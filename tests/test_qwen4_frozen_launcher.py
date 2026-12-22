"""Admit the recovered numerical profile only with its actual artifact contract."""
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.v100.launcher_command import (QWEN4_FC32, QWEN4_W16, QWEN4_RECOMMENDED, qwen4_configuration,
                                        qwen4_arguments, qwen4_defaults, validate_qwen4)


class FrozenLauncher(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'model.ninfer'
        self.objects = []
        for name, fmt, layout, shape in (
            ('native/lm_head/weight', 'BF16', 'contiguous-le-v1', [248320, 2048]),
            ('native/mtp/lm_head/weight', 'W8G128_F16S', 'volta-w8-n32k16-v1', [248320, 2048]),
            ('experimental/mtp4-fc-delta/down', 'FP32', 'contiguous-le-v1', [32, 2048]),
            ('experimental/mtp4-fc-delta/up_transposed', 'FP32', 'contiguous-le-v1', [32, 2048]),
            ('experimental/mtp4-fc-delta/proposal_gains', 'FP32', 'contiguous-le-v1', [3]),
            ('native/lm_head/bound_index/codes', 'U8', 'contiguous-le-v1', [4, 1940, 128, 32, 8]),
            ('native/lm_head/bound_index/factors', 'FP16', 'contiguous-le-v1', [4, 1940, 64, 32, 2]),
            ('native/lm_head/bound_index/row_norms', 'FP32', 'contiguous-le-v1', [4, 62080, 2]),
        ):
            self.objects.append(dict(name=name, kind='tensor', format=fmt, layout=layout, shape=shape))
        for suffix in [*(f'layers/{i}' for i in range(40)), 'draft']:
            self.objects.append(dict(name='experimental/moe-controls/' + suffix, kind='tensor',
                                     format='FP16', layout='contiguous-le-v1', shape=[4, 65, 128, 8, 16]))

    def write(self, weights=QWEN4_FC32):
        data = json.dumps(dict(identity=dict(model_id='qwen4-35b-a3b', weights_id=weights),
                               objects=self.objects)).encode()
        self.path.write_bytes(struct.pack('<8sQ', b'NINFER\0\3', len(data)) + bytes(16) + data)

    def settings(self, profile):
        return dict(model_profile='35b', **qwen4_configuration(profile))

    def test_web_profiles_and_1208_artifact_switch(self):
        from types import SimpleNamespace
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/v100'))
        self.addCleanup(sys.path.pop, 0)
        import ninfer_web as web
        repo = self.path.parent
        (repo / 'models').mkdir()
        self.path = repo / 'models/model-bf16-fc32-index-mtp1208.ninfer'
        self.write()
        index = str(self.path)
        self.path = repo / 'models/model-w8-fc32-mtp1208.ninfer'
        self.objects = [dict(name='native/lm_head/weight', format='W8G128_F16S')]
        self.write()
        with patch.dict('os.environ', clear=True):
            self.assertEqual(list(QWEN4_RECOMMENDED), ['tp4-mtp4-frozen', 'tp2-mtp4-1m', 'tp2-mtp4-32g'])
            defaults = web.DEFAULTS | qwen4_defaults(repo)
            self.assertEqual(defaults['artifact'], index)
            app = SimpleNamespace(repo=repo, defaults={'35b': defaults})
            settings = defaults
            for profile, drafts, lanes in [('tp2-mtp3-1m', 3, 1), ('tp2-mtp4-1m', 4, 1),
                                           ('tp2-mtp4-32g', 4, 1), ('tp2-mtp4-bf16', 4, 1), ('tp4-mtp4-c8', 4, 8), ('tp4-mtp4-frozen', 4, 1)]:
                result = web.Handler.action(None, app, '/api/generate',
                    dict(model_profile='35b', profile=profile, settings=settings))
                settings = web.normalize(result['settings'], defaults)
                dual = profile.startswith('tp2')
                self.assertEqual(settings['artifact'], str(self.path) if dual and profile != 'tp2-mtp4-bf16' else index)
                validate_qwen4(settings, Path(settings['artifact']))
                command = web.build_command(repo, settings, repo / 'test.jsonl', {})
                self.assertEqual(command[command.index('--draft-tokens') + 1], str(drafts))
                self.assertEqual(settings['max_concurrency'], lanes)
                self.assertEqual(settings['max_context'], 4096 if lanes == 8 else 1048576)
                self.assertIn('--qwen4-mtp4-long-context', command)
                fit = dual and profile != 'tp2-mtp4-32g'
                self.assertNotIn('--no-prefix-reuse', command)
                self.assertEqual('--ram-kv-window' in command, fit)
                if dual:
                    self.assertIn('--vision', command)
                    self.assertEqual(command[command.index('--vision-device') + 1], 'cpu')
                    self.assertEqual(settings['prefix_cache_tokens'], 1048576)
                    with self.assertRaises(ValueError):
                        validate_qwen4(settings | {'vision_device': 'gpu'}, Path(settings['artifact']))
                    self.assertEqual(settings['prefill_chunk'], 2560 if profile == 'tp2-mtp4-bf16' else 5632 if fit else 8192)
                    for option in ('--lm-head-draft', '--greedy', '--volta-fast-decode', '--qwen4-hcx-w16',
                                   '--qwen4-short-dense-attention', '--qwen4-mtp4-draft-dense-attention',
                                   '--qwen4-mtp4-early-verify'):
                        self.assertIn(option, command)
                if profile == 'tp2-mtp4-32g':
                    self.assertEqual(command[command.index('--kv-capacity') + 1], '1048576')
                if fit:
                    window = 'auto'
                    self.assertEqual(settings['ram_window'], 286720)
                    self.assertEqual(settings['ram_ratio'], '1')
                    self.assertNotIn('--kv-capacity', command)
                    self.assertEqual(command[command.index('--ram-kv-window') + 1], '286720')
                    dense = settings | {'ram_kv': False}
                    validate_qwen4(dense, Path(settings['artifact']))
                    cmd = web.build_command(repo, dense, repo / 'test.jsonl', {})
                    self.assertEqual(cmd[cmd.index('--kv-capacity') + 1], window)
                    self.assertEqual(settings['kv_capacity'], window)
                    with self.assertRaises(ValueError):
                        validate_qwen4(settings, self.path if profile == 'tp2-mtp4-bf16' else Path(index))
                if lanes == 8:
                    with self.assertRaises(ValueError):
                        validate_qwen4(settings | dict(vision=True), Path(index))

    def test_tp2_memory_plan(self):
        from tools.v100.launcher_resources import qwen4_tp2_host_plan
        objects = [{'name': 'native/model/visual/weight', 'bytes': 200},
                   {'name': 'native/model/language_model/embed_tokens/weight', 'bytes': 100},
                   {'name': 'native/model/language_model/layers/1/ple/ple_embedding/ngram_embedding/shard_0/weight',
                    'bytes': 300}]
        with patch('tools.v100.launcher_resources.artifact_objects', return_value=objects):
            settings = qwen4_configuration('tp2-mtp4-1m')
            self.assertEqual(qwen4_tp2_host_plan(self.path, settings),
                             dict(mapped=400, vision=400, archive=12180258816, branches=13024 * 1048576))
            settings.update(ram_kv=False, vision=False, prefix_reuse=False)
            self.assertEqual(qwen4_tp2_host_plan(self.path, settings),
                             dict(mapped=400, vision=0, archive=0, branches=0))

    def test_computer_use_matches_recommended_mtp4(self):
        self.write()
        base = self.settings('tp4-mtp4-frozen')
        settings = self.settings('computer-use')
        validate_qwen4(settings, self.path)
        self.assertEqual(settings, base | dict(qwen4_profile='computer-use',
            max_context=262144, kv_capacity='262144', vision=True,
            vision_device='gpu-tp4', vision_max_tokens=4096, no_thinking=True))
        self.assertEqual(qwen4_arguments(settings), qwen4_arguments(base))

    def test_default_follows_embedded_index(self):
        with patch.dict('os.environ', NINFER_35B_ARTIFACT=str(self.path)):
            self.write()
            settings = qwen4_defaults(self.path.parent)
            self.assertEqual(settings['qwen4_profile'], 'tp4-mtp4-frozen')
            validate_qwen4(settings, self.path)
            self.objects = [x for x in self.objects if not x['name'].endswith('/row_norms')]
            self.write()
            self.assertNotEqual(qwen4_defaults(self.path.parent)['qwen4_profile'], 'tp4-mtp4-frozen')
            self.write(QWEN4_W16)
            self.assertEqual(qwen4_defaults(self.path.parent)['qwen4_profile'], 'tp4-mtp4')
            self.objects.append(dict(name='dflash2/config.json', kind='resource'))
            self.write(QWEN4_W16)
            self.assertEqual(qwen4_defaults(self.path.parent)['qwen4_profile'], 'tp4-dflash7')

    def test_native_command_and_missing_index_rejection(self):
        self.write()
        settings = self.settings('tp4-mtp4-frozen')
        validate_qwen4(settings, self.path)
        flags = qwen4_arguments(settings)
        for flag in ('--qwen4-mtp4-long-context', '--qwen4-mtp4-early-verify',
                     '--qwen4-mtp4-draft-dense-attention', '--qwen4-hcx-w16'):
            self.assertIn(flag, flags)
        self.assertEqual((settings['draft_tokens'], settings['draft_selection']), (4, 'fixed'))
        self.assertEqual((settings['max_context'], settings['kv_capacity']), (1048576, '1048576'))
        self.objects = [x for x in self.objects if not x['name'].endswith('/row_norms')]
        self.write()
        with self.assertRaisesRegex(ValueError, 'embedded head bound index'):
            validate_qwen4(settings, self.path)

    def test_adaptive_requires_companion_and_same_native_flags(self):
        self.write()
        settings = self.settings('tp4-adaptive-frozen')
        with self.assertRaisesRegex(ValueError, 'embedded FP8'):
            validate_qwen4(settings, self.path)
        # The existing real companion schema tests cover all 82 objects.
        with patch('tools.v100.launcher_command.validate_df2_companion') as companion:
            validate_qwen4(settings, self.path)
            companion.assert_called_once_with(self.path)
            for policy in ('phase', 'phase-probe'):
                for device in ('cpu', 'gpu', 'gpu-tp4'):
                    validate_qwen4(settings | {'vision': True, 'vision_device': device, 'draft_selection': policy}, self.path)
                validate_qwen4(settings | {'draft_selection': policy}, self.path)
                with self.assertRaisesRegex(ValueError, 'indexed TP4'):
                    validate_qwen4(settings | {'draft_selection': policy, 'qwen4_profile':'tp4-adaptive'}, self.path)
        self.assertEqual(qwen4_arguments(settings), qwen4_arguments(self.settings('tp4-mtp4-frozen')))
        self.assertEqual((settings['draft_tokens'], settings['draft_selection']), (7, 'phase'))
        self.assertEqual((settings['max_context'], settings['kv_capacity']), (262144, '262144'))

    def test_changed_artifact_and_unsupported_runtime_rejected(self):
        settings = self.settings('tp4-mtp4-frozen')
        self.write(QWEN4_W16)
        with self.assertRaisesRegex(ValueError, 'requires FC32'):
            validate_qwen4(settings, self.path)
        self.write()
        validate_qwen4(settings | {'vision': True, 'vision_device': 'gpu'}, self.path)
        for key, bad in [('greedy', False), ('max_concurrency', 2),
                         ('draft_tokens', 5), ('cuda_graph', False)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_qwen4(settings | {key: bad}, self.path)
        self.objects[-1]['shape'] = [4, 64, 128, 8, 16]
        self.write()
        with self.assertRaisesRegex(ValueError, 'offline MoE controls'):
            validate_qwen4(settings, self.path)


if __name__ == '__main__':
    unittest.main()
