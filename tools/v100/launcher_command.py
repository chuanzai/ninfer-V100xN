"""Shared argument construction for the graphical launchers."""

import hashlib
import os
import shlex
import subprocess
import json
from functools import lru_cache
from pathlib import Path

if __package__:
    from .launcher_resources import artifact_identity, artifact_objects, ram_kv_cap, MemoryEstimate
    from .launcher_sampling import SAMPLING_LIMITS
else:
    from launcher_resources import artifact_identity, artifact_objects, ram_kv_cap, MemoryEstimate
    from launcher_sampling import SAMPLING_LIMITS

ESP_VECTORS = Path(__file__).resolve().with_name('esp') / 'quasar-v3.f32'
QWEN4_MODEL = 'qwen4-35b-a3b'
QWEN4_NATIVE_CONTEXT = 1048576
QWEN4_THINKING_BUDGET = 30000
QWEN4_W8 = 'nvfp4-w8g128'
QWEN4_N8K16 = QWEN4_W8 + '-n8k16'
QWEN4_W13 = QWEN4_N8K16 + '-w13k32'
QWEN4_W2 = QWEN4_W13 + '-mtp-w2k4'
QWEN4_W16 = QWEN4_W2 + '-hcx-w16-draft'
QWEN4_FC32 = QWEN4_W16 + '-fc32'
QWEN4_WEIGHTS = ('nvfp4', QWEN4_W8, QWEN4_N8K16, QWEN4_W13, QWEN4_W2, QWEN4_W16, QWEN4_FC32)
QWEN4_DF2_PROFILES = {
    'tp4-dflash7': ('fixed', 1),
    'tp4-adaptive': ('throughput', 1),
    'tp4-dflash7-c8': ('fixed', 8),
    'tp4-adaptive-c8': ('throughput', 8),
}
QWEN4_TP2_FC32 = ('tp2-mtp4-1m', 'tp2-mtp4-32g', 'tp2-mtp3-1m', 'tp2-mtp4-bf16')
QWEN4_FROZEN_PROFILES = ('tp4-mtp4-frozen', 'tp4-mtp4-c8', 'tp4-adaptive-frozen', 'computer-use')
QWEN4_RECOMMENDED = {
    'tp4-mtp4-frozen': '★ 推荐 · TP4 全速 MTP4 · 1M',
    'tp2-mtp4-1m': '★ 推荐 · 双卡 16 GB · 1208 MTP4 · 1M KVMem · 280K 驻留',
    'tp2-mtp4-32g': '★ 推荐 · 双卡 32 GB · 1208 MTP4 · 1M 全显存',
}
QWEN4_PROFILES = (*dict.fromkeys((*QWEN4_RECOMMENDED, *QWEN4_FROZEN_PROFILES, *QWEN4_TP2_FC32)), 'native', 'tp2-mtp4', 'tp4-mtp4',
                  *QWEN4_DF2_PROFILES)
QWEN4_INDEX = 'model-bf16-fc32-index-mtp1208.ninfer'
QWEN4_W8_MODEL = 'model-w8-fc32-mtp1208.ninfer'
QWEN4_INDEX_DF2 = 'model-bf16-fc32-index-df2-mtp1208.ninfer'
QWEN4_W16_DF2 = 'model-w16-df2-mtp1208.ninfer'


def qwen4_draft_revision(artifact: Path) -> str:
    """Recognize known draft markers without scanning the full container."""
    marker = 'native/mtp/layers/0/self_attn/q_norm/weight'
    control = 'experimental/moe-controls/draft'
    objects = {x.get('name'): x for x in artifact_objects(artifact)}
    if marker not in objects:
        return 'unknown'
    with artifact.open('rb') as stream:
        prefix = stream.read(16)
        if prefix[:8] != b'NINFER\0\2':
            return 'unknown'
        base = (16 + int.from_bytes(prefix[8:], 'little') + 4095) // 4096 * 4096

        def digest(name, size):
            obj = objects[name]
            if obj.get('bytes') != size or type(obj.get('offset')) is not int or obj['offset'] < 0:
                return ''
            stream.seek(base + obj['offset'])
            return hashlib.sha256(stream.read(size)).hexdigest()

        stamp = digest(marker, 512)
        if stamp == '4ecf26611badd07daf29c5cf21093c6a5809f35fde22c8f73a9368c936daeb4c':
            return '1204'
        if stamp != 'b635fe5bfdd3d16d0000888aaece244c85c022591632c75b1dd1f6b04dfe5499':
            return 'unknown'
        if control in objects and digest(control, 8519680) != (
                '3c38c688ae198a23acc451d91d3295fcbc90a46f4ac2f844782254dcfe5e07f7'):
            return 'mixed'
        return '1208'


def qwen4_profile_artifact(repo: Path, profile: str, current: str) -> str:
    override = os.environ.get('NINFER_35B_ARTIFACT_' + profile.upper().replace('-', '_'))
    if override:
        return override
    if profile in QWEN4_TP2_FC32:
        name = QWEN4_INDEX if profile == 'tp2-mtp4-bf16' else QWEN4_W8_MODEL
    elif profile == 'tp4-adaptive-frozen':
        name = QWEN4_INDEX_DF2
    elif profile in QWEN4_FROZEN_PROFILES:
        override = os.environ.get('NINFER_35B_ARTIFACT_TP4_MTP4_FROZEN')
        if override:
            return override
        name = QWEN4_INDEX
    elif profile in QWEN4_DF2_PROFILES:
        name = QWEN4_W16_DF2
    elif profile in ('tp2-mtp4', 'tp4-mtp4'):
        # A manually selected W16 model can carry its own post-trained draft.
        candidate = local_path(repo, current)
        if candidate.is_file():
            try:
                if artifact_identity(candidate).get('weights_id') == QWEN4_W16:
                    return current
            except (OSError, ValueError):
                pass
        name = 'model-w16-mtp1208.ninfer'
    elif profile == 'native':
        name = 'model-nvfp4-mtp1208.ninfer'
    else:
        return current
    directory = local_path(repo, current).parent
    for folder in (directory, repo / 'models', repo / 'models/qwen4'):
        if (folder / name).is_file():
            return str(folder / name)
    return current


QWEN4_DF2_OPTIONS = {'qwen4_short_dense_attention': False, 'qwen4_df2_row_prefill': False, 'qwen4_df2_long_context': False}


def qwen4_defaults(repo: Path, artifact_override: str = '') -> dict:
    binaries = [repo / folder / 'apps/ninfer-serve' for folder in ('build-v100-qwen4', 'build-v100', 'build')]
    models = [repo / folder / name for name in (QWEN4_INDEX, QWEN4_INDEX_DF2, QWEN4_W8_MODEL, QWEN4_W16_DF2)
              for folder in ('models', 'models/qwen4')]
    models += [repo / 'models/model-bf16-fc32-index.ninfer',
              repo / 'models/model-bf16-fc32-index-df2.ninfer',
              repo / 'models/qwen4_35b_a3b_df2_fp8.ninfer',
              repo / 'models/qwen4_35b_a3b_nvfp4_qpn_hc16.ninfer',
              Path.home() / 'Models/NInfer/Qwen4-35B-A3B/qwen4_35b_a3b_nvfp4.ninfer']
    settings = {
        'model_profile': '35b', 'qwen4_profile': 'native', **QWEN4_DF2_OPTIONS,
        'binary': os.environ.get('NINFER_35B_BINARY') or str(next((p for p in binaries if p.is_file()), binaries[0])),
        'artifact': artifact_override or os.environ.get('NINFER_35B_ARTIFACT') or str(next((p for p in models if p.is_file()), models[0])),
        'host': '127.0.0.1', 'port': 6202, 'tp': '2', 'pp': '1', 'devices': '0,1',
        'max_context': 8192, 'kv_capacity': 'auto', 'kv_dtype': 'int8', 'prefill_chunk': 1024,
        'max_concurrency': 1, 'spec': 'mtp', 'draft_tokens': 4, 'adaptive_mtp': False,
        'draft_selection': 'fixed', 'draft_selection_interval': 512,
        'lm_head_draft': True, 'cuda_graph': True, 'vision': False, 'vision_device': 'cpu',
        'prefix_reuse': True, 'prefix_cache_tokens': 384000, 'default_max_tokens': 4096,
        'thinking_budget': QWEN4_THINKING_BUDGET,
        'esp_strength_percent': 0, 'ram_kv': False, 'volta_fast_decode': False,
        'volta_long_attention': False,
    }
    artifact = local_path(repo, settings['artifact'])
    profile = 'tp4-dflash7' if artifact.is_file() else 'tp4-mtp4-frozen'
    if artifact.is_file():
        try:
            identity = artifact_identity(artifact)
            if identity.get('model_id') == QWEN4_MODEL and identity.get('weights_id') == 'nvfp4':
                profile = 'native'
            elif identity.get('model_id') == QWEN4_MODEL and identity.get('weights_id') == QWEN4_W16:
                if not any(x.get('name') == 'dflash2/config.json' for x in artifact_objects(artifact)):
                    profile = 'tp4-mtp4'
            elif identity.get('model_id') == QWEN4_MODEL and identity.get('weights_id') == QWEN4_FC32:
                if any(x.get('name') == 'native/lm_head/weight' and x.get('format') == 'W8G128_F16S'
                       for x in artifact_objects(artifact)):
                    profile = 'tp2-mtp4-1m'
                else:
                    validate_frozen_artifact(artifact)
                    profile = 'tp4-mtp4-frozen'
        except (OSError, ValueError):
            # Keep the launcher usable while the user fixes an incomplete artifact.
            pass
    settings.update(qwen4_configuration(profile))
    if profile == 'tp4-mtp4':
        settings.update(max_context=262144, kv_capacity='262144', prefill_chunk=4096,
                        default_max_tokens=128000, greedy=True)
    return settings


def qwen4_configuration(profile: str) -> dict:
    """All launchers apply the same 35B execution settings, keeping local paths and API details."""
    if profile in QWEN4_FROZEN_PROFILES:
        result = qwen4_df2_configuration('tp4-adaptive')
        adaptive = profile == 'tp4-adaptive-frozen'
        result.update(qwen4_profile=profile, spec='dflash' if adaptive else 'mtp',
                      draft_tokens=7 if adaptive else 4, qwen4_short_dense_attention=True,
                      draft_selection='phase' if adaptive else 'fixed',
                      max_context=262144 if adaptive else QWEN4_NATIVE_CONTEXT,
                      kv_capacity=str(262144 if adaptive else QWEN4_NATIVE_CONTEXT))
        if profile == 'tp4-mtp4-c8':
            result.update(max_concurrency=8, max_context=4096, kv_capacity='4096',
                          prefill_chunk=2048, default_max_tokens=1024)
        if profile == 'computer-use':
            result.update(vision=True, vision_device='gpu-tp4', vision_max_tokens=4096,
                          no_thinking=True,
                          max_context=262144, kv_capacity='262144')
        return result
    if profile in QWEN4_TP2_FC32:
        ram = profile != 'tp2-mtp4-32g'
        # Leave room for a larger resident set on 16 GiB cards. BF16 needs
        # more space for the target head than the W8 profiles.
        chunk = 2560 if profile == 'tp2-mtp4-bf16' else 5632 if ram else 8192
        return qwen4_configuration('tp4-mtp4-frozen') | dict(
            qwen4_profile=profile, tp='2', devices='0,1', draft_tokens=3 if profile == 'tp2-mtp3-1m' else 4,
            prefill_chunk=chunk, ram_kv=ram, ram_window=280 * 1024 if ram else 0, ram_ratio='1', ram_budget='32000000000',
            kv_capacity='auto' if ram else str(QWEN4_NATIVE_CONTEXT), prefix_reuse=True,
            vision=True, vision_device='cpu', vision_max_tokens=4096,
            prefix_cache_tokens=QWEN4_NATIVE_CONTEXT)
    if profile in QWEN4_DF2_PROFILES:
        return qwen4_df2_configuration(profile)
    if profile not in QWEN4_PROFILES:
        raise ValueError('Unknown 35B execution profile')
    tp4 = profile == 'tp4-mtp4'
    settings = {
        'qwen4_profile': profile, 'tp': '4' if tp4 else '2', 'pp': '1',
        'devices': '0,1,2,3' if tp4 else '0,1', 'max_concurrency': 1,
        'spec': 'mtp', 'draft_tokens': 4, 'adaptive_mtp': False, 'lm_head_draft': True,
        'greedy': False,
        'cuda_graph': True, 'volta_fast_decode': profile != 'native',
        'draft_selection': 'fixed', 'draft_selection_interval': 512,
        'thinking_budget': QWEN4_THINKING_BUDGET, **QWEN4_DF2_OPTIONS,
    }
    if tp4:
        settings['ram_kv'] = False
    elif profile == 'tp2-mtp4':
        settings['vision'] = False
    else:
        settings.update(max_context=8192, kv_capacity='auto', prefill_chunk=1024,
                        ram_kv=False, prefix_reuse=True)
    return settings


def qwen4_backend_settings(spec: str) -> dict:
    """Manual backend edits leave the device, capacity and sampling choices intact."""
    result = {'qwen4_profile': 'native', 'draft_selection': 'fixed', 'draft_tokens': 4,
              'lm_head_draft': spec != 'none', **QWEN4_DF2_OPTIONS}
    if spec == 'dflash':
        result.update(draft_tokens=7)
    return result


def qwen4_df2_configuration(profile: str = 'tp4-dflash7') -> dict:
    policy, concurrency = QWEN4_DF2_PROFILES[profile]
    # KV is reserved per lane. Never inherit a long single-request capacity when
    # selecting the eight-request profile on four 16 GiB cards.
    batch = concurrency == 8
    fixed = policy == 'fixed'
    return {'qwen4_profile': profile, 'tp': '4', 'pp': '1', 'devices': '0,1,2,3',
            'spec': 'dflash', 'draft_tokens': 7, 'adaptive_mtp': False,
            'draft_selection': policy, 'draft_selection_interval': 512,
            'qwen4_short_dense_attention': fixed,
            'qwen4_df2_row_prefill': batch or fixed, 'qwen4_df2_long_context': fixed and not batch, 'max_concurrency': concurrency,
            'max_context': 4096 if batch else 262144, 'prefill_chunk': 2048 if batch else 4096,
            'kv_capacity': '4096' if batch else '262144', 'default_max_tokens': 1024 if batch else 128000,
            'lm_head_draft': True, 'cuda_graph': True, 'volta_fast_decode': True,
            'volta_long_attention': False, 'esp_strength_percent': 0,
            'kv_dtype': 'int8', 'vision': False,
            'vision_api_base_url': '', 'vision_api_model': '', 'ram_kv': False,
            'prefix_reuse': True, 'prefix_cache_tokens': 384000, 'presence_penalty': '', 'frequency_penalty': '',
            'greedy': True, 'no_thinking': False, 'thinking_budget': QWEN4_THINKING_BUDGET}


def validate_draft_selection(settings: dict) -> None:
    policy = settings.get('draft_selection', 'fixed')
    interval = settings.get('draft_selection_interval', 512)
    if policy not in ('fixed', 'acceptance', 'throughput', 'phase', 'phase-probe'):
        raise ValueError('Unknown draft selection policy')
    if policy in ('phase', 'phase-probe') and settings.get('qwen4_profile') != 'tp4-adaptive-frozen':
        raise ValueError('Phase selection requires the indexed TP4 adaptive preset')
    if type(interval) is not int or not 1 <= interval <= 2147483647:
        raise ValueError('Draft selection interval must be in [1,2147483647]')
    if policy != 'fixed' and (settings.get('model_profile') != '35b' or
            settings.get('spec') != 'dflash' or int(settings.get('draft_tokens', 0)) != 7 or
            settings.get('adaptive_mtp')):
        raise ValueError('Adaptive proposer selection requires Qwen4 DFlash2-7 and fixed native MTP4')


def validate_df2_companion(artifact: Path) -> None:
    """Check the embedded directory only. The Engine binds the resource and every payload."""
    objects = {obj.get('name', obj.get('id')): obj for obj in artifact_objects(artifact)}
    config = objects.get('dflash2/config.json', {})
    tensors = {name: obj for name, obj in objects.items() if name and name.startswith('dflash2/')
               and name != 'dflash2/config.json'}
    shapes = {'dflash2/fc/weight': [2048, 10240],
              'dflash2/candidate_selector/hidden_projection/weight': [256, 2048],
              'dflash2/candidate_selector/predecessor_codebook': [248320, 256],
              'dflash2/candidate_selector/successor_codebook': [248320, 256]}
    # Only the projection banks may use FP8. Selector, norms and conv bases
    # stay BF16 in all three storage profiles.
    qkvo = {f'dflash2/layers/{layer}/self_attn/{part}_proj/weight'
            for layer in range(5) for part in ('q', 'k', 'v', 'o')}
    projections = qkvo | {'dflash2/fc/weight'} | {
        f'dflash2/layers/{layer}/{part}/weight' for layer in range(5) for part in
        ('mlp/gate_proj', 'mlp/up_proj', 'mlp/down_proj',
         'attention_conv/kernel_projection', 'mlp_conv/kernel_projection')}
    fp8 = {name for name, obj in tensors.items() if obj.get('format') == 'FP8_E4M3FN_ROW_BF16S'}
    if (config.get('kind') != 'resource' or config.get('encoding') != 'raw-bytes-v1' or len(tensors) != 81 or
            any(tensors.get(name, {}).get('shape') != shape for name, shape in shapes.items()) or
            (fp8 and fp8 != qkvo and fp8 != projections) or
            any(obj.get('kind') != 'tensor' or
                (obj.get('format'), obj.get('layout')) != (
                    ('FP8_E4M3FN_ROW_BF16S', 'volta-qpn-n32-k128-v1') if name in fp8
                    else ('BF16', 'contiguous-le-v1')) for name, obj in tensors.items())):
        raise ValueError('Qwen4 DFlash2 requires an embedded FP8 projections, FP8 QKVO or BF16 companion '
                         '(81 tensors and config)')


def validate_frozen_artifact(artifact: Path) -> None:
    objects = {obj.get('name', obj.get('id')): obj for obj in artifact_objects(artifact)}
    required = {
        'native/lm_head/weight': ('BF16', 'contiguous-le-v1', [248320, 2048]),
        'native/mtp/lm_head/weight': ('W8G128_F16S', 'volta-w8-n32k16-v1', [248320, 2048]),
        'experimental/mtp4-fc-delta/down': ('FP32', 'contiguous-le-v1', [32, 2048]),
        'experimental/mtp4-fc-delta/up_transposed': ('FP32', 'contiguous-le-v1', [32, 2048]),
        'experimental/mtp4-fc-delta/proposal_gains': ('FP32', 'contiguous-le-v1', [3]),
        'native/lm_head/bound_index/codes': ('U8', 'contiguous-le-v1', [4, 1940, 128, 32, 8]),
        'native/lm_head/bound_index/factors': ('FP16', 'contiguous-le-v1', [4, 1940, 64, 32, 2]),
        'native/lm_head/bound_index/row_norms': ('FP32', 'contiguous-le-v1', [4, 62080, 2]),
    }
    for name, (fmt, layout, shape) in required.items():
        obj = objects.get(name, {})
        if (obj.get('kind'), obj.get('format'), obj.get('layout'), obj.get('shape')) != ('tensor', fmt, layout, shape):
            raise ValueError('Indexed FC32 requires original BF16 target, W8 MTP and embedded head bound index: ' + name)
    for layer in [*(str(i) for i in range(40)), 'draft']:
        name = 'experimental/moe-controls/' + ('draft' if layer == 'draft' else 'layers/' + layer)
        obj = objects.get(name, {})
        if (obj.get('format'), obj.get('layout'), obj.get('shape')) != ('FP16', 'contiguous-le-v1', [4, 65, 128, 8, 16]):
            raise ValueError('Indexed FC32 requires offline MoE controls: ' + name)


def validate_qwen4(settings: dict, artifact: Path) -> None:
    validate_draft_selection(settings)
    identity = artifact_identity(artifact)
    weights = identity.get('weights_id')
    if identity.get('model_id') != QWEN4_MODEL or weights not in QWEN4_WEIGHTS:
        raise ValueError('35B requires a registered Qwen4 NVFP4 .ninfer model')
    value = settings.get
    tp = int(value('tp', 2))
    concurrency = int(value('max_concurrency', 1))
    if (tp not in (1, 2, 4) or int(value('pp', 1)) != 1 or not 1 <= concurrency <= 8 or
            (concurrency > 1 and (tp != 4 or value('vision') or value('ram_kv') or
                                  value('vision_api_base_url', '').strip())) or
            value('kv_dtype') != 'int8' or any(value(key) for key in
            ('esp_strength_percent', 'volta_long_attention', 'adaptive_mtp'))):
        raise ValueError('Qwen4 requires TP1/TP2/TP4, PP1 and INT8 KV. Only TP4 text with GPU KV supports 2–8 requests')
    if value('vision') and value('vision_device') not in ('gpu', 'cpu', 'gpu-tp4'):
        raise ValueError('Qwen4 built-in image/video encoding requires a GPU or CPU tower')
    if value('vision') and value('vision_device') == 'gpu-tp4' and tp != 4:
        raise ValueError('gpu-tp4 requires four GPUs')
    spec = value('spec')
    profile = value('qwen4_profile', 'native')
    if spec == 'mtp' or value('draft_selection', 'fixed') != 'fixed':
        if qwen4_draft_revision(artifact) == 'mixed':
            raise ValueError('1208 MTP draft has incompatible MoE controls. Rebuild with update_mtp.')
    if profile == 'computer-use' and (not value('vision') or value('vision_device') != 'gpu-tp4' or
                                      value('draft_selection') != 'fixed'):
        raise ValueError('computer use requires fixed MTP4 and gpu-tp4 Vision')
    frozen = profile in QWEN4_FROZEN_PROFILES
    if value('qwen4_short_dense_attention') and not frozen and profile not in QWEN4_TP2_FC32 and (
            spec != 'dflash' or value('draft_selection', 'fixed') != 'fixed' or not value('volta_fast_decode')):
        raise ValueError('DF2 short dense attention requires fixed DFlash2-7 with Fast Decode')
    if value('qwen4_df2_long_context') and (
            spec != 'dflash' or value('draft_selection', 'fixed') != 'fixed' or tp != 4 or concurrency != 1 or
            profile not in QWEN4_DF2_PROFILES or not value('volta_fast_decode') or value('ram_kv')):
        raise ValueError('DF2 long context requires a fixed TP4/C1 W16 DF2 preset, Fast Decode and complete GPU KV')
    if value('qwen4_df2_row_prefill') and (
            (not frozen and (spec != 'dflash' or profile not in QWEN4_DF2_PROFILES)) or int(value('prefill_chunk')) <= 256):
        raise ValueError('Row prefill requires a W16 DF2 or indexed FC32 preset and a prefill chunk above 256')
    if spec not in ('none', 'mtp', 'dflash') or (spec == 'mtp' and not 1 <= int(value('draft_tokens')) <= 5):
        raise ValueError('Qwen4 supports None, native MTP with 1–5 drafts or TP4 DFlash2-7')
    if spec == 'dflash':
        if (tp != 4 or int(value('draft_tokens')) != 7 or value('ram_kv') or
                value('vision_api_base_url', '').strip() or not value('greedy')):
            raise ValueError('Qwen4 DFlash2-7 requires TP4, complete GPU KV and forced greedy sampling')
        for key in ('presence_penalty', 'frequency_penalty'):
            if str(value(key, '')).strip() and float(value(key)) != 0:
                raise ValueError('Qwen4 DFlash2-7 requires zero presence and frequency penalties')
        validate_df2_companion(artifact)
    capacity = value('kv_capacity', '').strip()
    chunk = int(value('prefill_chunk'))
    context = int(value('max_context'))
    ram = bool(value('ram_kv'))
    if (not 1 <= context <= QWEN4_NATIVE_CONTEXT or not 128 <= chunk <= 8192 or chunk % 128 or
            not ram and capacity not in ('', 'auto') and
            (not capacity.isdecimal() or not context <= int(capacity) <= QWEN4_NATIVE_CONTEXT)):
        raise ValueError('Qwen4 context and KV capacity must fit within 1,048,576 tokens; chunk must be 128–8192 in multiples of 128')
    if ram:
        if tp != 2 or value('vision') and value('vision_device') != 'cpu':
            raise ValueError('Qwen4 RAM-KV requires TP2 PP1 Text or CPU Vision with one request')
        ram_kv_cap(context, chunk, int(value('ram_window', 0)), str(value('ram_ratio', '1.7')))
        budget = str(value('ram_budget', '32000000000')).strip()
        if not budget.isdecimal() or not 0 < int(budget) < 2**64:
            raise ValueError('Qwen4 RAM-KV archive budget must be a positive uint64 byte count')
    tp2_fast = tp == 2 and (weights != QWEN4_FC32 or profile in QWEN4_TP2_FC32)
    if weights != 'nvfp4' and (tp != 4 and not tp2_fast or not value('volta_fast_decode')):
        raise ValueError('Qwen4 W8 and FC32 require TP2/TP4 Fast Decode with a compatible preset')
    if profile in QWEN4_TP2_FC32:
        if (weights != QWEN4_FC32 or tp != 2 or (ram and profile == 'tp2-mtp4-32g') or
                (value('vision') and value('vision_device') != 'cpu') or
                spec != 'mtp' or int(value('draft_tokens')) != (3 if profile == 'tp2-mtp3-1m' else 4) or
                not all(value(k) for k in ('greedy', 'lm_head_draft', 'cuda_graph', 'volta_fast_decode'))):
            raise ValueError('TP2 FC32 requires greedy text or CPU Vision MTP, preset KV mode, Fast Decode and CUDA Graph')
        if profile == 'tp2-mtp4-bf16':
            validate_frozen_artifact(artifact)
        elif not any(x.get('name') == 'native/lm_head/weight' and x.get('format') == 'W8G128_F16S'
                   for x in artifact_objects(artifact)):
            raise ValueError('This TP2 profile requires a W8 target head')
    elif frozen:
        adaptive = profile == 'tp4-adaptive-frozen'
        if (weights != QWEN4_FC32 or tp != 4 or concurrency != (8 if profile == 'tp4-mtp4-c8' else 1) or ram or
                value('vision_api_base_url', '').strip() or not value('greedy') or
                spec != ('dflash' if adaptive else 'mtp') or int(value('draft_tokens')) != (7 if adaptive else 4) or
                value('draft_selection', 'fixed') not in (('throughput', 'phase', 'phase-probe') if adaptive else ('fixed',)) or
                not all(value(key) for key in ('lm_head_draft', 'cuda_graph', 'volta_fast_decode'))):
            raise ValueError('Indexed FC32 requires FC32, preset concurrency, greedy, complete GPU KV and optimized MTP4/DF2')
        validate_frozen_artifact(artifact)
    elif profile == 'tp4-mtp4':
        if (weights not in (QWEN4_W16, QWEN4_FC32) or tp != 4 or value('spec') != 'mtp' or
                int(value('draft_tokens')) != 4 or not all(value(key) for key in
                ('lm_head_draft', 'cuda_graph', 'volta_fast_decode'))):
            raise ValueError('TP4 MTP4 requires a W16/FC32 artifact, Fast Decode, CUDA Graph and the optimized MTP4 proposal head')
    elif profile == 'tp2-mtp4':
        if (weights != QWEN4_W16 or tp != 2 or value('vision') or value('spec') != 'mtp' or
                int(value('draft_tokens')) != 4 or not all(value(key) for key in
                ('lm_head_draft', 'cuda_graph', 'volta_fast_decode'))):
            raise ValueError('TP2 W16 MTP4 requires its W16 artifact, text, Fast Decode, CUDA Graph and optimized MTP4')
    elif profile in QWEN4_DF2_PROFILES:
        if (weights != QWEN4_W16 or spec != 'dflash' or not all(value(key) for key in
                ('lm_head_draft', 'cuda_graph', 'volta_fast_decode'))):
            raise ValueError('TP4 DFlash2-7 preset requires W16, Fast Decode, CUDA Graph and optimized proposal head')
    elif profile != 'native' or weights == QWEN4_FC32:
        raise ValueError('FC32 requires the TP4 MTP4 profile')


def qwen4_arguments(settings: dict) -> list[str]:
    if settings.get('model_profile') != '35b':
        return []
    profile = settings.get('qwen4_profile')
    if profile in QWEN4_FROZEN_PROFILES + QWEN4_TP2_FC32:
        return ['--qwen4-short-dense-attention', '--qwen4-mtp4-draft-dense-attention',
                '--qwen4-mtp4-early-verify', '--qwen4-mtp4-long-context', '--qwen4-hcx-w16',
                *(['--qwen4-df2-row-prefill'] if settings.get('qwen4_df2_row_prefill') else [])]
    if settings.get('spec') == 'dflash':
        flags = ['--qwen4-hcx-w16'] if profile in QWEN4_DF2_PROFILES else []
        if settings.get('qwen4_short_dense_attention'):
            flags.append('--qwen4-short-dense-attention')
        if settings.get('qwen4_df2_long_context'):
            flags.append('--qwen4-df2-long-context')
        if settings.get('qwen4_df2_row_prefill'):
            flags.append('--qwen4-df2-row-prefill')
        return flags
    if profile == 'tp2-mtp4':
        return ['--qwen4-hcx-w16']
    if profile == 'tp4-mtp4':
        return ['--qwen4-short-dense-attention', '--qwen4-mtp4-draft-dense-attention',
                '--qwen4-mtp4-early-verify', '--qwen4-hcx-w16']
    return []


def esp_arguments(percent: int) -> list[str]:
    if not percent:
        return []
    return ['--esp-vectors', str(ESP_VECTORS), '--esp-strength', format(percent / 100, '.2g')]


def validate_esp(percent: int, tp: int, pp: int, concurrency: int, backend: str,
                 *, vision: bool, ram_kv: bool, fast_decode: bool, long_attention: bool) -> None:
    if not 0 <= percent <= 100:
        raise ValueError('ESP strength must be 0–100%')
    if not percent:
        return
    if tp not in (2, 4) or (pp, concurrency) != (1, 1) or backend not in ('none', 'mtp') or (
            vision or ram_kv or fast_decode or long_attention):
        raise ValueError('ESP requires QUASAR v3 TP2 or TP4 / PP1, one text request, None or MTP, '
                         'full GPU KV and standard attention/decode')
    if not ESP_VECTORS.is_file():
        raise ValueError(f'ESP calibration file is missing: {ESP_VECTORS}')


def local_path(repo: Path, value: str) -> Path:
    path = Path(value.strip()).expanduser()
    return path if path.is_absolute() else repo / path


def screen_profile(settings):
    return settings and settings.get('model_profile') == '35b' and settings.get('qwen4_profile') == 'computer-use'


def runtime_environment(repo: Path, binary: Path, settings=None) -> dict[str, str]:
    environment = os.environ.copy()
    if screen_profile(settings):
        environment['NINFER_QWEN4_SCREEN'] = '0'
    libraries = [repo / 'build/_deps/install/lib', Path('/usr/local/cuda-12.8/lib64')]
    cache = binary.parent.parent / 'CMakeCache.txt'
    if cache.is_file():
        for line in cache.read_text(encoding='utf-8').splitlines():
            if line.startswith('CMAKE_PREFIX_PATH:'):
                libraries.extend(Path(prefix) / 'lib' for prefix in line.split('=', 1)[1].split(';') if prefix)
                break
    parts = list(dict.fromkeys(str(path) for path in libraries if path.is_dir()))
    if environment.get('LD_LIBRARY_PATH'):
        parts.append(environment['LD_LIBRARY_PATH'])
    environment['LD_LIBRARY_PATH'] = ':'.join(parts)
    return environment


def build_command(repo: Path, settings: dict, request_log: Path, secrets: dict) -> list[str]:
    value = settings.__getitem__
    command = [str(local_path(repo, value('binary'))), str(local_path(repo, value('artifact'))),
               '--request-log-jsonl', str(request_log), '--log-stats-interval-ms', '1000']

    def option(flag, item):
        command.extend((flag, str(item)))

    for key, flag in (('host', '--host'), ('port', '--port'), ('tp', '--tp'),
                      ('devices', '--devices'), ('max_context', '--max-context'),
                      ('kv_dtype', '--kv-dtype'), ('prefill_chunk', '--prefill-chunk'),
                      ('max_concurrency', '--max-concurrency'), ('default_max_tokens', '--default-max-tokens')):
        option(flag, str(value(key)).strip())
    if settings.get('model_profile') == '35b' and os.environ.get('NINFER_35B_MODEL_ID'):
        option('--model-id', os.environ['NINFER_35B_MODEL_ID'])
    option('--prefix-cache-tokens', value('prefix_cache_tokens'))
    if str(value('pp')) != '1':
        option('--pp', value('pp'))
        option('--pipeline-chunks', value('pipeline_chunks'))
    if value('ram_kv'):
        option('--ram-kv-window', value('ram_window') or 'auto')
        option('--ram-kv-ratio', value('ram_ratio').strip())
        option('--ram-kv-budget-bytes', value('ram_budget').strip())
    elif value('kv_capacity').strip():
        option('--kv-capacity', value('kv_capacity').strip())
    spec = value('spec')
    if spec != 'none':
        option('--spec', spec)
        option('--draft-tokens', value('draft_tokens'))
        if spec == 'dflash':
            option('--draft-selection', settings.get('draft_selection', 'fixed'))
            option('--draft-selection-interval', settings.get('draft_selection_interval', 512))
        if spec == 'mtp' and value('adaptive_mtp'):
            command.append('--mtp-adaptive')
        if value('lm_head_draft'):
            command.append('--lm-head-draft')
    if value('vision'):
        command.append('--vision')
        option('--vision-device', value('vision_device'))
        option('--vision-max-tokens', value('vision_max_tokens'))
        if value('vision_device') == 'cpu':
            option('--pending-timeout-ms', 600000)
    if value('vision_api_base_url').strip():
        option('--vision-api-base-url', value('vision_api_base_url').strip())
        option('--vision-api-model', value('vision_api_model').strip())
        if secrets.get('vision_api_key'):
            option('--vision-api-key', secrets['vision_api_key'])
    if secrets.get('api_key'):
        option('--api-key', secrets['api_key'])
    if value('thinking_budget'):
        option('--thinking-budget', value('thinking_budget'))
    command.extend(esp_arguments(value('esp_strength_percent')))
    command.extend(qwen4_arguments(settings))
    no_reuse = not value('prefix_reuse')
    for enabled, flag in ((not value('cuda_graph'), '--no-cuda-graph'),
                          (no_reuse, '--no-prefix-reuse'),
                          (value('volta_long_attention'), '--volta-long-attention'),
                          (value('volta_fast_decode'), '--volta-fast-decode'),
                          (value('no_thinking'), '--no-thinking'),
                          (value('preserve_thinking'), '--preserve-thinking'),
                          (value('greedy'), '--greedy'), (value('cors'), '--cors')):
        if enabled:
            command.append(flag)
    for key in SAMPLING_LIMITS:
        if value(key).strip():
            option('--' + key.replace('_', '-'), value(key).strip())
    return command


def display_command(command: list[str], *, portable: bool = False, settings=None) -> str:
    redacted = list(command)
    if portable and '--request-log-jsonl' in redacted:
        index = redacted.index('--request-log-jsonl')
        del redacted[index:index + 2]
    for flag in ('--api-key', '--vision-api-key'):
        if flag in redacted:
            redacted[redacted.index(flag) + 1] = '<API_KEY>'
    return ('NINFER_QWEN4_SCREEN=0 ' if screen_profile(settings) else '') + shlex.join(redacted)

@lru_cache(maxsize=32)
def _qwen4_layout(repo, command, binary_mtime, artifact_mtime):
    try:
        result = subprocess.run([command[0], '--estimate-memory', *command[1:]], cwd=repo,
                                env=runtime_environment(repo, Path(command[0])),
                                capture_output=True, text=True, timeout=12)
    except subprocess.TimeoutExpired as error:
        raise ValueError('读取模型布局超时') from error
    if result.returncode:
        errors = [line for line in result.stderr.splitlines() if '[error]' in line]
        raise ValueError(errors[0] if errors else '显存规划失败，请检查程序版本与模型配置')
    return json.loads(result.stdout)


def automatic_tp2_window(settings):
    if settings.get('qwen4_profile') not in QWEN4_TP2_FC32:
        return False
    return not settings.get('ram_window') if settings.get('ram_kv') else settings.get('kv_capacity') == 'auto'


def estimate_qwen4(repo, settings, binary, resolved_window=0):
    dynamic = automatic_tp2_window(settings)
    if dynamic:
        # The offline planner has no CUDA context. Report the prefill floor
        # until the server publishes the window selected after weight upload.
        floor = int(settings['prefill_chunk']) + 8192
        if settings['ram_kv']:
            settings = settings | {'ram_window': resolved_window or floor}
        else:
            size = min(settings['max_context'], resolved_window or floor)
            settings = settings | {'max_context': size, 'kv_capacity': str(size)}
    # Run the configured planner, never a path entered in an unsubmitted form.
    command = build_command(repo, settings, Path('unused'), {})
    command[0] = str(binary)
    artifact = Path(command[1])
    rows = _qwen4_layout(repo, tuple(command), binary.stat().st_mtime_ns, artifact.stat().st_mtime_ns)
    return [MemoryEstimate(row['weights'], row['kv'], row['state'], row['workspace'],
                           row['workspace'], 0, (dynamic and not resolved_window) or
                           (not settings.get('ram_kv') and settings['kv_capacity'] == 'auto')) for row in rows]
