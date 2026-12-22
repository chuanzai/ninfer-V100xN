"""MTP transfers must refresh the draft controls while preserving companion bytes."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.artifact.container import Artifact, TensorSpec, write_artifact
from tools.convert.qwen4_35b_a3b import update_mtp as updater


class UpdateDraft(unittest.TestCase):
    def test_update_preserves_companion_and_separate_head(self):
        with tempfile.TemporaryDirectory() as folder:
            source, base, output = (Path(folder) / k for k in ('source', 'old', 'updated'))
            mlp = 'native/mtp/layers/0/mlp/'
            names = [('gate', 256), ('shared_expert_gate', 1), ('shared_expert/gate_proj', 512),
                     ('shared_expert/up_proj', 512)]
            specs = [TensorSpec(mlp + k + '/weight', (n, 2048), 'BF16', 'contiguous-le-v1')
                     for k, n in names]
            specs += [TensorSpec(f'native/mtp/test/{i}', (1,), 'BF16', 'contiguous-le-v1')
                      for i in range(41)]
            values = [(s, bytes.fromhex('803f') * (s.shape[0] * s.shape[-1])) for s in specs]
            write_artifact(source, updater.W16_FC, values)
            keep = [(TensorSpec(name, (1,), 'BF16', 'contiguous-le-v1'), b'ab')
                    for name in ('native/mtp/lm_head/weight', 'dflash2/fc/weight')]
            control = TensorSpec(updater.CONTROL, (4, 65, 128, 8, 16), 'FP16', 'contiguous-le-v1')
            write_artifact(base, updater.W16_FC, keep + [(s, bytes(len(v))) for s, v in values]
                           + [(control, bytes(8519680))])
            with self.assertRaises(ValueError):
                updater.update(base, source, output)
            self.assertFalse(output.exists())
            with patch.object(updater, 'SOURCE_SHA256', hashlib.sha256(source.read_bytes()).hexdigest()):
                updater.update(base, source, output)
            with Artifact(output) as result:
                for obj, value in keep + values:
                    with result.payload(obj.name) as data:
                        self.assertEqual(data, value)
                with result.payload(updater.CONTROL) as data:
                    self.assertEqual(data, updater.packed_bank(result, mlp.rstrip('/')))
                    self.assertNotEqual(data, bytes(len(data)))
            with Artifact(base) as original, original.payload(updater.CONTROL) as data:
                self.assertEqual(data, bytes(len(data)))
