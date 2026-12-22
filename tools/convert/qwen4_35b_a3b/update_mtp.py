"""Copy the verified 1208 draft into a separate W16 or FC32 companion container."""

import argparse
from dataclasses import replace
import hashlib
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from tools.artifact.container import Artifact
from tools.convert.qwen4_35b_a3b.moe_controls import W16, W16_FC, packed_bank


SOURCE_SHA256 = '9d2a8c447c463c9e4df25e6075ef2cc1ceb358ac75014fb12a654402cc8d0751'
CONTROL = 'experimental/moe-controls/draft'


def update(base: Path, source: Path, output: Path):
    if output.exists():
        raise FileExistsError(output)
    with source.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != SOURCE_SHA256:
            raise ValueError('Use the verified W8 FC32 1208 file from apply_mtp.py')
    with Artifact(source) as donor, Artifact(base) as original:
        if original.identity not in (W16, W16_FC):
            raise ValueError('Expected a Qwen4 W16 or FC32 container')
        names = [o.name for o in donor.objects if o.name.startswith(
            ('native/mtp/', 'experimental/hcx-w16/draft/'))]
        if len(names) != 45:
            raise ValueError('Unexpected 1208 draft inventory')
        for name in names:
            obj = original.find(name)
            if obj != replace(donor.find(name), offset=obj.offset):
                raise ValueError(f'Incompatible draft layout for {name}')
        controls = None
        if any(o.name == CONTROL for o in original.objects):
            controls = packed_bank(donor, 'native/mtp/layers/0/mlp')
            obj = original.find(CONTROL)
            if (obj.shape, obj.format, obj.layout, obj.bytes) != (
                    (4, 65, 128, 8, 16), 'FP16', 'contiguous-le-v1', len(controls)):
                raise ValueError('Incompatible draft controls')
        with TemporaryDirectory(dir=output.parent) as folder:
            temp = Path(folder) / 'model.partial'
            shutil.copyfile(base, temp)
            with temp.open('r+b') as out:
                for name in names:
                    out.seek(original.payload_offset + original.find(name).offset)
                    with donor.payload(name) as payload:
                        out.write(payload)
                if controls is not None:
                    out.seek(original.payload_offset + original.find(CONTROL).offset)
                    out.write(controls)
                out.flush()
                os.fsync(out.fileno())
            with Artifact(temp) as result:
                for name in names:
                    with donor.payload(name) as expected, result.payload(name) as actual:
                        if expected != actual:
                            raise ValueError(f'Draft mismatch for {name}')
                if controls is not None:
                    with result.payload(CONTROL) as actual:
                        if controls != actual:
                            raise ValueError('Stale draft controls')
            os.link(temp, output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('base', 'source', 'output'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    update(args.base, args.source, args.output)
