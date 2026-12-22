"""Repack the published Agentic387 v3 NVFP4 file into the Volta W16 v2 profile."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tools.artifact.container import Artifact, ResourceSpec, TensorSpec
from . import hcx_w16 as hc
from .pack import pack_codes, pack_scales, pack_hc_up, pack_draft_w2, repack_tp4_w13
from .w8g128 import FORMAT, HEAD_LAYOUT, ROW_LAYOUT, TILE_LAYOUT, encode_tile_rows

# This pins the recipe, bindings, tensor geometry and layout, including proposal aliases.
DIRECTORY_SHA = '9f65689eb337efc4eb2c4f33414b88e0f08dc03fa8ed2852b52233a8152ae331'
DIRECT = 'contiguous-le-v1'
TEXT = 'native/model/language_model/'
PLE = TEXT + 'layers/1/ple/ple_embedding/'
# Neroued/ninfer src/core/nf4.h, ordered by the stored low-even nibble.
NF4 = np.array([
    0xbf800000, 0xbf3239b1, 0xbf066b30, 0xbeca32a0, 0xbe91a24d, 0xbe3d353f, 0xbdba7871, 0,
    0x3da2faff, 0x3e24cae3, 0x3e7c04dd, 0x3ead033a, 0x3ee1a4b8, 0x3f1007ab, 0x3f3913b3, 0x3f800000,
], dtype='<u4').view('<f4')
FP4 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def e4m3_table():
    code = np.arange(128)
    e = code >> 3
    positive = np.ldexp((code & 7) + 8 * (e > 0), np.maximum(e, 1) - 10).astype('<f4')
    positive[127] = np.nan
    return np.concatenate((positive, -positive))


FP8 = e4m3_table()


def bf16(values):
    values = np.asarray(values, dtype='<f4')
    if not np.isfinite(values).all():
        raise ValueError('nonfinite decoded weight')
    bits = values.view('<u4')
    return ((bits + 32767 + ((bits >> 16) & 1)) >> 16).astype('<u2')


def row_split(data, rows, width, bits):
    group = 32 if bits == 8 else 64
    padded = (width + 127) // 128 * 128
    count = rows * padded
    scale_offset = count * bits // 8
    scales = np.frombuffer(data, '<f2', offset=scale_offset).reshape(-1, 1)
    if bits == 8:
        codes = np.frombuffer(data, 'i1', count)
    else:
        low = np.frombuffer(data, 'u1', count // 2)
        codes = np.empty(count, dtype='i1')
        codes[::2], codes[1::2] = low & 15, low >> 4
        if bits > 4:
            high = np.frombuffer(data, 'u1', scale_offset - count // 2, count // 2)
            stride = 8 // (bits - 4)
            for i in range(stride):
                codes[i::stride] |= ((high >> (i * (bits - 4))) & ((1 << (bits - 4)) - 1)) << 4
        sign = 1 << (bits - 1)
        codes = (codes ^ sign) - sign
    values = codes.reshape(-1, group).astype('<f4') * scales
    return bf16(values.reshape(rows, padded)[:, :width])


def unpack_scales(data, matrices, rows, width):
    scales = np.frombuffer(data, 'u1').reshape(-1, width // 64, 32, 4, 4)
    if scales.max() > 126:
        raise ValueError('invalid NVFP4 block scale')
    return scales.transpose(0, 3, 2, 1, 4).reshape(matrices, rows, width // 16)


def tokenizer(data):
    vocab = json.loads(data)['model']['vocab']
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    decoder = {chr(b): b for b in visible}
    decoder.update({chr(256 + i): b for i, b in enumerate(b for b in range(256) if b not in visible)})
    if sorted(vocab.values()) != list(range(248044)):
        raise ValueError('unexpected BPE inventory')
    return b''.join(base64.b64encode(bytes(decoder[c] for c in token)) + b' %d\r\n' % rank
                    for token, rank in sorted(vocab.items(), key=lambda x: x[1]))


class Source:
    def __init__(self, stream):
        self.stream = stream
        prefix = stream.read(32)
        n = int.from_bytes(prefix[8:16], 'little')
        if prefix[:8] != b'NINFER\0\3' or n != 1639217:
            raise ValueError('expected Agentic387 v3')
        raw = stream.read(n)
        if hashlib.sha256(prefix + raw).hexdigest() != DIRECTORY_SHA:
            raise ValueError('unsupported v3 directory')
        self.base = (32 + n + 4095) // 4096 * 4096
        self.directory = json.loads(raw)
        if stream.seek(0, 2) != self.base + self.directory['files'][0]['payload_bytes']:
            raise ValueError('truncated or oversized Agentic387 file')
        self.objects = {x['id']: x for x in self.directory['objects']}
        self.bind = self.directory['bindings']
        self.aux = {use['parameter']: use['auxiliaries']['activation_input_divisor']['object']
                    for use in self.directory['uses'] if 'activation_input_divisor' in use.get('auxiliaries', {})}
        self.shards = [x['object'] for x in self.bind['text/layers/1/ple/table']['parts']]

    def read(self, key, offset=0, length=None):
        obj = self.objects[key]
        if length is None:
            length = obj['bytes'] - offset
        if offset < 0 or length < 0 or offset + length > obj['bytes']:
            raise ValueError(key)
        self.stream.seek(self.base + obj['offset'] + offset)
        data = self.stream.read(length)
        if len(data) != length:
            raise EOFError(key)
        return data

    def divisor(self, key, count=1):
        values = np.frombuffer(self.read(key, self.objects[key]['bytes'] - 4 * count), '<f4')
        if not np.all(np.isfinite(values) & (values > 0)):
            raise ValueError('invalid divisor ' + key)
        return values

    def words(self, role):
        binding = self.bind[role]
        part, = binding.get('parts', [binding])
        key = part['object']
        obj = self.objects[key]
        fmt = obj['format']
        start, end = part.get('range', (0, int(np.prod(obj['shape']))))
        if fmt in ('bf16', 'fp32'):
            size = 2 if fmt == 'bf16' else 4
            buf = self.read(key, start * size, (end - start) * size)
            return np.frombuffer(buf, '<u2') if size == 2 else bf16(np.frombuffer(buf, '<f4'))
        rows, width = obj['shape']
        if fmt == 'fp8_e4m3fn_row_bf16':
            if start % width or end % width:
                raise ValueError('partial FP8 row')
            codes = np.frombuffer(self.read(key, start, end-start), 'u1').reshape(-1, width)
            scale = np.frombuffer(self.read(key, rows*width + start//width*2, (end-start)//width*2), '<u2')
            factors = (scale.astype('<u4') << 16).view('<f4')
            result = np.empty_like(codes, dtype='<u2')
            for i in range(0, len(codes), 1024):
                result[i:i+1024] = bf16(FP8[codes[i:i+1024]] * factors[i:i+1024, None])
            return result.ravel()
        if fmt.startswith('q'):
            return row_split(self.read(key), rows, width, int(fmt[1])).ravel()[start:end]
        raise ValueError(role)

    def experts(self, layer, down, field):
        prefix = layer + '/moe/experts/'
        role = prefix + ('down' if down else 'gate')
        key = self.bind[role]['object'] if down else self.bind[role]['parts'][0]['object']
        count, rows, width = self.objects[key]['shape']
        divisors = self.divisor(key, count)
        if field == 'weight_scale_2':
            yield np.repeat(1 / divisors, 1 if down else 2).tobytes()
            return
        if field == 'input_scale':
            factors = [1 / self.divisor(self.aux[prefix + k])[0] for k in (('down',) if down else ('gate', 'up'))]
            yield np.tile(np.array(factors, '<f4'), count).tobytes()
            return
        size = rows * width
        for i in range(count):
            if field in ('weight', 'draft'):
                data = self.read(key, i * size//2, size//2)
            if field in ('weight_scale', 'draft'):
                scales = unpack_scales(self.read(key, count*size//2 + i*size//16, size//16), 1, rows, width)
            if field == 'draft':
                pairs = np.frombuffer(data, 'u1').reshape(-1, 8)
                factors = FP8[scales].reshape(-1, 1) / divisors[i]
                values = np.empty((len(pairs), 16), '<f4')
                values[:, ::2] = FP4[pairs & 15] * factors
                values[:, 1::2] = FP4[pairs >> 4] * factors
                words = bf16(values).tobytes()
                yield pack_draft_w2(memoryview(words)) if down else words
            else:
                codes = field == 'weight'
                packed = pack_codes(data, rows, width) if codes else pack_scales(scales.tobytes(), rows, width)
                yield packed if down else repack_tp4_w13(memoryview(packed), 8 if codes else 1)

    def ple_shard(self, key, multiplier):
        table = ple_table(self.divisor(key)[0], multiplier)
        rows = 1250028
        for page in range(0, (rows+55)//56, 1024):
            n = min(1024, (rows+55)//56-page)
            buf = self.read(key, page*4096, n*4096)
            pages = np.frombuffer(buf, 'u1').reshape(n, 4096)
            data = pages[:, :56*72].reshape(-1, 72)[:rows-page*56]
            if data[:, 64:].max() > 126:
                raise ValueError('invalid PLE scale')
            # Each lookup yields two adjacent E4M3 words, in low-nibble-first order.
            yield table[data[:, 64:, None], data[:, :64].reshape(-1, 8, 8)].tobytes()


def ple_table(divisor, multiplier):
    values = FP8[:127, None].astype('f8') * NF4[None, :] / divisor
    rounded = (bf16(values).astype('<u4') << 16).view('<f4') / multiplier
    upper = np.minimum(126, np.searchsorted(FP8[:127], abs(rounded)))
    lower = np.maximum(0, upper - 1)
    dl, du = abs(rounded) - FP8[lower], FP8[upper] - abs(rounded)
    codes = np.where((dl < du) | ((dl == du) & (lower % 2 == 0)), lower, upper)
    codes |= np.signbit(rounded).astype(int) << 7
    return (codes[:, None, :] + 256 * codes[:, :, None]).astype('<u2').reshape(127, 256)


def packed_words(words, layout):
    scales = []
    for first in range(0, len(words), 1024):
        block, scale = encode_tile_rows(words[first:first+1024], layout=layout)
        yield block.tobytes()
        scales.append(scale.tobytes())
    yield b''.join(scales)


def projection(source, spec, roles):
    parts = [source.words(role) for role in roles]
    if spec.name.endswith('/self_attn/q_proj/weight'):
        words = np.stack([p.reshape(16, 256, 2048) for p in parts], axis=1)
    elif spec.name.endswith('/conv1d/weight'):
        words = parts[0].reshape(4, -1).T
    elif spec.name.endswith('/input_mix_weight_up/weight'):
        return pack_hc_up(parts[0].tobytes())
    else:
        words = parts[0] if len(parts) == 1 else np.concatenate(parts)
    words = words.reshape(spec.shape)
    return packed_words(words, spec.layout) if spec.format == FORMAT else words.tobytes()


def projections():
    yield TEXT+'embed_tokens/weight', (248320, 2048), DIRECT, ['text/token_embedding']
    yield 'native/lm_head/weight', (248320, 2048), HEAD_LAYOUT, ['text/output_head']
    for name, role, shape in [('pre_fc_norm_embedding', 'pre_fc_embedding_norm', (2048,)),
                              ('pre_fc_norm_hidden', 'pre_fc_hidden_norm', (8192,)),
                              ('fc_embedding', 'fc_embedding', (2048, 2048)),
                              ('fc_hidden', 'fc_hidden', (2048, 2048))]:
        yield 'native/mtp/'+name+'/weight', shape, DIRECT if len(shape)==1 else ROW_LAYOUT, ['mtp/'+role]
    for family, root, count, layout in [('text/', TEXT, 40, TILE_LAYOUT), ('mtp/', 'native/mtp/', 1, ROW_LAYOUT)]:
        for i in range(-1, count):
            suffix = '' if i < 0 else f'layers/{i}/'
            dst, src = root+suffix, family+suffix
            connections = [('hyper_connection_mixer', 'final_hc')] if i < 0 else [
                ('attn_hyper_connection', 'attention_hc'), ('mlp_hyper_connection', 'moe_hc')]
            for block, group in connections:
                for name, role, shape in [('hc_norm', 'norm', (8192,)), ('input_mix_weight_down', 'down', (256, 8192)),
                                          ('input_mix_weight_up', 'up', (128, 16, 4, 256)),
                                          ('block_inject_weight', 'inject', (4, 8192))]:
                    if i >= 0 or role != 'inject':
                        yield dst+block+'/'+name+'/weight', shape, DIRECT, [src+group+'/'+role]
            if i < 0:
                continue
            for name, role, rows, width in [('gate', 'router', 256, 2048), ('shared_expert_gate', 'shared_score', 1, 2048),
                                           ('shared_expert/gate_proj', 'shared/gate', 512, 2048),
                                           ('shared_expert/up_proj', 'shared/up', 512, 2048),
                                           ('shared_expert/down_proj', 'shared/down', 2048, 512)]:
                yield dst+'mlp/'+name+'/weight', (rows, width), DIRECT, [src+'moe/'+role]
            if family == 'mtp/' or i % 4 == 3:
                for name, shape, roles in [
                        ('q_proj', (8192, 2048), ['query', 'output_gate']),
                        ('k_proj', (512, 2048), ['key']), ('v_proj', (512, 2048), ['value']),
                        ('o_proj', (2048, 4096), ['output']), ('indexer/index_qk_proj', (640, 2048), ['index_query', 'index_key']),
                        ('k_norm', (256,), ['key_norm']), ('q_norm', (256,), ['query_norm']),
                        ('indexer/k_layernorm', (128,), ['index_key_norm']), ('indexer/q_layernorm', (128,), ['index_query_norm'])]:
                    yield dst+'self_attn/'+name+'/weight', shape, layout if len(shape)==2 else DIRECT, [
                        src+'attention/'+r for r in roles]
            else:
                for name, shape, roles in [
                        ('in_proj_qkv/weight', (8192, 2048), ['query','key','value']),
                        ('in_proj_z/weight', (4096, 2048), ['z']), ('out_proj/weight', (2048, 4096), ['output']),
                        ('in_proj_a/weight', (32, 2048), ['a_projection']), ('in_proj_b/weight', (32, 2048), ['b_projection']),
                        ('A_log', (32,), ['a_log']), ('dt_bias', (32,), ['dt_bias']),
                        ('norm/weight', (128,), ['norm']), ('conv1d/weight', (8192, 1, 4), ['convolution'])]:
                    packed = len(shape)==2 and shape[0]>32
                    yield dst+'linear_attn/'+name, shape, layout if packed else DIRECT, [src+'gdn/'+r for r in roles]
    for name, role, shape in [('key_proj', 'key', (8192, 2048)), ('value_proj', 'value', (2048, 2048)),
                              ('conv1d', 'convolution', (8192, 1, 4)),
                              *((s, s, (8192,)) for s in ('norm_key','norm_query','norm_conv'))]:
        yield TEXT+'layers/1/ple/'+name+'/weight', shape, DIRECT, ['text/layers/1/ple/'+role]
    vis = 'native/model/visual/'
    yield vis+'pos_embed/weight', (2304,1152), DIRECT, ['vision/position_embedding']
    for field, bias in [('weight', ''), ('bias', '_bias')]:
        yield vis+'patch_embed/proj/'+field, (1152,) if bias else (1152,3,2,16,16), DIRECT, ['vision/patch_embedding'+bias]
        for i in range(27):
            for name, shape, roles in [('norm1', (1152,), ['norm1_'+field]), ('norm2', (1152,), ['norm2_'+field]),
                                       ('attn/qkv', (3456,1152), ['attention/'+r+bias for r in ('query','key','value')]),
                                       ('attn/proj', (1152,1152), ['attention/output'+bias]),
                                       ('mlp/linear_fc1', (4304,1152), ['mlp/fc1'+bias]),
                                       ('mlp/linear_fc2', (1152,4304), ['mlp/fc2'+bias])]:
                yield vis+f'blocks/{i}/'+name+'/'+field, shape[:1] if bias else shape, DIRECT, [
                    f'vision/layers/{i}/'+r for r in roles]
        for name, role, shape in [('norm', 'norm_'+field, (1152,)), ('linear_fc1', 'fc1'+bias, (4608,4608)),
                                  ('linear_fc2', 'fc2'+bias, (2048,4608))]:
            yield vis+'merger/'+name+'/'+field, shape[:1] if bias else shape, DIRECT, ['vision/merger/'+role]


def entries(source):
    components = source.directory['components']
    config = {'model_type': 'qwen4_moe', 'text_config': components['text']['config'],
              'vision_config': components['vision']['config']}
    resources = {
        'model/config.json': json.dumps(config).encode(),
        'model/quantization.json': json.dumps({'source': source.directory['provenance'],
            'conversion': 'Agentic387 v3 to W16, W8 target and draft head, FP8 PLE'}).encode(),
        'frontend/tiktoken.model': tokenizer(source.read('resource/text/tokenizer.json')),
        'frontend/tokenizer_config.json': source.read('resource/text/tokenizer_config.json'),
        'frontend/generation_config.json': source.read('resource/text/generation_config.json'),
    }
    for name, data in resources.items():
        yield ResourceSpec(name, 'raw-bytes-v1', len(data)), lambda data=data: data
    for name, shape, layout, roles in projections():
        spec = TensorSpec(name, shape, 'BF16' if layout == DIRECT else FORMAT, layout)
        yield spec, lambda spec=spec, roles=roles: projection(source, spec, roles)
    for down, name, shape, fmt in [(False, 'gate_up_proj', (256,1024,2048), 'BF16'),
                                    (True, 'down_proj_fp16_k4pair', (256,2048,64,16), 'U8')]:
        yield TensorSpec('native/mtp/layers/0/mlp/experts/'+name, shape, fmt, DIRECT), (
            lambda down=down: source.experts('mtp/layers/0', down, 'draft'))
    for i in range(40):
        layer = f'text/layers/{i}'
        for down, bank in [(False, 'gate_up'), (True, 'down')]:
            for field, fmt, unit in [('weight', 'U8', 8), ('weight_scale', 'FP8_E4M3FN', 1),
                                     ('weight_scale_2', 'FP32', 0), ('input_scale', 'FP32', 0)]:
                shape = (256,) if down else (256, 2)
                if unit:
                    shape = (256, 64, 32, 32*unit) if down else (256, 4, 32768*unit)
                yield TensorSpec(f'{layer}/moe/{bank}/{field}', shape, fmt, DIRECT), (
                    lambda l=layer, d=down, f=field: source.experts(l, d, f))
    for name, start, n in [('layer_multipliers', 0, 3), ('ngram_heads_vocab_sizes', 24, 16),
                           ('ngram_heads_offsets', 152, 16)]:
        yield TensorSpec(PLE+name, (n,), 'I64', DIRECT), (
            lambda start=start, n=n: source.read('resource/text/ple_hash_controls', start, n*8))
    # One global v2 multiplier covers every possible NF4 code/scale in every shard.
    multiplier = np.float32(1.0 / min(source.divisor(key)[0] for key in source.shards))
    prefix = PLE+'ngram_embedding/'
    yield TensorSpec(prefix+'weight_scale', (1,), 'FP32', DIRECT), multiplier.tobytes
    for i, key in enumerate(source.shards):
        yield TensorSpec(prefix+f'shard_{i}/weight', (1250028,128), 'FP8_E4M3FN', DIRECT), (
            lambda key=key: source.ple_shard(key, multiplier))


def convert(path, output):
    from tools.artifact.container import (MAGIC, PAYLOAD_ALIGNMENT, PREFIX, align_up,
                                         encode_directory, plan_objects)
    if output.exists():
        raise FileExistsError(output)
    with path.open('rb') as stream, TemporaryDirectory(dir=output.parent) as folder:
        source = Source(stream)
        jobs = list(entries(source))
        objects = plan_objects([spec for spec, _ in jobs] + list(hc.inventory()))
        directory = encode_directory(hc.DESTINATION, objects)
        base = align_up(PREFIX.size + len(directory), PAYLOAD_ALIGNMENT)
        stage = Path(folder)/'agentic.ninfer'
        with stage.open('xb') as target:
            target.write(PREFIX.pack(MAGIC, len(directory)) + directory)
            target.truncate(base + objects[-1].offset + objects[-1].bytes)
            for i, ((spec, produce), obj) in enumerate(zip(jobs, objects)):
                if i % 100 == 0:
                    print(f'{i}/{len(jobs)} {spec.name}', flush=True)
                target.seek(base + obj.offset)
                data = produce()
                for part in (data,) if isinstance(data, bytes) else data:
                    target.write(part)
                if target.tell() != base + obj.offset + obj.bytes:
                    raise ValueError('wrong payload size for '+spec.name)
                del data, part
            target.flush()
            with Artifact(stage) as model:
                hc.emit(model, target.fileno(), base, {o.name: o for o in objects},
                        dict(changed_words=0, max_absolute_error=0.0))
                hc.verify(model, model)
            os.fsync(target.fileno())
        os.link(stage, output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    convert(args.source, args.output)
