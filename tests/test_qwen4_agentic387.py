"""CPU codec oracles for the Agentic387 v3 -> W16 converter."""
from io import BytesIO
import struct
import unittest

import numpy as np

from tools.convert.qwen4_35b_a3b.agentic387 import (
    DIRECT, FP8, NF4, Source, TensorSpec, bf16, ple_table, projection, row_split, unpack_scales,
)


class Agentic387(unittest.TestCase):
    def test_reject_other_directories(self):
        with self.assertRaises(ValueError):
            Source(BytesIO(b'NINFER\x00\x02' + bytes(32)))
        with self.assertRaises(ValueError):
            Source(BytesIO(b'NINFER\x00\x03' + struct.pack('<Q', 1639217) + bytes(32)))

    def test_signed_planes_and_padding(self):
        for bits in (4, 5, 6, 8):
            mask = (1 << bits) - 1
            group = 32 if bits == 8 else 64
            values = [(i * 71 & mask) - (1 << (bits-1)) for i in range(256)]
            encoded = [v & mask for v in values]
            if bits == 8:
                payload = bytes(encoded)
            else:
                payload = bytes((a & 15) + ((b & 15) << 4) for a, b in zip(encoded[::2], encoded[1::2]))
                high = sum((v >> 4) << (i * (bits-4)) for i, v in enumerate(encoded))
                payload += high.to_bytes(32 * (bits-4), 'little')
            scales = [2.0 ** -i for i in range(256 // group)]
            payload += b''.join(struct.pack('<e', s) for s in scales)
            actual = row_split(payload, 2, 111, bits)
            expected = np.array([v * scales[i//group] for i, v in enumerate(values)], '<f4')
            np.testing.assert_array_equal(actual, (expected.view('<u4') >> 16).reshape(2,128)[:, :111])

    def test_nvfp4_batched_scales(self):
        expected = np.arange(2*256*16).reshape(2,256,16) % 127
        raw = bytearray(expected.size)
        for m, r, g in np.ndindex(expected.shape):
            tile = (m*2 + r//128)*4 + g//4
            raw[tile*512 + (r%32)*16 + (r%128//32)*4 + g%4] = expected[m,r,g]
        np.testing.assert_array_equal(unpack_scales(raw, 2, 256, 256), expected)

    def test_ple_pair_order_and_nearest_code(self):
        table = ple_table(2., .5)
        self.assertEqual(table[56, 0xf0], 0x38b8)
        self.assertEqual(table[56, 0x77], 0)
        for scale in (1, 43, 56, 126):
            for n in range(16):
                code = int(table[scale, n]) & 255
                value = float(FP8[scale]) * float(NF4[n])
                rounded = np.ldexp(round(np.frexp(value)[0]*256), int(np.frexp(value)[1])-8)
                nearest = np.min(abs(FP8[:127].astype(float)-abs(rounded)))
                self.assertEqual(abs(float(FP8[code])-rounded), nearest)

    def test_bf16_halfway_and_convolution(self):
        np.testing.assert_array_equal(bf16(np.array([0x3f808000, 0x3f818000], '<u4').view('<f4')),
                                      [0x3f80, 0x3f82])
        class Conv:
            def words(self, role):
                return np.arange(12, dtype='<u2')
        spec = TensorSpec('x/conv1d/weight', (3,1,4), 'BF16', DIRECT)
        actual = np.frombuffer(projection(Conv(), spec, ['conv']), '<u2')
        np.testing.assert_array_equal(actual, [0,3,6,9,1,4,7,10,2,5,8,11])
