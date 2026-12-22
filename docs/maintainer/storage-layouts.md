# NInfer Persistent Storage Layouts

This reference records the persistent tensor layouts and required-resource encoding used by current
`.ninfer` artifacts, including alignment, byte order, padding, encoded-size rules, and logical
decode. Numeric semantics come from [`tensor-formats.md`](tensor-formats.md); framing and object
ranges come from [`artifact-container.md`](artifact-container.md).

## 1. Registered identities

The storage registry contains exactly these identities:

| Identity | Kind | Compatible numeric formats | Logical shape | Object alignment |
|---|---|---|---|---:|
| `contiguous-le-v1` | tensor layout | `BF16`, `FP16`, `FP32`, `I32`, `I64`, `U8`, `FP8_E4M3FN` | rank `0..16` | 256 bytes |
| `row-split-k128-v1` | tensor layout | `Q4G64_F16S`, `Q5G64_F16S`, `Q6G64_F16S`, `W8G32_F16S` | rank 2 `[N,K]` | 256 bytes |
| `blockscale-k16-m128x4-v1` | tensor layout | `NVFP4` | rank 2 `[N,K]`, `N % 128 == 0`, `K % 64 == 0` | 256 bytes |
| `row-scale-v1` | tensor layout | `FP8_E4M3FN_ROW_BF16S` | rank 2 `[N,K]` | 256 bytes |
| `volta-qpn-n32-k128-v1` | tensor layout | `FP8_E4M3FN_ROW_BF16S` | rank 2 `[N,K]`, N32/K128 tiles | 256 bytes |
| `blockscale-m128-k128-v1` | tensor layout | `FP8_E4M3FN_BLOCK128_BF16S` | rank 2 `[N,K]`, both divisible by 128 | 256 bytes |
| `ggml-k256-v1` | tensor layout | `GGML_K` | rank 2 `[N,K]`, `K % 256 == 0` | 256 bytes |
| `volta-w8-n32k16-v1` | tensor layout | `W8G128_F16S` | rank 2 `[N,K]`, `N % 32 == 0`, `K % 128 == 0` | 256 bytes |
| `volta-w8-row-k8-v1` | tensor layout | `W8G128_F16S` | rank 2 `[N,K]`, `K % 128 == 0` | 256 bytes |
| `volta-w8-n8-k16-v1` | tensor layout | `W8G128_F16S` | rank 2 `[N,K]`, `N % 8 == 0`, `K % 128 == 0` | 256 bytes |
| `raw-bytes-v1` | resource encoding | not applicable | nonempty byte string | 1 byte |

These are closed identities, not templates. A format/layout combination not present in the table is
unsupported. In particular, a direct format cannot use a quantized layout, grouped
signed-integer formats cannot use `contiguous-le-v1`, and `NVFP4` cannot use
`row-split-k128-v1`. `FP8_E4M3FN_ROW_BF16S` uses `row-scale-v1` or the explicitly registered
`volta-qpn-n32-k128-v1` physical layout.
The distinct direct `FP8_E4M3FN` format carries only original code words and no
implicit row scales. Target-owned semantic consumers explicitly bind any companion multiplier.

Object alignment applies to the object's payload-relative `offset` in the `.ninfer` JSON. Internal
plane offsets and padding belong to the selected layout. Inter-object padding belongs to the
container and is not included in an object's `bytes`.

The helper used below is:

```text
align_up(x, a) = ceil_div(x, a) * a
```

All formula inputs and intermediate results are nonnegative integers. The container implementation
must reject a shape or calculation that cannot be represented by its file-offset and size types.

Direct contiguous tensors additionally admit startup slicing of an interior
logical dimension. Selected ascending, disjoint ranges concatenate inside each
outer row; the trailing dimensions keep their original byte order. This is a
pure selection of original words, with no new on-disk layout. A single range is
represented by one `PlaneCopy` with a source row stride and repetition count;
destination rows are tightly packed. Multiple ranges retain outer-row order.
The loader splits repeated rows at staging-buffer boundaries and counts only
selected bytes in H2D statistics. Qwen4 uses this for intermediate TP slices of
its native expert code/scale and BF16 banks.

## 2. `contiguous-le-v1`

### 2.1 Logical traversal

`contiguous-le-v1` stores direct logical words in C order: the last logical dimension varies
fastest. For shape `[D0, D1, ..., D(r-1)]`, coordinate `[i0, i1, ..., i(r-1)]` has linear index:

```text
index = (((i0 * D1 + i1) * D2 + i2) ... ) * D(r-1) + i(r-1)
```

A rank-zero shape `[]` contains one scalar word. For every other legal shape:

```text
elements = product(shape)
```

The layout performs no reshape, transpose, type conversion, or numerical canonicalization. Those
operations, when required, occur before layout encoding under the model-specific conversion recipe.

### 2.2 Word bytes

Words are serialized least-significant byte first:

| Format | Bytes per element | Stored word |
|---|---:|---|
| `BF16` | 2 | the exact 16-bit bfloat16 logical word, little-endian |
| `FP16` | 2 | the exact 16-bit IEEE-754 binary16 logical word, little-endian |
| `FP32` | 4 | the exact 32-bit IEEE-754 binary32 logical word, little-endian |
| `I32` | 4 | the exact 32-bit two's-complement logical word, little-endian |
| `I64` | 8 | the exact 64-bit two's-complement logical word, little-endian |
| `U8` | 1 | the exact unsigned byte |
| `FP8_E4M3FN` | 1 | the exact E4M3FN code byte; no embedded scale |

Signed zero, subnormal, infinity, NaN payload, and integer-word behavior are determined by the
numeric-format contract. The layout only preserves the word bits.

### 2.3 Encoded size

There is no internal prefix, stride table, per-row padding, or trailing padding:

```text
payload_bytes = elements * bytes_per_element(format)
```

The tensor object's JSON `bytes` must equal `payload_bytes` exactly.

## 3. `row-split-k128-v1`

### 3.1 Logical and physical geometry

The logical tensor is a positive rank-two matrix `[N,K]`. The format supplies code width `b` and
group size `G`:

| Format | `b` | `G` | Base bytes per group `B` | High bytes per group `H` |
|---|---:|---:|---:|---:|
| `Q4G64_F16S` | 4 | 64 | 32 | 0 |
| `Q5G64_F16S` | 5 | 64 | 32 | 8 |
| `Q6G64_F16S` | 6 | 64 | 32 | 16 |
| `W8G32_F16S` | 8 | 32 | 32 | 0 |

The layout extends the last axis to a multiple of 128:

```text
K_pad              = align_up(K, 128)
groups_per_row     = K_pad / G
logical_groups     = ceil_div(K, G)
physical_group_cnt = N * groups_per_row
```

`K_pad` is physical geometry and is not added to the JSON `shape`. Because both registered group
sizes divide 128, `groups_per_row` is integral.

For the final partially logical group, lanes whose column is at least `K` have signed code zero. Its
scale remains the scale of the logical group defined by the numeric-format contract. Any complete
physical group after `logical_groups` has scale word `0x0000` and all codes zero. Physical padding
therefore cannot change a decoded logical value.

### 3.2 Payload planes

The payload contains three conceptual planes in this order:

```text
base-code plane
zero padding to a 256-byte boundary
optional high-bit plane
zero padding to a 256-byte boundary
binary16 scale plane
```

Q4 and W8 have no high-bit bytes. They still place the scale plane at the first 256-byte boundary
after the base-code plane. There is no padding after the scale plane inside the object.

Within every plane, traversal order is:

```text
row 0 group 0, row 0 group 1, ..., row 1 group 0, ...
```

Bytes belonging to one group are adjacent.

### 3.3 Base-code plane

For Q4, Q5, and Q6, let `q[i]` be lane `i`'s signed code and let:

```text
u[i] = q[i] modulo 2^b
```

be its unsigned `b`-bit two's-complement word. Each consecutive lane pair occupies one base byte:

```text
base[j] = (u[2*j] & 0x0f) | ((u[2*j + 1] & 0x0f) << 4)
```

Thus the even lane is in the low nibble and the odd lane is in the high nibble. Every G64 group
occupies 32 base bytes.

For W8, each lane occupies one byte containing its exact 8-bit two's-complement word. Lane `i`
occupies byte `i`, so every G32 group occupies 32 base bytes. The numeric-format restriction that
excludes code `-128` remains in force.

The complete base plane is the concatenation of these per-group byte sequences in plane traversal
order.

### 3.4 High-bit plane

Only Q5 and Q6 have a high-bit plane. For each lane:

```text
high[i] = (u[i] >> 4) & ((1 << (b - 4)) - 1)
```

The high-bit stream is lane-major. Within one lane, bit 4 is emitted first, followed by bit 5 for
Q6. Stream bit `t` is stored in bit `(t mod 8)` of byte `floor(t / 8)`; bit zero is therefore the
first bit of every byte.

Equivalently:

- Q5 byte 0 contains the high bit of lanes 0 through 7 in byte bits 0 through 7;
- Q6 byte 0 contains lane 0 bits 4 and 5 in byte bits 0 and 1, lane 1 bits 4 and 5 in byte bits 2
  and 3, and so on.

One Q5 G64 group occupies 8 high bytes. One Q6 G64 group occupies 16 high bytes.

### 3.5 Scale plane

Every physical group owns one 16-bit scale word. Scale words follow the same row/group traversal as
the code planes and are stored little-endian:

```text
scale_index(row, group) = row * groups_per_row + group
```

For a logical group, the word is exactly the binary16 multiplier defined by its numeric format. The
padding rule in Section 3.1 defines the scale words for wholly physical groups.

### 3.6 Plane offsets and encoded size

Let:

```text
base_bytes  = N * groups_per_row * B
high_bytes  = N * groups_per_row * H
scale_bytes = N * groups_per_row * 2

base_offset  = 0
high_offset  = align_up(base_bytes, 256)
scale_offset = high_offset + align_up(high_bytes, 256)

payload_bytes = scale_offset + scale_bytes
```

The byte ranges are:

```text
base  = [base_offset,  base_offset  + base_bytes)
high  = [high_offset,  high_offset  + high_bytes)
scale = [scale_offset, scale_offset + scale_bytes)
```

When `H = 0`, `high_bytes = 0` and `scale_offset = high_offset`. Bytes between the end of the base
plane and `high_offset`, and between the end of a nonempty high plane and `scale_offset`, are zero.

The tensor object's JSON `bytes` must equal `payload_bytes`; it does not include the gap needed to
align the following object.

For example, a Q5 tensor with shape `[2,130]` has `K_pad=256`, four groups per row,
`base_bytes=256`, `high_bytes=64`, `scale_bytes=16`, `high_offset=256`, `scale_offset=512`, and
`payload_bytes=528`.

### 3.7 Row views and row slices

Row addressability is an intrinsic property of this layout. Define:

```text
base_row_bytes  = groups_per_row * B
high_row_bytes  = groups_per_row * H
scale_row_bytes = groups_per_row * 2
```

A non-owning logical view of consecutive rows `[row_begin, row_begin + row_count)` uses:

```text
base_view  = base_offset  + row_begin * base_row_bytes
high_view  = high_offset  + row_begin * high_row_bytes   # absent when H = 0
scale_view = scale_offset + row_begin * scale_row_bytes
```

and spans `row_count * base_row_bytes`, `row_count * high_row_bytes`, and
`row_count * scale_row_bytes` in the respective planes. Its logical shape is `[row_count,K]` and it
retains the parent object's `K_pad` and `groups_per_row`. A row view is therefore three plane spans,
not one assumed-contiguous payload range.

If those rows are materialized as a standalone payload, their three row spans are concatenated in
the same plane order, with the plane offsets and zero padding recomputed from Section 3.6 using
`N=row_count`. This produces another valid `row-split-k128-v1` tensor without decoding or repacking
individual codes.

## 4. `blockscale-k16-m128x4-v1`

This layout stores only rank-two `NVFP4` matrices `[N,K]` satisfying:

```text
N > 0
K > 0
N % 128 == 0
K % 64 == 0
```

It adds no logical padding. Let:

```text
code_plane_bytes      = N * K / 2
scale_plane_offset    = align_up(code_plane_bytes, 256)
scale_plane_bytes     = N * K / 16
weight_divisor_offset = scale_plane_offset + scale_plane_bytes
payload_bytes         = weight_divisor_offset + 4
```

The payload is a row-major E2M1 packed-code plane, zero padding to `scale_plane_offset`, a
swizzled E4M3FN scale plane, and the little-endian FP32 weight-divisor word. Within each packed code
byte, the low nibble is the smaller K coordinate and the high nibble is the next coordinate.

For logical row `n`, scale-group coordinate `g=floor(k/16)`, and `K_tiles=K/64`, define:

```text
row_tile   = floor(n / 128)
row_inner  = n % 128
scale_tile = floor(g / 4)
scale_lane = g % 4
```

The scale word's byte offset within the scale plane is:

```text
(row_tile * K_tiles + scale_tile) * 512
+ (row_inner % 32) * 16
+ floor(row_inner / 32) * 4
+ scale_lane
```

Layout decoding must recover the original packed E2M1 words, natural `[N,K/16]` E4M3FN scale-word
matrix, and exact divisor word. It never decodes and re-encodes either floating-point format.

## 5. `row-scale-v1`

`row-scale-v1` stores only rank-two `FP8_E4M3FN_ROW_BF16S` matrices `[N,K]` with positive
dimensions. It adds no logical or physical matrix padding. Let:

```text
code_plane_bytes   = N * K
scale_plane_offset = align_up(code_plane_bytes, 256)
scale_plane_bytes  = N * 2
payload_bytes      = scale_plane_offset + scale_plane_bytes
```

The payload begins with one row-major E4M3FN byte per logical weight. Coordinate `[n,k]` is stored
at code-plane offset `n * K + k`. Zero bytes fill the interval from `code_plane_bytes` to
`scale_plane_offset`.

The scale plane contains one little-endian BF16 word per logical row in increasing `n` order. Scale
word `n` begins at `scale_plane_offset + 2 * n`. The layout neither converts the BF16 multiplier nor
combines it with its E4M3FN row. Code and scale validity and represented-weight reconstruction are
defined by `FP8_E4M3FN_ROW_BF16S` in [`tensor-formats.md`](tensor-formats.md).

A logical row view consists of its `K` consecutive code bytes and its one BF16 scale word; those two
spans are not one assumed-contiguous payload range. A standalone consecutive slice or row gather is
encoded by concatenating the selected code rows, recomputing the scale-plane alignment for the new
row count, and appending the selected scale words in the same row order. It does not decode or
requantize either plane.

## 6. `raw-bytes-v1`

`raw-bytes-v1` is a required-resource encoding, not a tensor layout. Its enclosing object payload is
the resource byte string itself:

```text
payload_bytes = resource_length
alignment     = 1
```

It has no embedded length, header, terminator, filename, character encoding, compression, or
trailing padding. The resource object's JSON `bytes` is its exact nonzero length, and a reader
returns the complete span unchanged. A model contract assigns a resource name and interprets those
bytes; the common encoding does not infer that meaning from the name.

## 7. Decode boundary

Layout decoding yields only persistent logical words:

- `contiguous-le-v1` yields the direct BF16, FP32, or I32 words in logical coordinate order;
- `row-split-k128-v1` yields the grouped signed codes and binary16 scales for logical columns
  `0..K-1`, discarding physical columns `K..K_pad-1`;
- `blockscale-k16-m128x4-v1` yields the packed E2M1 words, natural E4M3FN group-scale words, and
  matrix-level FP32 weight divisor;
- `row-scale-v1` yields the natural row-major E4M3FN code words and one BF16 multiplier per logical
  row;
- `raw-bytes-v1` yields the enclosing resource bytes.
- `ggml-k256-v1` yields each row's unchanged Q4_K or Q6_K codes and scales.

Dequantized values follow the reconstruction rule in `tensor-formats.md`. This document does
not select a quantization encoder, output dtype, accumulation dtype, kernel, runtime device layout,
or model consumer.

## 8. `ggml-k256-v1`

This layout accepts `GGML_K` rank-two `[N,K]` matrices with positive dimensions and `K % 256 == 0`.
The payload starts with `N` little-endian unsigned 64-bit row descriptors, followed by zero padding
through `code_offset = align_up(8*N,256)`. Each descriptor is `(row_offset << 1) | codec`, where
`row_offset` is relative to the code plane and codec `0` means Q4_K and `1` means Q6_K. The code plane
concatenates each row's `K/256` raw GGML blocks, of 144 or 210 bytes respectively. Rows have no
additional padding; offsets must describe contiguous rows in logical order.

Encoded length depends on represented row codec tags as well as shape. The directory `bytes` must
fit a whole number of Q4_K and Q6_K rows, and the reader validates that the descriptors derive
exactly that length. There is no second directory schema or artifact version for this layout.

TP row slicing concatenates selected unchanged code rows and rebuilds the descriptor offsets and
padding. Column slicing accepts ascending, disjoint ranges whose boundaries are divisible by 256;
it concatenates whole blocks from those ranges within every row and rebuilds offsets. This preserves
GGUF GDN output columns when TP2 selects key-head groups from three tiled repeat sections without
requantizing any block. The materialization plan owns the generated descriptor
prefix until its host-to-device transfer completes. `Weight.qhigh` points to the descriptor table
and `Weight.qdata` to the code plane; scales remain inside the raw blocks.

## 9. `blockscale-m128-k128-v1`

Native FP8 codes are row-major bytes `[N,K]`; the BF16 scale plane is row-major
`[N/128,K/128]`. Its offset is `align_up(N*K,256)` and its length is
`2*(N/128)*(K/128)`. Internal padding is zero. There is no divisor or zero point.
The exact represented value is `decode_e4m3fn(code[n,k])*scale[n/128,k/128]`.

Row slicing, including fused disjoint row ranges, preserves complete 128-row blocks and
copies the corresponding scale rows. Column slicing accepts one contiguous range with
128-column-aligned boundaries, slicing each code row and each scale row together.
Neither operation changes codes or scale words. The execution view uses
`QuantLayout::BlockScale128`, `group=128`, BF16 scales and `scale_ne={K/128,N/128}`.

## 10. `volta-w8-n32k16-v1`

`W8G128_F16S` stores biased signed eight-bit codes and a little-endian binary16
multiplier per row and 128 input columns. For positive `[N,K]`, require N divisible
by 32 and K divisible by 128. The `N*K`-byte code plane contains
`[N/32,K/16,32,16]` tiles. Integer row `r` has Volta lane
`r%4 + (r/8%4)*4 + (r/4%2)*16`. In each group of eight columns the stored
order is `[0,4,1,5,2,6,3,7]`. The scale plane starts immediately after codes
and contains `N*(K/128)` words in logical row/group order. The represented
value is `(code-128)*scale`. The complete tensor has 256-byte alignment.

Row slicing accepts ascending, disjoint whole N32 tiles. It concatenates
their unchanged code tiles and matching logical scale rows into one local
payload. K-axis slicing is unsupported. The execution view has
`QuantLayout::VoltaW8N32K16`, `group=128` and FP16 scales.

## 11. `volta-w8-row-k8-v1`

This layout uses the same `W8G128_F16S` numeric format. For positive
`[N,K]` with K divisible by 128, the code plane contains N consecutive
K-byte rows, each with column order `[0,4,1,5,2,6,3,7]` within every K8.
The scale plane, extent and 256-byte alignment match
`volta-w8-n32k16-v1`. Row slicing accepts disjoint ascending whole rows
and copies their code and scale planes. A K slice selects one contiguous
range of complete K128 groups. Its two plane copies traverse the same
group range in every row at the parent's code and scale row strides.
The execution view uses `QuantLayout::VoltaW8RowK8`.

## 12. `volta-w8-n8-k16-v1`

The `N*K` code bytes form contiguous `[N/8,K/16,8,16]` tiles. Each
physical K16 fragment contains two K8 groups ordered as in
`volta-w8-row-k8-v1`. The eight rows of a tile remain in logical order.
The trailing FP16 scales retain logical `[N,K/128]` order.

Row slices concatenate ascending disjoint whole N8 tiles and their scale
rows. A contiguous K slice accepts complete K128 groups and copies the
selected K16 intervals from every N8 tile. It slices the same K128 groups
in the separate scale plane. The execution view uses
`QuantLayout::VoltaW8N8K16`.


## 13. `volta-qpn-n32-k128-v1`

This layout stores finite E4M3FN codes and one original BF16 row multiplier,
with positive N divisible by32 and K divisible by128. Its plane extents and
scale placement match `row-scale-v1`. Codes occupy physical
`[N/32,K/128,8,32,16]`. For logical row n and column k:

```text
r = n % 8
q = (n % 32) / 8
lane = (r & 3) | (q << 2) | ((r & 4) << 2)
code_offset = (((n/32 * (K/128) + k/128)*8 + (k%128)/16)*32 + lane)*16 + k%16
scale_offset = align_up(N*K,256) + 2*n
```

Integer divisions in this formula truncate. Row slicing concatenates complete
N32 tiles and their unchanged scale rows; ascending disjoint ranges are allowed.
Column slicing accepts one complete K128 range, copies its code blocks within
every N32 tile and retains every BF16 row scale. Both produce standalone tensors
of this same layout without decoding or requantization. The execution view uses
`QuantLayout::VoltaQpnPrepacked`; this descriptor explicitly distinguishes it
from row-major FP8 bytes. The codec preserves both signed zeros and every finite
E4M3FN subnormal. Source quantization belongs to the target converter.
