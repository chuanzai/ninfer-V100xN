# v0.4.2 · fly and Qwen4 MTP 1208

This release adds TP2 MTP 1208 presets, CPU Vision with paged prefix reuse,
host memory estimates and model installation in the WebUI. TP4 supports
MTP4, DFlash2-7, adaptive decoding and up to eight concurrent text requests.

## Recommended configuration

The launchers recommend **TP4 MTP4 1M**, **TP2 16 GB MTP4 1M RAM-KV** and **TP2 32 GB MTP4 1M**. Fixed
DF2 and adaptive profiles remain selectable. Download the [complete BF16 FC32 model](https://huggingface.co/tuxjhtd/Qwen4-35B-A3B-NVFP4-NInfer/resolve/main/model-bf16-fc32-index-mtp1208.ninfer)
for TP4 or the experimental TP2 BF16 preset, or use the repository’s 1208
delta instructions for TP2 W8. Put the files in `models/` or `models/qwen4/`.
The 1208 label describes the MTP weights. FC32 denotes the retained rank-32
draft correction. Explicit profile paths override automatic file selection.

| Profile | File | Allocation |
| --- | --- | --- |
| `tp4-mtp4-frozen` | `model-bf16-fc32-index-mtp1208.ninfer` | One 1M GPU KV window |
| `tp4-mtp4-c8` | Same indexed file | Eight 4096-token text lanes, chunk 2048 |
| `tp2-mtp4-bf16` (experimental) | Same indexed file as TP4 | 1M RAM-KV, 280K resident GPU budget, chunk 2560 |
| `tp2-mtp4-1m`, `tp2-mtp3-1m` | `model-w8-fc32-mtp1208.ninfer` | 1M RAM-KV, 280K resident GPU budget, chunk 5632 |
| `tp2-mtp4-32g` | Same W8 FC32 file | One full 1M GPU KV window, chunk 8192, RAM-KV disabled |
| `tp4-adaptive-frozen` | `model-bf16-fc32-index-df2-mtp1208.ninfer` | Embedded DF2 required |
| W16 adaptive and fixed DF2 | `model-w16-df2-mtp1208.ninfer` | Embedded DF2 required |

All TP2 FC32 presets enable CPU Vision with 4096 visual tokens per prompt
and a 1048576-token prefix history budget. On 16 GB cards RAM-KV keeps the 1M logical context.
The GPU resident budget is 286720 tokens (280 Ki tokens, 4480 pages).
The 1:1 ratio fills that window before eviction. The host archive covers
1048576 logical tokens (11.34 GiB for TP2 INT8 MTP). The 32000000000-byte
archive ceiling is independent of process RSS and the prefix history budget.
Eviction preserves packed KV, but approximate retrieval can miss relevant pages.
For a smaller GPU allocation, lower the resident budget or select zero for automatic
sizing. Disabling RAM-KV with automatic KV capacity limits context to the complete GPU window.

On two idle V100-SXM2 16 GB cards with MTP4, chunk 8192 and CPU Vision,
the RAM-KV windows were 201920 tokens for W8 and 114176 for BF16.
Available memory can change these values. Retrieval beyond the window is
approximate. Use numeric windows to reproduce the fixed caps in older measurements. The live archive holds the full logical context under the
32 GB byte cap. Prefix branches and checkpoint images consume additional host RAM.
A checkpoint restores the jointly selected logical working set, retrieval
queries and ranking cadence. A historical branch restores both the resident
and evicted packed pages together with selector keys and media identity. The MTP4 profiles use greedy decoding with W16, optimized proposal head,
short dense attention, draft dense attention, early verify, long context and fast decode.
Offline SM70 layout estimates include allowances for sorting and Vision scratch.
The UI adds a separate 256–768 MiB margin. Verify free memory before startup. Neither the context setting nor the 85K benchmark qualifies 1M quality.
Regenerate saved presets to pick up new paths. The launcher retains the current
path when it cannot find a matching update. Check the selected file before
starting. The public updates alone cannot run adaptive decoding.

To refresh an existing W16 or indexed FC32 companion file, run the following
from the repository root. Choose the output name in the table to match the
input profile. The tool keeps the embedded companion and any separate W8
proposal head, replaces the 45 draft tensors and rebuilds draft MoE controls
when present. It writes a separate full file.

```bash
python3 -m tools.convert.qwen4_35b_a3b.update_mtp \
  "$OLD_INDEXED_DF2" models/model-w8-fc32-mtp1208.ninfer \
  models/model-bf16-fc32-index-df2-mtp1208.ninfer
```

### Final build matrix

[144 measurements (CSV)](assets/fly/matrix.csv) · [Offline tables (HTML)](assets/fly/matrix.html)

The same eight greedy tasks and XHigh coding task ran on TP2 W8 and TP4
BF16 with 1204 and 1208 MTP3 and MTP4 at 2048 and 85000 uncached input
tokens. Each cell is one request. The eight-task rate excludes the first
token and divides 4096 timed tokens by total decode seconds. XHigh measures
the complete response including reasoning. All 16 XHigh programs passed
258 independent checks. Three 85K 1208 runs failed their generated tests
(TP2 MTP3, TP2 MTP4 and TP4 MTP3). The chart marks the affected MTP4 cell.

![fly 1208 MTP4](assets/fly/fly-mtp4.svg)

### 1208 single-request checks

The 2026-12-21 rebuild used the same 20 unpadded GPQA-Diamond questions
on NVLink V100-SXM2 16 GB cards. Both benchmark profiles ran greedy
XHigh with a 30000-token reasoning budget and a 128000-token total output
limit. TP2 used W8 FC32, chunk 8192 and a 131072-token RAM-KV window.
TP4 used the indexed BF16 FC32 target with a W8 draft head and chunk 4096.
Both scored **19/20**, with no output truncation or answer parsing failures.
TP2 missed item 130. TP4 missed item 147 after repeatedly enumerating
candidates. These are short prompts and a fixed subset of 198 questions.

The experimental TP2 BF16 target also scored 19/20, missing item 147.
It uses the indexed TP4 file with a separate W8 proposal head. Only TP4
uses the embedded search index. The smaller window accommodates the
larger head on two 16 GB cards. Allow about 15.5–16 GiB of free memory
per GPU, including the launcher margin.

In a live XHigh DSH source review, TP4 completed 27 streams and 52 tool
calls with 63511 peak input tokens and no unregistered names. It recovered
from a duplicated directory in a path. The final note conflated file
existence with JSON property validation. TP2 W8 reached 62379 input tokens
but issued its last tool call below 60K and misnamed a function in prose.
A follow-up corrected the identifier. A separate source-attached test
reached 85176 tokens and produced one unregistered `Read` instead of `read`.
Replaying that same request with complete TP2 GPU KV produced identical
reasoning and tool names and arguments. TP2 BF16 and TP4 BF16 used
registered names on that replay. The server did not rewrite tool names.

The TP2 BF16 live review reached 79388 input tokens with nine tool-bearing
requests above 60K. All 62 dispatched calls received results. The model
also emitted two calls during history compaction that the harness did
not dispatch. This failed the strict wire-to-execution comparison.
A separate source-attached TP2 BF16 review reached 84692 input tokens.
All 48 dispatched tools succeeded, with three tool-bearing requests above
60K and no unknown names. The answer still interpreted a missing path
as an undeclared JSON field. These runs do not establish an unqualified
tool-use pass.

For a separate matched TP2 code comparison, the matrix benchmark used
the same token IDs with prefix reuse disabled. After warmup, each length
ran three times per profile with 513 output tokens and 512 timed tokens.
The same profile and input reproduced the same output IDs on all three
runs. Rates use total timed tokens divided by total decode time.

| 1208 MTP4 profile | 2048 input tok/s | 85000 input tok/s |
| --- | ---: | ---: |
| W8 target, 131072 GPU window | 410.4 | 373.5 |
| BF16 target, 114688 GPU window | 401.5 | 379.9 |

The separate TP2 power baseline used the fixed code prompt, four
requests at each length and 512 timed decode tokens per request. Board
limits were 300 W each. NVML cumulative energy samples at approximately
25 ms intervals were interpolated at the decode boundaries. The table
divides total tokens and combined board energy by total decode time.
Host energy and prefill are excluded.

| Actual input | Decode tok/s | Both GPUs (W) | tok/J |
| ---: | ---: | ---: | ---: |
| 2048 | 398.24 | 330.41 | 1.205 |
| 85000 | 422.76 | 344.24 | 1.228 |

Both 85K W8 runs used 1208 FC32 MTP4 with the same 131072-token GPU
window. The fixed prompt measured 413.26, 426.44, 426.32 and 425.33 tok/s
(median 426.32 after excluding the first request). It accepted 381/533
drafts in 134 rounds per request. The matrix code prompt accepted 368/603
in 151 rounds. The two prompts have different input IDs.

A single limit cannot establish the most efficient cap or the lowest
cap that preserves throughput.

### TP2 W8 long-context MTP4 follow-up

The two-GPU W16 mixer now publishes both local up projections together.
With the original proposal policy this measured 428.65 tok/s versus 426.22
on the same rebuild and preserved all 513 output IDs and draft counters.
The TP2 W16 FP64, FP16 residual, rank replication, Graph replay, alias and
packet reuse checks passed.

For long-context TP2 W8 MTP4, the history weights are now 0.5/1/1/1
and the third-proposal margin threshold for a five-row verification is 1.
The BF16 target, TP4 and short-prompt policies are unchanged. On the
same fixed 85000-token prompt as the power baseline, with no prefix reuse,
the final build measured 451.95, 451.69, 450.62 and 451.04 decode tok/s
(**451.33** across 2048 timed tokens). Acceptance rose to 387/505
in 127 rounds. The first 126 output tokens matched the baseline, then
the continuations diverged. This is a changed-output result on one
prompt. The earlier task matrix and power table predate the policy change.

The final server repeated the 20 short GPQA prompts with the same
XHigh greedy settings and scored **19/20**, missing item 130, with zero
truncations or parse failures. These short inputs do not exercise the
long-prompt policy.

The candidate correctly emitted four lowercase `read` calls on the
85176-token replay. A fresh source-attached XHigh DSH run peaked at
93623 tokens with 39 streams and 11 tool-bearing requests above 60K.
All 51 calls matched actual executions and results, with no unknown
names or tool errors. The answer incorrectly claimed the parser sorts
argument keys. Its `ordered_json` preserves insertion order. This checks
tool dispatch only. The standard DSH workload was not rerun.

### TP2 W8 1208 MTP4 power sweep

The same final binary ran four fixed 2048-token requests followed by
four fixed 85000-token requests at each board limit. No prompt tokens
were reused. Each request generated 513 tokens with 512 timed. The
table includes the first request after the length change. Power covers
both GPU boards during decode using the NVML method above.

| Limit per GPU | 2K tok/s | 2K W | 2K tok/J | 85K tok/s | 85K W | 85K tok/J |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 150 W | 384.17 | 279.91 | 1.373 | 424.25 | 279.64 | 1.517 |
| 165 W | 393.12 | 301.88 | 1.302 | 434.57 | 303.84 | 1.430 |
| 180 W | 397.32 | 317.93 | 1.250 | 440.98 | 323.02 | 1.365 |
| 200 W | 399.05 | 326.88 | 1.221 | 443.40 | 333.99 | 1.328 |
| 240 W | 400.37 | 332.72 | 1.203 | 446.09 | 344.28 | 1.296 |
| 300 W | 400.52 | 337.95 | 1.185 | 447.38 | 348.42 | 1.284 |

150 W per board gave the highest measured tokens per joule. 200 W was
the lowest tested setting within 1% of 300 W on both lengths. At 240 W,
the first 85K request reached 430.72 tok/s and subsequent requests reached
451.24, 451.35 and 451.80. At 300 W the four rates were 433.70, 451.76,
453.22 and 451.43. All 24 long requests matched the standalone 85K run's
output IDs and draft counters. Both cards were restored to 300 W.

### Original release settings

Fresh WebUI, PyQt and TUI settings select **TP4 MTP4** for a compatible
FC32 container with BF16 target head, W8 MTP head, embedded bound index and
offline MoE controls. Set `NINFER_35B_ARTIFACT` to its path or place
`model-bf16-fc32-index.ninfer` or `model-bf16-fc32-index-df2.ninfer` under
`models/`. The native profile uses greedy text, one request, 1,048,576 INT8
group-64 KV tokens, chunk 4096, a 30K reasoning budget and prefix reuse on.
The older public FC32 file alone lacks the required index. Saved settings
remain unchanged.

For the W16 DF2 companion container, the default is **35B → TP4 W16 / DF2-7**.
It uses TP4, one request, complete
262144-token INT8 group-64 KV, chunk4096, CUDA Graphs, greedy sampling,
seven native DF2 drafts, full draft vocabulary, short dense attention,
row prefill and long-context DF2 verification. Reasoning defaults to a
30000-token budget, after which the model continues its answer. Benchmark
requests explicitly disable reasoning.

The long-context flag is opt-in in Engine/CLI and enabled by the fixed DF2
launcher preset. It changes floating-point reduction and selection arithmetic;
row prefill also can change outputs. Short dense attention applies only to
eligible short contexts; complete history remains available after the sparse
transition. These are numerical profiles, not claims of lossless acceleration.

Single-request `tp4-adaptive` uses ordinary sparse decode and row prefill off.
`tp4-dflash7-c8` and `tp4-adaptive-c8` reserve 4096 tokens per lane with chunk2048;
they enable row prefill, and only fixed DF2 enables short dense attention.
They do not imply eight simultaneous 1M contexts. DF2/adaptive in v0.4.1 is text-only
and supports prefix reuse. Complete-GPU-KV None/MTP supports prefix reuse,
including supported Vision requests. In v0.4.1 this excluded RAM-KV. Current TP2 builds support RAM-KV prefix reuse.

### Prefix tree in v0.4.1

History is enabled by default for full-speed MTP4, fixed DF2-7 and adaptive
`tp4-adaptive-frozen` (FC32 with embedded DF2, 256K, phase selection).
Regenerate a preset to replace old saved cache settings. WebUI deployments
can supply a separate path per preset, for example
`NINFER_35B_ARTIFACT_TP4_DFLASH7`, `NINFER_35B_ARTIFACT_TP4_MTP4_FROZEN`
and `NINFER_35B_ARTIFACT_TP4_ADAPTIVE_FROZEN`.

Development builds can use `--vision-device gpu-tp4` with `--vision` on TP4.
This experimental option replicates the visual tower on all four GPUs. For images
with at least 96 merged tokens it partitions queries by complete merge groups
and keeps full attention within each frame. On SM70 the patch and block projections use transient FP16 operands and FP32 accumulation with BF16 outputs. Reduction order and generated text
can change. The ordinary `gpu` setting retains the rank-zero tower. Repeated
images reuse immutable patches under the media cache budget. With this tower and
fixed DF2 long-context mode, image requests use indexed prefill from the first
frame, so crossing 2051 prompt tokens preserves compatible image checkpoints.

With this TP4 tower, the experimental startup setting `NINFER_QWEN4_LIVE=1`
reserves an additional 222056448 bytes of scratch per GPU for independent
visual encoding during request ingress. The last full-grid image of up to
1024 merged tokens can be encoded while an earlier request decodes.
The 96-token sharding threshold is unchanged. A separate 128 MiB host FIFO
stores final BF16 rows. Language prefill still waits for scheduler admission.
Use concurrent requests and discard superseded results on the client.
This prototype has no measured TP4 overlap or latency guarantee.

For screen navigation, set `NINFER_QWEN4_SCREEN=1` before launching the server
with `--vision --vision-device gpu-tp4`. This experimental setting is off by
default. It runs the complete tower and keeps every nonuniform 32×32 image
cell plus one sample per 3×3 lattice in flat regions. Positions refer to the
original grid. Capacity limits and tower allocation still use the full grid.
The language model sees fewer tokens, which can shift click coordinates or
change OCR. Videos are unaffected. For repeated screenshots use streaming
Responses with `store:true` and pass `previous_response_id` plus the next
image and instruction. A 64-color indexed PNG is suitable for flat interfaces.
Keep full color for gradients or photos.

For images in v0.4.1 select full-speed MTP4 and enable Vision.
Version 0.4.2 also accepts Vision on single-request TP4 DF2-7 and adaptive presets.
Use a companion artifact containing the visual tower. TP2 RAM-KV supports CPU Vision. Multi-request Vision remains unsupported.
The CPU or GPU encoder caches up to 128 MiB of final BF16 embeddings in host RAM,
keyed by media digest, type and grid. A changed prompt can reuse these rows even
when its token prefix misses. Only model prefix hits count toward cached tokens.

The engine restores the longest compatible saved prefill checkpoint per lane.
Generated continuations are not archived as new checkpoints. MTP lookahead
must match. Only restored tokens count as hits. On a fork, packed KV and
attention index data are copied to host memory. DF2 also retains its draft ring.
The default 384000-token history budget is divided among lanes. FIFO eviction
charges each archived path in 64-token pages, including shared prefixes.
Over-budget paths cannot be archived. The budget does not limit process RSS.
Use `--prefix-cache-tokens 0` for current-path reuse only or
`--no-prefix-reuse` for cold requests. Prior benchmark figures below used
their stated cache settings.

## Agentic387 v3 conversion

The CPU converter accepts the [Agentic387 NVFP4 file](https://huggingface.co/nerkyor/Qwen4-35B-A3B-Agentic387/tree/93168861d6cc9083587c1ce2e1d0f20337dc1987/NVFP4-NInfer)
from [issue #28](https://github.com/tuxKOH/ninfer-v100xN/issues/28). It matches that exact v3
directory and produces a separate W16 v2 file. Use Python 3.11+ with NumPy and
allow 44 GiB for the output in addition to the download.

```bash
input=Qwen4-35B-A3B-Agentic387-NVFP4.ninfer
echo "7c81e99fb0942eda1d3c0af6be23130e85f3fac5a4aea386515ef86d8674a0d0  $input" | sha256sum -c -
python3 -m tools.convert.qwen4_35b_a3b.agentic387 "$input" agentic-w16.ninfer
ninfer-serve agentic-w16.ninfer --host 127.0.0.1 --port 6202 --tp 4 --devices 0,1,2,3 \
  --spec mtp --draft-tokens 4 --lm-head-draft --greedy --kv-dtype int8 \
  --max-context 262144 --kv-capacity 262144 --prefill-chunk 4096 \
  --volta-fast-decode --qwen4-hcx-w16 --qwen4-short-dense-attention \
  --thinking-budget 30000 --default-max-tokens 128000 \
  --qwen4-mtp4-draft-dense-attention --qwen4-mtp4-early-verify
```

Add `--estimate-memory` for a layout check without starting the server.
Use the experimental TP4 W16 MTP4 profile. Agentic387 has its own MTP weights.
Keep the 1208 and FC32 updates separate. The converter preserves target expert
NVFP4 codes and scale words, maps FP32 divisors to reciprocal multipliers,
expands quantized vision and MTP experts, and re-encodes NF4 PLE as FP8.
It derives W16 operands locally. The target and MTP share the W8 head derived
from the target. The optional Q4 proposal head and AllowA4 activation path
are omitted. These changes can affect outputs.
The v2 engine uses its built-in prompt formatting with the converted BPE
ranks and source tokenizer configuration.

Offline checks on this file passed TP2/TP4 binding, TP4 Vision memory planning,
the frontend tests and 16 protocol fixtures. The converted BPE ranks matched
the public v2 tokenizer byte for byte. For PLE rows 0, 55, 56 and 1250027 of
each shard, the relative L2 error against NF4 codebook × scale / divisor
was 2.65%. This measures representation error only.

The converted file ran on four NVLink V100-SXM2 16 GB GPUs with the
command above, a 30000-token reasoning budget and 128000 maximum output
tokens. Greedy XHigh scored **18/20** on the same unpadded GPQA subset.
Items 147 and 108 were incorrect. All answers parsed and none reached
the total output limit. This is below the 19/20 release target. There
was no paired run of the original v3 implementation to isolate conversion
effects. In a separate GPU Vision smoke test with `--vision --vision-device
gpu-tp4 --vision-max-tokens 4096`, three 448×224 images showed red and
blue halves in alternating order. All three answers named the colors in
order. The swapped image reused zero prompt tokens. Returning to the
first image restored all 148 prompt tokens. This checks image routing
and prefix identity only.

## Model acquisition and conversion

Weights are separate from the release package. The public
[converted model repository](https://huggingface.co/tuxjhtd/Qwen4-35B-A3B-NVFP4-NInfer)
provides FC32 MTP weights without a DF2 companion.
DF2 requires a separate companion. Do not substitute that file for the
companion-bearing model in these measurements.

To produce the W16 DF2 container, obtain the
[RadixArk NVFP4 checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)
and [native DFlash2 companion](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).

Run from the source checkout with Python3.11, NumPy and PyTorch with BF16/FP8
CPU tensor support. `TARGET` and `COMPANION` below are local checkpoint directories:

```bash
python -m tools.convert.qwen4_35b_a3b.convert --model "$TARGET" --out native.ninfer
python -m tools.convert.qwen4_35b_a3b.w8g128 native.ninfer packed.ninfer \
  --tile-main-projections --pack-w13 --pack-mtp-w2
python -m tools.convert.qwen4_35b_a3b.hcx_w16 packed.ninfer w16.ninfer
python -m tools.convert.qwen4_35b_a3b.dflash2 attach \
  w16.ninfer "$COMPANION" qwen4_35b_a3b_df2_fp8.ninfer --profile fp8-projections-v1
```

The W16 step uses filesystem reflinks. Keep intermediate files on the same
reflink-capable filesystem and allow space for the target and combined container.
FP8 companion conversion records its error in the adjacent `.conversion.json`;
target NVFP4 codes/scales remain unchanged. This profile uses a W8 target head,
not the optional BF16 target-head conversion or FC32 correction. No new training
is performed. Set `NINFER_35B_ARTIFACT` or select the resulting file in the UI.

The Linux package can start it directly:

```bash
./bin/ninfer-serve /path/to/qwen4_35b_a3b_df2_fp8.ninfer \
  --tp 4 --devices 0,1,2,3 --max-context 262144 --kv-capacity 262144 \
  --kv-dtype int8 --prefill-chunk 4096 --max-concurrency 1 \
  --spec dflash --draft-tokens 7 --greedy \
  --volta-fast-decode --qwen4-hcx-w16 --qwen4-short-dense-attention \
  --qwen4-df2-row-prefill --qwen4-df2-long-context --thinking-budget 30000
```

Use `--help` for API bind/port and request limits. The [Docker instructions](docker.md#qwen4-35b-a3b)
show how to mount the same container and select the same launcher preset.

## Same-host throughput matrix

The new release matrix compares fly MTP4, fixed DF2-7 and adaptive against
1Cat1.6.1 MTP4 and DF2-7 at actual2048/85000 input tokens. All use TP4/C1,
chunk 4096, greedy sampling, thinking off and no prefix reuse. Optimized fly MTP4 reserves 1,048,576 tokens. All other cells reserve 262,144.
Each length/method has a separate513-output warmup; each task has one measured
513-output request, timing512 committed tokens after first publication.
EOS is ignored: these cells measure decode throughput, not completed-task
accuracy. Tasks cover code, Chinese writing, translation, logic, JSONL, AIME,
arithmetic, multilingual writing and a mixed writing/code opening.

The optimized MTP4 and adaptive columns use FC32 with the embedded index,
short dense attention and long MTP verification. Adaptive also has the DF2 companion.
Fixed DF2 uses the W16 container, row prefill, short dense attention and long DF2 verification.
1Cat enables short dense attention and its parallel prefill paths. The disabled
control uses W16 on all fly columns and disables short dense attention, row
prefill and optional long profiles. Changes in weights and settings mean that
the two matrices cannot isolate the cost of any single option.
fly uses INT8-G64 target KV and 1Cat uses FP16 KV. Outputs can differ.

Across all nine tasks, dividing total timed tokens by summed decode time gives
**467.55 tok/s for DF2 at 2K** and **388.34 tok/s for adaptive at 85K**, the
fastest aggregates at each length. At 85K the median first token took 10.38 s
for fly DF2 and 8.47 s for 1Cat DF2.

The 1Cat 1.6.1+cu128 source predicts the following defaults for Qwen4-35B-A3B
ModelOpt on four NVLink V100 16 GB GPUs with FP16 execution and PP1.
The matrix explicitly overrides the switches in both runs. Separate XHigh launches with an empty kernel configuration confirmed
all four resolved values for each method.

| 1Cat kernel setting | MTP4 | DF2-7 |
| --- | --- | --- |
| `qsa_dense_short_context` | off | on |
| `layer_execution.hc_prefill_sequence_parallel` | on | on |
| `layer_execution.hc_prefill_peer_norm` | on | on |
| `sm70_sparse.qsa_prefill_tp_rows` | on | on |

In the installed vLLM package, `config/kernel.py` initializes short dense
attention to false. The compact Qwen4 DFlash branch of
`sm70_profiles/auto_profile.py` enables it. The prefill phase in
`model_executor/models/runtime_defaults.py` enables the other three unset
options. Thus the enabled column matches these four DF2 defaults, while
neither MTP column uses the predicted default combination.

With optional paths disabled, 1Cat DF2 recorded 631.1 / 602.8 tok/s on code,
above its enabled 604.1 / 516.7. At 85K that control also exceeded fly
DF2's enabled 581.8. Each cell has one run, so the chart alone cannot
establish the cause of this change.

![Enabled decode matrix](assets/qwen4-tp4/decode-on.svg)

![Disabled decode matrix](assets/qwen4-tp4/decode-off.svg)

![Enabled cold TTFT](assets/qwen4-tp4/ttft-on.svg)

![Disabled cold TTFT](assets/qwen4-tp4/ttft-off.svg)

Cold TTFT includes request Engine work but excludes model loading. It is not
HTTP/network TTFT. The latency report below separately includes those layers.
Machine-readable [enabled](assets/qwen4-tp4/decode-on.json) and
[disabled](assets/qwen4-tp4/decode-off.json) reports retain counters, output
digests and settings; [exact prompt IDs](assets/qwen4-tp4/workload.json.gz) are
shared between methods. Reproduce using `ninfer_qwen4_draft_selection_bench`,
`tools/v100/bench_qwen4_1cat.py` and `tools/v100/plot_qwen4_matrix.py`.

## Repeated code controls and quality

Separate repeated controls of the integrated DF2 profile measure:

| Workload | fly DF2-7 tok/s | 1Cat1.6.1 DF2-7 tok/s |
| --- | ---: | ---: |
| Code2K | 728.549 | 590.711 |
| Code85K | 573.489 | 545.619 |
| JSONL85K | 908.227 | 928.736 |

fly code repetitions are728.484/728.614 at2K and
578.596/564.221/577.882 at85K; JSONL repetitions are
912.273/902.830/909.630. Rates divide all timed tokens by summed wall time.
These repeated controls and the single-run nine-task matrix are separate measurements.

The retained single-request DF2 numerical profile scored **19/20** on the
frozen GPQA subset (XHigh, greedy,30K reasoning cap) and completed real DSH
with **31 streams,47 actual tools,63687 maximum input tokens**. The exact
selector update preserves all513 measured IDs and speculative counters on
code2K/85K and JSONL85K; it does not claim a newly rerun GPQA score.
Independent FP64/exact top512 gates cover causality, ties, fragmented pages,
changed-input Graphs and positions near1M. Full actual85K accepted0..8,
rejected suffix and eager/Graph chronological-state/logit checks pass with
zero compared logit L2 error. These checks **do not qualify model quality at1M**.
The measured DF2 profile reserves 256K.

## Native MTP4 with eight concurrent requests

On four NVLink V100-SXM2 16 GB cards, the indexed BF16 FC32 1208
`tp4-mtp4-c8` profile reached **1632.9 aggregate full-batch decode tok/s**,
meeting the 1600 tok/s target. The tests used greedy
sampling, thinking disabled, 4096 tokens of capacity per request, INT8 KV
and a 2048-token prefill chunk. The original per-lane run measured 566.2
tok/s and the first packed verifier measured 908.1 tok/s.

Each run used a 128-token warmup wave followed by three measured waves.
Each wave submitted eight numbered Python interval-tree requests
simultaneously over loopback HTTP. All 48 measured requests completed
with 58–59 uncached input tokens and 1024 output tokens each. The combined
HTTP rate of **1339.8 tok/s** divides 49152 output tokens by 36.685 seconds of client wall time,
including prefill and the last request to finish.

| Run | HTTP waves (tok/s) | Aggregate HTTP (tok/s) | Full-batch decode (tok/s) |
| --- | --- | ---: | ---: |
| First | 1315.7, 1425.2, 1384.9 | 1373.8 | 1636.3 |
| Rebuild | 1276.0, 1354.2, 1294.9 | 1307.6 | 1629.5 |
| Combined | Six waves | **1339.8** | **1632.9** |

Full-batch decode counts committed tokens in server intervals with all
eight lanes decoding and no prefill, divided by their combined duration.
It excludes ramp-up and partial batches. Draft acceptance was 68.15%
in both runs. These
short-input measurements do not establish long-context throughput or
code correctness.

## MTP provenance and rejected candidates

The current native `tp4-mtp4-frozen` build measured **607.75 / 546.20 tok/s**
over two warmed code repetitions per length. All 513 IDs and acceptance counters
match the archived controls. The fresh GPQA subset scored **19/20** with XHigh,
greedy sampling, 30K thinking and 128K total output. Only item 147 missed.
No answer failed parsing or hit the total limit.

The same build completed three real DSH tasks across 34 streams with 48 tool
calls, 48 matching result IDs, zero unknown tools and zero tool errors.
All seven extra result events were verified as middle-pruned replays.
Six tool requests reached at least 60K input, peaking at 69,353.
One final explanation confused a missing filesystem path with an undeclared
JSON property. This evidence covers native MTP4 only. Semantic quality at 1M remains unverified.


The frozen historical `owned-long-qsa-image` binary and `owned-controls`
artifact reproduce **601.611/542.349 tok/s** at actual code2K/85K, with
1M capacity and chunk4096. Its quality record is GPQA19/20 and realDSH
44 streams/59 tools. It is a separate historical profile, not this release's
current-source MTP default or the DF2 artifact. It contains a certified BF16
target head, offline controls and three FC32 draft correction objects despite
its non-FC W16 identity. The archived binder activates those objects; proposal
gains are1.0153052/1.0133758/1.0131961. Do not attribute that result to a
BF16-head-only restoration. No training was performed in this release phase.

Two current-source long-MTP candidates are rejected for delivery:

| Candidate | Code2K /85K tok/s | GPQA | Real DSH |
| --- | ---: | ---: | --- |
| W8 target, long MTP4 | 572.857 /490.149 | 17/20 | Not run after GPQA failure |
| BF16 target, separate W8 MTP head, offline controls, no FC32 | 569.227 /485.371 | 19/20 | Failed:3 unregistered `Read` calls and invalid arguments |

The second DSH run has59 streams/90 tools, maximum input68383 and18 tool
requests above60K. Operator/state gates pass, but that does not override the
behavioral failure. Neither candidate inherits the historical qualification,
and neither is used for the recommended preset. Ordinary MTP in the disabled matrix
is a control, with long-MTP experiments off.

## Phase selection in v0.4.0

The `tp4-adaptive-frozen` preset defaults to `phase`. It uses MTP4 for
reasoning and switches to DF2 after the committed closing token. Choose
`phase-probe` to sample DF2 during high-yield reasoning. Both require
the indexed FC32 model with offline controls and embedded DF2, TP4/C1,
262144 INT8-G64 KV, chunk 4096 and greedy text. The public older FC32
artifact lacks these resources. The W16 DF2 conversion above is separate.

| Policy | GPQA subset | DSH streams | Tool calls | Peak input | Tool errors |
|---|---:|---:|---:|---:|---:|
| phase | 19/20 | 28 | 44 | 66,584 | 0 |
| phase-probe (512) | 19/20 | 47 | 61 | 64,872 | 0 |

Both missed item 147 with XHigh, a 30K thinking cap and a 128K total limit.
All result IDs matched. Both explanations of a nonexistent file path relied
on an argument about undeclared JSON properties. Tool execution succeeded
but the explanation was incomplete.

![Phase release matrix](assets/qwen4-tp4/phase.png)

Each method ran the same four prompts once with XHigh, a 32768 token limit,
no reasoning cap, no prefix reuse and a 513-token warmup on the first prompt.
All eight reached the first chat turn end. The Python task allocates cents
and the C++ task implements a blocking queue. Request time includes prefill.
The probe setting improved Python 2K decode but took longer on both 85K tasks.
The original nine-task matrix uses the earlier throughput policy.
[Results](assets/qwen4-tp4/phase.json) · [Inputs](assets/qwen4-tp4/phase-inputs.json.gz)

## XHigh code matrix

![XHigh code](assets/qwen4-tp4/xhigh-code.svg)

The selected Python task allocates integer cents by largest remainder with stable
ties. The 85K case was chosen because MTP4 was faster during reasoning and DF2
was faster for code. This is a crossover example, not a workload average.
All responses ended naturally. Probe 2048 at 85K failed one generated test. The other responses passed their own 15 tests.
These tests do not establish independent functional correctness.

| Input | Method | Reasoning tok/s | Answer tok/s | Decode tok/s | Output | Request s | Probes | Switches |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2048 | MTP4 | 443.1 | 497.7 | 454.5 | 6436 | 14.68 | 0 | 0 |
| 2048 | DF2-7 | 518.5 | 787.3 | 549.9 | 8878 | 16.40 | 0 | 0 |
| 2048 | Adaptive | 431.2 | 695.6 | 472.2 | 6436 | 14.01 | 0 | 1 |
| 2048 | Phase | 437.6 | 697.7 | 478.4 | 6436 | 13.83 | 0 | 1 |
| 2048 | Probe 512 | 460.4 | 722.2 | 502.0 | 6436 | 13.20 | 36 | 7 |
| 2048 | Probe 2048 | 437.6 | 722.6 | 480.9 | 6436 | 13.76 | 12 | 3 |
| 85000 | MTP4 | 491.5 | 627.7 | 513.1 | 7730 | 27.57 | 0 | 0 |
| 85000 | DF2-7 | 457.9 | 834.3 | 487.0 | 11430 | 34.14 | 0 | 0 |
| 85000 | Adaptive | 475.9 | 696.7 | 507.6 | 7750 | 27.87 | 0 | 1 |
| 85000 | Phase | 483.1 | 714.0 | 515.9 | 7750 | 27.62 | 0 | 1 |
| 85000 | Probe 512 | 479.5 | 691.6 | 513.4 | 8464 | 29.10 | 72 | 13 |
| 85000 | Probe 2048 | 471.1 | 691.8 | 506.4 | 7299 | 27.01 | 24 | 5 |

All use 262144 capacity, chunk 4096, TP4/C1, INT8-G64 KV, greedy XHigh,
a 32768 output ceiling, no separate reasoning cap and no prefix reuse.
The 513-token warmup uses the first prompt. Each input runs once per method.
Decode excludes the first token. Reasoning includes the entire round containing
the committed closing marker. Answer time is the remainder of decode wall time.
Request seconds include prefill. The FC32 adaptive path maintains both histories
and does not reproduce standalone W16 DF2 arithmetic. Adaptive is the earlier throughput policy. Phase stops MTP alignment after
reasoning and preserves both earlier adaptive output sequences on this task.
The 85K Phase decode rate is close to MTP4, with similar wall time.
Probe 512 was fastest by request time at 2K. Both probe intervals changed
the 85K answer. Probe 2048 sorted negative products modulo the denominator
and misallocated a remainder cent. Keep the 512 default for probing.
Timing decisions can change continuations. The two default-interval quality checks are reported above.

[Exact prompts](assets/qwen4-tp4/xhigh-code.json.gz) · [Measurements](assets/qwen4-tp4/xhigh-code.json)

## Adaptive full completions

A 2048-token prompt requests Chinese writing followed by Python implementation
and tests. With optional dense and row paths disabled, all three fly modes
emit the same 6992 IDs through model stop. Two runs measure DF2-7 at
497.5/498.5 tok/s, MTP4 at 383.9/385.9 and adaptive at 507.9/511.4.
Public timers include all probe and state-alignment costs.

On a separate 1256-token Chinese story completion, MTP4 is fastest at 267.6 tok/s,
versus 230.7 for DF2 and 249.6 for adaptive. Adaptive currently trades probe cost
for responsiveness; it is not always the fastest mode. These two prompts do not
establish general quality or speed ordering.

## Eight active TP4 requests

The retained full-eight-active decode mean is 1604.49 tok/s (SD 0.96), versus
1565.80 (SD 14.51) for the same-host 1Cat 1.6.1 control. Whole-batch throughput,
including prefill and the tail, remains 861.27 versus 901.76 tok/s. The full-eight
interval contains 3787/4096 fly timed tokens and 3287/4096 1Cat tokens;
the interval boundaries differ. This is a full-load decode lead, not a whole-batch
throughput lead. The tests retain separate lane histories and exercise mixed
accepted lengths, cancellation and reuse. The single-request quality record below does not qualify eight concurrent
requests or adaptive selection as equal-quality configurations.

## Prefill

The retained row-prefill, Page4 and projection changes measure 8309 tok/s at
actual 2K and 8050 at 85K on the saved code fixtures, versus 7774 and 6743 before
these changes. The 65-ID continuations for those fixtures match. This does not
establish universal output equality. The cold TTFT matrix above compares the
current combination against 1Cat directly.

## Prefix reuse latency

The retained cache change reuses the exact GDN prefill state in the reserved
slot0 and combines per-layer snapshot transfers into two pitched copies per
rank. It adds no resident GPU or host memory and changes no numerical operands.
It applies to complete-GPU-KV None/MTP and supported Vision; DF2/adaptive and
RAM-KV retain their existing cache behavior.

On the same four-card host, MTP4 full proposal head, W16/Fast, INT8-G64 KV,
262144 capacity, chunk 1024, greedy four-token output, two warmup cycles and
20 repetitions per case give these median first-nonempty-SSE latencies:

| Newly computed input | LAN before / after, ms | Server loopback before / after, ms |
| ---: | ---: | ---: |
| 0 | 26.811 / 15.750 | 13.368 / 1.945 |
| 100 | 129.587 / 94.877 | 114.873 / 80.065 |
| 500 | 226.208 / 193.286 | 206.455 / 173.137 |
| 1000 | 357.330 / 317.416 | 324.767 / 291.521 |

Full reuse hits 1043 prompt tokens. Added-input cases restore the 1024-token
checkpoint and compute exactly the indicated suffix. LAN includes the client,
HTTP/SSE, tokenization, queue, Engine work and network. Runs are sequential;
network and host scheduling noise remain. They do not isolate every saved
millisecond to a kernel. A raw Engine fixture has medians 11.249→0.676ms,
112.037→105.457ms, 207.949→199.912ms and 325.902→316.786ms respectively.
The per-tensor original snapshot-save median is 52.46ms; combined copies
measure 46.75ms in this run. The remembered~56 ms was principally snapshot
saving rather than full-hit restoration.

All 80 paired Engine results have identical output IDs. Sixteen complete saved
images match the independent per-tensor byte oracle. Text eager/Graph checks
cover repeated full hits, append, edits, MTP lookahead, opt-outs, cancellation
and a five-token final chunk followed by bank reuse. Image repeat/append/edit,
add/change-image and text transitions also pass exact IDs/logits/counters.
[Machine-readable latency report](assets/qwen4-tp4/prefix-reuse.json).

## Acknowledgments

- [meglinge](mailto:qh984963655@outlook.com) provided the first four-GPU machine for over a week.
- **胡桃的C137伺服器工坊** provided the second four-GPU machine.

[Buy me a coffee on Afdian](https://afdian.com/a/tuxjhtd).
Implementation references include [1Cat](https://github.com/1CatAI/1Cat-vLLM)
and [M4rkzzz/V1002x2](https://github.com/M4rkzzz/V1002x2); see NOTICE for attribution.
