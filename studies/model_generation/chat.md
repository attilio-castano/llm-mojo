# Native terminal chat with persistent KV caches

Completed locally on 2026-09-11. The terminal supports consecutive
Qwen2.5-0.5B-Instruct messages with one resident Mojo model, Fast dispatch and persistent KV
caches. `/reset`, `/exit`, Ctrl-C, EOF, context rejection and UTF-8 streaming are
implemented. See [the launch instructions](../../docs/chat.md).

## What was established

Seven prompt prefixes match the pinned HF chat template exactly. Fixtures cover
multiple turns, default/custom/empty system messages, Unicode, newlines and
special-token strings. Generation history retains actual token IDs; it does not
round-trip assistant text through tokenization. The native session tracks the
submitted prefix and consumes any pending final token plus turn closure before
processing the next user message.

The full-checkpoint driver exercises three turns on Apple M4 Pro / Metal and
retains 144 observations across all 24 layers' K/V caches. Every previously
cached prefix and inactive suffix is preserved byte-for-byte; every observed
cache value is finite. Reset reproduces the first prompt's logits byte-for-byte.
The driver also checks context rejection, invalid-session rejection, reset
recovery, and interruption before any prompt submission.

At each turn's first prediction, cached-suffix logits are compared with native
full-history replay on identical token history. All three selected token IDs
agree. The first prompt's logits are byte-identical; later maximum absolute
logit differences are 0.265625 and 0.3125, with KL divergences 0.000348 and
0.001534 nats. These are numerical diagnostics, not global tolerance gates, and
this comparison is against native replay rather than HF. See
[all three numerical observations](chat-diagnostics.csv).

Four piped turns and three controlling-terminal turns check actual interaction:
name retention, repeated reply after reset, invalid UTF-8, context overflow,
Ctrl-C while typing and during generation, continuation after interruption,
reset and Ctrl-D. Reporting on/off gives identical visible output on the piped
conversation. A separate public-launch smoke verifies asset checks, compilation,
native process replacement, and another two-turn conversation. All observed
terminal history and submission counters satisfy the cached-prefix invariant.

## Performance observations

These paired measurements compare cached-suffix prefill with recomputing the
whole conversation. Both arms use the existing Fast selector, BF16 storage,
the actual 24 learned layers, capacity 512 and maximum chunk size 256. The
public terminal instead allocates capacity 4096. Four blocks reverse arm order
in the middle two blocks; each arm receives three warmups and five retained
samples per block. The total is 120 retained timings.

| Turn | Already cached / prompt tokens | Cached suffix | Full-history replay |
| --- | --- | ---: | ---: |
| First | 0 / 37 | 26.46 ms | 25.62 ms |
| Second | 46 / 61 | 24.30 ms | 32.08 ms |
| Third | 66 / 87 | 21.84 ms | 44.68 ms |

Each time is the median of the four block medians. The median paired cached/full
ratios are 1.021, 0.756 and 0.491. The first turn has no prior cache to reuse;
the two follow-up observations reduce prefill time by approximately 24% and 51%.
These are bounded examples, not a universal speedup or chunk-size optimum.
[Raw-derived paired table](chat-forward.csv).

The timer covers token upload, model forward and final device synchronization.
Weight loading, allocation, logical reset, prior-prefix preparation, captures,
and greedy readback are excluded. Cached samples restore the logical prefix
and overwrite its suffix; full-history samples begin with empty logical caches.
Diagnostic captures are outside timing. Source, raw samples, machine/software
identity and before/after conditions are retained.

Actual terminal observations include formatting, tokenization, greedy readback
and output streaming. First visible text took 48–58 ms on the first turns after
native loading, and 22–27 ms on the subsequent or reset turns. The six completed
replies generated approximately 62–73 output tokens/second after the first token.
This rate is computed between the first and last non-stop token timestamps;
it excludes initial response latency and the stop token. Native loading was
about 1.6 seconds in the piped run, separate from Python verification and
compilation. These small instrumented observations describe the tested machine
and prompts; they are not an HF speed comparison. See
[terminal timing observations](chat-terminal.csv).

## Evidence and validation

Collection used clean source `cd14983`. The [archive manifest](chat-study.json)
binds the complete [compressed observations](chat-study.json.gz), approximately
41 KB, including both executable receipts, all 120 timing samples, numerical
metrics, all 144 cache observations, raw-capture hashes, terminal token histories,
stream events and public-launch evidence. Checkpoints, binaries and full cache
arrays remain in ignored `build/`. The three CSV tables regenerate offline:

```sh
uv run --locked python studies/model_generation/summarize.py
```

Validation passed 153 Python tests, native chat framing/state tests, model
primitive tests and both complete tokenizer parity suites (ordinary and Unicode,
including streaming). The full-checkpoint chat study and actual public command
also passed. Replay regressions reject altered cache flags and omitted timing
samples even when archive hashes are updated to match the damaged records.

The broader validation command was intentionally stopped during the unchanged
decoder-policy sweep after fixture preparation, Python tests and preceding
attention/chat suites. It is not reported as an unfiltered full-suite pass. The
focused suites and explicit checkpoint collection above define this milestone's
validation scope; no kernel arithmetic, precision or context capacity changed.

Fresh collection commands and terminal controls are in
[docs/chat.md](../../docs/chat.md#verification-and-measurements). Reproduction
requires a clean checkout, pinned local assets and a new output directory.

## Stock MAX and Mojo Fast on the M4 Pro

On December 9, 2026, both public chat backends ran the pinned BF16 Qwen2.5-0.5B-Instruct checkpoint on Apple M4 Pro / Metal with MAX 26.6.0 and Mojo 1.1.0. With the default 256-row chunk, both produced the same token IDs on every turn below. The mango exchange was “My code word is mango. Reply OK.” → “OK.”, then “What was my code word? Answer in one word.” → “Mango”. The counting exchange requested ascending integers from 1 and then from 101, with each reply capped at 32 tokens.

| Turn | Cached / new prompt tokens | Visible tokens | Mojo first token (ms) | MAX first token (ms) | Mojo tokens/s | MAX tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| Mango, first | 0 / 38 | 2 | 27.8 | 39.9 | 112.0 | 117.1 |
| Mango, follow-up | 40 / 21 | 2 | 23.1 | 41.0 | 115.2 | 115.5 |
| Counting, first | 0 / 48 | 32 | 28.5 | 40.3 | 121.5 | 117.8 |
| Counting, follow-up | 79 / 35 | 32 | 27.6 | 40.9 | 118.5 | 114.2 |

One pipe reader timed each public CLI from sending a user line to receiving the first visible token. Decode rate counts the remaining visible tokens over the time between the first and last. The two-token mango replies give a single decode interval. Counting gives 31 intervals per reply. The table shows the median of four block medians, each based on three dialogues after one warmup. Models stayed resident and the conversation reset before each pair. Backend order was reversed in the middle two blocks. Loading and compilation precede the clock.

Chunk size mattered for these short prompts. At 16 rows the first mango turn required three prefill calls and the follow-up required two. First-token latency rose to 55.8 and 36.8 ms for Mojo, and 123.9 and 83.6 ms for MAX. On the default chunk both fit in a single call. Block-level decode rates varied on both backends. The archive retains both chunk sizes, all observations, prompt and generated IDs, source and binary identities, and the collection script. [Raw measurements](max-chat-timing.json.gz)

The timing archive records `4fa4ac0` as the base checkout and hashes the
working copy of `max_chat.py` and `uv.lock`. The measured adapter predates
the shared batch packer and logits validation. Treat these as historical
direct-chat measurements. The EngineCore checks below compare model outputs.

## Driving a compiled MAX step from Mojo

The synchronous Mojo `ModelRunner` ran the full stock Qwen2.5-0.5B-Instruct model on Apple M4 Pro / Metal with MAX 26.6.0 and Mojo 1.1.0. The probe splits the existing decoder fixture `checkpoint_0` after its first 29 tokens and supplies its 30th token as the cached follow-up. Both calls use the same compiled model.

| Step | Input rows | Prior KV length | Mojo physical write slots | Greedy token ID | Last-row logits matching direct MAX |
|---|---:|---:|---|---:|---:|
| Prefill | 29 | 0 | 128–156 | 198 | 151,936 / 151,936 |
| Cached follow-up | 1 | 29 | 157 | 785 | 151,936 / 151,936 |

Mojo validates each `StepBatch` against the pool's written lengths. The in-process Python adapter uploads the token IDs as int64 and the row offsets, prior length and physical page table as uint32. MAX infers positions and write slots from this metadata. The runner synchronously returns the greedy token and advances the native page's written count.

The two caches store the same BF16 values in different orders. Mojo uses `[page, layer, K/V, slot, head, dim]` and MAX uses `[page, K/V, layer, slot, head, dim]`. The adapter maps the native pool, swaps the two axes and stages the pages through host memory in each direction. With two pages, 24 layers, 128 slots, two KV heads and head dimension 64, that copies 3 MiB each way per step. This study covers one sequence and synchronous execution.

The direct MAX reference uses physical page 0. Mojo maps the same sequence to page 1 and leaves page 0 empty. The probe erases MAX's working cache before each Mojo submission, then checks every logit bit and the entire returned page against the direct reference. It also checks that the first 29 slots survive the append, unused slots stay empty, and a duplicate submission fails without advancing the page. Replaying all 30 tokens from scratch gives the same final greedy token.

With the pinned checkpoint installed by `llm-mojo setup`, build a standalone executable from the repository root. On this toolchain the `mojo run` JIT launcher aborts when the embedded MAX session requests different compiler context options.

```sh
mkdir -p build/max-step
uv run --locked --extra max-chat mojo build -I src tests/max_step_batch_probe.mojo -o build/max-step/probe
uv run --locked --extra max-chat build/max-step/probe
```

### Keeping the KV pages in MAX

`ResidentMaxStepRunner.execute(batch)` drives the same compiled Qwen model through the in-process Python adapter. MAX owns one BF16 page buffer on Metal for the life of the runner. Mojo owns the page table in each batch and the written length of each physical page. It validates the append before submission and commits the new length after the step succeeds. Each call sends token IDs and step metadata and reads back one logits row. The resident runner allocates no native KV pool.

On M4 Pro / Metal, all 151,936 last-row logits matched the direct stock MAX reference bit for bit on **both** fixture steps. Prefill wrote 29 tokens to page 1 and selected token 198. The follow-up appended the fixture's last token to the same page and selected token 785. As a control, the probe replaced the prefix on page 0 with the reversed token sequence between submissions. Reading the follow-up from page 0 then produced different logits.

The probe checks device-buffer identity across both calls and rejects explicit driver transfers and in-place copies of that KV buffer during each resident submission. The reference reads back only logits in this mode. Build the probe as above, then run:

```sh
uv run --locked --extra max-chat build/max-step/probe --resident
```

### Two sequences in one resident step

On Apple M4 Pro / Metal, Mojo packed the first 29 tokens of `checkpoint_0` and the first 40 of `checkpoint_1` into one prefill. The next `StepBatch` appended the last fixture token to each sequence in a single MAX call. Both follow-up tokens had ID 198. Mojo reversed the sequence order for that call, so the different next-token predictions checked that each row used its own prefix. Physical pages 1 and 2 stayed resident throughout.

| Fixture / step | Physical page | Cached + new tokens | Greedy ID, paired and separate | Bit-identical logits vs separate (of 151,936) | Max absolute difference |
|---|---:|---:|---:|---:|---:|
| 0 prefill | 1 | 0 + 29 | 198 | 151,907 | 0.03125 |
| 1 prefill | 2 | 0 + 40 | 198 | 151,918 | 0.0625 |
| 1 follow-up | 2 | 40 + 1 | 73,594 | 10,720 | 0.28125 |
| 0 follow-up | 1 | 29 + 1 | 785 | 41,778 | 0.1875 |

The separate runs each started at zero on reference page 0 and processed the same two steps. A second reference used MAX's own `TextContext`, `PagedKVCacheManager` and batch processor with an independent cache allocation. Every logit in all four Mojo-driven rows matched that stock **batched** reference bit for bit. The differences above therefore also occur when stock MAX runs these fixtures together.

The runner supplies packed token IDs, row offsets, one prior length per sequence and a two-dimensional page table. It tracks written lengths by physical page and maps the returned logits to the requested sequence ends. The probe checks one model execution per submitted batch and guards against explicit KV pool transfers. After building the probe as above, run:

```sh
uv run --locked --extra max-chat build/max-step/probe --paired
```

### Cached decode and fresh prefill in one step

On Apple M4 Pro / Metal, the existing resident runner submitted both rows in one compiled MAX call. A seed step first put 29 tokens of `checkpoint_0` on page 1 and selected token 198. The mixed `StepBatch` then packed that token followed by the first 40 tokens of `checkpoint_1`. Its row offsets were `[0, 1, 41]` and its prior cache lengths were `[29, 0]`.

| Mixed batch row | Resident page | Cached + new tokens | Greedy token ID | Bit-identical logits vs stock MAX |
|---|---:|---:|---:|---:|
| Cached decode | 1 | 29 + 1 | 785 | 151,936 / 151,936 |
| Fresh prefill | 2 | 0 + 40 | 198 | 151,936 / 151,936 |

The stock reference ran the same seed and mixed batch through MAX's batch processor with its own cache manager. The probe checked that the mixed submission invoked the model once, kept the KV buffer on Metal, and advanced the two written lengths to 30 and 40. Build the probe as above and run:

```sh
uv run --locked --extra max-chat build/max-step/probe --mixed
```

### Crossing a page boundary during mixed decode and prefill

On Apple M4 Pro / Metal, a seed step filled physical page 1 with the first 128 tokens of `checkpoint_2` and selected token 11. Mojo submitted that token at logical position 128 with page table `[1, 3]`. The same compiled MAX call prefilled the first 40 tokens of `checkpoint_1` on page 2. Placing the fresh sequence between the decode sequence's two physical pages tests the page lookup at the boundary.

| Mixed batch row | Cached + new tokens | Physical write location | Greedy token ID | Bit-identical logits vs stock MAX |
|---|---:|---|---:|---:|
| Cached decode | 128 + 1 | Page 3, offset 0 | 6,500 | 151,936 / 151,936 |
| Fresh prefill | 0 + 40 | Page 2, offsets 0–39 | 198 | 151,936 / 151,936 |

The reference ran the same seed and mixed step through stock MAX's batch processor and independently allocated KV cache. The probe checked the write slots, a single model invocation for the mixed step, and the identity of the resident Metal KV buffer. Mojo recorded 128 written slots on page 1, 40 on page 2 and one on page 3.

### Paired cached decode after the crossing

The next `StepBatch` submitted the two greedy tokens from the mixed step together in one MAX invocation. Sequence A used the 128 cached tokens on page 1 and the token at offset 0 on page 3. Sequence B used its 40 cached tokens on page 2.

| Sequence | Input token ID | Cached tokens | New write location | Next greedy ID | Bit-identical logits vs stock MAX |
|---|---:|---:|---|---:|---:|
| A | 6,500 | 129 | Page 3, offset 1 | 9,892 | 151,936 / 151,936 |
| B | 198 | 40 | Page 2, offset 40 | 73,594 | 151,936 / 151,936 |

Stock MAX advanced both of its own contexts using its mixed-step predictions. Both full logits rows matched on M4 Pro / Metal. The runner reused the same resident buffer across all three submissions and finished with 128, 41 and 2 written slots on pages 1, 2 and 3 respectively. Build the probe as above and run all three steps with:

```sh
uv run --locked --extra max-chat build/max-step/probe --mixed-page-boundary
```

### Mojo EngineCore with compiled MAX models

The MAX engine chat and batch commands use the existing Mojo scheduler. At each
step it chooses the requests, packs their token IDs and positions, and assigns
physical pages. The Qwen runner takes a view of each sequence's active token
slice and calls the stock MAX batch processor to build the model inputs.
These Python contexts last for one step. Mojo supplies the cached lengths and
page table separately and keeps the conversation history.
MAX holds one BF16 KV allocation on Metal for the session. Mojo owns page
lifetime and the written-slot counts used for append, release and prefix
reuse. Last-token logits return to the host for greedy selection.

There are three full-model choices. `stock` uses the registered Qwen2 model.
`graph-mlp` replaces the MLP in each of the 24 decoder blocks with the same
graph used in the decoder study. `mojo-activation` replaces the gated
activation inside that MLP with our registered BF16 Mojo op. They share the
checkpoint, attention, output projection, scheduler and cache protocol.
The graph variants use the single-device graph-construction hook in pinned
MAX 26.6.0. A compile-time test traced 24 distinct replacement MLPs for each
variant and counted 24 custom activation calls in `mojo-activation`.

The Metal replay on the Apple M4 Pro used the runner, probe and locked
dependencies from `866dd3c`. The engine scheduled these steps from two requests.
The reference used MAX's own batch processor and a separately allocated paged
cache. Each row contained 151,936 FP32 logits. Every bit matched for each
runner against its reference and across the three compiled models.

| Scheduler step | Sequence A | Sequence B | Greedy IDs in row order |
| --- | --- | --- | --- |
| Prefill | 128 new tokens fill one page | Waiting to be submitted | 11 |
| Mixed | Decode at position 128 onto a second page | Prefill 40 tokens | 6,500 and 198 |
| Paired decode | Decode at position 129 using both pages | Decode at position 40 | 9,892 and 73,594 |

For the mixed step the probe checked that the packer saw exactly one token
for A and 40 for B. Its device token IDs matched Mojo's schedule and its row
offsets were `[0, 1, 41]`. Both FP32 rows matched the separately paged stock
reference bit for bit. Their SHA-256 digests also matched a run with the
previous hand-packed inputs in all three model modes:

| Mixed step | SHA-256 of the 151,936 FP32 logits |
| --- | --- |
| A, cached decode | `fbdd18865e55a5eb7a523e7af264f47d690a4a7061bc2cc54171f09b0f581a12` |
| B, fresh prefill | `ee72d3f438e6ddfefdcb6e336388bfff5698dfb83a235b0567362779e676a7ad` |

Each step invoked MAX once and kept the KV buffer resident. After both requests
finished, all three fixture pages were free. In a separate public chat run,
the first turn, follow-up and replay after `/reset` reused 0, 128 and 0 tokens,
respectively. All three replies matched the direct stock MAX conversation.
The public `batch` command also matched the token IDs, decoded replies and
finish reasons of two independently run stock conversations on the word
prompts in the integration test.

Both chat paths check the shape and finiteness of the logits before greedy
selection. The direct chat regression test injects NaN, both infinities,
a truncated vocabulary and an extra row. Each failed follow-up leaves the
previous turn's history, cached length and prefill statistics intact.

From the repository root after model setup:

```sh
mkdir -p build/max-step
uv run --locked --extra max-chat mojo build -I src tests/max_step_batch_probe.mojo -o build/max-step/probe
uv run --locked --extra max-chat build/max-step/probe --engine
LLM_MOJO_TEST_MAX_CHAT=1 uv run --locked --extra max-chat python -m unittest discover -s tests -p test_max_chat.py
```

See the [CLI guide](../../docs/cli.md#prepare-and-run) for interactive chat
and multi-request commands.
