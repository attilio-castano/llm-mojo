# Native terminal chat

The default terminal uses Qwen2.5-0.5B-Instruct, batch-one BF16 on Metal, greedy
decoding and the existing Fast dispatcher. Model weights, tokenizer and all 24 KV caches
stay resident between turns. The native session submits only tokens after the
cached prefix. Python verifies assets and builds the executable when needed,
then replaces itself with the Mojo process; there is no Python inference loop.

## Start

For first-time setup, follow the [README quickstart](../README.md#run-the-chat).
With the verified prepared checkpoint already available, start from the repository:

```sh
uv run llm-mojo chat
```

The default is `build/model-prepared-v1` under this source checkout, which
`llm-mojo setup` links to the shared model store. Use `--prepared /path/to/model`
to override it; relative overrides are resolved from your working directory.

Setup builds the chat executable. Launches reuse it when source, lockfile and
executable hashes match, and rebuild it after a source change. Each launch
verifies weights and tokenizer tables locally. Missing assets produce an error
that points to `llm-mojo setup`; the launcher does not download them.
Compilation, verification and loading happen once per session.

Type one message per line. `/reset` starts a new conversation without reloading
weights; `/exit` or Ctrl-D at an empty prompt exits. Ctrl-C while typing cancels
the line. During generation, it stops at a model-call boundary and retains the
partial reply, closing the assistant turn before the next user message.
Terminal line editing and echo use the OS's normal canonical mode.

Defaults are 256 generated tokens per reply and prompt chunks of at most 256
rows. These are bounded operating defaults, not a claim of optimal chunk size.
Use `--max-new-tokens` and `--chunk-rows` to change them. A UTF-8 `--system-file`
replaces Qwen's pinned default system instruction. The interface intentionally
supports plain system/user/assistant messages, not tool calls or chat-template
extensions. Greedy generation can still produce errors or repetition.

The entire history, formatting, requested reply allowance, and turn closure must
fit within 4096 tokens. A rejected message leaves the existing history and cache
unchanged. Use `/reset`, a shorter message, or a smaller reply limit. Old messages
are not silently removed. Input lines are limited to 65536 bytes; a terminal may
have a smaller canonical input-line limit. Invalid UTF-8 input is rejected.
An execution failure invalidates the default direct session; `/reset` is required
before reuse.

## Optional engine terminal chat

Use the existing Mojo chat session and scheduler with a compiled MAX model on Metal:

```sh
uv run --locked --extra max-chat llm-mojo chat --backend max --engine --mode graph-mlp --prefix-cache
```

The MAX runner can use the stock graph, our graph MLP, or the graph MLP with
a Mojo gated activation. It reuses complete 128-token pages between turns when
prefix caching is enabled. Use `/stats` to inspect the last turn. The
[CLI guide](cli.md#prepare-and-run) also covers the local multi-request command.

For the native Mojo runner:

```sh
uv run --locked llm-mojo chat --engine
uv run --locked llm-mojo chat --engine --prefix-cache
uv run --locked llm-mojo chat --engine --async-stepping
uv run --locked llm-mojo chat --engine --preset short --report /private/tmp/engine-chat.tsv
uv run --locked llm-mojo chat --engine --show-config
```

Without `--async-stepping`, the synchronous EngineCore adapter uses reference
configuration 27 and admits one request at a time with lifetime KV reservation.
Weights stay resident and conversation history remains in exact token IDs.
By default, each turn recomputes that whole history; completed or cancelled
replies release request ownership and valid KV extents. `--mode fast` is rejected.

`--prefix-cache` reuses full 32-token KV blocks from earlier turns. Blocks remain
immutable and unreferenced after a reply; each new request attaches the matching
prefix and computes its remaining prompt plus the final query needed for logits.
Partial blocks stay private. `/reset`, normal process close and execution/output
failure clear the cache. This option requires synchronous `--engine` and cannot
be combined with `--async-stepping`.

The existing streaming decoder displays tokens. `/reset` restores system-only
history without reloading weights. Without `--async-stepping`, Ctrl-C takes effect
at a synchronous step boundary and closes the partial assistant turn. Execution
or output failure invalidates the process, drains logical request ownership and
requires restarting the chat process. Device-loss recovery remains open.

Synchronous reports identify `reference-27/recompute-history`, retain exact
prompt/history tokens and executed rows/steps, and record free/owned/written KV and live requests
at each terminal. The [historical synchronous checkpoint evidence](../studies/model_generation/engine-chat-acceptance.json)
checks 123 generated tokens across seven histories and 455 reference rows,
including an interrupted prefix. Its injected nonfinite failure preserves the
delivered token and closed history and returns all logical KV ownership.
See the [engine study](../studies/model_generation/engine-core.md#optional-engine-terminal-chat-accepted-lifecycle)
for the retained execution and restore scope.

Prefix-cache reports instead identify `reference-27/prefix-cache-v1`, and add
`prefix_cache_hit_tokens`, `kv_cached` and `kv_private`. At a healthy terminal,
no request owns blocks, free plus cached blocks equals the pool, and written KV
contains exactly the full cached blocks. Executed rows exclude reused prompt
tokens. `prefix_cache_closed` records that normal close emptied the cache. These
records keep retained cached capacity separate from live request ownership.

### Optional asynchronous stepping

Add `--async-stepping` to `--engine` to select the two-context reference-27
runner. The flag requires `--engine`; the direct Fast chat remains the default.
Weights stay resident, and each turn still recomputes its exact token history.

The CPU can schedule and submit the next step while the GPU finishes the earlier
step. Each ticket has its own pinned metadata source, device metadata and token
result, and pinned readback destination. The next decode token is taken directly
from the preceding GPU result. Two Metal contexts order the shared model and KV
work: each new context waits for the already submitted prefix of its predecessor.
Collecting the older ticket waits only for its context. The two steps use the
same model buffers and cache in order; this does not run them concurrently on
the GPU.

There are at most two submitted, uncollected tickets inside an engine call, and
at most one when the call returns. An unknown stop may leave one additional
decode already submitted. Cancellation suppresses any undelivered result;
completion drains that work before releasing blocks or starting the next turn.
A known reply limit prevents submission beyond the limit. Incremental memory
pressure drains pending work before preemption and replay; terminal chat uses
lifetime reservation.

Async reports identify
`reference-27/async-two-context/recompute-history`, prove the actual device and
backend, and count submissions, completions, chained rows, selected and discarded
tokens, extra rows and peak pending tickets separately. Their timestamps are
host observations of submission, readback and delivery. They are not GPU kernel
durations. The current implementation uses the deliberately upgraded locked
Mojo 1.1.0 / MAX 26.6.0 runtime; older synchronous acceptance and timing records
retain their original runtime identity.

The [accepted async evidence](../studies/model_generation/engine-async-evidence/engine-async-acceptance.json)
matches all 123 natural reference tokens across seven terminal turns, with 455
necessary rows and 462 async executed rows: seven additional submitted rows
across the seven turns. Four normal synchronous/async terminal histories also match exactly.
The separate [24-run engine comparison](../studies/model_generation/engine-evidence.md#asynchronous-stepping)
has an inconclusive offline speed verdict and descriptive online distributions;
it establishes no chat-speed or production-serving result. See the
[evidence and restore scope](../studies/model_generation/engine-async-evidence/README.md).

## Ownership and turn boundaries

In the default direct session, `ChatHistory` owns exact token IDs. `ChatSession.length()`, the length the
session's block manager has committed, identifies the prefix already submitted
to all 24 layer caches; the session holds the conversation in 32-slot blocks,
which its block manager hands out as the conversation grows
([paged storage](layouts.md#paged-kv-storage)). Every model call receives a suffix beginning
at that position and selects Fast using the actual row count and cumulative
context length. Single-row M4 Pro Fast calls combine residual/RMSNorm fusion,
buffer swapping and GPU argmax; see the [measured study](../studies/model_generation/residual-norm.md).
Normal generation never resets the cache between turns.

Generated assistant tokens stay as token IDs; they are never decoded and
re-tokenized to rebuild history. The displayed text uses the existing incremental
UTF-8 decoder. A stop token can remain uncached. A reply limit can leave the final
ordinary token uncached; Ctrl-C may arrive before or after it is consumed. Each
case preserves the same prefix invariant. Ending the assistant turn adds a Qwen
end marker if needed, followed by the template newline. Those tokens enter the
cache before the next user message. An interruption before prefill completes
retains the whole accepted user message and an empty/partial assistant turn.

`ChatHistory.begin` constructs and checks the complete suffix before mutation.
It reserves two closure tokens beyond the configured generation allowance.
`/reset` synchronizes, resets the model, clears its KV pool's written slots and
releases its blocks before restoring the system-only history. Normal generation uses no signal handler: the
Darwin process blocks SIGINT before creating GPU threads and consumes it
synchronously between calls.

## Verification and measurements

The pinned HF oracle covers seven prompt prefixes, including multiple turns,
custom and empty system messages, Unicode normalization, newlines and literal
special-token strings. Exact parity follows the pinned HF template, including
its treatment of those strings. The ordinary test workflow packs committed
fixtures without downloading weights or importing HF:

```sh
uv run --locked python tests/fixtures/chat_reference.py --pack
uv run --locked mojo run -I src -I tests tests/test_chat.mojo
```

Regenerate and compare the independent oracle with existing local pinned assets:

```sh
uv run --locked --script tests/fixtures/chat_reference.py
```

The explicit checkpoint study requires clean source and new output paths:

```sh
uv run --locked python tests/chat_study.py --prepared build/model-prepared-v1 --output build/chat-study-repeat
```

It compiles and records exact native executables, checks preserved prefixes and
inactive capacity across all caches, compares logits with full-history replay,
and exercises actual terminal Ctrl-C, continuation, reset and EOF through a
controlling pseudo-terminal. Numerical differences remain diagnostic; token
accounting, finite outputs, cache preservation and reset replay are exact checks.

Named workloads and option precedence are described in the [CLI guide](cli.md).

For a session report, add `--report build/my-chat.tsv` with a new output path.
An adjacent `.config.json` records the resolved launch configuration.
The optional report contains conversation token IDs, cache counters and timing
observations. First visible text is timestamped after terminal output is flushed,
starting before formatting/tokenizing the user message. Native loading is
separate; compilation and Python asset verification are excluded. Per-token
observations include greedy readback and stream decoding, not only GPU forward
time. Instrumented observations are distinct from the paired study's synchronized
forward-only measurements. Reporting is optional and adds collection overhead.

The [completed chat study](../studies/model_generation/chat.md) retains numerical
diagnostics, exact cache checks, terminal execution and timing observations.
