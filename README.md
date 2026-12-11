# llm-mojo

An educational project on LLM inference: how much of a modern inference engine
can I build, understand and measure on a MacBook, from first principles, in
Mojo?

**Open the [interactive inference explorer](https://attilio-castano.github.io/llm-mojo/).** Follow a
prompt, inspect the serving core, compare accepted and rejected optimizations,
and explore compile-time token-selection checks. After cloning, open
[the standalone HTML](docs/explorer/index.html) offline with no setup.
[Evidence and refresh instructions](docs/explorer/README.md).

I am a mathematician using this project to learn three things by building them
myself:

- **A systems programming language.** Mojo lets one language cover the
  tokenizer, the model and the GPU kernels, with data flow, memory and
  synchronization written out instead of hidden behind a framework.
- **High-performance GPU kernels.** Why one kernel is faster than another comes
  down to tensor shapes, memory traffic, which thread owns which work, and when
  the GPU has to wait. The studies explain each optimization in those terms.
- **System design.** A chat for one person is only the start. Serving many
  requests at once raises the questions production engines are built around:
  which requests share a GPU step, who owns the cache memory, and what happens
  under memory pressure or failure.

The concrete engine runs Qwen2.5-0.5B-Instruct as an interactive chat on the GPU
of an Apple Silicon Mac, the hardware I have, so a MacBook sets the limits. Every
part, from the token IDs of your message to the GPU kernels, is documented,
tested against independent references and measured. Optimizations that did not
pay off stay in the record alongside the ones that did, with the reason.

## Where things stand

- **Chat works.** One conversation runs on the GPU, with the weights and cache
  kept loaded between turns. In retained MAX 26.5 / Mojo 1.0 measurements on
  Apple M4 Pro, replies streamed at 107–115 tokens per second after the first token
  ([how this was measured](studies/model_generation/residual-norm.md)).
- **The serving core works.** Paged KV storage, mixed prefill/decode,
  continuous admission, aborts and recomputation under memory pressure are native
  Mojo. The [engine study](studies/model_generation/engine-core.md) retains
  correctness checks and load measurements. Incremental admission remains the
  default; optional [lifetime reservation](studies/model_generation/engine-core.md#lifetime-reservation-admission-bounded-successor-study)
  removes repeated replay on the frozen pressure trace by waiting until a request's
  declared cache growth fits.
  The optional Fast engine route is qualified, with an inconclusive speed verdict;
  reference configuration 27 remains the default. Optional
  [asynchronous stepping](studies/model_generation/engine-core.md#asynchronous-stepping-implementation-and-acceptance-contract)
  now chains token IDs on the GPU and overlaps host submission with ordered GPU
  work using two Metal contexts. Its [accepted evidence](studies/model_generation/engine-async-evidence/README.md)
  retains numerical/lifecycle qualification, full validation and 24 measured
  runs. The bounded offline speed comparison is inconclusive, so async remains opt-in.
  Optional `chat --engine --prefix-cache` retains immutable full KV blocks for
  later requests, with exact prefix identity and idle eviction. It uses the
  synchronous reference runner; the [prefix study](studies/model_generation/engine-core.md#prefix-caching-retained-bounded-results)
  separates numerical qualification from measured reuse.
- **A compiled model behind the same scheduler.** EngineCore also runs Qwen through
  MAX on Metal. Mojo batches the requests and manages page ownership. MAX owns
  the resident KV allocation. Both interactive chat and the local multi-request
  command can use the stock model, our graph MLP, or our Mojo gated activation
  in all 24 blocks. See the [integration fixture](studies/model_generation/chat.md#mojo-enginecore-with-compiled-max-models).
- **Open questions.** For one conversation, submitting GPU work limits speed
  more than arithmetic does. Long prompts are slow to start. And whether building
  the same cache in different chunk sizes can give identical results is not yet
  established for the full model. The [project direction](docs/project.md)
  tracks each question, and the [study index](studies/README.md) holds every
  measurement.

## Run the chat

You need an Apple Silicon Mac with Xcode and its Metal toolchain, and
[uv](https://docs.astral.sh/uv/). The [development guide](docs/development.md)
lists the exact prerequisites. From the repository root:

```sh
uv run llm-mojo setup
uv run llm-mojo chat
```

To use the Mojo scheduler with MAX, choose a compiled model and enable reuse
of full 128-token pages between turns. Type `/stats` after a reply to see the
reuse count. The batch command accepts one independent chat prompt per argument.

```sh
uv run --locked --extra max-chat llm-mojo chat --backend max --engine --mode mojo-activation --prefix-cache
uv run --locked --extra max-chat llm-mojo batch --mode graph-mlp 'Say hello in Italian.' 'Say hello in Spanish.'
```

To use the native asynchronous reference runner:

```sh
uv run --locked llm-mojo chat --engine --async-stepping
```

This implementation uses stable Mojo 1.1.0 / MAX 26.6.0 resolved in `uv.lock`.
Historical measurements retain their recorded runtime. The accepted async study
does not establish a qualifying speed gain. The direct Fast chat remains the default.

`setup` checks the toolchain and prints the fix for anything missing. It
downloads the pinned model once per Mac, about 1 GB, into a shared store that
every checkout links to. It verifies every file and builds the chat program.
`uv run llm-mojo setup --check` reports readiness without changing anything.

Type a message and the reply streams back. `/reset` starts a new conversation
and keeps the weights loaded; `/exit` or Ctrl-D quits; Ctrl-C stops a reply or
clears your input. The [chat guide](docs/chat.md) covers system messages and
the 4,096-token context limit.

To continue raw text instead of chatting:

```sh
uv run llm-mojo generate --prompt "The capital of France is" --preset short
```

[Commands and configuration](docs/cli.md) covers everything else, including the
research modes, benchmarks and validation.

## How it works

- **Python prepares, Mojo runs.** Python verifies the model files and then hands
  over to a native Mojo program. Tokenization, the conversation, the model and
  streaming all run in Mojo.
- **The direct chat reuses its cache.** The model's 24 layers run on the GPU in BF16. A
  key-value cache keeps every processed token, so a new message computes only its
  own tokens, and each reply token after the first costs one model pass.
- **Speed comes from launching less.** For one conversation, generating a token
  is limited mostly by launching GPU work, not by arithmetic or memory
  bandwidth. The fast route launches fewer, fused kernels per token. Its fusions compute exactly the same
  bytes; its decode projections sum in a faster order, so their results can
  differ from the baseline route's in the last bits.

[How a token flows through the engine](docs/walkthrough.md) follows one chat turn
through the code, with every shape and size.

## What is checked

Every optimization has an independent numerical test and a reproducible
measurement. Some properties must match byte for byte: the pinned weights, the
conversation's tokens, cache contents, and routes that claim to compute the same
result. Comparisons with Hugging Face are recorded as diagnostics instead. On the
retained generation histories, 191 of 192 greedy next tokens matched, and the
exception was an exact tie
([numerical diagnosis](studies/model_generation/runtime.md#numerical-diagnosis)).
The [model contract](docs/model.md#correctness-and-diagnostic-policy) states the
rules.

## Where to go next

| To | Read |
| --- | --- |
| Find any guide or contract | [Documentation map](docs/README.md) |
| Follow a token through the code | [Walkthrough](docs/walkthrough.md) |
| See every measurement, and why each optimization was kept or not | [Study index](studies/README.md) |
| Read the goals and open questions, including determinism | [Project direction](docs/project.md) |
| See the plan for serving many requests at once | [Serving plan](docs/serving-plan.md) |
| Build, test and measure | [Development](docs/development.md) |

```text
src/llm_mojo/              Native inference, chat and development commands
src/llm_mojo/benchmarks/   Measurement, profiling and report generation
tests/                     Correctness tests and independent oracle generators
docs/                      Usage, contracts, the walkthrough and project direction
studies/                   Explanations, compact measurements and graphs
```
