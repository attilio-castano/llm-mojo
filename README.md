# llm-mojo

I built an inference engine in Mojo to follow a language model’s predictions
from the text on screen down to the GPU threads in my MacBook.

**How much can I change the way the model runs without changing what it says?**

[![Two recorded replies to “The capital of France is”. Sending five tokens together produced “third”. Sending four and then one produced “second”. Both rankings are wrong.](docs/explorer/twelfth-token.svg)](https://attilio-castano.github.io/llm-mojo/)

Same Qwen2.5-0.5B-Instruct weights. Same Apple M4 Pro GPU. No random sampling.
I sent the same five tokens, the pieces of text the model reads, first all
together and then four at a time. Of the 32 tokens it generated, the first
eleven agreed. The twelfth differed. The next twenty agreed again.

Both city rankings were wrong. What surprised me was how long the difference
took to show up.

**[Read *The twelfth token* →](https://attilio-castano.github.io/llm-mojo/)**

Replay both replies, follow one prediction through 24 layers and see why an
engine might split a prompt in the first place. After cloning, you can open
[the same page offline](docs/explorer/index.html) without installing Mojo or
downloading weights.

## Where did the difference hide?

A model assigns a score to every possible next token. In this
[recorded study](studies/model_generation/runtime.md#numerical-diagnosis),
I gave a reference implementation the exact token history the Mojo engine
had seen before each choice. Across six runs, **none of the 192 score vectors
matched exactly. The winning token matched 191 times.**

The exception was the twelfth token above. The reference gave “second” and
“third” equal scores. We can locate the first different choice. We still
don’t know which arithmetic operation tipped it.

[Inspect all 192 decisions](https://attilio-castano.github.io/llm-mojo/#bounds)
or [read the six replies](studies/model_generation/runtime-generations.csv).

## Four experiments

| Change one thing | What happened on this Mac |
| --- | --- |
| [Arithmetic](https://attilio-castano.github.io/llm-mojo/#arithmetic) · Copy the same query into more rows. | Sometimes only the last copy changed. A test of the first row would have [missed it](studies/model_generation/backend.md#why-identical-dot-products-can-differ). |
| [Execution](https://attilio-castano.github.io/llm-mojo/#execution) · Send fewer commands to the GPU. | With 1,024 cached tokens, [314 commands became 245](studies/model_generation/residual-norm.md). Time to a token fell from 11.01 to 8.37 ms. |
| [Memory](https://attilio-castano.github.io/llm-mojo/#memory) · Let eight readers share a document. | [Reusing the first 1,024 tokens](studies/model_generation/engine-prefix-evidence/README.md) cut the batch from 8,824 computed rows to 632. |
| [Scheduling](https://attilio-castano.github.io/llm-mojo/#scheduling) · Split prompt work into smaller pieces. | With four cache hits, the [longest pause shrank](studies/model_generation/engine-prefix-evidence/active-prefill/README.md#results) while the 95th percentile got worse. |

These are results from particular builds and workloads. The
[study index](studies/README.md) includes the controls, failed experiments
and follow-ups.

## Run the chat

On an Apple Silicon Mac with Xcode, the Metal toolchain and
[uv](https://docs.astral.sh/uv/), run these from the checkout.

```sh
uv run --locked llm-mojo setup
uv run --locked llm-mojo chat
```

Setup checks the toolchain, downloads and verifies about 1 GB of model files
once per Mac, and compiles chat and generation. Allow time for the first
build. Subsequent runs reuse the binaries. Use `/reset` for a new conversation
and `/exit` to quit. See [prerequisites](docs/development.md) and
[chat controls](docs/chat.md).

To try the opening question on the current engine, use plain-text generation.

```sh
uv run --locked llm-mojo generate --prompt "The capital of France is" --max-new-tokens 32 --chunk-rows 0
uv run --locked llm-mojo generate --prompt "The capital of France is" --max-new-tokens 32 --chunk-rows 4
```

Zero sends the whole prompt. Four limits each call to four input rows.
Look at tokens **9 and 12**. When I [ran this again on a newer build](https://attilio-castano.github.io/llm-mojo/#rerun),
the two replies first differed at token nine. One continued “in Europe” and
the other “in the world by population.” Your build may choose differently.
[Compare your token IDs with the recordings](docs/explorer/README.md#repeat-the-prompt).

## Inside the engine

I came to systems programming from mathematics. I’m using this project to
learn how to design GPU kernels, manage memory and serve multiple readers
on one machine.

- [Follow one token through the code](docs/walkthrough.md). The native path
  runs tokenization, the model, GPU kernels and streaming in Mojo.
- [Explore the serving core](https://attilio-castano.github.io/llm-mojo/#view=token&route=engine&component=engine&chapter=serving).
  Mojo schedules requests and manages cache pages. It can also run
  [three compiled MAX models](studies/model_generation/chat.md#mojo-enginecore-with-compiled-max-models)
  behind the same scheduler.
- [Inspect the proof](docs/finishing-record-execution.md). Once the scores
  are fixed, which ways of choosing the winner are equivalent?

[Documentation map](docs/README.md) · [Commands and modes](docs/cli.md) ·
[Build the website](docs/explorer/README.md) · [Open questions](docs/project.md)
