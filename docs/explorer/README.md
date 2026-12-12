# The twelfth token

Open [the website](https://attilio-castano.github.io/llm-mojo/) or open
[index.html](index.html) directly from a clone. This one file contains the
essay, four experiments, the interactive engine and the evidence guide.
No server, model files or network connection are needed to use the figures.
Links to full studies and source on GitHub require a connection.

## Reading routes

- [The essay](https://attilio-castano.github.io/llm-mojo/#essay) starts with
  two replies to the same five tokens. Scrub to position 12, follow the cost
  of the next prediction and return to the prompt with a different order of addition.
- [Experiments](https://attilio-castano.github.io/llm-mojo/#experiments)
  opens independent investigations of [arithmetic](https://attilio-castano.github.io/llm-mojo/#arithmetic),
  [execution](https://attilio-castano.github.io/llm-mojo/#execution),
  [memory](https://attilio-castano.github.io/llm-mojo/#memory) and
  [scheduling](https://attilio-castano.github.io/llm-mojo/#scheduling).
- [Evidence](https://attilio-castano.github.io/llm-mojo/#evidence) explains the
  [two MAX comparisons](https://attilio-castano.github.io/llm-mojo/#max) and the
  [192 decisions](https://attilio-castano.github.io/llm-mojo/#bounds). Select a
  decision to see the highlighted token in its original reply.
  [Compare two builds](https://attilio-castano.github.io/llm-mojo/#rerun) on the original prompt.
  The [build table](https://attilio-castano.github.io/llm-mojo/#builds) links eleven
  GPU recordings to their source revisions. The builder checks the recorded
  hardware and uses the compiler and runtime versions from each archive.
- [Engine](https://attilio-castano.github.io/llm-mojo/#view=token) opens the
  architecture map. Select a component to see its source and evidence.
  In [Chat](https://attilio-castano.github.io/llm-mojo/#view=start), replay
  17 tokens and inspect the code behind each stage.
  [Serving](https://attilio-castano.github.io/llm-mojo/#view=token&route=engine&chapter=serving)
  follows a batch through 46 steps.
  [Speed](https://attilio-castano.github.io/llm-mojo/#view=faster) compares two
  optimization decisions. [Proof](https://attilio-castano.github.io/llm-mojo/#view=contract)
  traces a token-selection plan. Existing `#view=` links open in this same layout.

The reading pages use ordinary fragment links. A link names a page or a
figure. Changing a figure in place does not update the URL. In the engine,
**Copy this view** preserves the selected view, route, component and example.
Use Back to return to the paragraph you left. With scripts disabled the
reading pages appear together as a continuous document with static results.

## Evidence and scope

The browser does no inference, compilation or performance measurement. The
diagrams of cache capacity, block locations and sample scores illustrate the
rules. Playback is slowed for reading. The timeline axes instead use the
recorded engine timestamps.

[figures.py](figures.py) derives the web data from the inputs identified in
[recordings.json](recordings.json). The observations span multiple builds.
The source revision at the foot of each engine view applies to that view.

| Figure | Inputs and comparison |
| --- | --- |
| Opening and score margins | [Six generations](../../studies/model_generation/runtime.md#numerical-diagnosis) at `3834fd8`, three prompts each sent whole and in chunks of up to four. The diagnostic history digest must match. The decoded IDs must recover every byte of all six continuations. Count the final prompt endpoint and 31 decode endpoints per run. Compare each to the reference on that run’s history. |
| Arithmetic | [Copied queries](../../studies/model_generation/backend.md), [exact rational sums](../../studies/model_generation/consistency.md) and [layer costs](../../studies/decoder_layer/policies.md) come from separate tests. The reference probe uses a CPU. The one-layer policy comparison uses Metal. |
| Execution | Eight profiled iterations after 1,024 cached positions. The [fusion study](../../studies/model_generation/residual-norm.md) reports mean active time and the [projection study](../../studies/model_generation/projection-arrangements.md) uses medians. Complete-token latencies use separate, untraced blocks. The [advancing comparison](../../studies/model_generation/projection-scheduling.md) uses 64 samples per arm per block. |
| Memory | Slot-major layouts for 64 sequences in the [first screen](../../studies/model_generation/paged-kv.md) and [rerun](../../studies/model_generation/paged-kv-loop.md). [Prefix reuse](../../studies/model_generation/engine-prefix-evidence/README.md) is measured separately with eight requests and 384 blocks. |
| Scheduling | [Cap study](../../studies/model_generation/engine-prefix-evidence/active-prefill/README.md), 40 blocks, four or eight prefix matches. The timeline and ordered gaps use block 0. The table takes medians of four per-run statistics. |
| Ending | [Reordered projections](../../studies/model_generation/batch-reordered.md#model-level-diagnostics), arrangements 5 and 8. Decode `history-1` from the token IDs of each free generation. The 32 fixed-input calls have a separate 53-token prefix. |

The source excerpts and checksums in the engine support a different set of
recordings. The introductory chat and the serving view use different inputs
from those in the essay.

The conversation is the first turn of selection 3 in the first retained terminal
block of `studies/model_generation/residual-norm.json.gz`. Its 44 prompt IDs and
128 generated IDs are decoded with a pinned subset of the original tokenizer.
The final cache contains 171 processed positions. The retained history also
contains the pending generated token and two turn-closing IDs.

The serving view preserves all 46 steps from the first non-calibration
`chunked` run in `studies/model_generation/engine-core-offline.json.gz`.
It uses synchronous reference configuration 27, a fixed 256-row budget,
128 blocks, and frozen synthetic token requests on actual Metal hardware.
Lanes show recorded delivered-token progress. Free-block counts are retained;
the archive does not record physical block identities.

The engine’s performance tables use the original four paired blocks and
their raw samples, with the original calibration thresholds. They retain
Mojo 1.0 / MAX 26.5 identities. Source excerpts and compiler receipts retain
their recorded revisions while the active implementation evolves.

The compile-time view uses the exact recorded graph constructors from
`tests/reduction_plan_cases.mojo` and the missing-input fixture at the compiler
receipt's source commit. Its eight-input example remains a historical example;
the current implementation supports parameterized computation shapes.
Its small numeric scores are illustrative; the compiler tests exercise separate
representative records. The result concerns selection from already rounded
BF16 scores and checked host evaluation. GPU schedule correspondence and
full-model schedule invariance remain open.

## Repeat the prompt

After [setup](../../README.md#run-the-chat), run the same two generation
commands with a report for each one. Choose fresh report paths.

```sh
uv run --locked llm-mojo generate --prompt "The capital of France is" --max-new-tokens 32 --chunk-rows 0 --report build/whole.tsv
uv run --locked llm-mojo generate --prompt "The capital of France is" --max-new-tokens 32 --chunk-rows 4 --report build/split.tsv
```

Read the actual device and the prompt configurations from each report. Compare
the generated IDs, counting the first choice as position one. This check also
shows whether your runs match the [later recording](../../studies/model_generation/runtime-prompt-replay.json).

```sh
python3 - <<'PY'
import csv, json
from itertools import zip_longest
from pathlib import Path
saved = json.loads(Path('studies/model_generation/runtime-prompt-replay.json').read_text())
runs = []
for name, recorded in zip(('whole', 'split'), saved['records']):
    with Path(f'build/{name}.tsv').open() as stream:
        events = list(csv.DictReader(stream, delimiter='\t'))
    def values(kind):
        return [e['value'] for e in events if e['event'] == kind]
    assert list(map(int, values('prompt'))) == saved['prompt_ids']
    runs.append(list(map(int, values('token'))))
    print(name, values('device'), values('configuration'), 'matches replay', runs[-1] == recorded['tokens'])
print('Lengths', [len(ids) for ids in runs])
print('Different positions', [i for i, (a, b) in enumerate(zip_longest(*runs), 1) if a != b])
PY
```

The two plain commands and their reported counterparts ran at `ccf14b5`
on Apple M4 Pro / Metal with Mojo 1.1.0 and MAX 26.6.0. Each plain output
matched the bytes printed with reporting enabled. The native source tree,
lockfile and project configuration were unchanged from
[`b4e31ea`](https://github.com/attilio-castano/llm-mojo/tree/b4e31ea608795f93460d06f1aa6f811d64c78619).
The dependency digest in the recording hashes the sorted, compact JSON of
the `sources` mapping from `build/generate/binary.json`.

All 32 whole-prompt IDs match the original whole-prompt run. All 32 split
IDs match arrangement 8 in the later [order-of-addition study](../../studies/model_generation/batch-reordered.md#model-level-diagnostics).
The split run used configuration 26 for the last prompt row, where the
original used 0. These are separate builds. Their prepared-model manifests
also differ. This comparison checks outputs only. The recordings leave
open which arithmetic operation caused the change.

## Rebuild and verify

Rebuild from the repository root with the Python standard library.

```sh
python3 -B docs/explorer/build.py
python3 -B docs/explorer/build.py --check
python3 -B -m unittest discover -s tests -p 'test_explorer*.py' -v
python3 -B -m unittest discover -s tests -p test_docs_links.py -v
```

For an optional browser check, use an environment with Node, Playwright and its
Chromium browser already installed. Run `node docs/explorer/check-browser.cjs`.
It opens the file offline, exercises keyboard and pointer controls, checks
navigation, tries six viewport widths from 320 to 1,360 pixels and opens a
second copy without JavaScript. Neither Node nor Playwright is part of the
page or required by GitHub Pages.

`recordings.json` freezes archive hashes, exact selections, source excerpts,
the tokenizer byte subset, and vendored runtime identities. Its `sourceArchive`
entry pins [recorded-sources.json.gz](recorded-sources.json.gz), a compact UTF-8
source archive extracted from the declared Git commits. Revision/path bindings
refer to SHA-256-addressed full source blobs. The archive contains exactly the
source excerpt and compiler receipt inputs, including the historical plan
fixtures. Both archive hashes and every original source digest are checked.
The builder needs neither Git history nor current engine sources, so a shallow
checkout or standalone copy can reproduce the historical page.

A normal build rejects changed recorded inputs. `--check` additionally rejects
stale generated HTML without overwriting it. Historical archives are never
rewritten. Changes to the active engine, fixtures, or lockfile leave this replay
of the recorded versions stable.

## Editing and provenance

Edit the source files and regenerate `index.html` with the command above.

- `reader.html`, `reader.css` and `reader.js` provide the reading layout,
  shared navigation and controls for `essay.html`.
- `experiments.html` links the four chapter files. Their interactions and styles
  live in `experiments.js` and `experiments.css`.
- `evidence.html`, `evidence.js` and `evidence.css` contain the evidence guide
  and the two decision inspectors.
- `engine.html` and `engine.css` place the five engine views in the reading layout.
  `explorer.template.html` supplies the document shell and the interactive tools.
  `build.py` assembles these pieces and embeds the recorded data.
- `twelfth-token.svg` illustrates the repository README. It is separate from the
  standalone website.

When choosing another recorded run or source revision, review the relevant manifest
hashes and excerpt ranges deliberately. Extract each retained source from its
declared Git commit and verify its existing digest before rebuilding the source
archive. Its `revisions` map binds revision/path pairs to the `blobs` map;
canonical sorted-key JSON and gzip with `mtime=0` keep the archive reproducible.
Update its compressed and uncompressed hashes in `sourceArchive`. Keep original
measurements and historical compiler receipts unchanged; checking a changed
contract requires fresh evidence with its own recorded sources.

Commit the contract sources, verifier, and its regression tests before running
the verifier. It captures `HEAD` before testing and requires every declared input
to match that commit, including the complete rejection-fixture set. Staged edits
alone are insufficient. It rechecks `HEAD`, the input set and the input hashes
after execution; a change aborts without replacing the active receipt. Unrelated
presentation edits and generated outputs do not prevent verification. These
endpoint checks detect persistent changes, not a transient edit restored during
compilation; they do not isolate the compiler from concurrent writers.

To reproduce the retained host compiler receipt, use a separate clean checkout
of its `source_commit` and that checkout's installed locked toolchain:

```sh
uv run --locked python docs/explorer/verify_contract.py
```

The verifier runs that checkout's positive/negative harness, stores detailed logs
under ignored `build/explorer/`, and writes the compact dated
`contract-receipt.json`. It binds source hashes, toolchain versions, commands,
exit codes and intended rejection diagnostics. The retained receipt records an
explicit compatible installed environment and a per-process Command Line Tools
selection used on this machine. Reproduction on another machine may use its own
installed compiler; `--compiler /absolute/path/to/mojo` selects one explicitly.

After selecting a new receipt, retain its exact committed sources in the source
archive, rebuild the page, and run the integrity checks above.
Commit the receipt and generated page separately from the source changes they
describe. The retained page continues to describe its historical receipt until
a replacement and matching source archive are deliberately selected. Refreshing
the page does not rerun the compiler tests.

The [original October 16 receipt](contract-receipt-2026-10-16-pre-provenance-fix.json)
is retained byte-for-byte (SHA-256
`9baa3e181fb9123ca6a0bc318cfb880f0384b4311b3032fccf25fb9760f9234e`).
Its `source_commit` names the checkout's earlier `HEAD`, which did not contain
the verifier and compiler-version test listed in its source hashes. The Mojo
contract and fixture hashes match that commit. This historical provenance defect
does not supply evidence against its recorded host outcomes; the later retained
receipt comes from a fresh run against committed inputs.

For a local HTTP preview, run from the repository root:

```sh
python3 -B -m http.server 8765 --bind 127.0.0.1 --directory docs/explorer
```

Open `http://127.0.0.1:8765/`.

## Publication

`.github/workflows/explorer-pages.yml` validates the generated page, retained
evidence and documentation links on pull requests. Its checks use Python's
standard library and the retained host compiler receipt; CI does not install
Mojo or execute a model.

On `main`, the workflow uploads only `index.html` and deploys it with GitHub
Pages. The repository's Pages source is GitHub Actions. Publication neither
refreshes measurements nor reruns the compiler harness.

The vendored Pretext module supplies responsive title measurement. Its license
and upstream notices are in `vendor/PRETEXT-LICENSE.txt` and are embedded in the
standalone page. System fonts keep the page independent of network requests.
