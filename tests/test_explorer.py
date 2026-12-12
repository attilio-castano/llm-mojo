"""The presentation must remain reproducible from its recorded evidence.

These checks use the retained raw records as independent oracles. They do not
run a model, compile Mojo, or turn a browser illustration into compiler evidence.
"""
from collections import Counter, defaultdict
from contextlib import contextmanager
import copy
import csv
import gzip
import hashlib
from html.parser import HTMLParser
from importlib import util
import json
import re
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import unittest
from xml.etree import ElementTree


ROOT = Path(__file__).resolve().parents[1]
EXPLORER = Path("docs/explorer")
SPEC = util.spec_from_file_location("explorer_build", ROOT / EXPLORER / "build.py")
builder = util.module_from_spec(SPEC)
SPEC.loader.exec_module(builder)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_json(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def paired_samples(archive, history, comparison):
    """Derive the report statistic without using the explorer's aggregation."""
    groups = defaultdict(list)
    for sample in archive["timing"]["samples"]:
        if (sample["prefix"], sample["comparison"]) == (history, comparison):
            groups[sample["block"], sample["arm"]].append(sample)
    arms = sorted({arm for _, arm in groups})
    if len(arms) != 2 or len(groups) != 8:
        raise AssertionError("Expected four complete pairs")
    medians = []
    for arm in arms:
        values = []
        for block in range(4):
            samples = groups[block, arm]
            if sorted(s["sample"] for s in samples) != list(range(10)):
                raise AssertionError("Expected ten retained samples in each arm")
            values.append(statistics.median(s["elapsed_ns"] for s in samples) / 1e6)
        medians.append(values)
    ratios = [candidate / control for control, candidate in zip(*medians)]
    return medians, ratios


class RuntimeResources(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = []
        self.ids = Counter()
        self.links = []
        self.labels = []

    def handle_starttag(self, tag, attributes):
        attributes = dict(attributes)
        if 'id' in attributes:
            self.ids[attributes['id']] += 1
        if tag == 'a' and 'href' in attributes:
            self.links.append(attributes['href'])
        if 'for' in attributes:
            self.labels.extend(attributes['for'].split())
        if 'aria-labelledby' in attributes:
            self.labels.extend(attributes['aria-labelledby'].split())
        if tag in {"script", "img", "iframe", "audio", "video", "source"} and "src" in attributes:
            self.urls.append(attributes["src"])
        if tag == "link" and attributes.get("rel") in {"stylesheet", "preload", "modulepreload"}:
            self.urls.append(attributes.get("href", ""))


class ExplorerEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = read_json(ROOT / EXPLORER / "recordings.json")
        cls.receipt = read_json(ROOT / EXPLORER / "contract-receipt.json")
        cls.recorded = read_json(ROOT / cls.manifest["sourceArchive"]["path"])
        cls.data = builder.build_data(ROOT)
        cls.archives = {
            name: read_json(ROOT / cls.manifest["assets"][name]["path"])
            for name in ("residualNorm", "projectionArrangements", "engineOffline")
        }

    @contextmanager
    def copied_inputs(self):
        """Copy only the standalone builder and its declared inputs."""
        with tempfile.TemporaryDirectory(prefix="llm-mojo-explorer-") as directory:
            root = Path(directory)
            shutil.copytree(ROOT / EXPLORER, root / EXPLORER,
                            ignore=shutil.ignore_patterns("__pycache__"))
            paths = set()
            for asset in self.manifest["assets"].values():
                paths.add(asset["path"])
                if "hashManifest" in asset:
                    paths.add(asset["hashManifest"])
            for relative in paths:
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / relative, target)
            yield root

    def write_recorded_archive(self, root, recorded):
        """Rehash the outer container so malformed source contents reach validation."""
        manifest = read_json(root / EXPLORER / "recordings.json")
        archive = manifest["sourceArchive"]
        expanded = json.dumps(recorded, sort_keys=True, separators=(",", ":")).encode()
        raw = gzip.compress(expanded, mtime=0)
        (root / archive["path"]).write_bytes(raw)
        archive["sha256"] = sha(raw)
        archive["uncompressedSha256"] = sha(expanded)
        (root / EXPLORER / "recordings.json").write_text(json.dumps(manifest))

    def check_cli(self, root):
        return subprocess.run(
            [sys.executable, "-B", str(root / EXPLORER / "build.py"), "--check"],
            cwd=root, capture_output=True, text=True, timeout=45,
        )

    def test_builder_imports_its_sibling_when_run_from_another_directory(self):
        builder_path = ROOT / EXPLORER / 'build.py'
        with tempfile.TemporaryDirectory() as directory:
            check = subprocess.run(
                [sys.executable, '-I', '-B', str(builder_path), '--help'],
                cwd=directory, capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(check.returncode, 0, check.stderr)

    def test_generated_page_is_current_and_deterministic(self):
        first = builder.render(ROOT)
        self.assertEqual(first, builder.render(ROOT))
        self.assertEqual((ROOT / EXPLORER / "index.html").read_text(), first)
        checked = self.check_cli(ROOT)
        self.assertEqual(checked.returncode, 0, checked.stdout + checked.stderr)

    def test_offline_page_embeds_its_runtime_resources(self):
        html = (ROOT / EXPLORER / "index.html").read_text()
        resources = RuntimeResources()
        resources.feed(html)
        self.assertEqual([url for url in resources.urls if not url.startswith("data:")], [])
        self.assertNotIn("__EXPLORER_DATA__", html)
        self.assertNotRegex(html, r"@import\s|url\(\s*['\"]?https?://")

    def test_reading_routes_and_accessible_references_resolve(self):
        page = RuntimeResources()
        html = (ROOT / EXPLORER / 'index.html').read_text()
        page.feed(html)
        self.assertNotRegex(html, r'__[A-Z_]+__')
        self.assertEqual([key for key, count in page.ids.items() if count != 1], [])
        self.assertTrue({'essay', 'experiments', 'evidence', 'batch', 'one-pass', 'arithmetic',
                         'execution', 'memory', 'scheduling'} <= page.ids.keys())
        for target in page.labels:
            self.assertIn(target, page.ids)
        for href in page.links:
            with self.subTest(href=href):
                if href.startswith('#'):
                    self.assertIn(href[1:], page.ids)
                else:
                    self.assertTrue(href.startswith(self.manifest['repository']), href)
        for name in ('reader', 'experiments', 'evidence'):
            script = (ROOT / EXPLORER / f'{name}.js').read_text()
            for target in re.findall(r"(?:\$|choose|slide|tracks|phrase)\('([\w-]+)'", script):
                self.assertIn(target, page.ids, name)

    def test_opening_figure_has_the_recorded_text_without_scripts(self):
        source = (ROOT / EXPLORER / 'essay.html').read_text()
        generations = self.data['figures']['generations']
        for side, words in zip('ab', generations['replies']):
            excerpt = re.search(fr'<p id="reply-{side}">(.+?)</p>', source)[1]
            self.assertEqual(re.sub('<[^>]+>', '', excerpt), ''.join(words[:18]).strip())
            self.assertIn('<mark>' + words[11].strip() + '</mark>', excerpt)
        self.assertEqual(re.findall(r'<span>(\w+)<small>(\d+)</small></span>', source),
                         [(t.strip(), str(i)) for t, i in zip(generations['prompt'], generations['ids'])])

    def test_readme_illustration_matches_both_recordings(self):
        generations = self.data['figures']['generations']
        drawing = ElementTree.parse(ROOT / EXPLORER / 'twelfth-token.svg')
        words = [el.text for el in drawing.iter('{http://www.w3.org/2000/svg}text')]
        self.assertEqual(' '.join(words[:5]), generations['prompts'][0])
        self.assertEqual(words[5:7], ['FIVE TOGETHER', 'FOUR, THEN ONE'])
        self.assertEqual(len(words), 15)
        for i, reply in enumerate(generations['replies'][:2]):
            self.assertEqual(' '.join(words[7+4*i:11+4*i]), ''.join(reply[:18]).strip())

    def test_check_rejects_stale_html_without_overwriting_it(self):
        with self.copied_inputs() as root:
            page = root / EXPLORER / "index.html"
            changed = page.read_text() + "\n<!-- stale -->\n"
            page.write_text(changed)
            checked = self.check_cli(root)
            self.assertNotEqual(checked.returncode, 0)
            self.assertIn("stale", checked.stderr)
            self.assertEqual(page.read_text(), changed)

    def test_modified_pinned_source_and_asset_are_rejected(self):
        asset = self.manifest["assets"]["residualNorm"]["path"]
        for relative in (self.manifest["sourceArchive"]["path"], asset,
                         self.manifest["assets"]["engineOffline"]["path"]):
            with self.subTest(path=relative), self.copied_inputs() as root:
                path = root / relative
                path.write_bytes(path.read_bytes() + b"\nchanged")
                checked = self.check_cli(root)
                self.assertNotEqual(checked.returncode, 0)
                self.assertIn("checksum mismatch", checked.stderr)

    def test_historical_render_does_not_require_git_or_current_sources(self):
        expected = (ROOT / EXPLORER / "index.html").read_text()
        with self.copied_inputs() as root:
            self.assertFalse((root / ".git").exists())
            paths = set(self.manifest["sources"]) | set(self.receipt["sources"])
            for relative in paths:
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"Changed current source; not historical evidence.\n")
            self.assertEqual(builder.render(root), expected)
            checked = self.check_cli(root)
            self.assertEqual(checked.returncode, 0, checked.stdout + checked.stderr)
            for relative in paths:
                (root / relative).unlink()
            self.assertEqual(builder.render(root), expected)
            checked = self.check_cli(root)
            self.assertEqual(checked.returncode, 0, checked.stdout + checked.stderr)

    def test_recorded_sources_match_exact_excerpt_and_receipt_closure(self):
        expected = {(spec["revision"], path): spec["sha256"]
                    for path, spec in self.manifest["sources"].items()}
        expected.update({(self.receipt["source_commit"], path): checksum
                         for path, checksum in self.receipt["sources"].items()})
        actual = {(revision, path): checksum
                  for revision, sources in self.recorded["revisions"].items()
                  for path, checksum in sources.items()}
        self.assertEqual(actual, expected)
        self.assertEqual(set(self.recorded["blobs"]), set(expected.values()))
        for checksum, text in self.recorded["blobs"].items():
            with self.subTest(checksum=checksum):
                self.assertEqual(sha(text.encode()), checksum)

    def test_missing_recorded_source_archive_is_rejected(self):
        with self.copied_inputs() as root:
            (root / self.manifest["sourceArchive"]["path"]).unlink()
            with self.assertRaises((OSError, ValueError)):
                builder.build_data(root)

    def test_changed_uncompressed_archive_digest_is_rejected(self):
        with self.copied_inputs() as root:
            manifest = copy.deepcopy(self.manifest)
            manifest["sourceArchive"]["uncompressedSha256"] = "0" * 64
            (root / EXPLORER / "recordings.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                builder.build_data(root)

    def test_rehashed_archive_cannot_hide_changed_source_bytes(self):
        for source, revision in (
                (next(path for path in self.manifest["sources"] if path.endswith(".mojo")),
                 self.manifest["sourceRevision"]),
                ("uv.lock", self.receipt["source_commit"])):
            with self.subTest(path=source), self.copied_inputs() as root:
                recorded = copy.deepcopy(self.recorded)
                checksum = recorded["revisions"][revision][source]
                recorded["blobs"][checksum] += "\nchanged historical source\n"
                self.write_recorded_archive(root, recorded)
                with self.assertRaises(ValueError):
                    builder.build_data(root)

    def test_rehashed_archive_rejects_missing_or_wrong_revision_bindings(self):
        revision = self.receipt["source_commit"]
        source = "uv.lock"
        for change in ("missing-source", "wrong-revision", "missing-blob", "extra-blob",
                       "retargeted-source"):
            with self.subTest(change=change), self.copied_inputs() as root:
                recorded = copy.deepcopy(self.recorded)
                if change == "missing-source":
                    del recorded["revisions"][revision][source]
                elif change == "wrong-revision":
                    recorded["revisions"]["0" * 40] = recorded["revisions"].pop(revision)
                elif change == "missing-blob":
                    del recorded["blobs"][recorded["revisions"][revision][source]]
                elif change == "extra-blob":
                    text = "Unreferenced historical source.\n"
                    recorded["blobs"][sha(text.encode())] = text
                else:
                    original = recorded["revisions"][revision][source]
                    text = recorded["blobs"][original] + "\nchanged historical source\n"
                    replacement = sha(text.encode())
                    recorded["blobs"][replacement] = text
                    recorded["revisions"][revision][source] = replacement
                    referenced = {checksum for sources in recorded["revisions"].values()
                                  for checksum in sources.values()}
                    if original not in referenced:
                        del recorded["blobs"][original]
                    self.assertEqual(set(recorded["blobs"]), referenced)
                    self.assertTrue(all(sha(text.encode()) == checksum
                                        for checksum, text in recorded["blobs"].items()))
                self.write_recorded_archive(root, recorded)
                if change == "retargeted-source":
                    with self.assertRaisesRegex(ValueError, "recorded source checksum mismatch: uv.lock"):
                        builder.build_data(root)
                else:
                    with self.assertRaises(ValueError):
                        builder.build_data(root)

    def test_rehashed_summary_cannot_replace_the_raw_measurement(self):
        with self.copied_inputs() as root:
            manifest = copy.deepcopy(self.manifest)
            asset = manifest["assets"]["residualNormSummary"]
            path = root / asset["path"]
            summary = read_json(path)
            summary["contexts"][0]["comparisons"][0]["median_reduction"] += 0.1
            path.write_text(json.dumps(summary))
            asset["sha256"] = sha(path.read_bytes())
            (root / EXPLORER / "recordings.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "summary disagrees"):
                builder.build_data(root)

    def test_invalid_source_line_range_is_rejected(self):
        with self.copied_inputs() as root:
            manifest = copy.deepcopy(self.manifest)
            source = next(iter(manifest["sources"].values()))
            source["startLine"] = 1000000
            source["endLine"] = 1000001
            (root / EXPLORER / "recordings.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "source excerpt range"):
                builder.build_data(root)

    def test_compiler_receipt_does_not_accept_fake_success(self):
        with self.copied_inputs() as root:
            path = root / EXPLORER / "contract-receipt.json"
            receipt = read_json(path)
            receipt["executions"] = []
            path.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, "compiler receipt"):
                builder.build_data(root)

    def test_source_excerpts_and_links_use_valid_pinned_ranges(self):
        self.assertGreater(len(self.data["sources"]), 10)
        for path, record in self.data["sources"].items():
            with self.subTest(path=path):
                checksum = self.recorded["revisions"][record["revision"]][path]
                source = self.recorded["blobs"][checksum].encode()
                lines = source.decode().splitlines()
                self.assertEqual(sha(source), record["sha256"])
                self.assertRegex(record["revision"], r"^[0-9a-f]{40}$")
                self.assertGreaterEqual(record["startLine"], 1)
                self.assertLessEqual(record["startLine"], record["endLine"])
                self.assertLessEqual(record["endLine"], len(lines))
                self.assertEqual(record["excerpt"], "\n".join(
                    lines[record["startLine"] - 1:record["endLine"]]))
                self.assertEqual(record["url"],
                                 f'{self.manifest["repository"]}/blob/{record["revision"]}/{path}'
                                 f'#L{record["startLine"]}')

    def test_evidence_decodes_all_six_recorded_continuations(self):
        f = self.data["figures"]["generations"]
        with (ROOT / "studies/model_generation/runtime-generations.csv").open() as source:
            rows = list(csv.DictReader(source))
        self.assertEqual([r["text"] for r in rows], ["".join(tokens) for tokens in f["replies"]])
        self.assertEqual([r["prompt"] for r in rows], [p for p in f["prompts"] for _ in range(2)])
        self.assertEqual(f["replies"][2][4:8], [" two", "-w", "he", "eled"])
        self.assertEqual(f["replies"][4], ["☕"] * 32)
        self.assertEqual(f["replies"][4], f["replies"][5])
        source = (ROOT / EXPLORER / "evidence.html").read_text()
        fallback = re.search(r'<p id="decision-reply">(.+?)</p>', source)[1]
        self.assertEqual(re.sub("<[^>]+>", "", fallback), rows[0]["text"].strip())

    def test_twelfth_token_and_same_history_bound(self):
        f = self.data["figures"]["generations"]
        self.assertEqual("".join(f["prompt"]), "The capital of France is")
        self.assertEqual([tokens[11] for tokens in f["replies"][:2]], [" third", " second"])
        # The CSV also contains intermediate prompt chunks. Keep the last
        # 32 scheduled endpoints per history, including its first prediction.
        histories = defaultdict(list)
        with (ROOT / "studies/model_generation/runtime-predictions.csv").open() as source:
            for r in csv.DictReader(source):
                if (r["run"], r["mode"], r["comparison"]) == (
                    "generation-history", "scheduled", "hf_same_history"
                ):
                    histories[r["case"]].append(dict(id=int(r["token"]), reference=int(r["reference_token"]),
                                                      margin=float(r["reference_margin"]), error=float(r["max_abs"])))
        expected = [histories[f"history-{i}"][-32:] for i in range(6)]
        self.assertEqual(f["decisions"], expected)
        self.assertEqual(f["counts"], dict(bound=154, match=37, changed=1))
        self.assertEqual([expected[0][i]["margin"] for i in (0, 4, 11)], [.75, .5, 0])
        self.assertTrue(all(expected[0][i]["error"] == .25 for i in (0, 4, 11)))

    def test_fixed_input_and_free_continuations_stay_separate(self):
        order = self.data["figures"]["order"]
        a, b = order["replies"]
        self.assertEqual([i for i in range(32) if a[i] != b[i]], list(range(8, 32)))
        self.assertEqual("".join(b[8:12]), " the world by population")
        self.assertEqual([c["call"] for c in order["fixed"] if c["before"] != c["after"]], [22])
        self.assertEqual([order["fixed"][i]["differing"] for i in (19, 21)], [151157, 134752])

    def test_prompt_rerun_preserves_build_and_schedule_boundaries(self):
        figures = self.data["figures"]
        original = figures["generations"]
        replay = read_json(ROOT / self.manifest["assets"]["promptReplay"]["path"])
        whole, split = replay["records"]
        self.assertEqual(whole["tokens"], [x["id"] for x in original["decisions"][0]])
        self.assertEqual(split["tokens"], figures["order"]["ids"][1])
        self.assertEqual([i for i, pair in enumerate(zip(whole["tokens"], split["tokens"]))
                          if pair[0] != pair[1]], list(range(8, 32)))
        text = (ROOT / EXPLORER / "evidence.html").read_text()
        for side, tokens in zip(("whole", "split"), figures["replay"]["replies"]):
            excerpt = re.search(fr'<p id="rerun-{side}">(.+?)</p>', text)[1]
            self.assertEqual(re.sub("<[^>]+>", "", excerpt), "".join(tokens[:tokens.index(".", 8)+1]).strip())
            self.assertIn(">" + tokens[8].strip() + "</mark>", excerpt)
        self.assertEqual(whole["prefill"], [{"offset": 0, "configuration": 0}])
        self.assertEqual(split["prefill"][-1], {"offset": 4, "configuration": 26})
        split["prefill"][-1]["configuration"] = 0
        tokenizer = self.manifest["tokenizer"]

        def decode(ids):
            return [bytes.fromhex(tokenizer["pieces"][str(i)]).decode() for i in ids]

        with self.assertRaisesRegex(ValueError, "replay route"):
            builder.figures.prompt_replay(
                replay, builder.load_asset(ROOT, self.manifest, "generation"),
                figures["order"], tokenizer, decode,
            )

    def test_gpu_table_requires_the_recorded_platform_and_build(self):
        runs = self.data["runs"]
        self.assertEqual(set(runs), set(builder.GPU_RUNS))
        html = (ROOT / EXPLORER / "index.html").read_text()
        for name, run in runs.items():
            with self.subTest(name=name):
                self.assertEqual(run["device"], "Apple M4 Pro / metal")
                recent = name in {"prefix", "caps", "promptReplay"}
                versions = ("1.1.0", "26.6.0") if recent else ("1.0.0", "26.5.0")
                self.assertEqual((run["mojo"], run["max"]), versions)
                self.assertIn('/commit/' + run["revision"], html)
                self.assertIn('/blob/main/' + self.manifest["assets"][name]["path"], html)
        build = copy.deepcopy(self.archives["residualNorm"]["timing"]["build"])
        build["environment"]["hardware"]["gpu_api"] = "cpu"
        with self.assertRaisesRegex(ValueError, "device"):
            builder.run_identity({"build": build})

    def test_measured_figures_match_the_published_studies(self):
        f = self.data["figures"]
        self.assertEqual(f["arithmetic"]["probes"][2][5]["rows"], [4])
        self.assertEqual(Counter(r["nearer"] for r in f["arithmetic"]["sums"]), dict(native=5, upstream=5))
        self.assertEqual([c["commands"] for c in f["profile"]["fusion"]], [314, 266, 293, 245])
        self.assertEqual([round(c["active"], 3) for c in f["profile"]["fusion"]],
                         [7.572, 7.496, 7.623, 7.445])
        self.assertEqual([round(c["projections"], 3) for c in f["profile"]["widths"]], [6.322, 4.957])
        self.assertEqual([round(x["ratio"], 3) for x in f["policies"][:3]], [2.389, 5.737, 5.979])
        self.assertEqual([x["result"] for x in f["policies"][3:]], ["inconclusive"] * 2)
        self.assertEqual([round((1-x["ratio"])*100, 2) for x in f["advancing"]], [.76, 2.53, 11.26])
        self.assertEqual([round(x["ratio"], 3) for x in f["paging"][3968][32]], [2.807, .987, 1.010])
        self.assertEqual([round(x[1]["reductionPct"], 2)
                          for x in self.data["studies"]["accepted"]["variants"]], [11.69, 10.64, 24.51])
        self.assertEqual([round(x, 6) for x in f["reuse"][8]], [.108679, .191188])
        full, half = f["schedule"][8], f["schedule"][4]
        for workload in (full, half):
            for comparison in workload.values():
                gaps = sorted(b - a for times in comparison["timing"] for a, b in zip(times, times[1:]))
                self.assertEqual(len(gaps), 120)
                self.assertEqual(len(comparison["ordered"]), 120)
                for gap, (observed, mixed) in zip(gaps, comparison["ordered"]):
                    # Each endpoint is rounded to 0.0001 ms for the timeline.
                    self.assertAlmostEqual(gap, observed, delta=.000101)
                    self.assertIsInstance(mixed, bool)
                self.assertEqual(sum(mixed for _, mixed in comparison["ordered"]), comparison["mixed"])
        caps = (0, 32, 16)
        self.assertEqual([round(full[c]["p95"], 2) for c in caps], [54.42, 31.60, 19.99])
        self.assertEqual([round(half[c]["worst"], 2) for c in caps], [55.41, 32.23, 21.45])
        self.assertEqual([half[c]["mixed"] for c in caps], [3, 6, 12])
        self.assertEqual([round(full[c]["timing"][0][1], 1) for c in caps], [107.7, 87.9, 74.0])
        self.assertEqual([round(full[c]["timing"][1][0], 1) for c in caps], [107.7, 120.8, 136.3])

    def test_chat_uses_one_recorded_turn_and_preserves_pending_token(self):
        archive = self.archives["residualNorm"]
        arm = next(arm for arm in archive["terminal"]["blocks"][0]["arms"]
                   if arm["selection"] == 3)
        turn = next(turn for turn in arm["turns"] if turn["turn"] == 1)
        chat = self.data["chat"]
        self.assertEqual(chat["promptIds"], turn["prompt"])
        self.assertEqual(chat["generatedIds"], turn["generated"])
        self.assertEqual(chat["historyIds"], turn["history"])
        self.assertEqual(len(chat["promptIds"]), 44)
        self.assertEqual(len(chat["generatedIds"]), 128)
        self.assertEqual(chat["closingIds"], [151645, 198])
        self.assertEqual(chat["historyIds"],
                         chat["promptIds"] + chat["generatedIds"] + chat["closingIds"])
        self.assertEqual(chat["cached"] + 1,
                         len(chat["promptIds"]) + len(chat["generatedIds"]))
        self.assertEqual(chat["cachedBefore"], 0)
        generated = b"".join(bytes(token["bytes"]) for token in chat["tokens"])
        self.assertEqual(chat["text"], generated.decode("utf-8"))
        self.assertEqual([token["id"] for token in chat["tokens"]], turn["generated"])
        token_events = [event for event in chat["events"] if event["event"] == "token"]
        text_events = [event for event in chat["events"] if event["event"] == "text"]
        self.assertEqual([int(event["value"]) for event in token_events], turn["generated"])
        self.assertEqual([int(event["value"]) for event in text_events],
                         [len(token["bytes"]) for token in chat["tokens"]])
        self.assertAlmostEqual(chat["firstTokenMs"], token_events[0]["nanoseconds"] / 1e6)
        self.assertAlmostEqual(chat["firstVisibleMs"], text_events[0]["nanoseconds"] / 1e6)
        self.assertEqual(chat["provenance"]["revision"],
                         archive["timing"]["build"]["source"]["repository"]["commit"])

    def test_serving_replay_is_complete_and_returns_all_blocks(self):
        archive = self.archives["engineOffline"]
        run = next(run for run in archive["runs"]
                   if run["arm"] == "chunked" and not run["calibration"])
        original = run["parsed"]
        serving = self.data["serving"]
        self.assertEqual(serving["steps"], original["steps"])
        self.assertEqual(serving["events"], original["events"])
        self.assertEqual(serving["requests"], archive["trace"]["requests"])
        self.assertEqual(serving["drained"], original["drained"])
        steps, events, requests = serving["steps"], serving["events"], serving["requests"]
        tokens = [event for event in events if event["kind"] == "token"]
        finishes = [event for event in events if event["kind"] == "finish"]
        self.assertEqual(len(steps), 46)
        self.assertEqual(len(requests), 8)
        self.assertEqual(len(tokens), 256)
        self.assertEqual(len(finishes), 8)
        self.assertEqual(Counter(event["request_id"] for event in tokens),
                         {request["request_id"]: request["max_new_tokens"] for request in requests})
        self.assertEqual(sum(step["prefill_tokens"] for step in steps),
                         sum(len(request["prompt_ids"]) for request in requests))
        self.assertEqual(sum(step["decode_seqs"] for step in steps), len(tokens) - len(requests))
        self.assertEqual(sum(step["finished"] for step in steps), len(requests))
        self.assertTrue(any(step["prefill_tokens"] and step["decode_seqs"] for step in steps))
        for step in steps:
            self.assertEqual(step["total_tokens"], step["prefill_tokens"] + step["decode_seqs"])
            self.assertLessEqual(step["total_tokens"], serving["tokenBudget"])
            self.assertTrue(0 <= step["blocks_free"] <= serving["blocks"])
        self.assertEqual(steps[-1]["waiting"], 0)
        self.assertEqual(steps[-1]["blocks_free"], serving["drained"]["free_blocks"])
        self.assertEqual(serving["drained"]["free_blocks"], serving["blocks"])

    def test_scheduling_figure_matches_the_recorded_emissions(self):
        html = (ROOT / EXPLORER / 'index.html').read_text()
        data = json.loads(re.search(r'id="explorer-data">(.+?)</script>', html)[1])
        self.assertNotIn('chat', data)
        self.assertNotIn('sources', data)
        replay = data['serving']
        raw = self.data['serving']
        self.assertEqual(len(replay['steps']), 46)
        self.assertEqual(len(raw['requests'][3]['prompt_ids']), 512)
        self.assertEqual([step['prefill_tokens'] for step in replay['steps'][3:6]], [253, 253, 6])
        self.assertEqual([step['decode_seqs'] for step in replay['steps'][3:6]], [3, 3, 3])
        for i, step in enumerate(replay['steps']):
            ids = [e['request_id'] for e in raw['events'] if e['kind'] == 'token' and e['step_id'] == i]
            self.assertEqual(step['recipients'], ids)
            self.assertEqual(len(ids), len(set(ids)))
            self.assertEqual(step['blocks_free'], raw['steps'][i]['blocks_free'])

    def check_study_row(self, row, archive, comparison):
        medians, ratios = paired_samples(archive, row["history"], comparison)
        _, calibration = paired_samples(archive, row["history"], 0)
        reduction = 1 - statistics.median(ratios)
        threshold = max(0.05, *(abs(ratio - 1) for ratio in calibration))
        self.assertEqual(row["pairedRatios"], ratios)
        self.assertEqual(row["controlMs"], statistics.median(medians[0]))
        self.assertEqual(row["candidateMs"], statistics.median(medians[1]))
        self.assertAlmostEqual(row["reductionPct"], 100 * reduction)
        self.assertAlmostEqual(row["requiredPct"], 100 * threshold)
        self.assertEqual(row["qualifies"], all(r < 1 for r in ratios) and reduction > threshold)

    def test_study_decisions_follow_paired_raw_samples_at_every_context(self):
        studies = self.data["studies"]
        for row in studies["accepted"]["rows"]:
            self.check_study_row(row, self.archives["residualNorm"], 3)
            self.assertTrue(row["qualifies"])
        self.assertEqual([row["history"] for row in studies["accepted"]["rows"]], [64, 1024, 3968])
        self.assertEqual(len(studies["rejected"]["rows"]), 5)
        for candidate in studies["rejected"]["rows"]:
            self.assertFalse(candidate["qualifies"])
            for row in candidate["cells"]:
                self.check_study_row(row, self.archives["projectionArrangements"], candidate["id"])
        for name, arm in (("accepted", "residualNorm"), ("rejected", "projectionArrangements")):
            source = self.archives[arm]["timing"]["build"]["source"]["repository"]["commit"]
            self.assertEqual(studies[name]["provenance"]["revision"], source)
            self.assertEqual(len(self.archives[arm]["timing"]["samples"]), 1440)

    def test_plan_root_coverage_allows_repetition_but_rejects_missing_input(self):
        plans = {plan["id"]: plan for plan in self.data["proof"]["plans"]}

        def leaves(plan, index):
            node = plan["nodes"][index]
            if node["kind"] == "empty":
                return Counter()
            if node["kind"] == "input":
                return Counter([node["input"]])
            self.assertLess(node["left"], index)
            self.assertLess(node["right"], index)
            return leaves(plan, node["left"]) + leaves(plan, node["right"])

        for plan in plans.values():
            coverage = leaves(plan, plan["root"])
            self.assertEqual(plan["support"], sorted(coverage))
            self.assertEqual(plan["missing"], sorted(set(range(8)) - set(coverage)))
            self.assertEqual(plan["accepted"], set(coverage) == set(range(8)))
        for name in ("sequential_plan", "balanced_plan", "earlier_root_plan"):
            self.assertEqual(leaves(plans[name], plans[name]["root"]), Counter(range(8)))
        repeated = plans["repeated_permuted_plan"]
        self.assertTrue(repeated["accepted"])
        self.assertEqual(leaves(repeated, repeated["root"]), {i: 2 for i in range(8)})
        missing = plans["invalid_plan"]
        self.assertFalse(missing["accepted"])
        self.assertEqual(missing["missing"], [7])

    def test_displayed_candidate_records_match_the_independent_two_pass_oracle(self):
        proof = self.data["proof"]
        inputs = proof["inputs"]
        self.assertEqual(len(inputs), 8)
        top = max(record["rank"] for record in inputs)
        expected = {
            "rank": top,
            "token": min(record["token"] for record in inputs if record["rank"] == top),
            "invalid": int(any(record["invalid"] for record in inputs)),
        }
        self.assertEqual(expected, {"rank": 3, "token": 31, "invalid": 1})
        self.assertEqual(proof["expected"], expected)
        self.assertTrue(any(record["invalid"] and record["rank"] < top for record in inputs))
        self.assertGreater(sum(record["rank"] == top for record in inputs), 1)

    def test_contract_receipt_binds_real_compiler_outcomes_to_recorded_sources(self):
        receipt = read_json(ROOT / EXPLORER / "contract-receipt.json")
        self.assertEqual(receipt["status"], "passed")
        self.assertTrue(receipt["sources_unchanged_during_run"])
        for path, expected in receipt["sources"].items():
            with self.subTest(path=path):
                checksum = self.recorded["revisions"][receipt["source_commit"]][path]
                self.assertEqual(checksum, expected)
                self.assertEqual(sha(self.recorded["blobs"][checksum].encode()), expected)
        results = {result["id"]: result for result in receipt["results"]}
        self.assertGreaterEqual(len(results), 16)
        self.assertEqual({result["status"] for result in results.values()}, {"passed"})
        self.assertTrue({"sequential", "balanced", "reordered-repeated", "missing-input"} <= results.keys())
        executions = receipt["executions"]
        self.assertEqual(len(executions), 14)
        self.assertEqual(sum(execution["stage"] == "execute" for execution in executions), 2)
        for execution in executions:
            if "compile_fail/" in execution["source"]:
                self.assertNotEqual(execution["exit_code"], 0)
                self.assertTrue(execution["diagnostic"])
            else:
                self.assertEqual(execution["exit_code"], 0)
        rejected = next(execution for execution in executions
                        if execution["source"] == "tests/compile_fail/reduction_plan_missing_input.mojo")
        self.assertEqual(rejected["diagnostic"], "argmax reduction plan rejected")

    def test_original_contract_receipt_is_preserved_byte_for_byte(self):
        original = ROOT / EXPLORER / "contract-receipt-2026-10-16-pre-provenance-fix.json"
        self.assertEqual(sha(original.read_bytes()),
                         "9baa3e181fb9123ca6a0bc318cfb880f0384b4311b3032fccf25fb9760f9234e")


if __name__ == "__main__":
    unittest.main()
