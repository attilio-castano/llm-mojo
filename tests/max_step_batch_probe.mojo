"""Drive a resident compiled Qwen model through the synchronous ModelRunner boundary."""
from max.gpu.host import DeviceContext
from std.python import Python, PythonObject
from std.sys import argv
from std.testing import assert_equal, assert_raises
from llm_mojo.models.qwen2.max_runner import MaxEngineRunner, MaxStepRunner, ResidentMaxStepRunner
from llm_mojo.serving.batch import StepBatch
from llm_mojo.serving.engine import EngineCore, TOKEN_EVENT
from llm_mojo.serving.kv_pool import KVPages, KVPool, KVGeometry
from llm_mojo.serving.runner import ModelRunner


def submit[R: ModelRunner](mut runner: R, batch: StepBatch, mut kv: KVPages[R.Storage]) raises -> List[Int]:
    return runner.execute(batch, kv)


def fixture_batch(oracle: PythonObject, step: Int) raises -> StepBatch:
    var start = 0 if step == 0 else 29
    var stop = 29 if step == 0 else 30
    var ids = List[Int]()
    for i in range(start, stop):
        ids.append(Int(py=oracle.ids[i]))
    return StepBatch.sequence(ids, start, [1], 128)


def check_staged(ctx: DeviceContext) raises:
    var runner = MaxStepRunner(2)
    var oracle = Python.import_module("max_step_support").CheckedSteps(runner.model, ctx.name())
    runner.model = oracle
    var kv = KVPool(ctx, 2, 128, KVGeometry(24, 2, 64))
    kv.storage.enqueue_fill(0)
    ctx.synchronize()
    for step in range(2):
        var batch = fixture_batch(oracle, step)
        var selected = submit(runner, batch, kv)
        assert_equal(len(selected), 1)
        assert_equal(selected[0], Int(py=oracle.logits[step].argmax()))
        with assert_raises(contains="written KV prefix"):
            _ = submit(runner, batch, kv)
        assert_equal(Int(py=oracle.completed), step + 1)
        assert_equal(kv.length(0), 0)
        assert_equal(kv.length(1), batch.seq_lens[0])
        with kv.storage.map_to_host() as mapped:
            oracle.check_pool(Int(mapped.unsafe_ptr()), len(kv.storage))
    print("Mojo StepBatch prefill and cached follow-up passed")


def check_resident(ctx: DeviceContext) raises:
    var runner = ResidentMaxStepRunner(2)
    var oracle = Python.import_module("max_step_support").CheckedResidentSteps(runner.model, ctx.name())
    runner.model = oracle
    for step in range(2):
        var batch = fixture_batch(oracle, step)
        var selected = runner.execute(batch)
        assert_equal(len(selected), 1)
        assert_equal(selected[0], Int(py=oracle.logits[step].argmax()))
        with assert_raises(contains="written KV prefix"):
            _ = runner.execute(batch)
        assert_equal(Int(py=oracle.completed), step + 1)
        assert_equal(runner.written[0], 0)
        assert_equal(runner.written[1], batch.seq_lens[0])
    print("Mojo StepBatch with resident MAX pages passed")


def fixture_rows(sequences: PythonObject, order: List[Int], starts: List[Int], ends: List[Int],
                 table: List[Int]) raises -> StepBatch:
    var ids = List[Int]()
    var positions = List[Int]()
    var slots = List[Int]()
    var offsets: List[Int] = [0]
    var width = len(table) // len(order)
    var logit_rows = List[Int]()
    var decode_count = 0
    for row in range(len(order)):
        var seq = order[row]
        if row == decode_count and ends[row] - starts[row] == 1:
            decode_count += 1
        for position in range(starts[row], ends[row]):
            ids.append(Int(py=sequences[seq][position]))
            positions.append(position)
            var page = table[row * width + position // 128]
            slots.append(page * 128 + position % 128)
        offsets.append(len(ids))
        logit_rows.append(len(ids) - 1)
    return StepBatch(ids^, positions^, offsets^, decode_count, ends.copy(), width, table.copy(), slots^, logit_rows^)


def check_paired(ctx: DeviceContext) raises:
    var runner = ResidentMaxStepRunner(3, max_batch_size=2)
    var oracle = Python.import_module("max_step_support").CheckedPairedSteps(runner.model, ctx.name())
    runner.model = oracle
    var a = len(oracle.ids[0]) - 1
    var b = len(oracle.ids[1]) - 1
    for step in range(2):
        # Reverse the row order on decode. Each sequence keeps its page.
        var order: List[Int] = [0, 1] if step == 0 else [1, 0]
        var starts: List[Int] = [0, 0] if step == 0 else [b, a]
        var ends: List[Int] = [a, b] if step == 0 else [b + 1, a + 1]
        var batch = fixture_rows(oracle.ids, order, starts, ends, [order[0] + 1, order[1] + 1])
        var selected = runner.execute(batch)
        assert_equal(len(selected), 2)
        for row in range(2):
            assert_equal(selected[row], Int(py=oracle.reference[order[row]][step].argmax()))
            assert_equal(runner.written[batch.block_table[row]], batch.seq_lens[row])
        assert_equal(runner.written[0], 0)
        with assert_raises(contains="written KV prefix"):
            _ = runner.execute(batch)
        assert_equal(Int(py=oracle.completed), step + 1)
    print("Two-sequence resident MAX prefill and cached follow-ups passed")


def check_mixed(ctx: DeviceContext, cross_page: Bool = False) raises:
    var runner = ResidentMaxStepRunner(4 if cross_page else 3, max_batch_size=2)
    var oracle = Python.import_module("max_step_support").CheckedMixedSteps(runner.model, ctx.name(), cross_page)
    runner.model = oracle
    var a = len(oracle.ids[0]) - 1
    var b = len(oracle.ids[1]) - 1
    var seed = fixture_rows(oracle.ids, [0], [0], [a], [1])
    var first = runner.execute(seed)
    assert_equal(len(first), 1)
    assert_equal(first[0], Int(py=oracle.stock[0][0].argmax()))
    assert_equal(runner.written[1], a)
    assert_equal(runner.written[2], 0)

    # A skips over B's page to reach page 3. B's second table entry is padding.
    var pages: List[Int] = [1, 3, 2, 2] if cross_page else [1, 2]
    var mixed = fixture_rows(oracle.ids, [0, 1], [a, 0], [a + 1, b], pages)
    assert_equal(mixed.decode_count, 1)
    mixed.token_ids[0] = first[0]
    if cross_page:
        assert_equal(a, 128)
        assert_equal(runner.written[3], 0)
        assert_equal(mixed.slot_mapping[0], 3 * 128)
    assert_equal(mixed.slot_mapping[1], 2 * 128)
    assert_equal(mixed.slot_mapping[b], 2 * 128 + b - 1)
    var selected = runner.execute(mixed)
    assert_equal(len(selected), 2)
    for row in range(2):
        assert_equal(selected[row], Int(py=oracle.stock[1][row].argmax()))
    assert_equal(runner.written[1], min(a + 1, 128))
    assert_equal(runner.written[2], b)
    if cross_page:
        assert_equal(runner.written[3], 1)
    assert_equal(runner.written[0], 0)
    assert_equal(Int(py=oracle.completed), 2)
    print("Resident MAX mixed decode and prefill passed")
    if cross_page:
        # Both inputs are greedy outputs of the mixed step, in sequence order.
        var followup = StepBatch(selected^, [a + 1, b], [0, 1, 2], 2, [a + 2, b + 1],
                                 2, pages^, [3 * 128 + 1, 2 * 128 + b], [0, 1])
        var next_tokens = runner.execute(followup)
        assert_equal(len(next_tokens), 2)
        for row in range(2):
            assert_equal(next_tokens[row], Int(py=oracle.stock[2][row].argmax()))
        assert_equal(runner.written[0], 0)
        assert_equal(runner.written[1], 128)
        assert_equal(runner.written[2], b + 1)
        assert_equal(runner.written[3], 2)
        assert_equal(Int(py=oracle.completed), 3)
        print("Paired cached decode after crossing the page boundary passed")


def check_engine(ctx: DeviceContext, mode: String) raises -> PythonObject:
    var runner = MaxEngineRunner(3, 2, mode)
    var kv = runner.create_chat_kv(384)
    var oracle = Python.import_module("max_step_support").CheckedEngineSteps(runner.model, ctx.name())
    runner.model = oracle
    var engine = EngineCore(3, 128, 384, 151936, token_budget=128, max_sequences=2, max_requests=2)
    for step in range(3):
        if step < 2:
            var ids = List[Int]()
            for i in range(len(oracle.ids[step]) - 1):
                ids.append(Int(py=oracle.ids[step][i]))
            _ = engine.add(step, ids, 3 - step, List[Int]())
        var record = engine.step(runner, kv)
        var count = 0
        for event in record.events:
            if event.kind == TOKEN_EVENT:
                assert_equal(event.token_id, Int(py=oracle.stock[step][event.request_id].argmax()))
                count += 1
        assert_equal(count, 1 if step == 0 else 2)
        assert_equal(record.decode_seqs, step)
        assert_equal(record.prefill_seqs, 0 if step == 2 else 1)
        assert_equal(Int(py=oracle.completed), step + 1)
    engine.check(kv)
    assert_equal(engine.live(), 0)
    assert_equal(engine.blocks.free_blocks(), 3)
    for written in kv.written:
        assert_equal(written, 0)
    print("EngineCore scheduled seed, mixed and paired steps with exact reference logits:", mode)
    return oracle.stock


def main() raises:
    Python.add_to_path("tests")
    var ctx = DeviceContext()
    assert_equal(ctx.api(), "metal")
    print("Device:", ctx.name(), "/", ctx.api(), flush=True)
    var args = argv()
    if len(args) == 1:
        check_staged(ctx)
    elif len(args) == 2 and args[1] == "--resident":
        check_resident(ctx)
    elif len(args) == 2 and args[1] == "--paired":
        check_paired(ctx)
    elif len(args) == 2 and args[1] == "--mixed":
        check_mixed(ctx)
    elif len(args) == 2 and args[1] == "--mixed-page-boundary":
        check_mixed(ctx, cross_page=True)
    elif len(args) == 2 and args[1] == "--engine":
        var stock = check_engine(ctx, "stock")
        var graph = check_engine(ctx, "graph-mlp")
        var custom = check_engine(ctx, "mojo-activation")
        Python.import_module("max_step_support").compare_engine_graphs(stock, graph, custom)
    else:
        raise Error("usage: probe [--resident | --paired | --mixed | --mixed-page-boundary | --engine]")
