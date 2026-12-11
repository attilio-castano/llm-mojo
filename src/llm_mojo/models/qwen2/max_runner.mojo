"""Synchronous MAX steps with native or MAX-owned KV pages."""
from std.python import Python, PythonObject
from llm_mojo.models.qwen2.runner import EngineChatRunner
from llm_mojo.runtime.clock import now
from llm_mojo.serving.batch import StepBatch
from llm_mojo.serving.kv_pool import KVGeometry, KVPages, KVPool
from llm_mojo.serving.runner import ModelRunner


comptime PAGE_SIZE = 128


def _load_step(blocks: Int, max_batch_size: Int = 1, mode: String = "stock") raises -> PythonObject:
    if blocks < 1 or blocks > 32:
        raise Error("MAX runner capacity must be 1..32 pages of 128 tokens")
    if max_batch_size < 1 or max_batch_size > blocks:
        raise Error("MAX batch capacity must fit the available pages")
    return Python.import_module("llm_mojo.models.qwen2.max_step").MaxStep(blocks, max_batch_size, mode)


def _validate_append(batch: StepBatch, written: List[Int], max_batch_size: Int = 1) raises:
    batch.validate(len(written), PAGE_SIZE, 151936)
    if batch.sequences() > max_batch_size:
        raise Error("MAX step exceeds the configured batch size")
    for seq in range(batch.sequences()):
        var past = batch.positions[batch.query_start[seq]]
        var used = (batch.seq_lens[seq] + PAGE_SIZE - 1) // PAGE_SIZE
        for i in range(used):
            var expected = min(max(past - i * PAGE_SIZE, 0), PAGE_SIZE)
            if written[batch.block_table[seq * batch.max_blocks + i]] != expected:
                raise Error("MAX append disagrees with the written KV prefix")


def _python_list(values: List[Int]) raises -> PythonObject:
    var result = Python.list()
    for value in values:
        result.append(Int(value))
    return result


def _finish(batch: StepBatch, logits: PythonObject, mut written: List[Int]) raises -> List[Int]:
    var result = List[Int]()
    for seq in range(batch.sequences()):
        var next_row = len(result)
        if next_row < len(batch.logits_rows) and batch.logits_rows[next_row] == batch.query_start[seq + 1] - 1:
            result.append(Int(py=logits[seq].argmax()))
    for seq in range(batch.sequences()):
        var stop = batch.seq_lens[seq]
        for i in range((stop + PAGE_SIZE - 1) // PAGE_SIZE):
            written[batch.block_table[seq * batch.max_blocks + i]] = min(stop - i * PAGE_SIZE, PAGE_SIZE)
    return result^


struct MaxStepRunner(ModelRunner):
    var model: PythonObject
    var blocks: Int

    def __init__(out self, blocks: Int) raises:
        self.model = _load_step(blocks)
        self.blocks = blocks

    def now_ns(self) -> Int:
        return Int(now())

    def execute(mut self, batch: StepBatch, mut kv: KVPool) raises -> List[Int]:
        if (kv.geometry != KVGeometry(24, 2, 64) or kv.head_major
            or kv.block_size != PAGE_SIZE or kv.blocks != self.blocks):
            raise Error("MAX runner requires token-major Qwen KV pages of 128 slots")
        _validate_append(batch, kv.written)
        var logits: PythonObject
        with kv.storage.map_to_host() as mapped:
            logits = self.model.execute(
                _python_list(batch.token_ids), _python_list(batch.query_start), batch.positions[0],
                _python_list(batch.block_table), Int(mapped.unsafe_ptr()), len(kv.storage)
            )
        return _finish(batch, logits, kv.written)


struct ResidentMaxStepRunner(Movable):
    """Own one MAX model and its pages together. Mojo tracks the committed slots per page."""
    var model: PythonObject
    var written: List[Int]
    var max_batch_size: Int

    def __init__(out self, blocks: Int, max_batch_size: Int = 1) raises:
        self.model = _load_step(blocks, max_batch_size)
        self.max_batch_size = max_batch_size
        self.written = List[Int](length=blocks, fill=0)

    def execute(mut self, batch: StepBatch) raises -> List[Int]:
        return _resident_step(self.model, batch, self.max_batch_size, self.written)


def _resident_step(model: PythonObject, batch: StepBatch, max_batch_size: Int, mut written: List[Int]) raises -> List[Int]:
    _validate_append(batch, written, max_batch_size)
    var starts = Python.list()
    for seq in range(batch.sequences()):
        starts.append(Int(batch.positions[batch.query_start[seq]]))
    var logits = model.execute_resident(
        _python_list(batch.token_ids), _python_list(batch.query_start), starts,
        _python_list(batch.block_table)
    )
    return _finish(batch, logits, written)


struct MaxEngineRunner(EngineChatRunner):
    """EngineCore schedules pages in the MAX model's allocation and owns their written counts."""
    comptime Storage = PythonObject
    var model: PythonObject
    var block_count: Int
    var max_sequences: Int
    var submitted: Int
    var valid: Bool
    var device_name: String
    var device_api: String
    var namespace: String

    def __init__(out self, blocks: Int, max_sequences: Int, mode: String = "stock") raises:
        self.model = _load_step(blocks, max_sequences, mode)
        self.block_count = blocks
        self.max_sequences = max_sequences
        self.submitted = 0
        self.valid = True
        self.device_name = String(py=self.model.model.device.model_name)
        self.device_api = String(py=self.model.model.device.api)
        self.namespace = String("qwen2-max/", mode, "/", Int(py=Python.import_module("builtins").id(self.model.pages)))

    @staticmethod
    def create_chat_runner(mode: String, capacity: Int, chunk_rows: Int) raises -> Self:
        return Self((capacity + PAGE_SIZE - 1) // PAGE_SIZE, 1, mode)

    def create_chat_kv(self, capacity: Int) raises -> KVPages[PythonObject]:
        if (capacity + PAGE_SIZE - 1) // PAGE_SIZE != self.block_count:
            raise Error("MAX allocation and engine capacity disagree")
        return KVPages[PythonObject](self.model.claim_pages(), self.block_count, PAGE_SIZE, KVGeometry(24, 2, 64))

    def prefix_cache_identity(self) -> String:
        return self.namespace

    def chat_valid(self) -> Bool:
        return self.valid

    def chat_device_name(self) -> String:
        return self.device_name

    def chat_device_api(self) -> String:
        return self.device_api

    def chat_submitted_rows(self) -> Int:
        return self.submitted

    def chat_synchronize(mut self) raises:
        self.model.model.device.synchronize()

    def chat_invalidate(mut self):
        self.valid = False

    def now_ns(self) -> Int:
        return Int(now())

    def execute(mut self, batch: StepBatch, mut kv: KVPages[PythonObject]) raises -> List[Int]:
        if (not self.valid or kv.blocks != self.block_count or kv.block_size != PAGE_SIZE
                or kv.geometry != KVGeometry(24, 2, 64) or kv.head_major or len(kv.written) != self.block_count
                or not Bool(py=self.model.owns_pages(kv.storage))):
            raise Error("MAX runner has an invalid or foreign KV pool")
        try:
            var selected = _resident_step(self.model, batch, self.max_sequences, kv.written)
            self.submitted += batch.rows()
            return selected^
        except error:
            self.valid = False
            self.chat_synchronize()
            raise error
