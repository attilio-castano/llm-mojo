"""Local multi-request chat. EngineCore admits and interleaves independent prompts."""
from std.python import Python, PythonObject
from std.sys import argv
from llm_mojo.models.qwen2.chat import ChatHistory, DEFAULT_SYSTEM
from llm_mojo.models.qwen2.max_runner import MaxEngineRunner, PAGE_SIZE
from llm_mojo.models.qwen2.model import VOCABULARY
from llm_mojo.models.qwen2.plan import MAX_CONTEXT
from llm_mojo.models.qwen2.tokenizer import Tokenizer, TokenizerWorkspace
from llm_mojo.models.qwen2.tokens import END_OF_TEXT, IM_END
from llm_mojo.serving.engine import EngineCore, FINISH_EVENT, TOKEN_EVENT


def main() raises:
    var args = argv()
    if len(args) < 7:
        raise Error("expected mode, tokenizer, reply limit, token budget, system file and prompts")
    var maximum = Int(args[3])
    var budget = Int(args[4])
    var system = String(DEFAULT_SYSTEM)
    if args[5].byte_length() > 0:
        system = String(from_utf8=open(args[5], "r").read_bytes())
    var tokenizer = Tokenizer(args[2])
    var work = TokenizerWorkspace()
    var blocks = MAX_CONTEXT // PAGE_SIZE
    var requests = len(args) - 6
    var concurrency = min(requests, blocks, budget)
    var engine = EngineCore(blocks, PAGE_SIZE, MAX_CONTEXT, VOCABULARY, token_budget=budget,
                            max_sequences=concurrency, max_requests=requests, reserve_lifetime=True)
    var generated = List[List[Int]]()
    for index in range(requests):
        var history = ChatHistory(tokenizer, work, system)
        history.begin(tokenizer, work, String(args[index + 6]), maximum, MAX_CONTEXT)
        _ = engine.add(index, history.tokens, maximum, [END_OF_TEXT, IM_END])
        generated.append(List[Int]())
    var runner = MaxEngineRunner(blocks, concurrency, String(args[1]))
    var kv = runner.create_chat_kv(MAX_CONTEXT)
    var json = Python.import_module("json")
    while engine.live() > 0:
        var record = engine.step(runner, kv)
        for event in record.events:
            var index = event.request_id
            if event.kind == TOKEN_EVENT:
                generated[index].append(event.token_id)
            elif event.kind == FINISH_EVENT:
                var tokens = Python.list()
                for token in generated[index]:
                    tokens.append(Int(token))
                var output = Python.dict(request_id=PythonObject(index), token_ids=tokens,
                    reply=PythonObject(tokenizer.decode(generated[index], skip_special=True)),
                    finish_reason=PythonObject(event.reason))
                print(String(py=json.dumps(output, ensure_ascii=False)), flush=True)
    engine.check(kv)
