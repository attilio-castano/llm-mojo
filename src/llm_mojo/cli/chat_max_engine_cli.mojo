"""Interactive Mojo EngineCore chat backed by a compiled MAX graph on Metal."""
from std.sys import argv
from llm_mojo.cli.chat_engine_cli import _run
from llm_mojo.models.qwen2.max_runner import MaxEngineRunner


def main() raises:
    var args = List[String]()
    for arg in argv():
        args.append(String(arg))
    if len(args) == 7:
        _run[MaxEngineRunner, False](args, "max/" + args[1])
    elif len(args) == 8 and args[7] == "prefix-cache":
        _run[MaxEngineRunner, False, True](args, "max/" + args[1])
    else:
        raise Error("expected model mode, tokenizer, maximum, chunk size, system file, report file and optional prefix-cache")
