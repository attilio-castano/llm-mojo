"""Validate launch inputs, prepare once, and hand inference to native Mojo."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

from llm_mojo.models.qwen2.assets import verify_prepared
from llm_mojo.models.qwen2.tokenizer_assets import ensure_prepared
from llm_mojo.runtime.build import ensure_binary


def report_paths(report):
    if report is None:
        return None
    path = Path(report)
    sidecar = path.with_name(path.name + '.config.json')
    for item in (path, sidecar):
        if item.exists() or not item.parent.is_dir():
            raise ValueError('report must be a new file in an existing directory: ' + str(item))
    return sidecar


def prepare_launch(config, command, native_command=None):
    w = config.workload
    sidecar = report_paths(w.report)
    if w.system_file is not None:
        Path(w.system_file).read_text(encoding='utf-8')
    if w.backend == 'max':
        model_source = config.mode.name  # MAX loads the pinned safetensors in the native process.
    else:
        prepared, _ = verify_prepared(Path(w.prepared))
        model_source = str(prepared)
    tables = ensure_prepared(download=False)
    entry = native_command or command
    binary = ensure_binary(entry, f'src/llm_mojo/cli/{entry}_cli.mojo')
    if sidecar is not None:
        from llm_mojo.configuration import resolved_dict
        with sidecar.open('x') as output:
            json.dump(dict(command=command, configuration=resolved_dict(config)), output, indent=2)
            output.write('\n')
    return binary, model_source, str(tables)


def max_chat_entrypoint():
    try:
        from llm_mojo.models.qwen2.max_chat import run_chat
    except ModuleNotFoundError as error:
        raise RuntimeError('Install the MAX chat dependencies with uv sync --locked --extra max-chat '
                           f'(missing {error.name}).') from error
    return run_chat


def launch_chat(config):
    w = config.workload
    entry = 'chat_engine' if w.engine else 'chat'
    if w.backend == 'max':
        run_chat = max_chat_entrypoint()
        if not w.engine:
            return run_chat(w)
        entry = 'chat_max_engine'
    binary, model_source, tables = prepare_launch(config, 'chat', entry)
    # Preserve the foreground process group; Mojo consumes SIGINT synchronously.
    os.execv(binary, [str(binary), model_source, tables, str(w.max_new_tokens), str(w.chunk_rows),
                     w.system_file or '', w.report or '',
                     *(['async'] if w.async_steps else ['prefix-cache'] if w.prefix_cache else [])])


def launch_batch(config, prompts):
    max_chat_entrypoint()
    binary, mode, tables = prepare_launch(config, 'batch', 'batch_max_engine')
    w = config.workload
    os.execv(binary, [str(binary), mode, tables, str(w.max_new_tokens), str(w.chunk_rows),
                      w.system_file or '', *prompts])


def launch_generate(config):
    w = config.workload
    if (w.prompt is None) == (w.prompt_file is None):
        raise ValueError('provide exactly one prompt or prompt file')
    text = w.prompt if w.prompt is not None else Path(w.prompt_file).read_text(encoding='utf-8')
    if not text:
        raise ValueError('prompt must not be empty')
    binary, prepared, tables = prepare_launch(config, 'generate')
    # Snapshot either input source; Python does no tokenization or inference.
    with tempfile.TemporaryDirectory(prefix='llm-mojo-prompt-') as directory:
        prompt = Path(directory) / 'prompt.txt'
        prompt.write_text(text, encoding='utf-8')
        subprocess.run([str(binary), prepared, tables, str(prompt), str(w.max_new_tokens),
                        str(w.chunk_rows), config.mode.name, *([w.report] if w.report else [])], check=True)
