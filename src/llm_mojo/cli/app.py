"""Public commands; configuration and launch services own execution details."""
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
from typing import Annotated

import typer

from llm_mojo.configuration import MODEL, resolve_run, resolve_bench, resolved_dict

app = typer.Typer(no_args_is_help=True, pretty_exceptions_enable=False,
                  help='Run and study native Mojo inference on Apple Silicon.')
models = typer.Typer(no_args_is_help=True, help='Supported models and explicit asset preparation.')
bench = typer.Typer(no_args_is_help=True, help='Existing paired studies and their evidence gates.')
fixture_cache = typer.Typer(no_args_is_help=True, help='The shared, read-only oracle fixtures that validate links.')
app.add_typer(models, name='models')
app.add_typer(bench, name='bench')
app.add_typer(fixture_cache, name='fixtures')

Preset = Annotated[str, typer.Option(help='Workload preset: interactive, short, whole-prompt.')]
Model = Annotated[str | None, typer.Option(help='Supported model identifier; Qwen is the default.')]
Mode = Annotated[str | None, typer.Option(
    help='Model execution mode. See this command’s description for supported modes.')]
Inspect = Annotated[bool, typer.Option('--show-config', help='Print resolved configuration without loading or compiling.')]


def configuration(command, **kwargs):
    try:
        return resolve_run(command, **kwargs)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error


def show(config):
    typer.echo(json.dumps(resolved_dict(config), indent=2))


@app.command()
def setup(offline: Annotated[bool, typer.Option('--offline', help='Never download; use the store or verified local copies.')] = False,
          check: Annotated[bool, typer.Option('--check', help='Only report readiness; change nothing.')] = False,
          import_from: Annotated[list[Path] | None, typer.Option(
              '--import-from', help='A checkout or model directory holding verified assets.')] = None,
          store: Annotated[Path | None, typer.Option(
              help='Shared store (default: LLM_MOJO_CACHE_DIR, else ~/.cache/llm-mojo).')] = None,
          build: Annotated[bool, typer.Option('--build/--no-build', help='Build the chat and generate executables.')] = True):
    """Check the toolchain, prepare the model once per machine, and build chat."""
    from llm_mojo.models.qwen2.assets import setup as run_setup
    status = run_setup(store, offline=offline, check=check, import_from=import_from or (), build=build,
                       log=typer.echo)
    if status:
        raise typer.Exit(status)


@app.command()
def chat(preset: Preset = 'interactive', model: Model = None, mode: Mode = None,
         backend: Annotated[str, typer.Option(help='Inference backend: mojo (default) or max.')] = 'mojo',
         engine: Annotated[bool, typer.Option('--engine', help='Schedule requests with Mojo EngineCore on the selected backend.')] = False,
         async_steps: Annotated[bool, typer.Option('--async-stepping', help='Pipeline GPU steps in the optional request engine. Requires --engine.')] = False,
         prefix_cache: Annotated[bool, typer.Option('--prefix-cache', help='Reuse full prompt KV blocks between turns. Requires synchronous --engine.')] = False,
         prepared: Path | None = None, max_new_tokens: int | None = None,
         chunk_rows: int | None = None, system_file: Path | None = None,
         report: Path | None = None, show_config: Inspect = False):
    """Chat with Qwen using Mojo or MAX. MAX engine modes include stock, graph-mlp and mojo-activation."""
    cfg = configuration('chat', preset=preset, model=model, mode=mode, engine=engine, backend=backend,
                        async_steps=async_steps, prefix_cache=prefix_cache,
                        prepared=prepared, max_new_tokens=max_new_tokens,
                        chunk_rows=chunk_rows, system_file=system_file, report=report)
    if show_config:
        show(cfg)
        return
    from llm_mojo.cli.launch import launch_chat
    launch_chat(cfg)


@app.command()
def batch(prompts: Annotated[list[str], typer.Argument(help='Independent chat prompts, in request ID order.')],
          mode: Mode = None, preset: Preset = 'interactive', max_new_tokens: int | None = None,
          chunk_rows: int | None = None, system_file: Path | None = None):
    """Run independent chats through Mojo EngineCore and resident MAX. Modes: stock, graph-mlp, mojo-activation."""
    cfg = configuration('chat', backend='max', engine=True, preset=preset, mode=mode,
                        max_new_tokens=max_new_tokens, chunk_rows=chunk_rows, system_file=system_file)
    if not all(prompts):
        raise typer.BadParameter('each request needs a nonempty prompt')
    from llm_mojo.cli.launch import launch_batch
    launch_batch(cfg, prompts)


@app.command()
def generate(preset: Preset = 'interactive', model: Model = None, mode: Mode = None,
             prompt: str | None = None, prompt_file: Path | None = None,
             prepared: Path | None = None, max_new_tokens: int | None = None,
             chunk_rows: int | None = None, report: Path | None = None,
             show_config: Inspect = False):
    """Generate from raw text (without a chat template)."""
    cfg = configuration('generate', preset=preset, model=model, mode=mode,
                        prompt=prompt, prompt_file=prompt_file, prepared=prepared,
                        max_new_tokens=max_new_tokens, chunk_rows=chunk_rows, report=report)
    if show_config:
        show(cfg)
        return
    if prompt is None and prompt_file is None:
        raise typer.BadParameter('provide --prompt or --prompt-file')
    from llm_mojo.cli.launch import launch_generate
    launch_generate(cfg)


@models.command('list')
def list_models(prepared: Path | None = None):
    """List supported capabilities, shared-store state and verified local preparation status."""
    from llm_mojo.models.qwen2 import assets
    report = assets.status()
    path = prepared.resolve() if prepared else assets.prepared_directory()
    try:
        assets.verify_prepared(path)
        status = 'ready' if report['tokenizer_tables'] == 'ready' else 'tokenizer preparation required'
    except (OSError, ValueError, KeyError, TypeError) as error:
        status = 'preparation required: ' + str(error)
    typer.echo(json.dumps(dict(**assets.capabilities(), prepared=str(path), status=status, **report), indent=2))


@models.command('prepare')
def prepare_model(model: Annotated[str, typer.Argument()] = MODEL, output: Path | None = None,
                  download: Annotated[bool, typer.Option(help='Download pinned assets only when missing.')] = False):
    """Prepare Qwen in the shared store and link this checkout; opt in to missing downloads."""
    if model != MODEL:
        raise typer.BadParameter('unsupported model: ' + model)
    from llm_mojo.models.qwen2.assets import prepare
    prepare(output, download=download)


@bench.command('list')
def list_studies():
    """List named presets, runnable studies and studies kept for replay only."""
    from llm_mojo.configuration import BENCH_PRESETS
    from llm_mojo.benchmarks.study import STUDIES, REPLAY_ONLY
    typer.echo(json.dumps(dict(presets={k: v.studies for k, v in BENCH_PRESETS.items()},
                              studies=[name for name in STUDIES if name not in REPLAY_ONLY],
                              replay_only=[name for name in STUDIES if name in REPLAY_ONLY]), indent=2))


@bench.command('build')
def build_bench(build_dir: Annotated[Path, typer.Option()]):
    """Build the existing study executables from a clean commit."""
    from llm_mojo.benchmarks.run import build
    build(build_dir.resolve())


@bench.command('run')
def run_bench(preset: str = 'core', study: Annotated[list[str] | None, typer.Option('--study')] = None,
              build_dir: Path | None = None, output: Path | None = None,
              parallelism_screen: Path | None = None, tile_screen: Path | None = None,
              tile_kernel_screen: Path | None = None, mlp_decode_screen: Path | None = None,
              policy_confirmation: Path | None = None,
              show_config: Inspect = False):
    """Run complete existing study grids with their original evidence checks."""
    try:
        cfg = resolve_bench(preset, studies=study, build_dir=build_dir, output=output,
                            parallelism_screen=parallelism_screen, tile_screen=tile_screen,
                            tile_kernel_screen=tile_kernel_screen, mlp_decode_screen=mlp_decode_screen,
                            policy_confirmation=policy_confirmation)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    if show_config:
        show(cfg)
        return
    if cfg.build_dir is None or cfg.output is None:
        raise typer.BadParameter('run requires --build-dir and --output')
    from llm_mojo.benchmarks.run import run
    options = {k: Path(v) if v is not None else None for k, v in asdict(cfg).items()
               if k not in ('studies', 'build_dir', 'output')}
    run(Path(cfg.build_dir), Path(cfg.output), cfg.studies, resolved_configuration=resolved_dict(cfg), **options)


@bench.command('tokenizer')
def tokenizer_bench(operation: Annotated[str, typer.Argument()],
                    build_dir: Annotated[Path, typer.Option()], output: Path | None = None):
    """Build, run or report the existing tokenizer study."""
    if operation not in ('build', 'run', 'report'):
        raise typer.BadParameter('operation must be build, run or report')
    from llm_mojo.benchmarks.run import main
    main([operation + '-tokenizer', '--build-dir', str(build_dir.resolve()),
          *(['--output', str(output.resolve())] if output is not None else [])])


@app.command(context_settings={'allow_extra_args': True, 'ignore_unknown_options': True}, add_help_option=False)
def tokenizer(ctx: typer.Context):
    """Tokenizer setup/encode/decode; --help lists the existing options."""
    from llm_mojo.models.qwen2.tokenizer_assets import main
    main(ctx.args)


@app.command()
def validate(prepare_only: bool = False,
             regenerate_fixtures: Annotated[bool, typer.Option(
                 '--regenerate-fixtures', help='Regenerate the cached large oracles; require a byte-for-byte match.')] = False,
             no_fixture_cache: Annotated[bool, typer.Option(
                 '--no-fixture-cache', help='Generate the large oracles in this checkout, not the shared store.')] = False):
    """Run the repository's frozen-oracle, Python, Mojo and smoke validation."""
    if regenerate_fixtures and no_fixture_cache:
        raise typer.BadParameter('--regenerate-fixtures compares against the shared store; drop --no-fixture-cache')
    from llm_mojo.validation.suite import main
    main([*(['--prepare-only'] if prepare_only else []),
          *(['--regenerate-fixtures'] if regenerate_fixtures else []),
          *(['--no-fixture-cache'] if no_fixture_cache else [])])


@fixture_cache.command('list')
def list_fixtures():
    """Show each cached entry, its size and the worktrees that link or select it."""
    from llm_mojo.validation.fixtures import report
    typer.echo(report())


@fixture_cache.command('prune')
def prune_fixtures(yes: Annotated[bool, typer.Option('--yes', help='Remove them; otherwise only list them.')] = False):
    """List set-aside, stale and unused entries, and remove them with --yes."""
    from llm_mojo.validation.fixtures import prune
    typer.echo(prune(yes=yes))


@fixture_cache.command('detach')
def detach_fixtures(family: Annotated[str, typer.Argument(help='attention_sublayer, mlp or decoder_layer')]):
    """Replace this checkout's link with a writable copy, for generator commands run by hand."""
    from llm_mojo.validation.fixtures import detach
    typer.echo(detach(family))


def main():
    try:
        app()
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
        typer.echo('Error: ' + str(error), err=True)
        raise SystemExit(1) from error


if __name__ == '__main__':
    main()
