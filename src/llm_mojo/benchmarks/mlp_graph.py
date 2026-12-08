"""Check or time the complete BF16 MLP through the pinned MAX Graph API."""
import argparse
import gzip
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from max.driver import Accelerator, Buffer, CPU
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, ops

from . import mlp_contract as contract
from .._repository import repository_root

INPUTS = ('X', 'norm', 'gate', 'up', 'down')
STAGES = tuple(contract.BOUNDARIES)
FROZEN = ('N', 'G', 'U', 'A', 'S', 'D')


def silu(value):
    fp = value.cast(DType.float32)
    return (fp / (1 + ops.exp(-fp))).cast(DType.bfloat16)


def make_graph(shapes, observe):
    specs = [TensorType(DType.bfloat16, shape, device=DeviceRef.GPU()) for shape in shapes]
    with Graph('mlp_observe' if observe else 'mlp_final', input_types=specs) as graph:
        x, weight, gate, up, down, *frozen = (v.tensor for v in graph.inputs)
        n = ops.rms_norm(x, weight, epsilon=1e-6, multiply_before_cast=False)
        g, u = n @ gate.T, n @ up.T
        a = silu(g)
        s = a * u
        d = s @ down.T
        if observe:
            fn, fg, fu, fa, fs, fd = frozen
            graph.output(n, g, u, a, s, d, x + d,
                         fn @ gate.T, fn @ up.T, silu(fg), fa * fu, fs @ down.T, x + fd)
        else:
            graph.output(x + d)
    return graph


def check_arrays(case, names, expected):
    for name in names:
        path = case / (name + '.npy')
        if contract.sha(path) != expected[f'{case.name}/{path.name}']['sha256']:
            raise ValueError(f'fixture checksum mismatch for {path}')


def check_primitive(session, device, case, expected, budgets):
    if case.name == 'activation':
        names, stage = ('sweep_G', 'sweep_A'), 'A'
    elif case.name == 'down_cancellation':
        names, stage = ('S', 'down', 'D'), 'D'
    else:
        raise ValueError(f'unknown primitive fixture {case}')
    check_arrays(case, names, expected)
    arrays = [np.load(case/(name + '.npy'), allow_pickle=False) for name in names]
    specs = [TensorType(DType.bfloat16, v.shape, device=DeviceRef.GPU()) for v in arrays[:-1]]
    with Graph(case.name, input_types=specs) as graph:
        inputs = [v.tensor for v in graph.inputs]
        graph.output(silu(inputs[0]) if stage == 'A' else inputs[0] @ inputs[1].T)
    model = session.load(graph)
    numerical = contract.numerics()
    buffers = [Buffer.from_numpy(numerical.bf16_bits(v)).view(DType.bfloat16).to(device) for v in arrays[:-1]]
    output = model.execute(*buffers)[0]
    if output.device != device:
        raise ValueError('unexpected output device')
    actual = numerical.from_bits(output.to(CPU()).view(DType.uint16).to_numpy())
    result = numerical.differences(actual, arrays[-1], budgets['operation'][stage])
    print(json.dumps(dict(case=case.name, stage=stage, **result)), flush=True)
    return result['failed'] == 0


def run_case(session, device, case, rows, mode, models, budgets):
    observe = mode == 'check'
    names = INPUTS + FROZEN if observe else INPUTS

    def array(name):
        data = np.load(case / (name + '.npy'), mmap_mode='r', allow_pickle=False)
        return data if name in INPUTS[1:] else data[:rows]

    arrays = [array(name) for name in names]
    shapes = tuple(v.shape for v in arrays)
    key = (observe, shapes)
    if key not in models:
        start = time.perf_counter_ns()
        models[key] = session.load(make_graph(shapes, observe))
        print(json.dumps(dict(load_ns=time.perf_counter_ns()-start, shapes=shapes, mode=mode)), flush=True)
    model = models[key]
    numerical = contract.numerics()
    inputs = [Buffer.from_numpy(numerical.bf16_bits(v)).view(DType.bfloat16).to(device) for v in arrays]
    outputs = model.execute(*inputs)
    device.synchronize()
    if observe:
        checks = [('N', 'local'), *((s, 'composition') for s in STAGES[1:]),
                  *((s, 'local') for s in STAGES[1:])]
    else:
        checks = [('Y', 'composition')]
    passed = True
    for buf, (stage, kind) in zip(outputs, checks, strict=True):
        if buf.device != device:
            raise ValueError('unexpected output device')
        actual = numerical.from_bits(buf.to(CPU()).view(DType.uint16).to_numpy())
        rule = budgets['operation' if kind == 'local' else 'composition'].get(stage)
        result = numerical.differences(actual, array(stage), rule)
        print(json.dumps(dict(case=case.name, rows=rows, mode=mode, stage=stage, kind=kind, **result)))
        passed &= not result.get('failed', 0)
    if mode in ('bench', 'trace'):
        if not passed:
            raise ValueError('final-only graph failed the fixture for this shape')
        for _ in range(10):
            outputs = model.execute(*inputs)
            device.synchronize()
        samples = []
        for _ in range(10):
            if mode == 'trace':
                time.sleep(0.12)
            start = time.perf_counter_ns()
            outputs = model.execute(*inputs)
            device.synchronize()
            samples.append(time.perf_counter_ns() - start)
        print(json.dumps(dict(case=case.name, rows=rows, elapsed_ns=samples)), flush=True)
        if mode == 'trace':
            time.sleep(0.25)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['check', 'primitive', 'final', 'bench', 'trace'])
    parser.add_argument('cases', nargs='+', type=Path)
    parser.add_argument('--rows', type=int, help='take this prefix of each fixture')
    args = parser.parse_args()
    device = Accelerator(0)
    if device.api != 'metal' or device.model_name != 'Apple M4 Pro':
        raise RuntimeError(f'expected M4 Pro Metal, got {device.model_name} / {device.api}')
    print(json.dumps(dict(device=device.model_name, backend=device.api)), flush=True)
    session = InferenceSession(devices=[device])
    models = {}
    passed = True
    fixture_dir = repository_root() / 'tests/fixtures/mlp'
    archive = (fixture_dir/'development.json.gz').read_bytes()
    anchor = json.loads((fixture_dir/'checksums.json').read_text())
    if hashlib.sha256(archive).hexdigest() != anchor['evidence_sha256']:
        raise ValueError('frozen fixture identity changed')
    expected = json.loads(gzip.decompress(archive))['arrays']
    budgets = anchor['specification']['budgets']
    for case in args.cases:
        if args.mode == 'primitive':
            passed &= check_primitive(session, device, case, expected, budgets)
            continue
        check_arrays(case, (*INPUTS, *STAGES), expected)
        available = len(np.load(case/'X.npy', mmap_mode='r'))
        rows = available if args.rows is None else args.rows
        if not 1 <= rows <= available:
            raise ValueError('invalid fixture prefix')
        passed &= run_case(session, device, case, rows, args.mode, models, budgets)
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
