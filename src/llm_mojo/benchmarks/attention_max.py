"""Run stock MAX attention or a complete decoder block on one cached Qwen prompt."""
import argparse
import gzip
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from max.driver import Accelerator, Buffer, CPU
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, ops
from max.nn import MLP, RMSNorm
from max.nn.transformer import TransformerBlock
from max.nn.attention import AttentionWithRope
from max.nn.kv_cache import MHAKVCacheParams
from max.nn.kv_cache.cache_params import BatchCharacteristics, KVCacheAssignments
from max.nn.rotary_embedding import RotaryEmbedding

from .._repository import repository_root
from ..models.qwen2 import max_mlp
from ..models.qwen2.max_mlp import CUSTOM_OPS, CustomActivationMLP, GraphMLP


def bf16(array):
    bits = np.ascontiguousarray(array).view(np.uint32)
    if np.any(bits & 0xffff):
        raise ValueError('expected lossless FP32 storage of BF16 fixture values')
    return Buffer.from_numpy((bits >> 16).astype(np.uint16)).view(DType.bfloat16)


def compile_layer(session, params, weights, *, decoder, mlp_type=MLP):
    gpu = params.devices[0]
    rope = RotaryEmbedding(dim=896, n_heads=14, theta=1_000_000, max_seq_len=128, interleaved=False)
    layer = AttentionWithRope(rope=rope, num_attention_heads=14, num_key_value_heads=2,
                              hidden_size=896, kv_params=params, devices=[gpu],
                              dtype=DType.bfloat16, has_bias=True)
    if decoder:
        def norm():
            return RMSNorm(896, DType.bfloat16, eps=1e-6, multiply_before_cast=False)

        layer = TransformerBlock(
            attention=layer,
            mlp=mlp_type(dtype=DType.bfloat16, quantization_encoding=None, hidden_dim=896,
                         feed_forward_length=4864, devices=[gpu], activation_function='silu'),
            attention_norm=norm(), mlp_norm=norm(),
        )
    layer.load_state_dict(weights)
    specs = [TensorType(DType.bfloat16, ['rows', 896], device=gpu),
             TensorType(DType.uint32, [2], device=gpu), *params.get_symbolic_inputs().flatten()]
    extensions = [CUSTOM_OPS] if mlp_type is CustomActivationMLP else []
    with Graph('qwen_decoder' if decoder else 'qwen_attention', input_types=specs,
               custom_extensions=extensions) as graph:
        x, offsets, *kv = graph.inputs
        cache = params.unflatten_kv_inputs(iter(kv)).inputs[0]
        layer_idx = ops.constant(0, DType.uint32, device=DeviceRef.CPU())
        graph.output(layer(layer_idx, x.tensor, cache, rope.freqs_cis, offsets.tensor))

    return session.load(graph, weights_registry=layer.state_dict())


def checked_array(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'fixture checksum mismatch: {path.name}')
    return np.load(path, allow_pickle=False)


def attention_weights(qkv, bias, output):
    weights = {'o_proj.weight': bf16(output)}
    for kind, array in [('weight', qkv), ('bias', bias)]:
        for name, part in zip('qkv', np.split(array, [896, 1024]), strict=True):
            weights[f'{name}_proj.{kind}'] = bf16(part)
    return weights


def attention_case(fixtures):
    anchor = json.loads((repository_root()/'tests/fixtures/attention_sublayer/checkpoint_checksums.json').read_text())

    def fixture(name):
        path = fixtures/(name + '.npy')
        return checked_array(path, anchor['array_sha256'][path.name])

    weights = attention_weights(fixture('17_weight'), fixture('17_bias'), fixture('17_output_weight'))
    return (weights, fixture('upstream_17_normalized'), fixture('fp32_17_projected'),
            anchor['contract']['composition_atol'], anchor['contract']['composition_rtol'],
            anchor['revision'], 17)


def decoder_fixtures(fixtures):
    directory = repository_root()/'tests/fixtures/decoder_layer'
    anchor = json.loads((directory/'checksums.json').read_text())
    packed = (directory/'development.json.gz').read_bytes()
    if hashlib.sha256(packed).hexdigest() != anchor['evidence_sha256']:
        raise ValueError('decoder fixture manifest checksum mismatch')
    case = 'checkpoint_0'
    arrays = json.loads(gzip.decompress(packed))['cases'][case]['arrays']

    def fixture(name):
        path = fixtures/case/(name + '.npy')
        return checked_array(path, arrays[name]['sha256'])

    return anchor, case, fixture


def decoder_case(fixtures):
    anchor, case, fixture = decoder_fixtures(fixtures)
    attn = attention_weights(fixture('input_qkv'), fixture('input_bias'), fixture('input_wo'))
    weights = {'self_attn.' + k: v for k, v in attn.items()}
    weights['input_layernorm.weight'] = bf16(fixture('input_input_norm'))
    weights['post_attention_layernorm.weight'] = bf16(fixture('input_post_norm'))
    for proj in ('gate', 'up', 'down'):
        weights[f'mlp.{proj}_proj.weight'] = bf16(fixture('input_' + proj))
    gate = anchor['specification']['whole_layer_gates']['Y']
    return (weights, fixture('input_X'), fixture('full_Y'), gate['atol'], gate['rtol'],
            anchor['checkpoint']['revision'], case)


def differences(actual, expected, atol, rtol):
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError('nonfinite layer output')
    error = np.abs(actual - expected)
    failed = error > atol + rtol * np.abs(expected)
    record = dict(rows=len(expected), elements=expected.size, max_abs=float(error.max()),
                  outside_tolerance=int(np.count_nonzero(failed)))
    if failed.any():
        i, j = np.unravel_index(np.argmax(np.where(failed, error, -1)), error.shape)
        record['largest_violation'] = dict(row=int(i), column=int(j),
                                           actual=float(actual[i, j]), reference=float(expected[i, j]))
    return record


def compare_activation_values(session, device, split, fixtures):
    """Isolate the two activation expressions using identical frozen projections."""
    _, _, fixture = decoder_fixtures(fixtures)
    spec = TensorType(DType.bfloat16, ['rows', 4864], device=DeviceRef.GPU())
    with Graph('qwen_swiglu', input_types=[spec, spec], custom_extensions=[CUSTOM_OPS]) as graph:
        gate, up = (v.tensor for v in graph.inputs)
        graph.output(max_mlp.gated_activation(gate, up), CustomActivationMLP.activation(gate, up))
    model = session.load(graph)
    records = []
    for prefix, rows in [('full', split), (f'chunk_{split}', 1)]:
        inputs = [bf16(fixture(f'{prefix}_{name}')[:rows]).to(device) for name in ('G', 'U')]
        outputs = model.execute(*inputs)
        bits = []
        for output in outputs:
            if output.device != device or output.dtype != DType.bfloat16 or tuple(output.shape) != (rows, 4864):
                raise ValueError('unexpected activation output')
            bits.append(output.to(CPU()).view(DType.uint16).to_numpy())
        baseline, candidate = bits
        records.append(dict(inputs=f'{prefix}_G/U', elements=baseline.size,
                            bitwise_unequal_elements=int(np.count_nonzero(candidate != baseline))))
    return records


def run_schedule(model, device, params, x, reference, atol, rtol, *, timed):
    buffers = params.allocate_buffers(total_num_pages=1)

    def u32(value):
        return Buffer.from_numpy(np.array(value, dtype=np.uint32))

    def inputs(start, stop):
        rows = stop - start
        assignment = KVCacheAssignments(
            cache_lengths_by_device=[u32([start]).to(device)],
            lookup_table_by_device=[{str(params.group_id): u32([[0]]).to(device)}],
            max_prompt_length=u32([rows]), max_cache_length=u32([stop]),
            batch_characteristics=BatchCharacteristics(1, rows, stop),
        )
        return [bf16(x[start:stop]).to(device), u32([0, rows]).to(device),
                *params.build_runtime_inputs([assignment], buffers).flatten()]

    split = len(x) - 1
    steps = [inputs(0, split), inputs(split, len(x))]
    records = []
    outputs = []
    cache_hashes = []
    prefix = None
    for args, expected in zip(steps, [reference[:split], reference[split:]], strict=True):
        result, = model.execute(*args)
        device.synchronize()
        if result.device != device or result.dtype != DType.bfloat16 or tuple(result.shape) != expected.shape:
            raise ValueError('unexpected result device, dtype or shape')
        bits = result.to(CPU()).view(DType.uint16).to_numpy()
        actual = (bits.astype(np.uint32) << 16).view(np.float32)
        outputs.append(actual)
        records.append(differences(actual, expected, atol, rtol))
        # Observe K and V outside timing. MAX lays out this page as [K/V, layer, slot, head, dim].
        page = buffers[0].values[0].to(CPU()).view(DType.uint16).to_numpy()[0, :, 0]
        if prefix is None:
            prefix = page[:, :split].copy()
            if not prefix.any() or page[:, split:].any():
                raise ValueError('prefill did not populate just its cache slots')
        else:
            np.testing.assert_array_equal(page[:, :split], prefix)
            if not page[:, split].any() or page[:, split+1:].any():
                raise ValueError('cached step did not append at the next slot')
        cache_hashes.append(hashlib.sha256(page.tobytes()).hexdigest())
    if timed:
        samples = [[], []]
        for _ in range(5):
            for args, times in zip(steps, samples, strict=True):
                start = perf_counter_ns()
                result, = model.execute(*args)
                device.synchronize()
                times.append((perf_counter_ns()-start)/1e6)
        for record, times in zip(records, samples, strict=True):
            record.update(warm_ms=times, median_ms=median(times))
    return records, outputs, cache_hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixtures', type=Path, help='checkpoint fixture directory for the selected layer')
    parser.add_argument('--no-timing', action='store_true', help='check numerical and cache results only')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--decoder', action='store_true', help='run the complete first decoder block')
    modes.add_argument('--compare-mlps', action='store_true',
                       help='compare stock and graph MLPs inside the decoder on the 29+1 fixture, without timing')
    modes.add_argument('--compare-activation', action='store_true',
                       help='compare graph and custom Mojo SwiGLU inside the graph MLP on the same 29+1 fixture')
    args = parser.parse_args()
    compare = args.compare_mlps or args.compare_activation
    decoder = args.decoder or compare
    load_case = decoder_case if decoder else attention_case
    family = 'decoder_layer' if decoder else 'attention_sublayer'
    fixtures = args.fixtures or repository_root()/'build/oracle_data'/family
    weights, x, reference, atol, rtol, revision, case = load_case(fixtures)

    device = Accelerator(0)
    if device.api != 'metal' or device.model_name != 'Apple M4 Pro':
        raise RuntimeError(f'expected M4 Pro Metal, got {device.model_name}/{device.api}')
    params = MHAKVCacheParams(dtype=DType.bfloat16, head_dim=64, num_layers=1,
                              devices=[DeviceRef.GPU()], n_kv_heads=2, page_size=128)
    session = InferenceSession(devices=[device])
    control_type = GraphMLP if args.compare_activation else MLP
    model = compile_layer(session, params, weights, decoder=decoder, mlp_type=control_type)
    records, control_outputs, control_cache = run_schedule(model, device, params, x, reference, atol, rtol,
                                                           timed=not compare and not args.no_timing)
    report = dict(device=device.model_name, backend=device.api, max_version=version('max'),
                  mojo_version=version('mojo'), checkpoint_revision=revision, fixture=case, rtol=rtol, atol=atol,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), cache_prefix_preserved=True)
    if compare:
        if args.compare_activation:
            control, candidate, candidate_type = 'graph', 'custom', CustomActivationMLP
            report.update(custom_op='llm_mojo_bf16_swiglu', custom_op_source_sha256=hashlib.sha256(
                (CUSTOM_OPS / '__init__.mojo').read_bytes()).hexdigest())
        else:
            control, candidate, candidate_type = 'stock', 'graph', GraphMLP
        candidate_model = compile_layer(session, params, weights, decoder=True, mlp_type=candidate_type)
        variant_records, variant_outputs, variant_cache = run_schedule(
            candidate_model, device, params, x, reference, atol, rtol, timed=False)
        if variant_cache != control_cache:
            raise ValueError('decoder blocks wrote different KV page contents')
        report.update(reference='checkpoint_0/full_Y', layout='BF16 [rows,896], intermediate 4864',
                      mlp_source_sha256=hashlib.sha256(Path(max_mlp.__file__).read_bytes()).hexdigest(),
                      steps=[])
        failed = False
        for phase, baseline, variant, control_ref, variant_ref, cache_sha in zip(
                ('prefill', 'cached_follow_up'), control_outputs, variant_outputs,
                records, variant_records, control_cache, strict=True):
            direct = differences(variant, baseline, atol, rtol)
            direct['bitwise_unequal_elements'] = int(np.count_nonzero(
                variant.view(np.uint32) != baseline.view(np.uint32)))
            report['steps'].append({'phase': phase, f'{control}_vs_fixture': control_ref,
                                    f'{candidate}_vs_fixture': variant_ref, f'{candidate}_vs_{control}': direct,
                                    'shared_kv_page_sha256': cache_sha})
            failed |= any(cmp['outside_tolerance'] for cmp in (control_ref, variant_ref, direct))
        if args.compare_activation:
            activations = compare_activation_values(session, device, len(x) - 1, fixtures)
            for step, activation in zip(report['steps'], activations, strict=True):
                step['activation_on_frozen_projections'] = activation
        print(json.dumps(report, indent=2))
        if failed:
            raise SystemExit('decoder comparison exceeded the frozen tolerance')
        return
    print(json.dumps(dict(**report, steps=records), indent=2))
    if any(r['outside_tolerance'] for r in records):
        raise SystemExit('layer output exceeded the frozen tolerance')


if __name__ == '__main__':
    main()
