"""One bounded protocol and evidence format for the maintained kernel studies."""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

# Stable IDs are local to each operation; they are returned by launch branches.
STUDIES = {
    'rms_norm': dict(operation='rms_norm', control=0, candidates=[0, 1], rows=[1, 16, 128, 512, 4096],
                     names={0: 'shared tree', 1: 'SIMD reduction'},
                     layout='X/O[M,896], weight[896]; contiguous row major'),
    'linear_decode': dict(operation='linear', control=0, candidates=[0, 1, 2], rows=[1],
                         names={0: 'separate QKV', 1: 'packed QKV', 2: 'packed two-output'},
                         layout='X[1,896], W[1152,896], bias[1152], O[1,1152]; contiguous row major'),
    'linear_prefill': dict(operation='linear', control=1, candidates=[1, 3, 4, 5, 6], rows=[1, 8, 16, 64, 256],
                          names={1: 'rowwise', 3: 'direct 8x16', 4: 'shared BK16', 5: 'register 2x2', 6: 'Apple MMA'},
                          layout='X[M,896], W[1152,896], bias[1152], O[M,1152]; contiguous row major'),
    'rope': dict(operation='rope', control=0, candidates=[0], rows=[1, 16, 256, 4096],
                 names={0: 'pair ownership'},
                 layout='X/O[M,14,64], cosine/sine[M,64], start=0; contiguous row major'),
    'token_selection': dict(
        operation='token_selection', control=0, candidates=[0, 1, 2],
        rows=[1, 16], layers=[1, 24], opt_in=True,
        names={0: 'sequential local, 128x1 finishing',
               1: 'balanced local, 128x1 finishing',
               2: 'sequential local, balanced 64x3 finishing'},
        layout='logits[M,151936], partials[M*149,3], result[M,3]; contiguous row major; three-word trailing guards',
        arithmetic='BF16 logits; UInt32 rank/token/invalid partials and output',
        inputs='Seeded finite BF16 logits with tied 1.0 winners; untimed unique-winner, tie and losing-NaN checks; timed calls reuse the same resident buffers',
        timing='Host monotonic enqueue through one synchronization per sample; microseconds per complete argmax call. Layers 1/24 repeat over the same resident logits, partials and output buffers; allocation and correctness readback excluded.'),
    'gqa_decode': dict(operation='gqa_decode', control=0, candidates=[0, 1, 4, 9], rows=[1, 16, 64, 256, 1024, 4096],
                       names={0: 'materialized', 1: 'fused G1', 4: 'fused G32', 9: 'split64 H4'},
                       layout='Q/O[1,14,64], K/V[T,2,64]; contiguous row major'),
}
PREFILL_NAMES = {0: 'materialized', 1: 'cooperative softmax', 2: 'streaming',
                 3: 'tile 8x32', 4: 'tile 16x32', 5: 'tile 32x32', 6: 'tile 16x64',
                 7: 'MMA 16x32', 8: 'MMA 32x32', 9: 'MMA H2', 10: 'MMA H4'}
STUDIES['gqa_prefill'] = dict(
    operation='gqa_prefill', control=8, candidates=[0, 7, 8, 10],
    workloads=[dict(query_rows=r, rows=t) for r,t in
               [(n,n) for n in (16,64,256,1024,4096)] +
               [(16,256),(16,1024),(16,4096),(64,1024),(64,4096),(256,4096)]],
    names=PREFILL_NAMES,
    layout='Q/O[R,14,64], K/V[T,2,64]; contiguous row major; query position T-R+r',
    arithmetic='BF16 scaled scores; FP32 online states for fused paths; MMA rounds unnormalized tile weights to BF16 before PV; output BF16')
STUDIES['gqa_prefill_screen'] = dict(
    **{k: v for k,v in STUDIES['gqa_prefill'].items() if k not in ('workloads','candidates','control')},
    workloads=[dict(query_rows=r,rows=t) for r,t in ((256,256),(1024,1024),(64,4096))],
    control=0, candidates=list(PREFILL_NAMES))
RESOURCE_NAMES = {8: 'MMA 32x32', 11: 'fragment accumulators',
                  12: 'rolled QK reduction', 13: 'score barrier removed',
                  14: 'probability barrier removed', 15: 'lane-owned scores'}
STUDIES['gqa_prefill_resources_screen'] = dict(
    **{k:v for k,v in STUDIES['gqa_prefill'].items() if k not in ('workloads','candidates','names')},
    workloads=[dict(query_rows=r,rows=t) for r,t in
               [(16,16),(1024,1024),(4096,4096),(16,4096),(64,4096)]],
    candidates=list(RESOURCE_NAMES), names=RESOURCE_NAMES)
# Frozen after the five-ablation screen: only the rolled reduction qualified.
STUDIES['gqa_prefill'].update(candidates=[8,12],names={v:RESOURCE_NAMES[v] for v in (8,12)})
PREFILL_PROFILE_WORKLOADS = [(16,16),(1024,1024),(64,4096)]
from .attention_sublayer_contract import ARITHMETIC, INPUTS, TIMING
STUDIES['attention_sublayer'] = dict(
    operation='attention_sublayer', control=3, candidates=[3],
    workloads=[dict(query_rows=r, rows=t) for r,t in
               [(1,n) for n in (1,16,64,256,1024,4096)] +
               [(n,n) for n in (16,64,256,1024,4096)] +
               [(4,64),(16,256),(64,1024),(64,4096)]],
    names={3: 'FP32 attention baseline'},
    layout='X/O[R,896], Wqkv[1152,896], Wo[896,896], K/V[T,2,64]; row major',
    arithmetic=ARITHMETIC, inputs=INPUTS, timing=TIMING)

# One candidate: fixed FP32 GQA, replacing only Wo's rowwise mapping.
# Full-matrix execution is conditional on the five-shape screen's result.
STUDIES['attention_sublayer_wo'] = dict(
    **{k:v for k,v in STUDIES['attention_sublayer'].items() if k not in ('candidates','names')},
    candidates=[3,4], names={3:'rowwise Wo',4:'MMA 8x16 Wo'})
STUDIES['attention_sublayer_wo_screen'] = dict(
    **{k:v for k,v in STUDIES['attention_sublayer_wo'].items() if k != 'workloads'},
    workloads=[dict(query_rows=r,rows=t) for r,t in
               [(1,64),(1,4096),(256,256),(1024,1024),(64,4096)]])

# Fixed rowwise Wo; only the FP32 decode ownership changes.
STUDIES['attention_sublayer_decode'] = dict(
    **{k:v for k,v in STUDIES['attention_sublayer'].items() if k not in ('workloads','candidates','names')},
    workloads=[dict(query_rows=1,rows=t) for t in (1,16,64,256,1024,4096)],
    candidates=[3,5,6], names={3:'materialized FP32',5:'FP32 G32',6:'FP32 split64 H4'})
STUDIES['attention_sublayer_decode_screen'] = dict(
    **{k:v for k,v in STUDIES['attention_sublayer_decode'].items() if k != 'workloads'},
    workloads=[dict(query_rows=1,rows=t) for t in (64,4096)])


# One prefill candidate with the earlier Wo mapping fixed in both arms.
STUDIES['attention_sublayer_prefill'] = dict(
    **{k:v for k,v in STUDIES['attention_sublayer'].items()
       if k not in ('control','workloads','candidates','names')},
    workloads=[w for w in STUDIES['attention_sublayer']['workloads'] if w['query_rows'] > 1],
    control=4, candidates=[4,7], names={4:'materialized FP32 + MMA Wo',7:'FP32 rolled MMA + MMA Wo'})
STUDIES['attention_sublayer_prefill_screen'] = dict(
    **{k:v for k,v in STUDIES['attention_sublayer_prefill'].items() if k != 'workloads'},
    workloads=[dict(query_rows=r,rows=t) for r,t in ((256,256),(1024,1024),(64,4096))])

# Integrate the existing packed QKV and Wo mappings with the validated GQA.
# 8 fixes GQA/Wo to the integrated policy but retains separate rowwise Q/K/V.
# 9 exercises the public integrated enqueue, including the explicit unpack.
# Two fresh paired comparisons: incremental projection value and total value.
STUDIES['attention_sublayer_projections'] = dict(
    **{k:v for k,v in STUDIES['attention_sublayer'].items() if k not in ('control','candidates','names')},
    control=8, candidates=[8,9], names={8:'separate QKV + FP32 GQA/Wo policy',9:'integrated packed QKV + FP32 GQA/Wo policy'})
STUDIES['attention_sublayer_integrated'] = dict(
    **{k:v for k,v in STUDIES['attention_sublayer'].items() if k not in ('candidates','names')},
    candidates=[3,9], names={3:'original materialized FP32 / rowwise projections',9:'integrated packed QKV + FP32 GQA/Wo policy'})

# Four candidates, fixed integrated control. The full run selects at most one
# from each family from the completed screen; it never widens the search.
PARALLELISM_NAMES = {9:'integrated BQ32',10:'query tile 16',11:'query tile 8',
                     12:'KV split4',13:'KV split8'}
STUDIES['attention_sublayer_parallelism'] = dict(
    **{k:v for k,v in STUDIES['attention_sublayer'].items() if k not in ('control','candidates','names')},
    control=9, candidates=list(PARALLELISM_NAMES), names=PARALLELISM_NAMES)
STUDIES['attention_sublayer_parallelism_screen'] = dict(
    **{k:v for k,v in STUDIES['attention_sublayer_parallelism'].items() if k != 'workloads'},
    workloads=[dict(query_rows=r,rows=t) for r,t in ((64,1024),(64,4096),(1024,1024))])


def select_parallelism_finalists(summary):
    """Both modes must qualify at (64,4096); prefer the weaker-mode gain.

    Ties choose the lower candidate ID: BQ16 before BQ8, split4 before split8.
    Selection consumes the complete, hash-validated screen via load_run.
    """
    target = {(r['candidate'],r['layers']):r for r in summary
              if (r.get('query_rows'),r['rows']) == (64,4096)}
    if set(target) != {(v,l) for v in PARALLELISM_NAMES for l in (1,24)}:
        raise ValueError('parallelism selection requires every target comparison')
    finalists = []
    for family in ((10,11),(12,13)):
        eligible = [v for v in family if all(target[v,l]['decision'] == 'faster' for l in (1,24))]
        if eligible:
            finalists.append(min(eligible, key=lambda v:(max(target[v,l]['ratio'] for l in (1,24)),v)))
    return finalists


# Projection ownership study: two tiles, current integrated control, then
# conditional full-Wo and same-tile QKV transfer. No combined new mappings.
TILE_NAMES = {9:'MMA 8x16 control',14:'Wo MMA 16x16',15:'Wo MMA 8x32',
              16:'QKV MMA 16x16',17:'QKV MMA 8x32'}
_TILE_BASE = {k:v for k,v in STUDIES['attention_sublayer'].items()
              if k not in ('control','candidates','names','workloads')}
STUDIES['attention_sublayer_tiles_screen'] = dict(
    **_TILE_BASE, control=9,candidates=[9,14,15],names=TILE_NAMES,opt_in=True,
    measurement='whole_attention',
    workloads=[dict(query_rows=r,rows=t) for r,t in ((16,16),(64,64),(1024,1024),(64,4096))])
STUDIES['attention_sublayer_tiles_kernel_screen'] = dict(
    **{k:v for k,v in STUDIES['attention_sublayer_tiles_screen'].items()
       if k not in ('measurement','timing','inputs')}, mode='wo',measurement='isolated_wo',
    inputs='Frozen fp32_7_attention BF16 suffix, Wo weights from case 7; odd ring weights negated. Same input in both arms.',
    timing='Host enqueue of bias-free Wo only through completion. Hot one call; ring24 distinct weights, one sync, divide by 24. Allocation, fixture reads and checks excluded.')
STUDIES['attention_sublayer_tiles'] = dict(
    **{k:v for k,v in STUDIES['attention_sublayer_tiles_screen'].items() if k != 'workloads'},
    workloads=STUDIES['attention_sublayer']['workloads'])
STUDIES['attention_sublayer_tiles_qkv'] = dict(
    **{k:v for k,v in STUDIES['attention_sublayer_tiles_screen'].items() if k not in ('workloads','candidates')},
    candidates=[9,16,17],
    workloads=[dict(query_rows=r,rows=t) for r,t in [(n,n) for n in (16,64,256,1024,4096)]+[(64,4096)]])
STUDIES['attention_sublayer_split_domain'] = dict(
    **_TILE_BASE,control=9,candidates=[9,13],names={9:'integrated BQ32',13:'KV split8'},
    opt_in=True,measurement='whole_attention',
    workloads=[dict(query_rows=r,rows=t) for r in (16,64,256) for t in (1024,4096)])
STUDIES['attention_sublayer_timing'] = dict(
    **_TILE_BASE,control=9,candidates=[9],names={9:'identical integrated control'},
    opt_in=True,measurement='whole_attention',
    workloads=[dict(query_rows=r,rows=t) for r,t in ((16,16),(64,64),(64,1024))])
STUDIES['attention_sublayer_timing_buffered'] = dict(
    **{k:v for k,v in STUDIES['attention_sublayer_timing'].items() if k != 'measurement'},
    mode='buffered',measurement='whole_attention_buffered')


# Compose the independently validated winning projections; GQA remains fixed.
STUDIES['attention_sublayer_combined'] = dict(
    **_TILE_BASE,control=9,candidates=[9,18],opt_in=True,
    measurement='whole_attention',
    names={9:'integrated 8x16 projections',18:'combined 16x16 QKV and Wo'},
    workloads=STUDIES['attention_sublayer']['workloads'])


# Close the composition gap on the prior split domain plus the known short
# projection regression. Two independent paired comparisons, no new selector.
_SPLIT_COMBINED_WORKLOADS = [dict(query_rows=16,rows=256),
                           *STUDIES['attention_sublayer_split_domain']['workloads']]
for suffix,control in (('projections',13),('gqa',18)):
    STUDIES['attention_sublayer_split_combined_'+suffix] = dict(
        **_TILE_BASE,control=control,candidates=[control,19],opt_in=True,
        measurement='whole_attention',
        names={13:'split8 + 8x16 projections',18:'unsplit + 16x16 projections',
               19:'split8 + 16x16 projections'},
        workloads=_SPLIT_COMBINED_WORKLOADS)


def select_projection_tile(block_summary, kernel_summary):
    """Require isolated and whole-block gains in both modes at full 1024."""
    def target(summary):
        rows={(s['candidate'],s['layers']):s for s in summary
              if (s.get('query_rows'),s['rows'])==(1024,1024)}
        if set(rows)!={(v,l) for v in (9,14,15) for l in (1,24)}:
            raise ValueError('projection selection requires every target comparison')
        return rows
    block,kernel=target(block_summary),target(kernel_summary)
    eligible=[v for v in (14,15) if all(table[v,l]['decision']=='faster'
              for table in (block,kernel) for l in (1,24))]
    return min(eligible,key=lambda v:(max(block[v,l]['ratio'] for l in (1,24)),v)) if eligible else None


from . import mlp_contract as mlp
STUDIES['mlp'] = dict(operation='mlp',control=0,candidates=[0],rows=mlp.ROWS,
    names={0:'materialized rowwise MLP'},layout='X/Y[R,896]; gate/up[I,H], down[H,I]; I=4864; row major',
    arithmetic=mlp.ARITHMETIC,inputs=mlp.INPUTS,timing=mlp.TIMING,seed=1601,
    measurement='whole_mlp',opt_in=True)
for stage in range(7):
    STUDIES[f'mlp_stage_{stage}'] = {**STUDIES['mlp'], 'rows':mlp.PROFILE_ROWS,
        'layers':[1], 'mode':f'stage{stage}', 'measurement':f'mlp_stage_{stage}',
        'timing':'Host enqueue through completion of one isolated stage on exact upstream operands; allocation, upload and checks excluded.'}

for name,stage,variants in [('gate',1,[0,1,2,3]),('down',5,[0,4,5,6])]:
    STUDIES[f'mlp_{name}_screen'] = {
        **STUDIES[f'mlp_stage_{stage}'], 'rows':[1,16,17,1024], 'layers':[1,24],
        'candidates':variants, 'names':{v:mlp.NAMES[v] for v in variants},
        'timing':'Isolated projection enqueue through completion on exact upstream operands; hot or 24 distinct weight copies with shared upstream input and one sync. Allocation, upload, checks and printing excluded.'}


def select_mlp_projection(summary, variants):
    """Qualify at R=1024 in both modes; minimize the worse mode, then tile ID."""
    target = {(r['candidate'],r['layers']):r for r in summary if r['rows']==1024}
    if set(target) != {(v,l) for v in variants for l in (1,24)}:
        raise ValueError('MLP selection needs the complete declared screen')
    eligible = [v for v in variants if v != 0 and
                all(target[v,l]['decision']=='faster' for l in (1,24))]
    return min(eligible,key=lambda v:(max(target[v,l]['ratio'] for l in (1,24)),v)) if eligible else 0


# Frozen after the complete gate/down screens at source a8b62cd: both selected
# 16x16. These are direct follow-ups, with matched control self-pairs.
STUDIES['mlp_up_confirmation'] = {
    **STUDIES['mlp_gate_screen'], 'candidates':[0,2], 'mode':'stage2',
    'measurement':'mlp_stage_2', 'names':{v:mlp.NAMES[v] for v in (0,2)}}
for name,control,candidate in [('gate_up',0,2),('down_increment',2,7)]:
    STUDIES[f'mlp_{name}'] = {
        **STUDIES['mlp'], 'rows':[1,16,17,1024], 'layers':[1,24],
        'control':control, 'candidates':[control,candidate],
        'names':{v:mlp.NAMES[v] for v in (control,candidate)}}

STUDIES['mlp_final'] = {
    **STUDIES['mlp'], 'control':0, 'candidates':[0,7], 'layers':[1,24],
    'names':{v:mlp.NAMES[v] for v in (0,7)}}


for phase, rows, control in [('decode', [1], 0), ('prefill', [17, 1024], 7)]:
    STUDIES['mlp_max_matmul_' + phase] = {
        **STUDIES['mlp'], 'rows': rows, 'layers': [1, 24],
        'control': control, 'candidates': [control, mlp.MAX_MATMUL],
        'names': {v: mlp.NAMES[v] for v in (control, mlp.MAX_MATMUL)}}


def workloads(spec):
    return spec.get('workloads', [dict(rows=r) for r in spec.get('rows', [])])


BLOCKS, REPETITIONS, WARMUP = 4, 10, 10
FIELDS = ['block', 'rows', 'layers', 'candidate', 'arm', 'variant', 'repetition', 'us']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + '\n')


def encode_samples(samples):
    stream = io.StringIO(newline='')
    fields = (['query_rows'] + FIELDS) if samples and 'query_rows' in samples[0] else FIELDS
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(samples)
    return gzip.compress(stream.getvalue().encode(), mtime=0)


def read_samples(path):
    with gzip.open(path, 'rt', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames not in (FIELDS, ['query_rows'] + FIELDS):
            raise ValueError('unexpected sample columns')
        return [{k: (v if k == 'arm' else float(v) if k == 'us' else int(v))
                 for k, v in row.items()} for row in reader]


def parse_output(output, control, candidate, first, *, rows, layers, seed, operation, query_rows=None, measurement=None):
    lines = output.splitlines()
    expected_headers = [f'shape: {rows} {layers} seed: {seed}',
                        f'variants: {control} {candidate} candidate-first: {int(first)}',
                        'api: metal', 'correctness: passed', 'BENCHMARK_COMPLETE']
    if operation in ('gqa_prefill', 'attention_sublayer', 'decoder_layer'):
        if type(query_rows) is not int or not 1 <= query_rows <= rows:
            raise ValueError('invalid prefill query rows')
        expected_headers.append(f'query rows: {query_rows}')
    if measurement is not None:
        expected_headers.append(f'measurement: {measurement}')
    if operation != 'gqa_decode':
        expected_headers.append(f'operation: {operation}')
    if any(lines.count(h) != 1 for h in expected_headers) or not output.rstrip().endswith('BENCHMARK_COMPLETE'):
        raise ValueError('missing or mismatched runtime contract/completion')
    devices = [line.removeprefix('device: ') for line in lines if line.startswith('device: ')]
    if len(devices) != 1 or not devices[0].startswith('Apple '):
        raise ValueError('runtime did not prove an Apple GPU')
    samples = []
    for line in lines:
        if line.startswith('SAMPLE '):
            _, arm, variant, rep, value = line.split()
            us = float(value)
            if not math.isfinite(us) or us <= 0:
                raise ValueError('timings must be finite and positive')
            samples.append(dict(arm=arm, variant=int(variant), repetition=int(rep), us=us))
    arms = [('control', control), ('candidate', candidate)]
    if first:
        arms.reverse()
    expected = [(arm, variant, r) for arm, variant in arms for r in range(REPETITIONS)]
    if [(s['arm'], s['variant'], s['repetition']) for s in samples] != expected:
        raise ValueError('wrong implementation, sample count or execution order')
    return dict(device=devices[0], api='metal', correctness='passed',
                **({'measurement':measurement} if measurement is not None else {})), samples


def summarize(samples, spec):
    """Reject partial grids; derive noise and every conclusion from raw observations."""
    grouped = defaultdict(list)
    observed = set()
    for s in samples:
        key = (s.get('query_rows', 0),) + tuple(s[k] for k in ('block', 'rows', 'layers', 'candidate', 'arm', 'repetition'))
        if key in observed or not math.isfinite(s['us']) or s['us'] <= 0:
            raise ValueError('duplicate or invalid observation')
        observed.add(key)
        expected_variant = spec['control'] if s['arm'] == 'control' else s['candidate']
        if s['variant'] != expected_variant:
            raise ValueError('sample implementation differs from requested arm')
        grouped[(s.get('query_rows',0),s['rows'], s['layers'], s['candidate'], s['block'], s['arm'])].append(s['us'])
    expected = {(w.get('query_rows',0), b, w['rows'], l, c, a, n) for b in range(1, BLOCKS + 1)
                for w,l,c in comparisons(spec)
                for a in ('control', 'candidate') for n in range(REPETITIONS)}
    if observed != expected:
        raise ValueError('incomplete or unexpected study grid, including self-pair calibration')
    result = []
    for workload in workloads(spec):
        rows = workload['rows']
        query_rows = workload.get('query_rows',0)
        for layers in spec.get('layers', (1, 24)):
            def medians(candidate, arm):
                return [statistics.median(grouped[(query_rows,rows, layers, candidate, b, arm)]) for b in range(1, BLOCKS + 1)]
            noise_ratios = [a / b for a, b in zip(medians(spec['control'], 'candidate'), medians(spec['control'], 'control'))]
            floor = max(0.05, max(abs(1 - r) for r in noise_ratios))
            for candidate in candidates_for(spec,workload,layers):
                a, b = medians(candidate, 'candidate'), medians(candidate, 'control')
                ratios = [x / y for x, y in zip(a, b)]
                ratio = statistics.median(ratios)
                decision = 'calibration' if candidate == spec['control'] else (
                    'faster' if ratio < 1 - floor and all(r < 1 for r in ratios) else
                    'slower' if ratio > 1 + floor and all(r > 1 for r in ratios) else 'inconclusive')
                result.append(dict(**workload, layers=layers, candidate=candidate,
                                   control_us=statistics.median(b), candidate_us=statistics.median(a),
                                   ratio=ratio, ratio_min=min(ratios), ratio_max=max(ratios),
                                   noise_floor=floor, decision=decision))
    return result


def evidence_directory(directory):
    """Accept a study root or a flat external run directory."""
    return directory / 'data' if (directory / 'data').is_dir() else directory


def run_directories(root):
    """Study folders holding a paired-benchmark run.json: what plot renders by default.

    Archive-based studies (model_generation, tokenizer) have their own replay commands.
    """
    return sorted(d for d in Path(root).glob('*/') if (evidence_directory(d) / 'run.json').is_file())


def load_numerical_record(path):
    """Read a historical record, checking both compressed and original bytes."""
    record = json.loads(path.read_text())
    if record.get('format') != 'lossless-json-gzip-v1':
        return record
    name = record['record']
    if name != Path(name).name:
        raise ValueError('numerical record must be adjacent to its summary')
    raw = (path.parent / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != record['sha256']:
        raise ValueError('compressed numerical record changed')
    decoded = gzip.decompress(raw)
    if hashlib.sha256(decoded).hexdigest() != record['uncompressed_sha256']:
        raise ValueError('original numerical record changed')
    return json.loads(decoded)


def load_run(directory, prefix=''):
    directory = Path(directory)
    directory = evidence_directory(directory)
    record = json.loads((directory / (prefix+'run.json')).read_text())
    if record.get('schema') != 1 or not record.get('completed_utc'):
        raise ValueError('incomplete or unsupported run')
    if record['samples_sha256'] != sha(directory / (prefix+'samples.csv.gz')):
        raise ValueError('raw sample hash mismatch')
    if record['repository']['dirty'] or record['runtime']['api'] != 'metal' or not record['runtime']['device'].startswith('Apple '):
        raise ValueError('unverified source or GPU execution')
    if record['repository'] != record['build']['repository']:
        raise ValueError('run/build source identity mismatch')
    if (record.get('blocks'), record.get('repetitions'), record.get('warmup')) != (BLOCKS, REPETITIONS, WARMUP):
        raise ValueError('unsupported timing/calibration protocol')
    if [c['block'] for c in record['conditions']] != list(range(1, BLOCKS + 1)):
        raise ValueError('missing block conditions')
    samples = read_samples(directory / (prefix+'samples.csv.gz'))
    # Use the frozen run specification: later matrix changes cannot reinterpret evidence.
    summary = summarize(samples, record['specification'])
    return record, samples, summary


def prefill_profile_grid(spec):
    """Validate the fixed diagnostic shapes and an explicit bounded comparison."""
    from .attention_prefill_contract import VARIANTS
    variants = spec['variants']
    original = len(variants) == 2 and variants[0] == 0 and variants[1] in range(2,11)
    resources = (len(variants) in (2,3) and variants[0] == 8
                 and all(v >= 11 and v in VARIANTS for v in variants[1:]))
    if not (original or resources) or len(set(variants)) != len(variants):
        raise ValueError('invalid prefill profile variants')
    if [tuple(w) for w in spec['workloads']] != PREFILL_PROFILE_WORKLOADS:
        raise ValueError('invalid prefill profile grid')
    stages = {v: (['QK','softmax','PV'] if v == 0 else ['fused']) for v in variants}
    return stages, {(r,t,v) for r,t in spec['workloads'] for v in variants}


def load_mlp_profile(directory,prefix=''):
    directory=Path(directory)
    record=json.loads((directory/(prefix+'profiles.json')).read_text())
    path=directory/(prefix+'profile_samples.csv.gz')
    if record.get('schema')!=4 or record['samples_sha256']!=sha(path):
        raise ValueError('MLP profile sample hash/schema mismatch')
    spec=record['specification'];variants=spec['variants']
    rows=[w['rows'] for w in spec['workloads']]
    if (not variants or any(type(v)is not int or v not in mlp.VARIANTS for v in variants)
        or len(set(variants))!=len(variants) or not rows
        or any(type(r)is not int or r not in mlp.PROFILE_ROWS for r in rows)
        or len(set(rows))!=len(rows)):
        raise ValueError('invalid declared MLP profile grid')
    grid={(r,v) for r in rows for v in variants}
    if len(record['captures'])!=len(grid) or {(c['rows'],c['variant']) for c in record['captures']}!=grid:
        raise ValueError('missing or duplicate MLP profile capture')
    expected=set()
    for capture in record['captures']:
        r,v=capture['rows'],capture['variant'];identity=capture['capture']
        if identity['repository']!=record['common']['repository'] or identity['repository']['dirty']:
            raise ValueError('MLP profile source mismatch')
        if identity['runtime']['backend']!='metal' or not identity['runtime']['device'].startswith('Apple '):
            raise ValueError('MLP profile runtime mismatch')
        workload=identity['workload']
        mlp.configuration({**identity,**workload,'profile_warmup_iterations':workload['warmup_iterations']})
        if (identity['operation']!='mlp' or identity['implementation']!=f'mlp_{v}'
            or workload['profile_rows']!=r or workload['rows']!=r):
            raise ValueError('MLP profile shape or implementation mismatch')
        stages=mlp.stages(v)
        expected.update((r,v,j,stage) for j in range(workload['profile_iterations']) for stage in stages)
    observed=set();grouped=defaultdict(list);totals=defaultdict(float)
    with gzip.open(path,'rt',newline='') as stream:
        for row in csv.DictReader(stream):
            key=(int(row['rows']),int(row['variant']),int(row['iteration']),row['stage'])
            duration=int(row['duration_ns'])
            if key in observed or duration<=0:
                raise ValueError('invalid/duplicate MLP profile dispatch')
            observed.add(key);grouped[key[0],key[1],key[3]].append(duration/1000)
            totals[key[0],key[1]]+=duration/1000
    if observed!=expected:
        raise ValueError('incomplete MLP profile dispatch sequence')
    return [dict(rows=r,variant=v,stage=stage,count=len(values),
                 median_us=statistics.median(values),mean_us=statistics.mean(values),
                 minimum_us=min(values),maximum_us=max(values),
                 active_share_percent=100*sum(values)/totals[r,v])
            for (r,v,stage),values in grouped.items()]


def load_profile(directory, prefix=''):
    directory = Path(directory)
    directory = evidence_directory(directory)
    record = json.loads((directory / (prefix+'profiles.json')).read_text())
    path = directory / (prefix+'profile_samples.csv.gz')
    if record.get('schema') in (5,6,7):
        return load_decoder_profile(directory,prefix)
    if record.get('schema') == 4:
        return load_mlp_profile(directory,prefix)
    if record.get('schema') not in (1,2,3) or record['samples_sha256'] != sha(path):
        raise ValueError('profile sample hash/schema mismatch')
    sublayer = record['schema'] == 3
    prefill = record['schema'] in (2,3)
    if prefill:
        if sublayer:
            from .attention_sublayer_contract import profile_grid
            stages, grid = profile_grid(record['specification'])
        else:
            stages, grid = prefill_profile_grid(record['specification'])
    else:
        stages = {0: ['QK', 'softmax', 'PV'], 4: ['fused'], 9: ['decode', 'merge']}
        grid = {(0,0,v) for v in stages}
    actual = {(c.get('query_rows',0),c.get('rows',0),c['variant']) for c in record['captures']}
    if len(record['captures']) != len(grid) or actual != grid:
        raise ValueError('missing or duplicate profile capture')
    expected = set()
    for capture in record['captures']:
        variant = capture['variant']
        identity = capture['capture']
        if identity['repository'] != record['common']['repository'] or identity['repository']['dirty']:
            raise ValueError('profile source mismatch')
        if identity['runtime']['backend'] != 'metal' or not identity['runtime']['device'].startswith('Apple '):
            raise ValueError('profile runtime mismatch')
        r,t = capture.get('query_rows',0),capture.get('rows',0)
        if prefill:
            if sublayer:
                from .attention_sublayer_contract import configuration, OPERATION
            else:
                from .attention_prefill_contract import configuration, OPERATION
            workload = identity['workload']
            configuration({**identity,**workload,
                           'profile_warmup_iterations':workload['warmup_iterations']})
            if identity['operation'] != OPERATION or workload['rows'] != r:
                raise ValueError('prefill profile operation or rows mismatch')
        implementation = f'attention_sublayer_{variant}' if sublayer else f'gqa_prefill_{variant}'
        if prefill and (identity['implementation'] != implementation or
                        identity['workload']['profile_rows'] != r or identity['workload']['key_value_rows'] != t):
            raise ValueError('prefill profile shape or implementation mismatch')
        expected.update((r,t,variant, iteration, stage)
                        for iteration in range(identity['workload']['profile_iterations'])
                        for stage in stages[variant])
    observed, grouped = set(), defaultdict(list)
    with gzip.open(path, 'rt', newline='') as stream:
        for row in csv.DictReader(stream):
            key = (int(row.get('query_rows',0)),int(row.get('rows',0)),int(row['variant']), int(row['iteration']), row['stage'])
            duration = int(row['duration_ns'])
            if key in observed or duration <= 0:
                raise ValueError('invalid/duplicate profile dispatch')
            observed.add(key)
            grouped[(key[0],key[1],key[2],key[4])].append(duration / 1000)
    if observed != expected:
        raise ValueError('incomplete profile dispatch sequence')
    return [dict(**(dict(query_rows=r,rows=t) if prefill else {}),variant=variant, stage=stage, count=len(values),
                 median_us=statistics.median(values), minimum_us=min(values), maximum_us=max(values))
            for (r,t,variant,stage), values in grouped.items()]


# Frozen single-token decode screens: separate families against rowwise MLP.
for family, variants in [('gate_up',[0,8,9,10]), ('down',[0,11,12])]:
    STUDIES['mlp_decode_'+family] = {
        **STUDIES['mlp'], 'rows':[1], 'layers':[1,24], 'candidates':variants,
        'names':{v:mlp.NAMES[v] for v in variants}}


def select_mlp_decode(summary, variants):
    target = {(r['candidate'],r['layers']):r for r in summary if r['rows']==1}
    if set(target) != {(v,l) for v in variants for l in (1,24)}:
        raise ValueError('decode selection requires complete declared screen')
    eligible = [v for v in variants if v != 0 and all(target[v,l]['decision']=='faster' for l in (1,24))]
    return min(eligible,key=lambda v:(max(target[v,l]['ratio'] for l in (1,24)),v)) if eligible else 0


STUDIES['mlp_decode_final'] = {
    **STUDIES['mlp'], 'rows':[1], 'layers':[1,24], 'candidates':[0],
    'names':mlp.NAMES}


def mlp_decode_finalists(gate, down):
    if gate not in (0,8,9,10) or down not in (0,11,12):
        raise ValueError('invalid decode family finalists')
    return [0] + ([gate] if gate else []) + ([down] if down else []) + (
        [13+(gate-8)*2+(down-11)] if gate and down else [])


from . import decoder_layer_contract as decoder
STUDIES['decoder_layer'] = dict(operation=decoder.OPERATION,control=0,candidates=[0],
    names={0:'identical decoder baseline'},seed=4001,measurement='whole_decoder',opt_in=True,
    workloads=[dict(query_rows=r,rows=t) for r,t in decoder.WORKLOADS],
    arithmetic=decoder.ARITHMETIC,inputs=decoder.INPUTS,timing=decoder.TIMING,
    layout='Row major X/Y[R,896], cache[T,2,64], weights[out,in], intermediate width 4864.')

for _control in (0,3):
    STUDIES[f'decoder_policies_baseline_{_control}'] = {
        **STUDIES['decoder_layer'], 'control':_control, 'candidates':[_control,20],
        'layers':[1,24], 'names':{v:decoder.NAMES[v] for v in (_control,20)},
        'workloads':[dict(query_rows=r,rows=t) for r,t,v in decoder.policy_declaration()['workloads'] if v==_control]}
STUDIES['decoder_policies_self'] = {
    **STUDIES['decoder_layer'], 'control':20, 'candidates':[20], 'layers':[1,24],
    'names':{20:decoder.NAMES[20]},
    'workloads':[dict(query_rows=r,rows=t) for r,t,_ in decoder.policy_declaration()['workloads']]}




# Each new parameter choice stays in the existing measurement matrix.
for _round in decoder.policy_declaration().get('rounds',[]):
    for _screen in _round['screens']:
        STUDIES[_screen['name']] = {
            **STUDIES['decoder_layer'], 'control':_screen['control'],
            'candidates':_screen['candidates'], 'layers':_screen.get('layers',[1,24]),
            'names':{v:decoder.NAMES[v] for v in _screen['candidates']},
            'workloads':[dict(query_rows=r,rows=t) for r,t in _screen['workloads']]}


if 'final_confirmation' in decoder.policy_declaration():
    STUDIES.update(decoder.policy_confirmation_specs())


def load_decoder_profile(directory,prefix=''):
    directory=Path(directory)
    record=json.loads((directory/(prefix+'profiles.json')).read_text())
    path=directory/(prefix+'profile_samples.csv.gz')
    selected=record.get('schema') in (6,7)
    if record.get('schema') not in (5,6,7) or sha(path)!=record['samples_sha256']:
        raise ValueError('decoder profile evidence changed')
    if record['schema']==7:
        spec=record['specification']
        grid=set(decoder.policy_profile_grid(spec))
        source=record['common']['source_sha256']
        if source.get(decoder.POLICY_PATH)!=spec['policies_sha256']:
            raise ValueError('decoder profiles do not match their built policy declaration')
    elif selected:
        spec=record['specification']
        if hashlib.sha256((json.dumps(spec['selection'],indent=2)+'\n').encode()).hexdigest()!=spec['selection_sha256']:
            raise ValueError('decoder profile selection identity changed')
        grid=set(decoder.profile_selection(spec['selection']))
        if sorted(map(list,grid))!=sorted(record['specification']['captures']):
            raise ValueError('decoder selected profile grid changed')
    else:
        if record.get('specification')!={'workloads':[[r,t] for r,t,n in decoder.PROFILES],'variants':[0]}:
            raise ValueError('decoder profile specification changed')
        grid={(r,t,0) for r,t,n in decoder.PROFILES}
    captures=record['captures']
    if len(captures)!=len(grid) or {(c['query_rows'],c['rows'],c['variant']) for c in captures}!=grid:
        raise ValueError('decoder profile capture census changed')
    expected=set()
    for c in captures:
        r,t,v=c['query_rows'],c['rows'],c['variant'];identity=c['capture'];w=identity['workload']
        if identity['repository']!=record['common']['repository'] or identity['repository']['dirty']:
            raise ValueError('decoder profile source changed')
        if identity['operation']!='decoder_layer' or identity['runtime']['backend']!='metal' or not identity['runtime']['device'].startswith('Apple '):
            raise ValueError('decoder profile runtime changed')
        if identity['implementation']!=f'decoder_layer_{v}':raise ValueError('decoder profile variant changed')
        decoder.configuration({**identity,**w,'profile_warmup_iterations':w['warmup_iterations']})
        n=next(n for rr,tt,n in decoder.PROFILES if (rr,tt)==(r,t))
        if w['profile_rows']!=r or w['key_value_rows']!=t or w['profile_iterations']!=n or w['warmup_iterations']!=10:
            raise ValueError('decoder profile workload changed')
        expected.update((r,t,v,j,stage) for j in range(n) for stage in decoder.stages(v,r))
    observed=set();grouped=defaultdict(list);totals=defaultdict(float)
    with gzip.open(path,'rt',newline='') as stream:
        for row in csv.DictReader(stream):
            key=(int(row['query_rows']),int(row['rows']),int(row['variant']),int(row['iteration']),row['stage'])
            duration=int(row['duration_ns'])
            if int(row['end_ns'])<int(row['start_ns'])+duration:
                raise ValueError('decoder profile interval is invalid')
            if key in observed or duration<=0:
                raise ValueError('decoder duplicate or invalid dispatch')
            observed.add(key);grouped[key[0],key[1],key[2],key[4]].append(duration/1000)
            totals[key[0],key[1],key[2]]+=duration/1000
    if observed!=expected:raise ValueError('decoder incomplete profile sequence')
    return [dict(query_rows=r,rows=t,**(dict(variant=variant) if selected else {}),stage=s,count=len(v),median_us=statistics.median(v),
                 mean_us=statistics.mean(v),active_share_percent=100*sum(v)/totals[r,t,variant])
            for (r,t,variant,s),v in grouped.items()]


def load_decoder_windows(directory,prefix=''):
    """Enclose each complete capture; gaps include scheduling and preemption."""
    directory=Path(directory)
    load_decoder_profile(directory,prefix)
    record=json.loads((directory/(prefix+'profiles.json')).read_text())
    selected=record['schema'] in (6,7)
    grid=(decoder.policy_profile_grid(record['specification']) if record['schema']==7 else
          decoder.profile_selection(record['specification']['selection']) if selected else [(r,t,0) for r,t,_ in decoder.PROFILES])
    grouped=defaultdict(list)
    with gzip.open(directory/(prefix+'profile_samples.csv.gz'),'rt',newline='') as stream:
        for row in csv.DictReader(stream):
            grouped[int(row['query_rows']),int(row['rows']),int(row['variant'])].append(row)
    result=[]
    for r,t,v in grid:
        n=next(n for rr,tt,n in decoder.PROFILES if (r,t)==(rr,tt))
        rows=grouped[r,t,v]
        active=sum(int(row['duration_ns']) for row in rows)
        span=max(int(row['end_ns']) for row in rows)-min(int(row['start_ns']) for row in rows)
        if not 0<active<=span:
            raise ValueError('decoder active time exceeds its enclosing window')
        extra={}
        if selected:
            stages=decoder.stages(v,r)
            mlp_stages=set(stages[stages.index('MLP RMSNorm'):])
            extra=dict(variant=v,active_us_per_call=active/n/1000,
                gqa_share_percent=100*sum(int(row['duration_ns']) for row in rows if row['stage'].startswith('FP32 GQA'))/active,
                mlp_share_percent=100*sum(int(row['duration_ns']) for row in rows if row['stage'] in mlp_stages)/active)
        result.append(dict(query_rows=r,rows=t,**extra,iterations=n,dispatches=len(rows),
            active_us=active/1000,enclosing_us=span/1000,gap_us=(span-active)/1000,
            gap_share_percent=100*(span-active)/span))
    return result


def candidates_for(spec,workload,layers):
    if 'comparisons' not in spec:return spec['candidates']
    return [c['candidate'] for c in spec['comparisons']
            if c['query_rows']==workload['query_rows'] and c['rows']==workload['rows'] and c['layers']==layers]


def comparisons(spec):
    result=[(w,l,c) for w in workloads(spec) for l in spec.get('layers',(1,24))
            for c in candidates_for(spec,w,l)]
    if 'comparisons' in spec:
        actual=[dict(**w,layers=l,candidate=c) for w,l,c in result]
        if len(actual)!=len(spec['comparisons']) or any(actual.count(c)!=1 for c in actual):
            raise ValueError('duplicate or unknown comparison cell')
        for w in workloads(spec):
            for l in spec.get('layers',(1,24)):
                if spec['control'] not in candidates_for(spec,w,l):
                    raise ValueError('missing per-cell self-pair')
    return result


for _family,(_grid,_variants) in decoder.SCREEN_GRIDS.items():
    _base={**STUDIES['decoder_layer'], 'workloads':[dict(query_rows=r,rows=t) for r,t in _grid],
           'candidates':_variants,'names':{v:decoder.NAMES[v] for v in _variants}}
    STUDIES['decoder_selection_'+_family+'_screen']=_base
    STUDIES['decoder_selection_'+_family+'_confirmation']={**_base,'requires_selection':True}
STUDIES['decoder_selection_calibration']={**STUDIES['decoder_layer'],
    'workloads':[dict(query_rows=1,rows=t) for t in (256,4096)]}
STUDIES['decoder_selection_buffered']={**STUDIES['decoder_selection_calibration'],
    'layers':[1],'mode':'buffered','measurement':'whole_decoder_buffered',
    'timing':'Diagnostic only: 16 ordered hot decoder calls and one synchronization, divided by 16. Fixed suffix overwrite; setup excluded. Cannot promote raw hot performance.'}


def _decoder_ids(spec):
    return {spec['control']} | set(spec['candidates']) | {c['candidate'] for c in spec.get('comparisons', [])}


# Decoder studies whose arms include configurations the engine no longer has. Their
# retained runs replay from the specification frozen in each run.json; re-running
# them needs the commit recorded in that run (the configurations exist through edb610a).
REPLAY_ONLY = frozenset(name for name, spec in STUDIES.items() if spec.get('operation') == decoder.OPERATION
                        and not _decoder_ids(spec) <= decoder.RUNNABLE_POLICY_VARIANTS)
