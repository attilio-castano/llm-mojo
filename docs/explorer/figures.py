"""Select observations for The twelfth token. Never invoke a model or read local weights."""
from collections import Counter
from fractions import Fraction
import json
from statistics import mean, median, quantiles


def require(ok, message):
    if not ok:
        raise ValueError(message)


def generations(generation, diagnostics, generation_hash, decode):
    """Compare only calls that select a generated token, including the end of prefill."""
    cases = diagnostics['specification']['cases']
    runs = generation['records']
    require(len(runs) == len(cases) == 6
            and diagnostics['specification']['history_source_sha256'] == generation_hash,
            'diagnostics belong to a different generation')
    source = generation['build']['source']['repository']
    require(not source['dirty'] and source['commit'] == '3834fd8205d7d5cd606c362e397afc60e5ad9c7c'
            and generation['policy'] == 'fast', 'recorded prompt source or policy changed')
    decisions = []
    for run, case in zip(runs, cases):
        prompt = run['prompt_ids']
        device = [e['value'] for e in run['events'] if e['event'] == 'device']
        require(device == ['Apple M4 Pro/metal'] and run['unobserved_output_exact'],
                'generation device or observer check changed')
        require(case['ids'] == prompt + run['tokens'][:-1], 'diagnostic history changed')
        rows = sorted((x for x in diagnostics['diagnostics']
                       if x['case'] == case['name'] and x['mode'] == 'scheduled'
                       and x['stage'] == 'logits' and x['comparison'] == 'hf_same_history'
                       and x['start'] + x['rows'] >= len(prompt)), key=lambda x: x['call'])
        require([x['start'] + x['rows'] - len(prompt) for x in rows] == list(range(32))
                and [x['token'] for x in rows] == run['tokens'], 'prediction endpoints disagree')
        decisions.append([dict(id=x['token'], reference=x['reference_token'],
                               margin=x['reference_margin'], error=x['max_abs']) for x in rows])
        require(not any(x['exact'] for x in rows), 'score equality count changed')
    counts = Counter()
    for series in decisions:
        for x in series:
            if x['margin'] > 2 * x['error']:
                require(x['id'] == x['reference'], 'inconsistent winner bound')
                counts['bound'] += 1
            else:
                counts['match' if x['id'] == x['reference'] else 'changed'] += 1
    require(counts == dict(bound=154, match=37, changed=1), 'margin census changed')
    a, b = runs[:2]
    require(a['prompt_ids'] == b['prompt_ids'] == [785, 6722, 315, 9625, 374]
            and [a['chunk_rows'], b['chunk_rows']] == [0, 4]
            and [i for i, (x, y) in enumerate(zip(a['tokens'], b['tokens'])) if x != y] == [11],
            'opening comparison changed')
    calls = [[(int(e['index']), int(e['value'])) for e in r['events'] if e['event'] == 'configuration']
             for r in (a, b)]
    require(calls == [[(0, 0)], [(0, 0), (4, 0)]], 'prompt configuration changed')
    for whole, split in zip(runs[::2], runs[1::2]):
        require((whole['chunk_rows'], split['chunk_rows']) == (0, 4)
                and whole['prompt'] == split['prompt'] and whole['prompt_ids'] == split['prompt_ids'],
                'generation pair has different prompts or schedules')
    texts = [decode(r['tokens']) for r in runs]
    require([''.join(t) for t in texts] == [r['text'] for r in runs], 'recorded text mismatch')
    return dict(prompt=decode(a['prompt_ids']), ids=a['prompt_ids'], replies=texts,
                decisions=decisions, counts=counts, prompts=[r['prompt'] for r in runs[::2]])


def projections(archive, decode):
    diag = archive['diagnostics']
    require(archive['timing']['build']['source']['repository']['commit'] ==
            '3185eea5cf08ec4d6a13a9b5694567ccdab31f5f', 'projection source changed')
    ids = []
    for arm, expected in [('5', (56, 186)), ('8', (57, 185))]:
        choices = diag['hf'][arm]['choices']
        # history-1 = prompt 0, chunk size 4. Its one-row prefill tail is call 1.
        rows = [x for x in choices if x['source'] == 'history' and x['case'] == 'history-1']
        require([x['call'] for x in rows] == list(range(1, 33))
                and Counter(x['source'] for x in choices) == {'decode': 57, 'history': 187}
                and Counter(x['source'] for x in choices if x['token'] == x['reference_token'])
                == {'decode': expected[0], 'history': expected[1]}, 'projection comparison changed')
        ids.append([x['token'] for x in rows])
    replies = [decode(tokens) for tokens in ids]
    require(replies[0][:8] == replies[1][:8] and
            [t[8] for t in replies] == [' Europe', ' the'], 'unexpected ninth token')
    calls = diag['decode_comparison']['calls']
    return dict(replies=replies, ids=ids, fixed=[
        dict(call=x['call'], differing=round(x['logits']['differing'] * 151936),
             before=x['reference_token'], after=x['candidate_token']) for x in calls])


def prompt_replay(replay, original, order, tokenizer, decode):
    """Compare schedules within each build, then compare the actual IDs across studies."""
    model = replay['model']
    require(model['revision'] == tokenizer['modelRevision']
            and model['tokenizer_sha256'] == tokenizer['sourceSha256']
            and model['tokenizer_tables_sha256'] == original['tokenizer_sha256']
            and replay['prompt_ids'] == original['records'][0]['prompt_ids']
            and replay['prompt'] == original['records'][0]['prompt']
            and replay['mode'] == original['policy'], 'different replay prompt, tokenizer or mode')
    whole, split = replay['records']
    replies = []
    for run, cap, calls in [(whole, 0, [(0, 0)]), (split, 4, [(0, 0), (4, 26)])]:
        require(run['device'] == 'Apple M4 Pro/metal' and run['unobserved_output_exact']
                and run['chunk_rows'] == cap and run['decode_configuration'] == 26
                and [(c['offset'], c['configuration']) for c in run['prefill']] == calls
                and run['decode_calls'] == 31 and run['cached_positions'] == 36
                and run['finish'] == 'limit' and len(run['tokens']) == 32,
                'prompt replay route or output check changed')
        pieces = decode(run['tokens'])
        require(''.join(pieces) == run['text'], 'prompt replay text mismatch')
        replies.append(pieces)
    require(whole['tokens'] == original['records'][0]['tokens']
            and split['tokens'] == order['ids'][1], 'prompt replay does not match earlier token IDs')
    changed = [i for i, (a, b) in enumerate(zip(whole['tokens'], split['tokens'])) if a != b]
    require(changed == list(range(8, 32)), 'later prompt schedules no longer diverge at nine')
    return dict(replies=replies)


def arithmetic(geometry, rounding):
    probes = {k: {} for k in (2, 6, 7)}
    for row in geometry:
        if row['length'] == '15':
            probes[int(row['keys'])][int(row['query_rows'])] = dict(
                rows=json.loads(row['different_rows']), delta=float(row['all_rows_max_abs']))
    require(all(set(v) == set(range(1, 9)) for v in probes.values()), 'incomplete dispatch grid')
    sums = []
    for r in rounding:
        exact = Fraction(int(r['exact_numerator']), int(r['exact_denominator']))
        native, hf = Fraction(r['native']), Fraction(r['upstream'])
        nearer = 'native' if abs(exact - native) < abs(exact - hf) else 'upstream'
        require(nearer == r['closer_to_exact'], 'rounding diagnosis changed')
        sums.append(dict(layer=int(r['layer']), stage=r['stage'], index=int(r['coordinate']),
                         exact=r['exact_sum'], native=r['native'], hf=r['upstream'],
                         midpoint=float((native + hf) / 2), nearer=nearer))
    return dict(probes=probes, sums=sums)


def policies(rows):
    """Use the published paired ratios, distinct from ratios of the displayed times."""
    hot = [dict(rows=int(r['query_rows']), total=int(r['rows']), fast=float(r['control_us']),
                deterministic=float(r['candidate_us']), ratio=float(r['ratio']), result=r['decision'])
           for r in rows if r['layers'] == '1' and (r['query_rows'] == r['rows'] or r['query_rows'] == '1')]
    require([(r['rows'], r['total']) for r in hot] ==
            [(16, 16), (256, 256), (4096, 4096), (1, 256), (1, 4096)], 'unexpected layer workloads')
    return hot


def paired_blocks(selected, sample_count):
    """Per-arm block medians in ms and ratios paired by block number."""
    arms = sorted({s['arm'] for s in selected})
    require(len(arms) == 2, 'paired timing requires two arms')
    blocks = sorted({s['block'] for s in selected})
    require(blocks == [0, 1, 2, 3], 'timing block missing')
    values = []
    for arm in arms:
        medians = []
        for block in blocks:
            group = [s for s in selected if s['arm'] == arm and s['block'] == block]
            require(sorted(s['sample'] for s in group) == list(range(sample_count)),
                    'timing sample missing')
            medians.append(median(s['elapsed_ns'] for s in group) / 1e6)
        values.append(medians)
    ratios = [b/a for a, b in zip(*values)]
    return dict(arms=arms, ratios=ratios, control_block_ms=values[0], candidate_block_ms=values[1],
                median_reduction=1-median(ratios))


def latency_pair(samples, count):
    result = paired_blocks(samples, count)
    return dict(control=median(result['control_block_ms']), candidate=median(result['candidate_block_ms']),
                ratio=median(result['ratios']))


def advancing(archive):
    timing = archive['timing']
    result = []
    for prefix in (64, 1024, 3968):
        subset = [s for s in timing['samples'] if s['mode'] == 'advance' and s['prefix'] == prefix
                  and s['comparison'] == 1]
        require(all(not s['marks'] for s in subset), 'observed samples in advancing comparison')
        pair = latency_pair(subset, 64)
        published = next(s for s in timing['summary'] if s['mode'] == 'advance' and s['prefix'] == prefix)
        require(abs(1 - pair['ratio'] - published['median_reduction']) < 1e-11,
                'advancing-token reduction changed')
        result.append(dict(prefix=prefix, **pair))
    return result


def paging(original, loop):
    """For each layout compare with that build's own large-block control."""
    def measurements(section, size, context):
        return latency_pair([s for s in section['samples'] if s['sequences'] == 64
                             and s['context'] == context and s['comparison'] == {32: 1, 64: 3, 128: 5}[size]], 10)
    result = {}
    for context in (64, 1024, 3968):
        result[context] = {size: [measurements(run['timing'], size, context) for run in (original, loop)]
                           for size in (32, 64, 128)}
        result[context][32].append(measurements(loop['confirmation'], 32, context))
    return result


def profiles(accepted, rejected):
    """Compute command count and active durations from the separate 1,024-token traces."""
    def profile(capture, aggregate):
        steps = [[] for _ in range(8)]
        for x in capture['samples']:
            if x['kind'] == 'compute':
                steps[x['iteration']].append(x)
        count = capture['provenance']['dispatches_per_iteration']
        require(capture['prefix'] == 1024 and all(len(s) == count for s in steps),
                'unexpected profile dimensions')
        def duration(s, projections=False):
            return sum(x['duration_ns'] for x in s
                       if not projections or x['stage'].endswith(' projection'))
        return dict(commands=count, active=aggregate(duration(s) for s in steps) / 1e6,
                    projections=aggregate(duration(s, True) for s in steps) / 1e6,
                    stages=[x['stage'] for x in steps[0]])
    return dict(fusion=[profile(c, mean) for c in accepted['captures']],
                widths=[profile(c, median) for c in rejected['captures'][:2]])


def measures(archive, matches, blocks):
    cell_id = f'prefix-1024-reuse-{matches}-blocks-{blocks}'
    cell = next(c for c in archive['cells'] if c['cell_id'] == cell_id)
    histories = set()
    for run in cell['runs']:
        if run['calibration']:
            continue
        parsed = run['parsed']
        phase = parsed['phases']['measure']
        events = [e for e in phase['events'] if e['kind'] == 'token']
        requests = [[e for e in events if e['request_id'] == n] for n in range(8)]
        require(parsed['device'] == 'Apple M4 Pro/metal' and len(events) == 128
                and all(len(series) == 16 for series in requests), 'invalid serving recording')
        histories.add(tuple(tuple(e['token_id'] for e in series) for series in requests))
        reused = sum(hit['cached_tokens'] for hit in phase['hits'])
        rows = sum(step['total_tokens'] for step in phase['steps'])
        require(len(histories) == 1 and reused == (matches * 1024 if run['cache'] == 'enabled' else 0)
                and rows + reused == 8824, 'different histories or work in paired comparison')
        yield run, phase, requests


def reuse(archive):
    results = {}
    for matches in (0, 4, 8):
        times = {}
        for run, phase, _ in measures(archive, matches, 384):
            span = run['parsed']['phase_times']
            times[run['block'], run['cache']] = (phase['drained']['elapsed_ns'],
                                                  span['measure']['end_ns'] - span['seed']['begin_ns'])
        results[matches] = [median(times[i, 'enabled'][k] / times[i, 'disabled'][k]
                                   for i in range(4)) for k in (0, 1)]
    return results


def scheduling(archive):
    results = {}
    for matches in (4, 8):
        groups = {0: {}, 16: {}, 32: {}}
        for run, phase, requests in measures(archive, matches, 40):
            steps = {s['step_id']: s for s in phase['steps']}
            gaps = []
            interruptions = []
            for series in requests:
                for a, b in zip(series, series[1:]):
                    gaps.append((b['emitted_ns'] - a['emitted_ns']) / 1e6)
                    interruptions.append(steps[b['step_id']]['prefill_tokens'] > 0)
            groups[run['active_prefill_cap']][run['block']] = dict(
                timing=[[round(e['emitted_ns'] / 1e6, 4) for e in series] for series in requests],
                ordered=sorted(zip(gaps, interruptions)),
                mixed=sum(interruptions), steps=len(steps), over50=sum(x > 50 for x in gaps),
                p95=quantiles(gaps, n=100, method='inclusive')[94], worst=max(gaps),
                completion=phase['drained']['elapsed_ns'] / 1e6)
        results[matches] = {}
        for cap, runs in groups.items():
            require(set(runs) == set(range(4)), 'incomplete scheduler comparison')
            stats = {k: median(r[k] for r in runs.values()) for k in runs[0]
                     if k not in ('timing', 'ordered')}
            first = runs[0]
            require(len(first['ordered']) == 120 and first['worst'] <= 60,
                    'unexpected gap count or waits outside the figure scale')
            results[matches][cap] = dict(stats, timing=first['timing'], ordered=first['ordered'])
    return results


def derive(manifest, load, accepted, rejected):
    def decode(ids):
        return [bytes.fromhex(manifest['tokenizer']['pieces'][str(i)]).decode() for i in ids]
    # Load the larger serving archives separately. Only the figures travel to the browser.
    history_source = manifest['assets']['generation']['uncompressedSha256']
    original = load('generation')
    histories = generations(original, load('history'), history_source, decode)
    order = projections(load('reordered'), decode)
    replay = prompt_replay(load('promptReplay'), original, order, manifest['tokenizer'], decode)
    return dict(generations=histories, order=order, replay=replay,
                arithmetic=arithmetic(load('geometry'), load('rounding')),
                policies=policies(load('policies')), advancing=advancing(load('advancing')),
                paging=paging(load('paged'), load('loop')),
                profile=profiles(accepted, rejected), reuse=reuse(load('prefix')),
                schedule=scheduling(load('caps')))
