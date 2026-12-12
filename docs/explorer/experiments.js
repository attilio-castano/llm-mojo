// Both bars share zero and the larger value. Ratios come from paired blocks.
  function bars(id, a, b, labels, digits = 3) {
    const max = Math.max(a, b);
    $(id).innerHTML = [a,b].map((value, i) => `
      <div class="bar-line">
        <span>${labels[i]}</span>
        <div aria-hidden="true"><i style="width:${100 * value / max}%"></i></div>
        <b>${value.toFixed(digits)} ms</b>
      </div>`).join('');
  }
  // Most experiments have two controls feeding a single observation.
  function pair(first, x, second, y, update) {
    choose(first, x, value => { x = value; update(x,y); });
    choose(second, y, value => { y = value; update(x,y); });
  }

  let keys = 2;
  function compareQueries(n) {
    const rows = F.arithmetic.probes[keys];
    const current = rows[n];
    $('query-number').value = n;
    $('probe-matrix').innerHTML = Object.entries(rows).map(([size, probe]) => {
      const cells = Array.from({length:+size}, (_, i) =>
        `<i class="${probe.rows.includes(i) ? 'changed' : 'match'}">${i + 1}</i>`);
      return `<div class="${+size === n ? 'current' : ''}"><span>${size} ×</span>${cells.join('')}</div>`;
    }).join('');
    const work = n * 64 * keys;
    const changed = current.rows.map(i => i+1).join(', ');
    const result = !changed ? 'All scores agree.' :
      (current.rows.length === 1 ? `Row ${changed} differs.` : `Rows ${changed} differ.`)
      + ` Largest change = ${current.delta.toExponential(3)}.`;
    $('probe-result').textContent = `${n} × 64 × ${keys} = ${number(work)} products per head. ${result}`;
  }
  choose('probe-keys', keys, value => { keys = value; compareQueries(+$('query-count').value); });
  slide('query-count', compareQueries);
  choose('sum-index', 0, i => {
    const r = F.arithmetic.sums[i];
    const stages = {B_mlp:'MLP down', K_raw:'Key', Q_raw:'Query', V_raw:'Value', G:'Gate'};
    $('sum-location').textContent = `Layer ${r.layer} · ${stages[r.stage]} projection · Coordinate ${r.index}`;
    $('sum-exact').textContent = r.exact;
    $('sum-middle').textContent = r.midpoint;
    $('sum-mojo').textContent = r.native;
    $('sum-hf').textContent = r.hf;
    const distance = Number(r.exact) - r.midpoint;
    const closer = r.nearer === 'native' ? 'Mojo' : 'The reference';
    $('sum-result').textContent = `The sum lies about ${Math.abs(distance).toExponential(2)} ${distance < 0 ? 'below' : 'above'} the midpoint. ${closer} is closer.`;
  });
  choose('layer-options', 1, i => {
    const r = F.policies[i];
    bars('layer-latency', r.fast/1000, r.deterministic/1000, ['Fast','Deterministic']);
    $('layer-result').textContent = r.rows === 1
      ? `One new row, ${number(r.total)} total positions. The cost difference was inconclusive.`
      : `With ${number(r.rows)} new rows the deterministic policy took ${r.ratio.toFixed(2)}× as long as Fast.`;
  });

  let tree = 2;
  function comparePlans(last) {
    const plans = ['sequential_plan', 'balanced_plan', 'repeated_permuted_plan', 'invalid_plan'];
    const routes = ['sequential', 'balanced', 'reordered-repeated', 'missing-input'];
    const plan = DATA.proof.plans.find(p => p.id === plans[tree]);
    const scores = [1,4,2,8,3,6,8,last];
    const winners = [], steps = [];
    function winner(a, b) {
      if (a === null) return b;
      if (b === null) return a;
      if (scores[a] === scores[b]) return Math.min(a,b);
      return scores[a] > scores[b] ? a : b;
    }
    for (const node of plan.nodes) {
      if (node.kind === 'merge') {
        const a = winners[node.left], b = winners[node.right];
        winners[node.id] = winner(a,b);
        steps.push(`<span>${a ?? '∅'}, ${b ?? '∅'} → <b>${winners[node.id]}</b></span>`);
      } else winners[node.id] = node.kind === 'empty' ? null : node.input;
    }
    $('comparison-steps').innerHTML = steps.join('');
    const full = scores.indexOf(Math.max(...scores));
    const root = winners[plan.root];
    $('last-number').value = last;
    $('score-candidates').innerHTML = scores.map((score, i) =>
      `<div class="${plan.missing.includes(i) ? 'omitted' : i === root ? 'wins' : ''}">
        <b>${score}</b><i style="height:${score*10}px"></i><span>ID ${i}</span>
      </div>`
    ).join('');
    const verdict = plan.accepted ? `All inputs covered. ID ${root} wins.` :
      `Rejected. Ignoring ID 7 would yield ID ${root}. ${root === full ? 'It happens to agree here.' : 'The real winner is ID ' + full + '.'}`;
    $('tree-result').textContent = verdict + (full === 3 ? ' The smaller ID breaks the tie at 8.' : '');
    $('inspect-plan').href = `#view=contract&plan=${routes[tree]}&scenario=tie&component=selection`;
  }
  choose('tree-options', tree, i => { tree = i; comparePlans(+$('last-score').value); });
  slide('last-score', comparePlans);

  choose('launch-options', 3, i => {
    const [control] = F.profile.fusion;
    const candidate = F.profile.fusion[i];
    const pair = DATA.studies.accepted.variants[i-1][1];
    $('launch-grid').innerHTML = commands(control, 'Before') + commands(candidate, 'After');
    const changes = ['', '− 48', '− 23 + 2', '− 48 − 23 + 2'];
    $('launch-count').textContent = `${control.commands} ${changes[i]} = ${candidate.commands} commands`;
    bars('active-bars', control.active, candidate.active, ['Before', 'After']);
    bars('latency-bars', pair.controlMs, pair.candidateMs, ['Before', 'After']);
    $('launch-effect').textContent = `Complete-token latency fell by ${pair.reductionPct.toFixed(2)}% at 1,024 cached tokens.`;
  });
  choose('history-options', 1, i => {
    const screen = DATA.studies.rejected.rows[0].cells[i];
    const followup = F.advancing[i];
    const labels = ['Original', 'Fixed width'];
    bars('width-bars', screen.controlMs, screen.candidateMs, labels);
    $('width-ratios').innerHTML = screen.pairedRatios.map((ratio, block) =>
      `<span>Block ${block+1}<b>${ratio < 1 ? '+' : ''}${((1-ratio)*100).toFixed(2)}%</b></span>`
    ).join('');
    $('width-result').textContent = `The paired reduction was ${screen.reductionPct.toFixed(2)}%. The required reduction was ${screen.requiredPct.toFixed(2)}%.`;
    bars('advance-bars', followup.control, followup.candidate, labels);
    $('advance-result').textContent = `With a growing history the reduction was ${((1-followup.ratio)*100).toFixed(2)}%.`;
  });

  // Capacity and address translation are illustrations. The two timings below
  // use separate recorded studies, each paired against its own control.
  slide('positions', n => {
    const kib = 12 * n;
    $('position-count').value = number(n);
    $('kv-size').textContent = kib % 1024 ? number(kib) + ' KiB' : kib/1024 + ' MiB';
    $('kv-blocks').textContent = Math.ceil(n / 32);
    $('kv-slack').textContent = (32 - n % 32) % 32;
    $('storage').innerHTML = Array.from({length:128}, (_, i) => {
      const filled = Math.max(0, Math.min(1, n / 32 - i));
      return `<i style="--full:${100 * filled}%"></i>`;
    }).join('');
  });
  let scattered = 0;
  function showAddress(n) {
    const table = scattered ? [2,0,3,1] : [0,1,2,3];
    const block = Math.floor((n-1)/32);
    const letter = i => 'ABCD'[i];
    $('address-number').value = n;
    $('logical-order').innerHTML = table.map((slot, i) =>
      `<span class="${block === i ? 'located' : ''}">${letter(i)}<small>${32*i+1}–${32*i+32}</small></span>`
    ).join('');
    $('physical-order').innerHTML = table.map((_, slot) =>
      `<span class="${table[block] === slot ? 'located' : ''}">${letter(table.indexOf(slot))}<small>Block ${slot}</small></span>`
    ).join('');
    $('address-lines').innerHTML = table.map((slot,i) => {
      const x = 50 + i * 100, y = 50 + slot * 100;
      return `<path class="${i === block ? 'located' : ''}" d="M${x} 0 C${x} 40 ${y} 40 ${y} 80"/>`;
    }).join('');
    $('address-result').textContent = `Token ${n} is in ${letter(block)}. Read physical block ${table[block]}, offset ${(n-1)%32}.`;
  }
  choose('mapping-options', scattered, value => { scattered = value; showAddress(+$('address').value); });
  slide('address', showAddress);
  pair('block-sizes', 32, 'block-context', 3968, (size, length) => {
    const [old, revised, confirmation] = F.paging[length][size];
    const labels = ['One block', size + ' slots'];
    bars('block-old', old.control, old.candidate, labels, 2);
    bars('block-new', revised.control, revised.candidate, labels, 2);
    const confirmed = confirmation ? ` Fresh confirmation for 32 slots gave ${confirmation.ratio.toFixed(3)}×.` : '';
    $('block-result').textContent = `Small blocks took ${old.ratio.toFixed(3)}× the control time in the first screen and ${revised.ratio.toFixed(3)}× in the rerun.` + confirmed;
  });
  choose('matching', 8, matches => {
    const [batch, episode] = F.reuse[matches];
    $('shared-readers').innerHTML = Array.from({length:8}, (_, i) =>
      `<div><span>${'ABCDEFGH'[i]}</span><i class="${i < matches ? 'shared-sample' : 'bound'}"></i><i class="bound"></i></div>`
    ).join('');
    $('saved-rows').textContent = number(1024 * matches);
    $('new-rows').textContent = number(8 * (1024 + 64 + 15) - 1024 * matches);
    const pct = n => (100 * n).toFixed(1) + '%';
    $('reused-time').textContent = `The batch took ${pct(batch)} of the time with reuse disabled. Including setup and handoff, the episode took ${pct(episode)}.`
      + (matches ? '' : ' Both differences were inconclusive.');
  });

  // The reference batch has its own trace and pool, separate from the cap study.
  const batch = DATA.serving;
  function showBatch(n) {
    const step = batch.steps[n - 1];
    $('batch-step').value = n;
    $('batch-position').value = n + ' / ' + batch.steps.length;
    $('batch-prev').disabled = n === 1;
    $('batch-next').disabled = n === batch.steps.length;
    $('batch-decode').style.width = 100 * step.decode_seqs / batch.tokenBudget + '%';
    $('batch-prefill').style.width = 100 * step.prefill_tokens / batch.tokenBudget + '%';
    $('decode-count').textContent = step.decode_seqs + ' decode';
    $('prefill-count').textContent = step.prefill_tokens + ' prefill';
    $('unused-count').textContent = (batch.tokenBudget - step.total_tokens) + ' unused';
    const emitted = batch.events.filter(e => e.kind === 'token' && e.step_id <= step.step_id);
    const active = [];
    $('batch-lanes').innerHTML = batch.requests.map((request, i) => {
      const label = 'ABCDEFGH'[i];
      const tokens = emitted.filter(e => e.request_id === request.request_id);
      if (tokens.some(e => e.step_id === step.step_id)) active.push(label);
      const squares = Array.from({length:request.max_new_tokens}, (_, j) =>
        !tokens[j] ? '<i></i>' : tokens[j].step_id === step.step_id ? '<i class="now"></i>' : '<i class="past"></i>');
      return `<div><span>${label}</span><div aria-hidden="true">${squares.join('')}</div><span>${tokens.length} / ${request.max_new_tokens}</span></div>`;
    }).join('');
    const recipients = active.length === batch.requests.length ? 'All eight' : active.join(', ');
    $('batch-summary').textContent = `${recipients} ${active.length === 1 ? 'gets' : 'get'} a token. ${step.blocks_free} of ${batch.blocks} cache blocks free.`;
    $('batch-record').textContent = `Step ID ${step.step_id} (counting from zero) · ${step.total_tokens} rows · ${step.admitted} admitted · ${step.waiting} waiting · ${step.finished} finished · ${step.preempted} preempted · ${(step.execute_ns / 1e6).toFixed(3)} ms executing`;
  }
  slide('batch-step', showBatch);
  $('batch-prev').onclick = () => showBatch(+$('batch-step').value - 1);
  $('batch-next').onclick = () => showBatch(+$('batch-step').value + 1);
  for (const button of $('batch-replay').querySelectorAll('button[value]')) {
    button.onclick = () => showBatch(+button.value);
  }

  choose('reader-count', 2, count => {
    const privateBlocks = count * 3;
    const required = 32 + privateBlocks;
    $('pool').innerHTML = Array.from({length: Math.max(40, required)}, (_, i) => {
      const kind = i < 32 ? 'shared-sample' : i >= 40 ? 'changed' : i < required ? 'bound' : 'match';
      const owner = i >= 32 && i < required ? 'ABC'[Math.floor((i - 32) / 3)] : '';
      return `<i class="${kind}">${owner}</i>`;
    }).join('');
    const summary = ['','Five blocks remain.','Two blocks remain. A third reader would need three.',
                     'One block short. The third reader must wait.'];
    $('pool-result').textContent = `32 + ${count} × 3 = ${required} blocks. ${summary[count]}`;
  });

  pair('stream-cap', 0, 'stream-window', 1200, (cap, end) => {
    const times = F.schedule[8][cap].timing;
    const labels = Array.from('ABCDEFGH');
    const visible = end === 200 ? 2 : 8;
    $('streams').classList.toggle('compressed', end === 1200);
    tracks('streams', times.slice(0,visible), labels, end);
    const a = times[0][1].toFixed(1), b = times[1][0].toFixed(1);
    $('stream-result').textContent = `A’s second token arrived at ${a} ms. B’s first arrived at ${b} ms.`;
    $('emissions').innerHTML = times.map((row,i) =>
      `<p><b>${labels[i]}</b> ${row.map(t => t.toFixed(2)).join(' · ')} ms</p>`).join('');
  });
  choose('gap-matches', 8, matches => {
    const caps = [0,32,16];
    const label = cap => cap ? 'Cap ' + cap : 'No cap';
    const group = F.schedule[matches];
    $('gap-plots').innerHTML = caps.map(cap => {
      const ordered = group[cap].ordered;
      // Inclusive p95 is at zero-based index .95 × 119 = 113.05.
      const p95 = .95 * ordered[113][0] + .05 * ordered[114][0];
      const bars = ordered.slice(-30).map(([ms,mixed],i) =>
        `<i class="${mixed ? 'mixed' : 'bound'}" style="height:${ms/60*100}%" title="Gap ${i+91} · ${ms.toFixed(2)} ms"></i>`
      ).join('');
      return `<div class="gap-plot">
        <div><b>${label(cap)}</b><span>p95 · ${p95.toFixed(2)} ms</span></div>
        <div aria-hidden="true">${bars}</div>
      </div>`;
    }).join('');
    const table = caps.map(cap => {
      const s = group[cap];
      return `<tr><th scope="row">${label(cap)}</th><td>${s.mixed}</td><td>${s.p95.toFixed(2)}</td>
        <td>${s.worst.toFixed(2)}</td><td>${s.completion.toFixed(0)}</td></tr>`;
    }).join('');
    $('percentile-table').innerHTML = `<table><caption>Four-run medians</caption>
      <thead><tr><th scope="col">Policy</th><th scope="col">Mixed gaps</th><th scope="col">p95</th>
      <th scope="col">Worst</th><th scope="col">Finish</th></tr></thead><tbody>${table}</tbody></table>`;
    $('gap-result').textContent = matches === 8
      ? 'With eight matches, p95 and the worst gap fall together.'
      : 'With four matches, the worst gap falls but p95 goes up.';
  });
