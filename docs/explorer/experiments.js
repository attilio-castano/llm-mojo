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
