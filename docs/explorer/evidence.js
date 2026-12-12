function outcome(row) {
    if (row.margin > 2 * row.error) return 'bound';
    return row.id === row.reference ? 'match' : 'changed';
  }
  let selectedRow = 0;
  const censusRows = generations.decisions.map((series, r) => {
    const group = document.createElement('div');
    const prompt = ['France', 'Bicycle', 'Coffee'][Math.floor(r/2)];
    const label = prompt + (r % 2 ? ' · ≤4' : ' · All');
    const pick = document.createElement('button');
    pick.textContent = label;
    pick.setAttribute('aria-label', prompt + (r % 2 ? ', chunks of up to four' : ', whole prompt'));
    group.append(pick);
    const strip = document.createElement('div');
    strip.setAttribute('aria-hidden', 'true');
    for (const [i, row] of series.entries()) {
      const cell = document.createElement('i');
      cell.className = outcome(row);
      cell.title = `${label} · ${i+1} · ${cell.className}`;
      // Every square is also reachable via the labelled row buttons and slider.
      cell.onclick = () => inspect(r, i+1);
      strip.append(cell);
    }
    group.append(strip);
    pick.onclick = () => inspect(r, +$('decision-token').value);
    $('decisions').append(group);
    return {pick, strip};
  });
  function inspect(r, position) {
    selectedRow = r;
    $('decision-token').value = position;
    $('decision-number').value = position;
    const row = generations.decisions[r][position - 1];
    censusRows.forEach(({pick, strip}, i) => {
      pick.setAttribute('aria-pressed', String(r === i));
      Array.from(strip.children).forEach((el, j) => el.classList.toggle('selected', r === i && j === position - 1));
    });
    const mode = r % 2 ? 'Up to four per call' : 'Whole prompt';
    $('decision-case').textContent = `“${generations.prompts[Math.floor(r/2)]}” · ${mode} · Token ${position}`;
    const tokens = generations.replies[r];
    const piece = tokens[position - 1].trimStart();
    $('decision-token').setAttribute('aria-valuetext', `Token ${position} of 32, “${piece}”`);
    phrase('decision-reply', tokens, position, position - 1, outcome(row) === 'changed');
    const rest = document.createElement('span');
    rest.textContent = tokens.slice(position).join('');
    $('decision-reply').append(rest);
    $('decision-lead').textContent = row.margin;
    $('decision-limit').textContent = 2 * row.error;
    $('decision-ref').textContent = row.reference;
    $('decision-id').textContent = row.id;
    $('decision-status').textContent = {
      bound: 'Same winner. Even the worst permitted movement leaves a positive lead.',
      match: 'Same winner in this run. The bound alone cannot guarantee it.',
      changed: 'Different winner. The reference scores tied. ID 2086 is “second” and 4843 is “third.”',
    }[outcome(row)];
  }
  slide('decision-token', n => inspect(selectedRow, n));
  $('fixed-bars').innerHTML = F.order.fixed.map(x =>
    `<i style="height:${x.differing/151936*100}%" class="${x.before === x.after ? '' : 'changed'}" title="Call ${x.call} · ${number(x.differing)} scores"></i>`
  ).join('');
  slide('fixed-call', n => {
    $('fixed-number').value = n;
    const {differing, before, after} = F.order.fixed[n - 1];
    for (const [i, bar] of Array.from($('fixed-bars').children).entries()) bar.classList.toggle('selected', i === n - 1);
    const winner = before === after ? `both chose ID ${before}` : `the winning ID changed from ${before} to ${after}`;
    $('fixed-result').textContent = `At call ${n}, ${number(differing)} scores differed and ${winner}.`;
  });

  choose('rerun-options', 1, later => {
    const pair = later ? F.replay.replies : generations.replies.slice(0, 2);
    const first = pair[0].findIndex((piece, i) => piece !== pair[1][i]);
    for (const [i, tokens] of pair.entries()) {
      const stop = tokens.indexOf('.', first) + 1;
      phrase(i ? 'rerun-split' : 'rerun-whole', tokens, stop, first, Boolean(i));
    }
    differences('rerun-strip', pair);
    $('rerun-result').textContent = later
      ? 'The first eight tokens agree. All 24 remaining positions differ.'
      : 'Only the twelfth token differs. The next twenty agree again.';
  });
