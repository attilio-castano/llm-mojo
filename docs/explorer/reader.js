// Static HTML remains readable with scripts disabled. Fragments select
// articles and figures. Old explorer links lead to the corresponding figure.
(() => {
  const book = $('book');
  const F = DATA.figures;
  const generations = F.generations;
  const number = value => value.toLocaleString('en-US');
  function choose(id, initial, show) {
    const buttons = Array.from($(id).querySelectorAll('button'));
    function select(value) {
      for (const b of buttons) b.setAttribute('aria-pressed', String(+b.value === value));
      show(value);
    }
    for (const b of buttons) b.addEventListener('click', () => select(+b.value));
    select(initial);
    return select;
  }
  function slide(id, update) {
    const input = $(id);
    input.addEventListener('input', () => update(+input.value));
    update(+input.value);
  }
  function phrase(element, tokens, stop, focus, accent = false) {
    const target = $(element);
    target.replaceChildren();
    for (const [i, text] of tokens.slice(0, stop).entries()) {
      if (i !== focus) target.append(text);
      else {
        const mark = document.createElement('mark');
        mark.textContent = text.trimStart();
        if (accent) mark.className = 'accent';
        // Some pieces start in the middle of a word, such as “-w”, “he”, “eled”.
        target.append(text.slice(0, text.length - mark.textContent.length), mark);
      }
    }
  }

  let timer;
  function pause() {
    clearInterval(timer);
    timer = null;
    $('replay').textContent = 'Replay';
  }
  function showReply(n) {
    $('cursor').value = n;
    $('position').value = n + ' / 32';
    $('cursor').setAttribute('aria-valuetext', n + ' of 32 generated tokens');
    // Keep the playback bar still. Everything past the period at 18 is shared.
    const stop = Math.min(n, 18);
    phrase('reply-a', generations.replies[0], stop, 11);
    phrase('reply-b', generations.replies[1], stop, 11);
    $('common-tail').hidden = n <= 18;
    $('reply-tail').textContent = generations.replies[0].slice(18,n).join('').trim();
  }
  slide('cursor', n => { pause(); showReply(n); });
  $('replay').onclick = () => {
    if (timer) return pause();
    $('replay').textContent = 'Pause';
    let n = 1;
    showReply(n);
    timer = setInterval(() => {
      showReply(++n);
      if (n === 32) pause();
    }, 330);
  };
  $('jump').onclick = () => { pause(); showReply(12); };
  document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });

  function feed(n) {
    const text = generations.replies[0];
    $('context').textContent = text.slice(0, n).join('');
    const ids = n ? [generations.decisions[0][n - 1].id] : generations.ids;
    $('input-ids').textContent = ids.join(' · ');
    $('row-count').textContent = n ? '1 new row × 896 numbers' : '5 new rows × 896 numbers';
    $('choice').textContent = text[n];
    $('choice-id').textContent = 'Token ' + generations.decisions[0][n].id;
    $('advance').textContent = 'Feed “' + text[n].trim() + '” back in →';
    $('advance').disabled = n === 11;
    $('reset-pass').disabled = n === 0;
    $('advance').onclick = () => feed(n + 1);
  }
  feed(0);
  $('reset-pass').onclick = () => feed(0);
  slide('calls', n => {
    $('call-count').value = n;
    let all = '', saved = '';
    for (let i = 0; i < n; ++i) {
      for (let j = 0; j < 12; ++j) {
        const active = j < i + 5;
        all += `<i class="${active ? 'new' : ''}"></i>`;
        saved += `<i class="${!active ? '' : i && j < i + 4 ? 'saved' : 'new'}"></i>`;
      }
    }
    $('repeat-grid').innerHTML = all;
    $('cache-grid').innerHTML = saved;
    $('repeat-rows').textContent = (5 * n + n * (n - 1) / 2) + ' rows';
    $('cache-rows').textContent = (4 + n) + ' rows';
  });
  choose('lead-options', 0, i => {
    const {margin, error} = generations.decisions[0][i];
    $('leader').style.left = (100 * margin / 1.25) + '%';
    const slack = margin - 2 * error;
    $('lead-result').textContent = slack > 0
      ? `A lead of ${margin} leaves a gap of at least ${slack}. Both chose “Paris.”`
      : slack === 0 ? 'A lead of 0.50 allows a tie. The bound is silent. Both chose “the.”'
        : 'The reference had a tie and chose “second.” The native run chose “third.”';
  });

  function commands(trace, label) {
    const squares = trace.stages.map(name => {
      const kind = name.includes('copy') ? 'copy' : name.startsWith('argmax') ? 'pick'
        : name.endsWith(' RMSNorm') ? 'norm' : '';
      return `<i class="${kind}" title="${escapeHTML(name)}"></i>`;
    }).join('');
    return `<div class="command-row"><span>${label}</span><div aria-hidden="true">${squares}</div><b>${trace.commands}</b></div>`;
  }
  $('command-example').innerHTML = commands(F.profile.fusion[0], 'Before') + commands(F.profile.fusion[3], 'After');

  function tracks(id, series, labels, end) {
    $(id).innerHTML = series.map((times, i) => {
      const ticks = times.filter(t => t <= end).map((t, j) =>
        `<i style="left:${100 * t / end}%" title="Token ${j+1} · ${t.toFixed(1)} ms"></i>`).join('');
      return `<div><span>${labels[i]}</span><div class="line">${ticks}</div></div>`;
    }).join('') + `<div><span></span><div class="ticks"><span>0</span><span>${end/2}</span><span>${end} ms</span></div></div>`;
  }
  choose('wait-options', 0, cap => {
    const times = F.schedule[8][cap].timing;
    tracks('wait-tracks', times.slice(0, 2), ['You', 'Them'], 200);
    const a = times[0][1].toFixed(1), b = times[1][0].toFixed(1);
    $('wait-result').textContent = cap
      ? `Your second token arrived at ${a} ms. Their first arrived at ${b} ms.`
      : `Your second token and their first became available together at ${a} ms.`;
  });
  let adjacent = false;
  function showLane(lane) {
    $('lane-number').value = lane;
    const indices = Array.from({length:4}, (_, i) => adjacent ? lane*4 + i : lane + 32*i);
    $('lane-indices').textContent = 'Product indices ' + indices.join(', ');
    $('products').innerHTML = Array.from({length:128}, (_, i) => {
      const kind = !indices.includes(i) ? '' : adjacent ? 'contiguous' : 'strided';
      return `<i class="${kind}" title="Product ${i}"></i>`;
    }).join('');
  }
  slide('lane', showLane);
  choose('order-options', 0, i => {
    adjacent = Boolean(i);
    showLane(+$('lane').value);
    phrase('ending', F.order.replies[i], adjacent ? 13 : 18, 8, adjacent);
  });
  function differences(id, [a,b]) {
    $(id).innerHTML = a.map((token, i) => token === b[i] ? '<i></i>' : '<i class="changed"></i>').join('');
  }
  differences('split-strip', generations.replies.slice(0, 2));
  differences('sum-strip', F.order.replies);

  __EXPERIMENTS_SCRIPT__
  __EVIDENCE_SCRIPT__

  // Preserve the line a reader left when returning from another chapter.
  if ('scrollRestoration' in history) history.scrollRestoration = 'manual';
  document.addEventListener('click', event => {
    const link = event.target.closest('a[href^="#"]');
    if (!link || event.defaultPrevented || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    if (link.hash === '#reading') {
      event.preventDefault();
      const main = document.querySelector(link.hash);
      main.tabIndex = -1;
      main.focus({preventScroll:true});
      main.scrollIntoView();
      return;
    }
    history.replaceState({top: window.scrollY}, '', location.href);
  });
  function position(target, scrollTarget) {
    if (location.hash) {
      target.tabIndex = -1;
      target.focus({preventScroll: true});
    }
    if (history.state?.top != null) window.scrollTo(0, history.state.top);
    else if (scrollTarget) target.scrollIntoView();
    else window.scrollTo(0, 0);
  }
  function previousView(params) {
    const view = params.get('view');
    if (view === 'contract') {
      const plans = ['sequential', 'balanced', 'reordered-repeated', 'missing-input'];
      const index = plans.indexOf(params.get('plan'));
      if (index >= 0) selectTree(index);
      return 'winner';
    }
    if (view === 'faster') return params.get('case') === 'rejected' ? 'width' : 'launches';
    if (view === 'start') return 'five';
    if (params.get('chapter') === 'serving' || params.get('route') === 'engine') {
      const step = Number(params.get('step'));
      if (params.has('step') && Number.isInteger(step) && step >= 0 && step < batch.steps.length) {
        showBatch(step + 1);
        return 'batch-replay';
      }
      return 'batch';
    }
    if (['blocks', 'kv'].includes(params.get('component'))) return 'pages';
    return 'one-pass';
  }
  function navigate() {
    pause();
    const params = new URLSearchParams(location.hash.slice(1));
    if (params.has('view')) history.replaceState(history.state, '', '#' + previousView(params));
    const target = document.getElementById(location.hash.slice(1));
    const page = target?.closest('[data-page]') || $('essay');
    for (const item of book.querySelectorAll('[data-page]')) item.hidden = item !== page;
    for (const a of book.querySelectorAll('.mast nav a')) {
      if (a.hash === '#' + (page.dataset.parent || page.id)) a.setAttribute('aria-current', 'page');
      else a.removeAttribute('aria-current');
    }
    document.title = (page === $('essay') ? 'The twelfth token' : page.dataset.page) + ' · llm-mojo';
    const anchor = target && target !== page && page.contains(target);
    position(anchor ? target : $('reading'), anchor);
  }
  book.classList.add('ready');
  window.addEventListener('hashchange', navigate);
  navigate();
})();
