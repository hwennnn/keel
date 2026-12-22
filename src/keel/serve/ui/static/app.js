// The dashboard's one script. It sets text with textContent and builds nodes with
// createElement; the page works without it, with every tab and panel shown in turn.
document.documentElement.classList.add('js');
const doneWords = {
  approve: 'Approved. Your decision is stored with your name.',
  deny: 'Denied. Your decision is stored with your name.',
  cancel: 'Cancelled.',
  retry: 'Set to run again from that step. What happened before is kept under Events.',
  pause: 'Paused. The run stops before its next step.',
  resume: 'Resumed.',
  label: 'Label saved.',
  'release-hold': 'Released. Its amount is free for new calls again.',
};
const said = document.getElementById('said');
function say(text, bad) {
  if (!said) return;
  said.textContent = text;
  said.className = bad ? 'bad' : '';
}
function token() {
  try { return sessionStorage.getItem('keel-token'); } catch (err) { return null; }
}
function headers(json) {
  const out = json ? {'Content-Type': 'application/json'} : {};
  const given = token();
  if (given) out['Authorization'] = 'Bearer ' + given;
  return out;
}

// The stored blocks under the JSON tab.
function put(list, name, value) {
  const dt = document.createElement('dt');
  dt.textContent = name;
  const dd = document.createElement('dd');
  dd.textContent = value;
  list.append(dt, dd);
}
function showBlock(button) {
  if (!graph) return;
  const node = graph.nodes.find((item) => item.id === button.dataset.node);
  const facts = document.getElementById('facts');
  if (!node || !facts) return;
  document.getElementById('hint').textContent = node.name;
  facts.replaceChildren();
  put(facts, 'Kind', node.kind);
  put(facts, 'Status', node.status);
  put(facts, 'Cost USD', node.cost_usd == null ? '' : String(node.cost_usd));
  put(facts, 'Duration ms', node.duration_ms == null ? '' : String(node.duration_ms));
  put(facts, 'Detail', node.detail || '');
  put(facts, 'Id', node.id);
}
const opened = document.querySelector('.node.kind-tool.status-error')
  || document.querySelector('.node');
if (opened) showBlock(opened);

// Tabs of the run page: #trace, #events, #report, #json; #n-... is a node of the trace.
const tabNames = ['trace', 'events', 'report', 'json'];
function showTab(name) {
  document.querySelectorAll('.tabn').forEach((link) => {
    link.classList.toggle('on', link.dataset.tab === name);
    link.setAttribute('aria-selected', link.dataset.tab === name ? 'true' : 'false');
  });
  document.querySelectorAll('section.tab').forEach((tab) => {
    tab.classList.toggle('on', tab.dataset.tab === name);
  });
}

// The trace: select a row, fold a step, move with the keys.
let selected = null;
const folded = new Set();
function rows() { return Array.from(document.querySelectorAll('.tgrid .tr[data-node]')); }
function rowOf(id) { return document.getElementById('r-' + id.slice(2)); }
// ``quiet`` leaves the address alone: the row the page opens on is not written to it, so
// the browser does not scroll a newly opened page down to that row's panel.
function select(id, scroll, quiet) {
  const row = rowOf(id);
  const panel = document.getElementById(id);
  if (!row || !panel) return;
  selected = id;
  rows().forEach((item) => item.classList.toggle('sel', item === row));
  document.querySelectorAll('.panel').forEach((item) => item.classList.toggle('on', item === panel));
  let up = row.dataset.parent;
  while (up) {
    if (folded.has(up)) setFold(up, false);
    const parent = rowOf(up);
    up = parent ? parent.dataset.parent : '';
  }
  if (scroll) {
    const box = row.getBoundingClientRect();
    if (box.top < 60 || box.bottom > window.innerHeight) row.scrollIntoView({block: 'center'});
  }
  if (!quiet && location.hash !== '#' + id) history.replaceState(null, '', '#' + id);
}
function descendants(id) {
  const out = [];
  const all = rows();
  const below = new Set([id]);
  all.forEach((row) => {
    if (below.has(row.dataset.parent)) { below.add(row.dataset.node); out.push(row); }
  });
  return out;
}
function setFold(id, closed) {
  const row = rowOf(id);
  if (!row || row.getAttribute('aria-expanded') === null) return;
  if (closed) folded.add(id); else folded.delete(id);
  row.setAttribute('aria-expanded', closed ? 'false' : 'true');
  row.classList.toggle('closed', closed);
  const button = row.querySelector('.fold');
  if (button) button.textContent = closed ? '▸' : '▾';
  descendants(id).forEach((item) => {
    let hide = false;
    let up = item.dataset.parent;
    while (up) {
      if (folded.has(up)) { hide = true; break; }
      const parent = rowOf(up);
      up = parent ? parent.dataset.parent : '';
    }
    item.classList.toggle('hid', hide);
  });
}
function readFolds() {
  folded.clear();
  rows().forEach((row) => {
    if (row.getAttribute('aria-expanded') === 'false') folded.add(row.dataset.node);
  });
}
function firstNode() {
  // The first failed or refused step, else the run itself.
  const bad = rows().find((row) => row.classList.contains('d1')
    && row.querySelector('.ts .badge.s-error, .ts .badge.s-failed, .ts .badge.s-denied, '
      + '.ts .badge.s-timed_out'));
  const pick = bad || rows()[0];
  return pick ? pick.dataset.node : null;
}
function fromHash() {
  // A malformed fragment (#%) must not stop the rest of the script: read it raw instead.
  let hash = location.hash.slice(1);
  try { hash = decodeURIComponent(hash); } catch (err) { /* keep the raw text */ }
  if (tabNames.includes(hash)) { showTab(hash); return; }
  showTab('trace');
  if (hash.startsWith('n-') && document.getElementById(hash)) { select(hash, true); return; }
  const first = firstNode();
  if (first) select(first, false, true);
}
readFolds();
fromHash();
window.addEventListener('hashchange', fromHash);

document.addEventListener('click', (event) => {
  const target = event.target;
  if (!(target instanceof Element)) return;
  const block = target.closest('.node');
  if (block) { showBlock(block); return; }
  const tab = target.closest('.tabn');
  if (tab) {
    event.preventDefault();
    showTab(tab.dataset.tab);
    history.replaceState(null, '', '#' + tab.dataset.tab);
    return;
  }
  const fold = target.closest('.fold');
  if (fold && fold.closest('.tr')) {
    const row = fold.closest('.tr');
    setFold(row.dataset.node, row.getAttribute('aria-expanded') === 'true');
    return;
  }
  const row = target.closest('.tgrid .tr[data-node]');
  if (row) {
    event.preventDefault();
    select(row.dataset.node, false);
    return;
  }
  const link = target.closest('a[href^="#n-"]');
  if (link) {
    event.preventDefault();
    showTab('trace');
    select(link.getAttribute('href').slice(1), true);
    return;
  }
  const ptab = target.closest('.ptab');
  if (ptab) {
    const panel = ptab.closest('.panel');
    panel.querySelectorAll('.ptab').forEach((item) => item.classList.toggle('on', item === ptab));
    panel.querySelectorAll('.pbody').forEach((item) => {
      item.classList.toggle('on', item.dataset.ptab === ptab.dataset.ptab);
    });
    return;
  }
  const button = target.closest('.run');
  if (button) {
    const params = new URLSearchParams(location.search);
    const offset = params.get('offset');
    const suffix = offset ? ('?offset=' + encodeURIComponent(offset)) : '';
    location.href = '/ui/runs/' + encodeURIComponent(button.dataset.run) + suffix;
  }
});
document.addEventListener('keydown', (event) => {
  const grid = event.target instanceof Element ? event.target.closest('.tgrid') : null;
  if (!grid || !selected) return;
  const shown = rows().filter((row) => !row.classList.contains('hid'));
  const at = shown.findIndex((row) => row.dataset.node === selected);
  const row = shown[at];
  if (event.key === 'ArrowDown' && at < shown.length - 1) select(shown[at + 1].dataset.node, true);
  else if (event.key === 'ArrowUp' && at > 0) select(shown[at - 1].dataset.node, true);
  else if (event.key === 'ArrowLeft' && row) {
    if (row.getAttribute('aria-expanded') === 'true') setFold(selected, true);
    else if (row.dataset.parent) select(row.dataset.parent, true);
  } else if (event.key === 'ArrowRight' && row && row.getAttribute('aria-expanded') === 'false') {
    setFold(selected, false);
  } else return;
  event.preventDefault();
});
document.addEventListener('change', (event) => {
  const target = event.target;
  if (!(target instanceof HTMLInputElement)) return;
  if (target.id === 'squeeze') {
    const trace = document.getElementById('trace');
    if (trace) trace.classList.toggle('sq', target.checked);
  } else if (target.id === 'compact') {
    const list = document.querySelector('.events');
    if (list) list.classList.toggle('compact', target.checked);
  }
});

// Operator actions and labels: the same requests as the HTTP API, with the name typed.
const by = document.getElementById('by');
if (by) {
  try { by.value = localStorage.getItem('keel-by') || ''; } catch (err) { by.value = ''; }
}
// A stuck hold on the overview is released at /holds/<id>/release; every other action is
// the run page's, at /runs/<id>/<verb>.
async function send(verb, body, hold) {
  const path = hold ? '/holds/' + encodeURIComponent(hold) + '/release'
    : '/runs/' + encodeURIComponent(graph.run_id) + '/' + verb;
  return fetch(path, {method: 'POST', headers: headers(true), body: JSON.stringify(body)});
}
document.addEventListener('click', async (event) => {
  const button = event.target instanceof Element ? event.target.closest('button[data-verb]') : null;
  if (!button || button.disabled) return;
  const hold = button.dataset.hold || '';
  if (!hold && !graph) return;
  const verb = button.dataset.verb;
  const name = by ? by.value.trim() : '';
  if (!name) {
    say('Enter your name first. It is recorded with the action.', true);
    if (by) { by.focus(); by.scrollIntoView({block: 'center'}); }
    return;
  }
  try { localStorage.setItem('keel-by', name); } catch (err) { /* private mode */ }
  const decides = verb === 'approve' || verb === 'deny';
  if (decides && !button.dataset.step) {
    // The page was drawn before someone else decided: nothing is left to decide here.
    say('This approval is not waiting for a decision any more. The page now shows who '
      + 'decided it.', true);
    refresh(true);
    return;
  }
  // Retry names the step picked beside it, so the question says what runs again.
  const picked = verb === 'retry' ? document.getElementById('retry-step') : null;
  const from = picked && picked.selectedOptions[0] ? picked.selectedOptions[0].textContent : '';
  const ask = (button.dataset.ask || '').replace('{step}', from);
  if (ask && !confirm(ask)) return;
  const body = {by: name};
  const note = document.getElementById('note').value.trim();
  if (note) body.note = note;
  if (button.dataset.step) body.step = button.dataset.step;
  // The request this page shows: a decision on it is refused if it was asked again since.
  if (button.dataset.request) body.request = button.dataset.request;
  if (button.dataset.verdict) body.verdict = button.dataset.verdict;
  if (picked) body.step = picked.value;
  say('Sending…');
  try {
    let reply = await send(verb, body, hold);
    if (reply.status === 401) {
      const given = prompt('This server needs its bearer token.');
      if (!given) { say('Not sent: no token given.', true); return; }
      try { sessionStorage.setItem('keel-token', given.trim()); } catch (err) { /* */ }
      reply = await send(verb, body, hold);
    }
    let data = {};
    try { data = await reply.json(); } catch (err) { data = {}; }
    if (reply.ok) {
      say(doneWords[verb] || 'Done.');
      if (hold) setTimeout(() => location.reload(), 600);
      else setTimeout(() => refresh(true), 600);
    } else {
      const why = data.detail || data.message || data.error || '';
      // 409: the run changed since the page was drawn, most often because someone else
      // decided or retried first. The page is read again so it shows what is true now.
      const again = reply.status === 409 ? ' The page has been read again.' : '';
      say('Not done: ' + (why || 'the server answered ' + reply.status) + '.' + again, true);
      if (reply.status === 409) setTimeout(() => refresh(true), 600);
    }
  } catch (err) {
    say('The request did not reach the server.', true);
  }
});

// A live run: check the cursor every 2 seconds (30 when the tab is hidden), and when the
// run changed, read the page again and swap in its parts, keeping the selection and folds.
const live = document.getElementById('run-live');
const swapped = ['run-head', 'run-banners', 'run-stats', 'run-acts', 'tab-trace', 'tab-events',
  'tab-report'];
let cursor = live ? live.dataset.cursor : '';
async function refresh(force) {
  if (!live) return;
  try {
    if (!force) {
      const reply = await fetch('/runs/' + encodeURIComponent(live.dataset.run) + '/cursor',
        {headers: headers(false)});
      if (!reply.ok) return;
      const data = await reply.json();
      if (data.cursor === cursor) return;
    }
    const page = await fetch(location.pathname + location.search, {headers: headers(false)});
    if (!page.ok) return;
    const fresh = new DOMParser().parseFromString(await page.text(), 'text/html');
    const next = fresh.getElementById('run-live');
    if (!next) return;
    const y = window.scrollY;
    const keep = Array.from(folded);
    const squeeze = document.getElementById('squeeze');
    const squeezed = squeeze ? squeeze.checked : null;
    const tab = document.querySelector('section.tab.on');
    const asked = () => {
      const button = document.querySelector("button[data-verb='approve']");
      return button ? (button.dataset.request || '') : '';
    };
    const before = asked();
    swapped.forEach((id) => {
      const old = document.getElementById(id);
      const now = fresh.getElementById(id);
      if (old && now) old.replaceWith(document.adoptNode(now));
    });
    cursor = next.dataset.cursor;
    live.dataset.live = next.dataset.live;
    const after = asked();
    if (before && after && before !== after) {
      say('The approval was asked again with a new request. Read it again before you decide.',
        true);
    }
    readFolds();
    keep.forEach((id) => setFold(id, true));
    const box = document.getElementById('squeeze');
    if (box && squeezed !== null) {
      box.checked = squeezed;
      document.getElementById('trace').classList.toggle('sq', squeezed);
    }
    if (tab) showTab(tab.dataset.tab);
    if (selected && document.getElementById(selected)) select(selected, false);
    else { const first = firstNode(); if (first) select(first, false, true); }
    window.scrollTo(0, y);
  } catch (err) { /* the next check tries again */ }
}
function tick() {
  if (!live || live.dataset.live !== '1') return;
  setTimeout(async () => { await refresh(false); tick(); }, document.hidden ? 30000 : 2000);
}
tick();
