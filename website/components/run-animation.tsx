'use client';

import { useEffect, useRef, useState } from 'react';
import { midship } from './boat-paths';

// One run of the email loop from examples/email_loop.py, as `python -m examples.email_loop`
// prints it: each model turn and tool call passes Keel's checks, the send waits for a person,
// the process dies right after sending, and the next start finds the email. The same story,
// with the same timings, is docs/assets/keel-run.svg for the README (drawn by
// scripts/gen_run_svg.py): change both together.

const LOOP = 14; // seconds
// The frame shown before the script runs, and to readers who prefer reduced motion: the process
// died and was started again. The send is still marked as a crash, and a plain retry has sent twice.
const FINAL = 7.9;
const START = 4.1; // where the first showing begins: five steps are stored and the send waits
const RESTART = 7.3; // the second start; a plain retry sends again here (the README's picture counts it at 8.6)
const TICK = 100; // ms
const CAP = 0.05; // the run's spend cap, in dollars

type Kind = 'run' | 'wait' | 'done' | 'replay' | 'crash';
type State = { text: string; kind: Kind; from: number; to: number };
type Row = { label: string; touches: string; states: State[] };
type Span = { from: number; to: number };

const rows: Row[] = [
  {
    label: 'turn 1',
    touches: 'model call',
    states: [
      { text: 'cap: fits · calling', kind: 'run', from: 0.4, to: 1.2 },
      { text: 'cap ok · stored', kind: 'done', from: 1.2, to: 7.4 },
      { text: 'cap ok · replayed $0', kind: 'replay', from: 7.4, to: LOOP },
    ],
  },
  {
    label: 'read_contact',
    touches: 'crm · read',
    states: [
      { text: 'allow list: crm read?', kind: 'run', from: 1.3, to: 1.9 },
      { text: 'allowed · stored', kind: 'done', from: 1.9, to: 7.5 },
      { text: 'allowed · replayed', kind: 'replay', from: 7.5, to: LOOP },
    ],
  },
  {
    label: 'past_threads',
    touches: 'inbox · read',
    states: [
      { text: 'allow list: inbox read?', kind: 'run', from: 2, to: 2.6 },
      { text: 'allowed · stored', kind: 'done', from: 2.6, to: 7.6 },
      { text: 'allowed · replayed', kind: 'replay', from: 7.6, to: LOOP },
    ],
  },
  {
    label: 'company_news',
    touches: 'search · read · $0.01',
    states: [
      { text: 'cap: $0.01 reserved', kind: 'run', from: 2.7, to: 3.3 },
      { text: 'charged $0.01 · stored', kind: 'done', from: 3.3, to: 7.7 },
      { text: 'cap ok · $0.01 once', kind: 'replay', from: 7.7, to: LOOP },
    ],
  },
  {
    label: 'turn 2',
    touches: 'model call',
    states: [
      { text: 'cap: fits · calling', kind: 'run', from: 3.4, to: 4 },
      { text: 'cap ok · stored', kind: 'done', from: 4, to: 7.8 },
      { text: 'cap ok · replayed $0', kind: 'replay', from: 7.8, to: LOOP },
    ],
  },
  {
    label: 'send',
    touches: 'mail · write',
    states: [
      { text: 'approval: waiting', kind: 'wait', from: 4.1, to: 5.2 },
      { text: 'approved by sam', kind: 'done', from: 5.2, to: 5.6 },
      { text: 'sending', kind: 'run', from: 5.6, to: 6.1 },
      { text: 'crash: sent, not stored', kind: 'crash', from: 6.1, to: 8 },
      { text: 'reconcile: sent already?', kind: 'run', from: 8, to: 8.6 },
      { text: 'approved by sam · sent once', kind: 'replay', from: 8.6, to: LOOP },
    ],
  },
  {
    label: 'turn 3',
    touches: 'model call',
    states: [
      { text: 'cap: fits · calling', kind: 'run', from: 8.7, to: 9.3 },
      { text: 'cap ok · answered', kind: 'replay', from: 9.3, to: LOOP },
    ],
  },
];

const banners: { text: string; kind: 'muted' | 'crash' | 'ok'; from: number; to: number }[] = [
  { text: "Each turn and tool call passes Keel's checks before it runs", kind: 'muted', from: 0, to: 4.1 },
  { text: "Send waits: a first contact needs a person's review", kind: 'muted', from: 4.1, to: 5.2 },
  { text: 'sam approves, and the next start sends', kind: 'muted', from: 5.2, to: 6.1 },
  { text: 'Crash: the process dies right after the mail server took the email', kind: 'crash', from: 6.1, to: 7.3 },
  { text: 'Started again: finished turns and tools come from the store', kind: 'muted', from: 7.3, to: 9.3 },
  { text: 'Done: one email, $0.01 spent, 8 steps on the record', kind: 'ok', from: 9.3, to: LOOP },
];

// When each of the 8 steps of the record was stored: turns, tools, then the approval, the
// send (once reconcile found it) and the last turn.
const stored = [1.2, 1.9, 2.6, 3.3, 4, 5.2, 8.6, 9.3];

const at = <T extends Span>(items: T[], t: number) =>
  items.find((item) => item.from <= t && t < item.to);

// How far the boat in the corner leans: a little under way, hard when the process dies, and
// upright again once the store has brought the run back.
const heel = [
  { deg: 7, from: 0, to: 6.1 },
  { deg: 38, from: 6.1, to: 7.3 },
  { deg: 15, from: 7.3, to: 8.6 },
  { deg: 0, from: 8.6, to: LOOP },
];

const label =
  "The email agent's tool loop under Keel, for ana in tenant north. Each model turn fits the $0.05 run cap, each tool call passes the allow list, and the paid search reserves $0.01. The send waits until sam approves. The process dies right after the email went out; on restart the turns come from the store, reconcile finds the email and it is sent once, where a plain retry would send it twice. The record holds 8 steps and $0.01 spent.";

export function RunAnimation() {
  // The server-rendered frame already tells the crash and the two emails, so the page reads without JavaScript.
  const [t, setT] = useState(FINAL);
  const [still, setStill] = useState(false);
  const box = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)');
    let timer: ReturnType<typeof setInterval> | undefined;
    let inView = false;
    let started = false;
    const update = () => {
      clearInterval(timer);
      timer = undefined;
      setStill(reduce.matches);
      if (reduce.matches) {
        setT(FINAL);
      } else if (inView) {
        if (!started) setT(START);
        started = true;
        timer = setInterval(() => setT((now) => (now + TICK / 1000) % LOOP), TICK);
      }
    };
    const watcher = new IntersectionObserver(([entry]) => {
      inView = entry.isIntersecting;
      update();
    });
    if (box.current) watcher.observe(box.current);
    reduce.addEventListener('change', update);
    update();
    return () => {
      clearInterval(timer);
      watcher.disconnect();
      reduce.removeEventListener('change', update);
    };
  }, []);

  const spent = t >= 3.3 ? 0.01 : t >= 2.7 ? (0.01 * (t - 2.7)) / 0.6 : 0;
  const withKeel = t >= 6.1 ? 1 : 0;
  const plain = t >= RESTART ? 2 : t >= 6.1 ? 1 : 0;
  const steps = stored.filter((moment) => t >= moment).length;
  const dimmed = t >= 6.2 && t < 7.3;
  const banner = at(banners, t);

  return (
    <figure ref={box} className="run not-prose" aria-label={label}>
      <div className="run-title">
        <span>One run of the email loop, through Keel</span>
        <span className="run-mono">email-ana · tenant north</span>
      </div>
      <ol className="run-rows run-mono" aria-hidden="true">
        {rows.map((row) => {
          const state = at(row.states, t);
          return (
            <li
              key={row.label}
              data-kind={state?.kind}
              style={dimmed && row.label !== 'send' ? { opacity: 0.4 } : undefined}
            >
              <span className="run-name">{row.label}</span>
              <span className="run-touches">{row.touches}</span>
              <span className={`run-state ${state?.kind === 'crash' && !still ? 'keel-shake' : ''}`}>
                {state?.text ?? '·'}
              </span>
            </li>
          );
        })}
      </ol>
      <dl className="run-gauges" aria-hidden="true">
        <div className="run-heel">
          <HeelGauge deg={at(heel, t)?.deg ?? 0} />
        </div>
        <div>
          <dt>Spend</dt>
          <dd>
            <span className="run-count">${spent.toFixed(2)}</span>
            <div className="run-bar">
              <div style={{ width: `${(spent / CAP) * 100}%` }} />
            </div>
            of a $0.05 run cap
          </dd>
        </div>
        <div className="run-emails">
          <dt>Emails sent</dt>
          <dd className="run-pair">
            <span>
              <span className="run-count">{withKeel}</span>
              with Keel
            </span>
            <span className={plain === 2 ? 'run-twice' : undefined}>
              <span className="run-count">{plain}</span>
              plain retry
            </span>
          </dd>
        </div>
        <div>
          <dt>On the record</dt>
          <dd>
            <span className="run-count">{steps}</span>
            steps stored
          </dd>
        </div>
      </dl>
      <figcaption data-kind={banner?.kind}>{banner?.text}</figcaption>
    </figure>
  );
}

/** The boat end on, leaning as far as the run does. */
function HeelGauge({ deg }: { deg: number }) {
  return (
    <svg viewBox="0 0 260 200" className="heel">
      <path d="M0 100H260" className="heel-sea" />
      <g className="heel-boat" style={{ transform: `rotate(${deg}deg)` }}>
        <path d="M130 62V-70" className="heel-mast" />
        <path d="M132 46H196C190 8 168-36 132-70Z" className="heel-sail" />
        <path d={midship.top} className="heel-hull" />
        <path d={midship.low} className="heel-keel" />
      </g>
    </svg>
  );
}
