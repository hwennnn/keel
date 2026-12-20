'use client';

import { useEffect, useRef, useState } from 'react';

// One run of the email loop from examples/email_loop.py, as `python -m examples.email_loop`
// prints it: each model turn and tool call passes Keel's checks, the send waits for a person,
// the process dies right after sending, and the next start finds the email. The same story,
// with the same timings, is docs/assets/keel-run.svg for the README (drawn by
// scripts/gen_run_svg.py): change both together.

const LOOP = 14; // seconds
const FINAL = 13; // the frame shown before the script runs, and to readers who prefer reduced motion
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

const rowTone: Record<Kind, string> = {
  run: 'border-fd-primary/40 bg-fd-primary/10',
  wait: 'border-fd-primary/40 bg-fd-primary/10',
  done: 'bg-fd-card',
  replay: 'border-emerald-500/40 bg-emerald-500/10',
  crash: 'border-red-500/50 bg-red-500/10',
};

const textTone: Record<Kind, string> = {
  run: 'text-fd-primary',
  wait: 'text-fd-primary',
  done: 'text-fd-foreground',
  replay: 'text-emerald-700 dark:text-emerald-400',
  crash: 'text-red-600 dark:text-red-400',
};

const bannerTone = {
  muted: 'text-fd-muted-foreground',
  crash: 'text-red-600 dark:text-red-400',
  ok: 'text-emerald-700 dark:text-emerald-400',
};

const label =
  "The email agent's tool loop under Keel, for ana in tenant north. Each model turn fits the $0.05 run cap, each tool call passes the allow list, and the paid search reserves $0.01. The send waits until sam approves. The process dies right after the email went out; on restart the turns come from the store, reconcile finds the email and it is sent once, where a plain retry would send it twice. The record holds 8 steps and $0.01 spent.";

export function RunAnimation() {
  // The server-rendered frame is the finished run, so the page reads without JavaScript.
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
        if (!started) setT(0);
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
  const plain = t >= 8.6 ? 2 : t >= 6.1 ? 1 : 0;
  const steps = stored.filter((moment) => t >= moment).length;
  const dimmed = t >= 6.2 && t < 7.3;
  const banner = at(banners, t);

  return (
    <figure
      ref={box}
      className="not-prose my-6 w-full rounded-2xl border bg-fd-background p-4 text-left shadow-sm sm:p-6"
      aria-label={label}
    >
      <div className="mb-3 flex items-center justify-between gap-3 text-xs">
        <span className="font-semibold uppercase tracking-wide text-fd-muted-foreground">
          One run of the email loop, through Keel
        </span>
        <span className="font-mono text-fd-muted-foreground">email-ana · tenant north</span>
      </div>
      <div className="grid gap-5 md:grid-cols-[1fr_11rem]">
        <ol className="flex flex-col gap-2" aria-hidden="true">
          {rows.map((row) => {
            const state = at(row.states, t);
            const isCrash = state?.kind === 'crash';
            return (
              <li
                key={row.label}
                className={`flex items-center gap-3 rounded-lg border px-3 py-2 text-sm transition-[background-color,border-color,opacity] duration-300 motion-reduce:transition-none ${
                  state ? rowTone[state.kind] : 'bg-fd-card'
                } ${dimmed && row.label !== 'send' ? 'opacity-40' : ''}`}
              >
                <span className="w-28 shrink-0 truncate font-mono font-medium">{row.label}</span>
                <span className="hidden min-w-0 flex-1 truncate font-mono text-xs text-fd-muted-foreground sm:block">
                  {row.touches}
                </span>
                <span
                  className={`ml-auto shrink-0 text-right font-mono text-xs ${
                    state ? textTone[state.kind] : 'text-fd-muted-foreground'
                  } ${isCrash && !still ? 'keel-shake' : ''}`}
                >
                  {state?.text ?? '·'}
                </span>
              </li>
            );
          })}
        </ol>
        <div className="grid grid-cols-3 gap-4 md:grid-cols-1" aria-hidden="true">
          <div>
            <div className="text-xs font-semibold uppercase tracking-wide text-fd-muted-foreground">Spend</div>
            <div className="mt-1 text-3xl font-semibold tabular-nums">${spent.toFixed(2)}</div>
            <div className="mt-2 h-2 overflow-hidden rounded-full bg-fd-border">
              <div className="h-2 rounded-full bg-fd-primary" style={{ width: `${(spent / CAP) * 100}%` }} />
            </div>
            <div className="mt-1 font-mono text-xs text-fd-muted-foreground">of a $0.05 run cap</div>
          </div>
          <div>
            <div className="text-xs font-semibold uppercase tracking-wide text-fd-muted-foreground">
              Emails sent
            </div>
            <div className="mt-1 flex gap-6">
              <div>
                <div className="text-3xl font-semibold tabular-nums">{withKeel}</div>
                <div className="font-mono text-xs text-fd-muted-foreground">with Keel</div>
              </div>
              <div>
                <div
                  className={`text-3xl font-semibold tabular-nums ${plain === 2 ? 'text-red-600 dark:text-red-400' : ''}`}
                >
                  {plain}
                </div>
                <div className="font-mono text-xs text-fd-muted-foreground">plain retry</div>
              </div>
            </div>
          </div>
          <div>
            <div className="text-xs font-semibold uppercase tracking-wide text-fd-muted-foreground">
              On the record
            </div>
            <div className="mt-1 text-3xl font-semibold tabular-nums">{steps}</div>
            <div className="font-mono text-xs text-fd-muted-foreground">steps stored</div>
          </div>
        </div>
      </div>
      <figcaption className={`mt-4 text-sm font-medium ${banner ? bannerTone[banner.kind] : ''}`}>
        {banner?.text}
      </figcaption>
      <div className="mt-3 h-0.5 overflow-hidden rounded-full bg-fd-border" aria-hidden="true">
        <div className="h-full bg-fd-primary/60" style={{ width: `${(t / LOOP) * 100}%` }} />
      </div>
    </figure>
  );
}
