import Link from 'next/link';
import { ServerCodeBlock } from 'fumadocs-ui/components/codeblock.rsc';
import { plan } from '@/components/boat-paths';
import { Hero } from '@/components/hero';
import { RunAnimation } from '@/components/run-animation';
import { appName, basePath, repoFile, repoUrl } from '@/lib/shared';

// Only the lines Keel adds, as the README shows them. Each is a line of loopFile, the complete
// program the quickstart runs; the `with` line is wrapped here so the panel does not scroll.
const loopFile = 'docs/snippets/readme_loop.py';
const loopCode = `from keel import durable_tool, wrap_messages

tools = {"send": durable_tool(send, system="mail", approval="review")}

with wrap_messages(
    client, store="agent.sqlite", run_id="email-ana", spend_cap=0.05
) as guarded:
    answer = agent_loop(guarded, tools)  # your loop, unchanged
`;

// The dashboard `keel serve` serves, on the store examples/email_agent/demo.py seeds.
const dashboardImage = {
  light: `${basePath}/img/dashboard/hero-light.png`,
  dark: `${basePath}/img/dashboard/hero-dark.png`,
};

// Only what a test proves, offline with fake models: the two clients, and the adapters in
// keel.integrations. The docs say how each is tested.
const worksWith = [
  'Anthropic Python client',
  'OpenAI Python client',
  'OpenAI Agents SDK',
  'LangGraph',
  'Pydantic AI',
];
const runsOn = ['SQLite', 'Postgres', 'Temporal'];

// What the lines in the code panel beside it add to the loop, with the part of the keel each
// one comes from, in the order of the lines.
const gains = [
  { part: 4, text: "The send waits for a person's approval, and the process may exit while it waits" },
  { part: 1, text: 'Each model call is checked against the $0.05 spend cap before it is sent' },
  {
    part: 2,
    text: 'Starting the same run id again reads finished turns from the store, so nothing is paid for twice',
  },
  { part: 5, text: 'Every turn, tool call and approval is on the record' },
];

// Short ways into the docs, from the floor of the page.
const ways = [
  { text: 'Quickstart', href: '/docs/getting-started/quickstart' },
  { text: `Add ${appName} to your agent`, href: '/docs/add-keel' },
  { text: `Let ${appName} run the steps`, href: '/docs/add-keel/steps' },
  { text: 'Examples', href: '/docs/getting-started/examples' },
  { text: 'Production', href: '/docs/guides/production' },
  { text: 'Python API', href: '/docs/reference/python-api' },
  { text: 'Why Keel', href: '/docs/why-keel' },
  { text: 'All docs', href: '/docs' },
];

const dashboardAlt =
  "The Keel dashboard's overview: three emails waiting on a person's approval, one with a deadline, each tenant's spend against its cap, a send the allow list refused, a run a spend cap stopped, and the latest runs";

export default function HomePage() {
  return (
    <main className="flex flex-1 flex-col">
      <Hero />

      <section className="band band-run">
        <div className="wrap">
          <div className="run-head">
            <h2>One crash, one email</h2>
            <p>
              The email agent&apos;s tool loop under Keel. Each turn and tool call is checked
              against the spend cap and the allow list, and the send waits for a person&apos;s
              approval. The process dies after the email went out; on restart the email is not sent
              again, and every step is on the record.
            </p>
          </div>
          <RunAnimation />
        </div>
      </section>

      <section className="band band-code">
        <div className="wrap">
          <h2>Already have an agent?</h2>
          <p className="lede">
            Wrap the model client and the tools, and pass them to the loop you already have. Here{' '}
            <code>client</code> is your Anthropic client, <code>send</code> is your tool and{' '}
            <code>agent_loop</code> is your loop.
          </p>
          <div className="chart">
            <div className="chart-code">
              <ServerCodeBlock
                lang="python"
                code={loopCode}
                codeblock={{ title: 'The lines Keel adds' }}
              />
            </div>
            {/* From the end of each line to its note: approval, spend_cap, run_id, the loop. */}
            <svg viewBox="0 0 96 256" className="chart-leaders" aria-hidden="true">
              <path d="M0 101H20L52 32H88M0 155H28L52 96H88M0 155H28L52 160H88M0 191H20L52 224H88" />
            </svg>
            <ul className="chart-notes">
              {gains.map(({ part, text }) => (
                <li key={part}>
                  <span className="part-number" aria-hidden="true">
                    {part}
                  </span>
                  {text}
                </li>
              ))}
            </ul>
          </div>
          <p className="after">
            The complete program, about 50 lines, runs offline:{' '}
            <a href={repoFile(loopFile)}>{loopFile}</a>. The{' '}
            <Link href="/docs/getting-started/quickstart">quickstart</Link> runs it.
          </p>
          <p className="after">
            <Link href="/docs/add-keel">Add {appName} to your agent</Link>, or{' '}
            <Link href="/docs/add-keel/steps">let {appName} run the steps</Link>.
          </p>
          <dl className="fits">
            <dt>Works with</dt>
            <dd>
              {worksWith.map((name) => (
                <span key={name}>{name}</span>
              ))}
            </dd>
            <dt>Runs on</dt>
            <dd>
              {runsOn.map((name) => (
                <span key={name}>{name}</span>
              ))}
            </dd>
          </dl>
        </div>
      </section>

      <section className="band band-record">
        <div className="wrap record">
          <div className="record-words">
            <h2>Every run, on the record</h2>
            <p>See each step, what it cost, who approved it, and what was refused.</p>
            <p>
              <Link href="/docs/guides/dashboard">The dashboard</Link>
            </p>
          </div>
          <div className="record-picture">
            {/* eslint-disable @next/next/no-img-element */}
            <img src={dashboardImage.light} alt={dashboardAlt} width={2560} height={1996} loading="lazy" className="dark:hidden" />
            <img src={dashboardImage.dark} alt={dashboardAlt} width={2560} height={1996} loading="lazy" className="hidden dark:block" />
            {/* eslint-enable @next/next/no-img-element */}
          </div>
        </div>
      </section>

      <footer className="floor">
        <div className="wrap floor-grid">
          <nav aria-label="Docs">
            <ul>
              {ways.map(({ text, href }) => (
                <li key={href}>
                  <Link href={href}>{text}</Link>
                </li>
              ))}
              <li>
                <a href={repoUrl}>GitHub</a>
              </li>
            </ul>
          </nav>
          <svg viewBox="0 0 700 500" className="floor-plan" aria-hidden="true">
            <path d="M0 140H700M0 380H700" className="floor-axis" />
            <path d={plan.stock} />
            <path d={plan.topsides} />
            <path d={plan.bottom} />
            <path d={plan.stationsHigh} className="floor-thin" />
            <path d={plan.stationsLow} className="floor-thin" />
            <path d={plan.waterlines} className="floor-thin" />
            <path d={plan.planks} className="floor-thin" />
            <path d={plan.rudder} />
            {plan.faces.map((face) => (
              <path key={face} d={face} className="floor-keel" />
            ))}
            <path d={plan.half} />
          </svg>
          <p>{appName} · keel-runtime · Apache 2.0 · beta</p>
        </div>
      </footer>
    </main>
  );
}
