import Link from 'next/link';
import { ServerCodeBlock } from 'fumadocs-ui/components/codeblock.rsc';
import { ArrowRight, Check } from 'lucide-react';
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

// `python3 -m pip`: a Mac has no command named pip.
const installCommand = 'python3 -m pip install keel-runtime';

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

// What the lines in the code panel beside it add to the loop.
const gains = [
  'Each model call is checked against the $0.05 spend cap before it is sent',
  "The send waits for a person's approval, and the process may exit while it waits",
  'Starting the same run id again reads finished turns from the store, so nothing is paid for twice',
  'Every turn, tool call and approval is on the record',
];

const values = [
  {
    title: 'Spend caps',
    body: "A model call that does not fit the run's cap, or the cap of the tenant (the customer the run is for), is not sent.",
    prevents: 'A loop that ran all night.',
    href: '/docs/add-keel/spend',
  },
  {
    title: 'Writes that happen once',
    body: 'Before a tool that writes runs again, Keel asks your reconcile function whether the write is already there.',
    prevents: 'A retry that sent the email twice.',
    href: '/docs/add-keel/retries',
  },
  {
    title: 'Permissions in code',
    body: 'Each tool names the system it touches and whether it writes. An allow list per tenant decides.',
    prevents: 'A model that called a tool it should not have.',
    href: '/docs/add-keel/permissions',
  },
  {
    title: 'Approvals on the record',
    body: 'A person approves or denies, with a deadline. Who, when and why are stored.',
    prevents: 'An approval nobody recorded.',
    href: '/docs/add-keel/approval',
  },
  {
    title: 'A full record of every run',
    body: 'The step timeline, spend per call, approvals, refused calls and a report for each run.',
    prevents: 'A run nobody can explain afterwards.',
    href: '/docs/add-keel/record',
  },
];

export default function HomePage() {
  return (
    <main className="flex flex-1 flex-col">
      <section className="relative overflow-hidden keel-hero-glow">
        <div className="pointer-events-none absolute inset-0 keel-grid-bg" aria-hidden="true" />
        <div className="relative mx-auto flex w-full max-w-4xl flex-col items-center px-6 pb-10 pt-16 text-center md:pt-24">
          <p className="mb-6 inline-flex items-center gap-2 rounded-full border bg-fd-card px-3 py-1 text-xs text-fd-muted-foreground">
            <span className="size-1.5 rounded-full bg-fd-primary" />
            Open source · Python · beta
          </p>
          <h1 className="text-4xl font-semibold tracking-tight md:text-6xl">Guardrails for AI agents</h1>
          <p className="mt-6 max-w-2xl text-lg text-fd-muted-foreground md:text-xl">
            {appName} is a Python library that wraps the model client and the tools of the agent you
            already have. It adds spend caps, writes that happen once, permissions, approvals and a
            record of every run.
          </p>
          <div className="mt-8 flex flex-wrap items-center justify-center gap-3">
            <Link
              href="/docs/getting-started/quickstart"
              className="inline-flex items-center gap-2 rounded-lg bg-fd-primary px-5 py-2.5 text-sm font-medium text-fd-primary-foreground transition hover:opacity-90"
            >
              Quickstart <ArrowRight className="size-4" />
            </Link>
            <a
              href={repoUrl}
              className="inline-flex items-center rounded-lg border bg-fd-card px-5 py-2.5 text-sm font-medium transition hover:bg-fd-accent"
            >
              GitHub
            </a>
          </div>
          <div className="mt-6 w-full max-w-xl text-left">
            <ServerCodeBlock lang="bash" code={installCommand} />
          </div>
        </div>
      </section>

      <section className="mx-auto w-full max-w-4xl px-6 pb-20">
        <RunAnimation />
        <p className="mt-2 text-center text-sm text-fd-muted-foreground">
          The email agent&apos;s tool loop under Keel. Each turn and tool call is checked against
          the spend cap and the allow list, and the send waits for a person&apos;s approval. The
          process dies after the email went out; on restart the email is not sent again, and every
          step is on the record.
        </p>
      </section>

      <section className="border-y bg-fd-card/40">
        <div className="mx-auto flex w-full max-w-4xl flex-wrap items-center justify-center gap-x-10 gap-y-3 px-6 py-6 text-sm">
          <span className="text-fd-muted-foreground">Works with</span>
          {worksWith.map((name) => (
            <span key={name} className="font-medium">
              {name}
            </span>
          ))}
          <span className="text-fd-muted-foreground">Runs on</span>
          {runsOn.map((name) => (
            <span key={name} className="font-medium">
              {name}
            </span>
          ))}
        </div>
      </section>

      <section className="mx-auto w-full max-w-5xl px-6 py-24">
        <h2 className="text-center text-2xl font-semibold tracking-tight md:text-3xl">
          What {appName} adds
        </h2>
        <div className="mt-12 grid gap-x-10 gap-y-12 sm:grid-cols-2 lg:grid-cols-3">
          {values.map(({ title, body, prevents, href }) => (
            <Link key={title} href={href} className="group">
              <h3 className="font-medium group-hover:text-fd-primary">{title}</h3>
              <p className="mt-2 text-sm text-fd-muted-foreground">{body}</p>
              <p className="mt-2 text-sm">
                <span className="text-fd-muted-foreground">Prevents: </span>
                {prevents}
              </p>
            </Link>
          ))}
        </div>
        <p className="mx-auto mt-14 max-w-2xl text-center text-sm text-fd-muted-foreground">
          Each check happens before the call, in code the model cannot edit. A runaway loop stops at
          the spend cap, or sooner at a loop limit.
        </p>
      </section>

      <section className="mx-auto grid w-full max-w-6xl gap-10 px-6 pb-24 lg:grid-cols-[1fr_1.7fr] lg:items-center">
        <div>
          <h2 className="text-2xl font-semibold tracking-tight md:text-3xl">Already have an agent?</h2>
          <p className="mt-4 text-fd-muted-foreground">
            Wrap the model client and the tools, and pass them to the loop you already have. Here{' '}
            <code>client</code> is your Anthropic client, <code>send</code> is your tool and{' '}
            <code>agent_loop</code> is your loop.
          </p>
          <ul className="mt-6 space-y-2 text-sm">
            {gains.map((gain) => (
              <li key={gain} className="flex gap-2">
                <Check className="mt-0.5 size-4 shrink-0 text-fd-primary" aria-hidden="true" />
                {gain}
              </li>
            ))}
          </ul>
          <div className="mt-8 flex flex-col gap-2 text-sm">
            <Link
              href="/docs/add-keel"
              className="inline-flex items-center gap-1 font-medium text-fd-primary hover:underline"
            >
              Add {appName} to your agent <ArrowRight className="size-4" />
            </Link>
            <Link
              href="/docs/add-keel/steps"
              className="inline-flex items-center gap-1 text-fd-muted-foreground hover:text-fd-foreground"
            >
              Or let {appName} run the steps <ArrowRight className="size-4" />
            </Link>
          </div>
        </div>
        <div className="keel-hero-code min-w-0 text-left">
          <ServerCodeBlock
            lang="python"
            code={loopCode}
            codeblock={{ title: 'The lines Keel adds' }}
          />
          <p className="mt-3 text-sm text-fd-muted-foreground">
            The complete program, about 50 lines, runs offline:{' '}
            <a href={repoFile(loopFile)} className="font-medium text-fd-primary hover:underline">
              {loopFile}
            </a>
            . The{' '}
            <Link
              href="/docs/getting-started/quickstart"
              className="font-medium text-fd-primary hover:underline"
            >
              quickstart
            </Link>{' '}
            runs it.
          </p>
        </div>
      </section>

      <section className="border-t">
        <div className="mx-auto w-full max-w-5xl px-6 py-24 text-center">
          <h2 className="text-2xl font-semibold tracking-tight md:text-3xl">Every run, on the record</h2>
          <p className="mx-auto mt-4 max-w-2xl text-fd-muted-foreground">
            See each step, what it cost, who approved it, and what was refused.
          </p>
          {/* eslint-disable @next/next/no-img-element */}
          <img
            src={dashboardImage.light}
            alt="The Keel dashboard's overview: three emails waiting on a person's approval, one with a deadline, each tenant's spend against its cap, a send the allow list refused, a run a spend cap stopped, and the latest runs"
            width={2560}
            height={1996}
            className="mt-10 h-auto w-full rounded-xl border shadow-lg dark:hidden"
          />
          <img
            src={dashboardImage.dark}
            alt="The Keel dashboard's overview: three emails waiting on a person's approval, one with a deadline, each tenant's spend against its cap, a send the allow list refused, a run a spend cap stopped, and the latest runs"
            width={2560}
            height={1996}
            className="mt-10 hidden h-auto w-full rounded-xl border shadow-lg dark:block"
          />
          {/* eslint-enable @next/next/no-img-element */}
          <p className="mt-6 text-sm">
            <Link href="/docs/guides/dashboard" className="font-medium text-fd-primary hover:underline">
              The dashboard
            </Link>
          </p>
        </div>
      </section>

      <footer className="border-t">
        <div className="mx-auto flex w-full max-w-5xl flex-wrap items-center justify-between gap-4 px-6 py-8 text-sm text-fd-muted-foreground">
          <span>{appName} · keel-runtime · Apache 2.0</span>
          <div className="flex gap-5">
            <Link href="/docs" className="hover:text-fd-foreground">
              Docs
            </Link>
            <Link href="/docs/why-keel" className="hover:text-fd-foreground">
              Why Keel
            </Link>
            <a href={repoUrl} className="hover:text-fd-foreground">
              GitHub
            </a>
          </div>
        </div>
      </footer>
    </main>
  );
}
