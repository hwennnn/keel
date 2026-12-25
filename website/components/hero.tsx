import Link from 'next/link';
import { ServerCodeBlock } from 'fumadocs-ui/components/codeblock.rsc';
import { Boat, boatLabel, parts, tall, wide } from './boat';
import { appName, basePath, repoUrl } from '@/lib/shared';

// `python3 -m pip`: a Mac has no command named pip.
const installCommand = 'python3 -m pip install keel-runtime';

// Where the lettering of the five parts starts, under the drawing.
const columns = [512, 694, 876, 1058, 1240];

// The same on a phone, in two rows so that each name has room under its casting.
const names = [
  { name: 'Spend caps', x: 44, y: 400 },
  { name: 'Writes once', x: 104, y: 430 },
  { name: 'Permissions', x: 170, y: 400 },
  { name: 'Approvals', x: 233, y: 430 },
  { name: 'Record', x: 292, y: 400 },
] as const;

/** The sky, the sea and the boat between them, with the words set where the drawing leaves room. */
export function Hero() {
  return (
    <section className="hero">
      <div className="hero-stage">
        <svg viewBox="0 0 1440 730" className="hero-art hero-wide" role="img" aria-label={boatLabel}>
          <path d="M-2000-20H4000V440H-2000Z" className="b-air" />
          <path d="M-2000 440H4000" className="b-sea" />
          <g className="b-wind">
            <path d="M64 312C150 296 214 330 300 314S480 246 570 270 670 276 704 250" />
            <path d="M64 354C150 338 214 372 300 354S430 336 512 356" />
            <path d="M64 396C150 380 214 414 300 398S430 376 505 398" />
          </g>
          <g className="b-leader">
            <path d="M1132 150L1176 92H1238" />
            <path d="M1030 590L1150 520H1238" />
            {columns.map((x, i) => (
              <path key={x} d={`M${wide.soles[i][0]} ${wide.soles[i][1]}V694L${x} 708V726`} />
            ))}
          </g>
          <g className="b-rights">
            <Boat art={wide} big />
          </g>
        </svg>
        <svg viewBox="0 0 390 442" className="hero-art hero-tall" role="img" aria-label={boatLabel}>
          <path d="M-900-20H1400V248H-900Z" className="b-air" />
          <path d="M-900 248H1400" className="b-sea" />
          <g className="b-leader">
            {names.map(({ x, y }, i) => (
              <path key={x} d={`M${tall.soles[i][0]} ${tall.soles[i][1]}V378L${x} 384V${y - 13}`} />
            ))}
          </g>
          <g className="b-rights">
            <Boat art={tall} big={false} />
          </g>
          {names.map(({ name, x, y }, i) => (
            <a key={name} href={`${basePath}${parts[i].href}`} tabIndex={-1}>
              <text x={x} y={y} textAnchor="middle" className="b-name">
                {name}
              </text>
            </a>
          ))}
        </svg>
        <h1 className="hero-title">Guardrails for AI&nbsp;agents</h1>
        <p className="hero-wind" aria-hidden="true">
          <span>a loop that runs all night</span>
          <span>a retry that sends twice</span>
          <span>a crash halfway</span>
        </p>
        <p className="hero-agent" aria-hidden="true">
          Your agent
          <span>model client, tools, loop</span>
        </p>
        <p className="hero-agent hero-keel" aria-hidden="true">
          Keel
          <span>the weight that rights it</span>
        </p>
        <div className="hero-copy">
          <p>
            {appName} is a Python library that wraps the model client and the tools of the agent you
            already have. It adds spend caps, writes that happen once, permissions, approvals and a
            record of every run.
          </p>
          <div className="hero-actions">
            <Link href="/docs/getting-started/quickstart" className="button button-ink">
              Quickstart
            </Link>
            <a href={repoUrl} className="button">
              View on GitHub
            </a>
          </div>
          <div className="hero-install">
            <ServerCodeBlock lang="bash" code={installCommand} />
          </div>
        </div>
        <div className="hero-adds">
          <h2>What {appName} adds</h2>
          <p>
            Each check happens before the call, in code the model cannot edit. A runaway loop stops
            at the spend cap, or sooner at a loop limit.
          </p>
        </div>
        <ol className="hero-parts">
          {parts.map((part, i) => (
            <li key={part.href} data-part={i + 1}>
              <h3>
                <Link href={part.href}>
                  <span className="hero-part-number">{i + 1}</span>
                  {part.title}
                </Link>
              </h3>
              <p>{part.body}</p>
              <p className="hero-part-prevents">
                <span>Prevents:</span> {part.prevents}
              </p>
            </li>
          ))}
        </ol>
      </div>
    </section>
  );
}
