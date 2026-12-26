# Examples

Run every command from the repository root, in a checkout with the package installed in a virtual
environment:

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install .
```

You need Python 3.11 or newer. From another folder Python says `No module named 'examples'`.
None of these files ship in the wheel or the sdist. Every example is offline unless it says
otherwise: the model is a scripted fake, no provider is called, and no API key is read.

## Start here: an email agent's tool loop

`email_loop.py` is an email agent written the usual way: a plain Anthropic tool loop. Keel is
added in a few lines around it: `wrap_messages` around the client, and `durable_tool` around
each tool. The page
[Run the full example](https://hwennnn.github.io/keel/docs/getting-started/examples) shows what
it prints and explains each run.

```bash
python -m examples.email_loop
```

Add `--dir PATH` to keep the store.

## The same agent as a step list

`email_agent/` is the same agent with Keel running named steps instead of a loop. `agent.py` is
the program, `systems.py` holds the mock CRM, threads, news search and mail server, and
`policy.json` holds the caps and each tenant's allow list. See
[the step list](https://hwennnn.github.io/keel/docs/add-keel/steps).

```bash
python -m examples.email_agent
```

Add `--dir PATH` to keep the store.

`python -m examples.email_agent.demo --store demo.sqlite` fills a store with 16 runs: done,
waiting, paused, failed, denied, cancelled and interrupted. It keeps its fake systems in
`demo.sqlite.systems/` beside it, for [the dashboard](https://hwennnn.github.io/keel/docs/guides/dashboard), which shows
how to serve it.

## A run that lasts days: onboard a new hire

`onboarding/` onboards a fictional hire across four fake systems (HR, tickets, accounts, chat)
over three days: a timeout reconciled without a second account, a wait for a signal, an
approval, a check that fails the run, and a `retry_from` that replays seven steps for $0. The
code is `onboarding/workflow.py`.

```bash
python -m examples.onboarding
```

Add `--dir PATH` to keep the files.

## Crash and resume

`crash_resume.py` exits at a point you choose: `--crash-after 1` after the first step, `2` in the
middle of a priced tool's side effect, `3` during a retry backoff. The second command resumes the
run. `--expire-lease` clears the dead process's tool lease, so you need not wait out its 30
seconds; without it a start inside the lease prints `lease held on ...` and exits 1.

```bash
python -m examples.crash_resume --store crash.sqlite --crash-after 2
python -m examples.crash_resume --store crash.sqlite --expire-lease
```

The resumed run calls `charge` again, and `crash.effects` still holds one line for it.

## Under an agent SDK

The SDK keeps the loop and Keel is the guardrail layer under it. Each example is the same email
story under a spend cap and an allow list, using `guarded_model` and `guarded_tool` from its
`keel.integrations` module. The [Agent SDK integrations](https://hwennnn.github.io/keel/docs/guides/integrations)
guide walks through them.

```bash
pip install ".[pydantic-ai]"
python -m examples.integrations.pydantic_ai_email --dir email-demo
python -m examples.integrations.pydantic_ai_email --dir email-demo \
  --approve dana --request ID
python -m examples.integrations.pydantic_ai_email --dir email-demo
```

```bash
pip install ".[langgraph]"
python -m examples.integrations.langgraph_email
```

Add `--dir PATH` to keep the files.

```bash
pip install ".[openai-agents]"
python -m examples.integrations.openai_agents_email \
  --dir examples/.data/email --run-id email-1
python -m examples.integrations.openai_agents_email \
  --dir examples/.data/email --run-id email-1 --approve sales-lead --request ID
python -m examples.integrations.openai_agents_email \
  --dir examples/.data/email --run-id email-1
```

The first start of the Pydantic AI and Agents SDK examples stops at the approval and prints the
request id to pass as `ID`. The last start sends the email once and prints the run report.

## Telemetry

`telemetry_otlp.py` prints the email agent's spans through OpenTelemetry, one line per span;
`telemetry_otlp.out` is what it prints. With `--otlp` it exports to the collector
`OTEL_EXPORTER_OTLP_ENDPOINT` names. See [Telemetry](https://hwennnn.github.io/keel/docs/guides/telemetry).

```bash
pip install ".[otel]"
python -m examples.telemetry_otlp
```

## More tasks

- `note_agent.py`: the smallest task. Look up a contact, then draft a note; a second run with
  the same id replays both steps. `python examples/note_agent.py --store note.sqlite`
- `research_agent.py`: plan, fetch, summarise, answer. Each fetch appends one line to a local
  file, keyed by the step, so a crash does not write it twice. `--live
  --i-understand-this-spends --spend-cap 0.25` calls a real model and spends money: it needs
  `ANTHROPIC_API_KEY` and `pip install ".[anthropic]"`, or `OPENAI_API_KEY` and
  `pip install ".[openai]"`.
  `python -m examples.research_agent --store research.sqlite --effects notes.txt`
- `serve_tasks.py`: two offline tasks behind `keel serve` (needs the `serve` extra). See
  [Run in production](https://hwennnn.github.io/keel/docs/guides/production).
  `keel serve --store serve.sqlite --app examples.serve_tasks:TASKS`
- `production_quickstart.py`: a task as a Temporal workflow, approved by signal. Needs the
  `temporal` extra; it starts Temporal's time-skipping test server, downloaded on first use. See
  [Run on Temporal](https://hwennnn.github.io/keel/docs/guides/temporal).
  `python -m examples.production_quickstart`

The lower-level pieces (`wrap`, `wrap_model` with middleware, a policy file, store roles) are in
[`docs/snippets/sdk_tour.py`](../docs/snippets/sdk_tour.py), which the
[Lower-level API](https://hwennnn.github.io/keel/docs/reference/lower-level) page shows. The
chaos soak on real workers is a test harness: `python -m tests.soak --help`.

## Notes

- The examples import only public names: the ones on the
  [Python API page](https://hwennnn.github.io/keel/docs/reference/python-api). The one
  exception is the fake clock in `crash_resume.py`. `tests/docs/test_docs.py` checks both.
- `KEEL_TOOL_ALLOW` and `KEEL_POLICY` narrow what every run may touch, so an example's tool
  steps can be refused. Unset them to run the examples as written.
- Without `--store`, the examples meant to be run again (crash, note, research) keep their store
  in `examples/.data/`, which git ignores. The `production_quickstart` worker table uses files in
  the current directory.
