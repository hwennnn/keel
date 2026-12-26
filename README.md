<img src="website/app/icon.svg" width="72" height="72" alt="">

# Keel

Keel is a Python library that puts guardrails on the AI agent you already have. It wraps the model client and the tools, and adds spend caps, writes that happen once, permissions, approvals and a record of every run. No server and no account: runs are stored in a SQLite file. Beta (0.5.0): a minor release can still change the API, and [says how](https://hwennnn.github.io/keel/docs/reference/compatibility).

[![CI](https://github.com/hwennnn/keel/actions/workflows/ci.yml/badge.svg)](https://github.com/hwennnn/keel/actions/workflows/ci.yml) [![PyPI](https://img.shields.io/pypi/v/keel-runtime)](https://pypi.org/project/keel-runtime/) [![Python versions](https://img.shields.io/pypi/pyversions/keel-runtime)](https://pypi.org/project/keel-runtime/) [![License](https://img.shields.io/github/license/hwennnn/keel)](LICENSE)

[Docs](https://hwennnn.github.io/keel/docs) · [Quickstart](https://hwennnn.github.io/keel/docs/getting-started/quickstart) · [Examples](examples/README.md) · [Why Keel](https://hwennnn.github.io/keel/docs/why-keel)

<p align="center"><img src="docs/assets/keel-run.svg" width="760" alt="The email agent's tool loop under Keel, for ana in tenant north. Each model turn fits the $0.05 run cap, each tool call passes the allow list, and the paid search reserves $0.01. The send waits until sam approves. The process dies right after the email went out; on restart the turns come from the store, reconcile finds the email and it is sent once, where a plain retry would send it twice. The record holds 8 steps and $0.01 spent."></p>

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install keel-runtime
```

Python 3.11 or newer, on macOS or Linux: `python3 --version` says which you have. Windows is not tested yet. `No matching distribution found for keel-runtime` means that Python is too old, as the 3.9 that comes with Apple's command line tools is: install a newer one from [python.org](https://www.python.org/downloads/) and make the environment again with it, such as `python3.13 -m venv --clear .venv`.

You install `keel-runtime` and import `keel`. Keep the `anthropic` or
`openai` client you already have: Keel wraps it, and adds only `httpx`.

Extras, for when you need them:

| You want | Install |
| --- | --- |
| The dashboard and HTTP API (`keel serve`) | `pip install "keel-runtime[serve]"` |
| `provider_client()` to build the model client for you (the `anthropic` or `openai` extra) | `pip install "keel-runtime[anthropic]"` |

[Configuration](https://hwennnn.github.io/keel/docs/reference/configuration) lists every extra.

## Your loop under Keel

Keep your agent loop. Wrap the client and the tools, and pass them to the loop you already have:

<!-- This snippet is not run by the tests. A test checks each line is a line of docs/snippets/readme_loop.py. -->
```python
from keel import durable_tool, wrap_messages

tools = {"send": durable_tool(send, system="mail", approval="review")}

with wrap_messages(
    client, store="agent.sqlite", run_id="email-ana", spend_cap=0.05
) as guarded:
    answer = agent_loop(guarded, tools)  # your loop, unchanged
```

- `wrap_messages` checks the spend cap before each model call and stores each turn.
- `durable_tool` runs `send` once, and makes it wait for a person's approval first.

[`docs/snippets/readme_loop.py`](docs/snippets/readme_loop.py) is this as a complete program of about 50 lines. It uses a fake model, so it runs offline, and it prints:

```text
first start
  waiting on review.send.0: {'to': 'ana@oakline.example', 'body': 'Hi Ana'}
after sam approves
  mail server: sent to ana@oakline.example
  Sent. Model calls in all: 2
```

Run it again and both starts print `Sent. Model calls in all: 0`: the run is finished, so every call is read from `agent.sqlite`. Delete the file to start over.

In your code `client` is `anthropic.Anthropic()` (`wrap_openai` does the same for OpenAI). `run_id` names one piece of work: start it again with the same id and finished calls are read from the store, not paid for again. Use a new id for new work.

The cap is checked before each call; [Spend](https://hwennnn.github.io/keel/docs/add-keel/spend) shows a refusal. While a run waits, `keel runs show email-ana --store agent.sqlite` prints the request and the command that approves it, so a person can decide from a shell.

## What Keel adds

- **Spend caps and loop limits.** A model call that does not fit the run's cap, or the cap of its tenant (a customer you run the agent for) for all time or per day, is not sent, and a loop that repeats itself stops at a limit. [Spend](https://hwennnn.github.io/keel/docs/add-keel/spend)
- **Writes that happen once.** Before a tool that writes runs again, Keel asks your `reconcile` function whether the write is already there, so a retry does not send the email twice. [Safe retries](https://hwennnn.github.io/keel/docs/add-keel/retries)
- **Permissions in code.** Each tool names the system it touches, and an allow list per tenant decides before the tool runs. A wrapped loop is checked only when you pass a `Policy` as `policy=`, or the operator sets `KEEL_TOOL_ALLOW` or `KEEL_POLICY`; with none of them every tool runs. [Permissions](https://hwennnn.github.io/keel/docs/add-keel/permissions)
- **Approvals on the record.** A tool call waits until a person approves or denies it, and the decision holds only for the arguments they saw. [Approval](https://hwennnn.github.io/keel/docs/add-keel/approval)
- **A record of every run.** Each model call, tool call, charge, approval and refused call is in a report and a dashboard. [The run record](https://hwennnn.github.io/keel/docs/add-keel/record)
- **Your agent SDK.** The OpenAI Agents SDK, LangGraph and Pydantic AI run under the same guardrails, one adapter each, tested offline with fake models. [Integrations](https://hwennnn.github.io/keel/docs/guides/integrations)
- **Your tracing tool.** Every run is OpenTelemetry spans and metrics that follow OpenTelemetry's GenAI semantic conventions, for Langfuse, Datadog or any OTLP collector. [Telemetry](https://hwennnn.github.io/keel/docs/guides/telemetry)

Keel is for an agent that spends real money or writes to real systems, for more than one customer or with a person's approval on the record. [Why Keel](https://hwennnn.github.io/keel/docs/why-keel) says when a provider spend limit, a tracing tool or Temporal is enough.

## Run the full example

The example lives in the repository, so this is the one place you need a clone. Run it in the environment from [Install](#install):

```bash
git clone https://github.com/hwennnn/keel.git && cd keel
python -m pip install . && python -m examples.email_loop
```

This runs an email agent three times and prints what Keel did each time. It is offline: scripted turns stand in for the model, and the mail server is local.

| Run | What goes wrong | What Keel does |
| --- | --- | --- |
| **ana** | The email is a first contact, and the process dies right after the mail server takes it. | The send waits until a person approves it. On restart, the finished model turns are read from the store, and Keel asks the mail server before sending again. One email goes out, not two. |
| **gus** | The model keeps asking for a paid search, at $0.01 each. | The fifth search is refused: the run has spent $0.04 of its $0.05 cap. |
| **di** | The agent tries to send mail for a tenant on a trial plan. | The send is refused: that tenant may read mail, not send it. |

[Run the full example](https://hwennnn.github.io/keel/docs/getting-started/examples) walks through [`examples/email_loop.py`](examples/email_loop.py) line by line, with the full output.

## Status and limits

- Beta, version 0.5.0, Python only. A 0.x minor release can still change the API: see [Compatibility](https://hwennnn.github.io/keel/docs/reference/compatibility).
- No streaming: a streamed call is refused before anything is sent. That is `stream=True` and the `stream()` methods on `wrap_messages` and `wrap_openai`, and the agent SDK adapters' stream methods.
- A wrapped loop has no `when` rules (run a step only if a condition holds) and no check steps (a last step that reads the real system, so the run is done only if it passes). Both need a [step list](https://hwennnn.github.io/keel/docs/add-keel/steps), where Keel runs the steps.
- A tool whose write cannot be read back can still write twice after a crash.
- `keel serve` has one shared token, not per-user access control.
- Not tested against a live model provider in CI. [Crash cases](https://hwennnn.github.io/keel/docs/reference/crash-cases) lists what is tested.

## Compatibility

A 0.x patch breaks nothing on purpose. A breaking change waits for a minor release and is marked **Breaking** in the [changelog](CHANGELOG.md) with what to do. Your store carries over: a test continues stores written by every earlier release, with exceptions for a few unfinished 0.1.x runs. [Compatibility](https://hwennnn.github.io/keel/docs/reference/compatibility) has the whole promise, and [Upgrade](https://hwennnn.github.io/keel/docs/guides/upgrade) says what to check first.

## Next steps

- [Add Keel to your agent](https://hwennnn.github.io/keel/docs/add-keel): one page per guardrail, each with a before and an after.
- [From a plain loop](https://hwennnn.github.io/keel/docs/guides/from-a-plain-loop): the email loop, one guardrail at a time.
- [The step list](https://hwennnn.github.io/keel/docs/add-keel/steps), when you would rather Keel ran the steps: it adds `when` rules and check steps.
- [Run in production](https://hwennnn.github.io/keel/docs/guides/production): Postgres, many workers, cron and the dashboard.

## Help and contributing

Ask a question or report a bug in [GitHub issues](https://github.com/hwennnn/keel/issues); report a vulnerability privately, as [SECURITY.md](SECURITY.md) says. [CONTRIBUTING.md](CONTRIBUTING.md) has the setup, test and lint commands. See also the [changelog](CHANGELOG.md) and the [code of conduct](CODE_OF_CONDUCT.md).

## License

Apache-2.0. See [LICENSE](LICENSE).
