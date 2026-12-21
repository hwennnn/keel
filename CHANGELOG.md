# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## 0.1.0 - Unreleased

The first public version. It is alpha: the API can still change.

### Added

- **Guardrails on your own loop.** `wrap_messages`, `wrap_openai` and `durable_tool` put an Anthropic or OpenAI tool loop under Keel without changing it. [Add Keel to your agent](https://hwennnn.github.io/keel/docs/add-keel)
- **Spend caps and loop limits.** Spend is reserved before each model or priced tool call against the run's, the tenant's, the account's and the provider's caps, across workers; `max_turns`, `max_tool_calls` and `max_repeats` stop a loop that repeats itself. A reservation a crash left behind counts in every window for an hour, then shows as a stuck hold in `keel runs health` until `keel runs release-hold` frees it. [Spend](https://hwennnn.github.io/keel/docs/add-keel/spend)
- **Writes that happen once.** A tool's `reconcile` is asked whether a write is already there before the tool runs again. [Safe retries](https://hwennnn.github.io/keel/docs/add-keel/retries)
- **Permissions and tenants.** Each tool names the system it touches; a `Policy` allow list per tenant decides before it runs, and secrets are scrubbed from the record. [Permissions](https://hwennnn.github.io/keel/docs/add-keel/permissions)
- **Approvals.** A tool call or step waits for a person, with a deadline; who decided, and when, is stored. An approval is bound to the arguments and earlier outputs it showed, and a rerun or a changed input asks again. Each request has an id, and every decision names the request its approver read: one without an id, or with another request's, is refused. `pending_approvals` and `keel runs show` list what waits with its id and arguments. [Approval](https://hwennnn.github.io/keel/docs/add-keel/approval)
- **Show the approver what is decided.** `wait_for_approval(..., shows={...})`, `wait_for_approval_async(..., shows=)` and `Step(approval=True, shows=)` (a dict, or a function of `prior` and `input`) give an approval with no tool something to show. It is listed as `shows` in `pending_approvals`, `keel runs show`, `waiting_on.call` in `GET /runs/<id>`, the report and the dashboard, and it is part of the request: when it changes, the approval asks again. The dashboard's waiting banner shows the call next to Approve and Deny, and "Needs a person" lists the tool and a short summary of its arguments. [Approval](https://hwennnn.github.io/keel/docs/add-keel/approval#show-what-is-decided)
- **The record.** Each model call, tool call, charge, approval and refusal is stored, and read with `run_report`, `keel runs report` and the `keel serve` dashboard. [The run record](https://hwennnn.github.io/keel/docs/add-keel/record)
- **Crash recovery.** A run started again after a crash reads its finished steps from the store and does not pay for them again. [Survive a crash](https://hwennnn.github.io/keel/docs/add-keel/crash)
- **Step lists.** `run()` and `App` run a list of steps when you would rather Keel run them. [Steps](https://hwennnn.github.io/keel/docs/add-keel/steps)
- **Agent SDKs and tracing.** Adapters for the OpenAI Agents SDK, LangGraph and Pydantic AI, and OpenTelemetry spans and metrics under the GenAI names. [Integrations](https://hwennnn.github.io/keel/docs/guides/integrations), [Telemetry](https://hwennnn.github.io/keel/docs/guides/telemetry)
- **Production.** SQLite or Postgres stores, many workers, `keel runs tick` for cron, `keel serve` for HTTP, and Temporal as a host. [Run in production](https://hwennnn.github.io/keel/docs/guides/production), [Temporal](https://hwennnn.github.io/keel/docs/guides/temporal)
- **Packaging.** CI on Python 3.11 to 3.14, and a tagged release that publishes to PyPI with trusted publishing once a maintainer approves.

### Removed

Before the first release, Keel dropped what no guarantee needed:

- **Undo, approval reminders, check repair and step renames.** `Tool(undo=)`, `undo_run`, `keel runs undo`, `POST /runs/<id>/undo` and the `undone` status; `Step(remind=, remind_after=, remind_every=, max_reminders=)`; `Step(repair_attempts=)` and `CheckFailed.redo`; and `renamed=` on `run()`, `App.run()`, `start_run()`, `tick()`, `build_worker()`, `keel runs start`, `tick --renamed` and `POST /runs`. A start whose step list leaves out a step with stored work still raises `TaskChanged` and changes nothing. A cancel only cancels.
- **Keel's own provider clients.** `AnthropicClient`, `OpenAIClient`, `ProviderClient`, their settings classes and `build_llm`. `provider_client()` returns the official `anthropic` or `openai` SDK client, so it needs that extra. [Use a live model](https://hwennnn.github.io/keel/docs/guides/live-model)
- **`call_with_retry`** and the job scheduler. Wrap the client or use a step's `retry=`.
- **The table prefix.** `prefix=`, `--prefix` and `call.prefix`. Tables have plain names (`spend`, `events`, ...), and a Postgres store is the schema `keel` unless `schema=` names another. [Store schema](https://hwennnn.github.io/keel/docs/reference/schema)
- **Telemetry exporters.** `exporter=`, `vendor=`, `legacy_metrics=`, `KEEL_TELEMETRY=console` and the vendor names. `instrument()` writes to the providers you pass or the global ones; `KEEL_TELEMETRY=1` still turns it on. [Telemetry](https://hwennnn.github.io/keel/docs/guides/telemetry)
- **`KEEL_REPLAY_MODULES`.** A replay never imports a module: a stored error is its live class when that class's module is already loaded, and a `ReplayedError` with the live message otherwise.
- **The reply copy on the spend row.** A model reply lives in its step's checkpoint. `ReplyText.truncated` and `KEEL_REPLY_TEXT_LIMIT` are gone.
- **The `jobs` table**, which nothing wrote.
- **Examples:** `byo_anthropic_loop`, `byo_openai_loop`, `wrapped_loop`, `byo_wait_for_signal`, `spend_cap_demo`, `crash_resume_demo`, `sdk_tour` and `real_soak`. The chaos soak moved to `tests/soak` (`python -m tests.soak`). [Examples](examples/README.md)

### Changed

- **`keel serve` is the `serve` extra.** The HTTP API and the dashboard need `pip install "keel-runtime[serve]"`, which adds Jinja2; the dashboard's pages are templates with autoescape on. `import keel` never imports Jinja2.
- **One run model for the CLI and HTTP.** `keel runs show --json` and `GET /runs/<id>` print one body, with the report's step list. HTTP takes the run ids Python and the CLI take, and a label on a step the run never had raises `UnknownStep` everywhere.
- **The `keel serve --queue` queue is an inbox.** The run's own lease and fence keep a second start out, and a cancel over HTTP goes through `cancel_run`.
- **Masking is a short rule.** Every way out but the approval view masks exact registered secrets, whole tokens of a known format, values under a name with a strong secret word, and three text shapes: the token after `Bearer`, a URL's password and the value after such a name. Register a secret to have it masked everywhere. `SECURITY.md` lists the known gaps. The approval view is unchanged.
- **Temporal retries follow `KeelError.retryable`,** and a step's error details reach the history as one masked text.
- **A tool call an agent SDK begins after its refused run's block ended raises the new `BlockClosed`.** It runs nothing and bills nothing. A call already running still finishes, is billed once, and the run reads `denied`.

### Upgrading from a pre-release build

- **Use a new store.** A store records catalog 19 and nothing else. A pre-release store is refused with `SchemaMismatch` and left as it is; `keel migrate` upgrades nothing.
- **Finish or cancel runs in flight on the old build.** Values a pre-release build stored inside a run are not read, and a Temporal workflow it parked does not replay. Upgrade every Temporal worker on a task queue together.
- **Decisions need the request id.** `approve()` and `deny()` take `request=`, the CLI `--request`, HTTP `"request"`, and a Temporal `Decision` `request=`.
- **The store keeps exact values, less the secrets Keel knows.** Restrict access to it, encrypt it at rest and prune it.
- **Renamed caps.** `KEEL_SPEND_CAP`, `KEEL_ACCOUNT_CAP`, `KEEL_OPENAI_CAP` and `spend_cap=` replace the `*_BUDGET_USD` names and `budget=`; the policy keys are `spend_cap`, `account_cap`, `provider_caps` and `tenant_caps`. An old name is not read.
