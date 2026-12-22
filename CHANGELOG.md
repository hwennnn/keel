# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## 0.1.1 - 2026-12-22

Releases 0.1.0 and 0.1.1 use the same store catalog, so the upgrade needs no migration.

### Fixed

- A wrapped block stops with its run. Once a call inside `with wrap_messages(...)`, `with wrap_openai(...)` or `with wrapped.as_run()` has raised `RunSuspended`, `ApprovalDenied` or `LoopLimit`, or a model call has raised `BudgetExceeded`, every later model call, `durable_tool` call and wait in that block raises the same error, with nothing sent or billed. A loop that hands tool errors to the model with `except Exception` can no longer go on past a pending approval. The block stores the stop's outcome even when its code caught the error and returned.
- A start of a finished run with a different input is still refused with `StepMismatch`, and the run now stays `done`. Before, the run read `failed`.
- A second, different model call at the same place in the conversation no longer raises `StepMismatch` inside one start. A trimmed history, or a helper call with its own messages, is stored as a turn of its own (`{step}~{start of its request hash}`) and replayed for the same request. The first call a start makes at each place is still held to what the run stored.
- A retry keeps why the run had stopped. Before, a retry of a wrapped loop removed every record of the failure.
- A run `keel serve --queue` accepted with `202` is never out of sight. `keel runs show`, `keel runs list` and `GET /runs/<id>`, on every server that shares the store, read it as `queued` from the moment it is accepted. When no `--queue` server took jobs from the store for over a minute, `keel runs health` and `GET /health` list it in `unserved_runs` (exit 1, `503`) and `keel runs tick` starts it. Before, a queued run whose server was killed read `no such run`, `tick` skipped it and health said `ok`.
- An approval request never shows a cut value as if it were whole. A text longer than 65,536 characters is shown as `{"$cut": ..., "sha256": ..., "text": ...}`: its first 65,536 characters, its full length and the SHA-256 of all of it. `keel runs show` and the dashboard say `Not shown whole` before the call. The decision is bound to the whole value, as before. A dict key that long raises `TypeError` before anything is asked.
- A `durable_tool` built with a `policy=` of its own no longer replaces the policy of the run it is called in, which skipped the run's tenant grants and tenant cap. A tool whose policy differs from the run's raises `PolicyError` and does not run, in a wrapped block and inside a `run()` tool step.
- A wrapped turn's reply in a run with a tenant loses each credential `current_credential()` returned to that tenant, in the reply handed back and in the stored one.
- An operator's name in the approval and operator telemetry events (`keel.approval.by`, `keel.operator.by`) is masked like every other text Keel shows, and so are `by` and `note` of a label returned by `list_runs()` and `labels()`.
- The dashboard shows a decided approval as decided: the banner says who approved or denied and when, Approve and Deny are greyed out and say why, and the overview lists the run under "Already decided" instead of "Needs a person". A decision that cannot be taken is refused in words, without a status code.
- Text in another script is shown as written, not as `\u` codes, in the dashboard's approval banner and overview, in `keel runs show` and in the report. The run list's search finds such text in a run's input.
- Dashboard layout: a long unbroken argument no longer pushes the overview's Deadline column under the next card, the run list moves above the run in a narrow window, and a newly opened run page no longer scrolls down to the selected step's panel.
- Pausing a run while a step runs no longer adds a step named `paused` to `GET /runs/<id>`, `keel runs show` and the report.
- Every step in `GET /runs/<id>`, `keel runs show --json` and `run_report` has a `status`. A step that began and has no outcome yet reads `started`, where the key was missing.
- `GET /health` and `keel runs health` no longer fail because a tenant is at its spend cap: `capped_runs` counts those runs and `keel runs health` prints them.
- `approve`, `deny`, `retry`, `pause` and `resume` on a run the store does not hold answer `404` over HTTP, as `cancel` and `label` do, and `keel runs approve` and `deny` print `no such run`.
- A request that does not parse is answered in JSON with the headers every reply has, not with Python's HTML error page.
- The report lists a tool call whose function ran again after an earlier call died inside it: `Try 1: no outcome recorded`, `Try 2, run again: done`.
- `keel runs deny` no longer says `wait_for_approval` raises the denial when the approval came from `durable_tool(approval=)`.
- `keel runs approve`, `deny` and `signal` say to send a Temporal workflow its `resume` signal instead of running `keel runs tick`. The store does not record which host runs a run, so `tick` cannot skip a run Temporal hosts: the Temporal guide says not to tick those stores.
- An `async def` task function is refused with a message that says to run the coroutine inside a plain function. Before, the error said the task returned a coroutine.
- Telemetry records no zero in the token histograms for a model call that reports no token counts, such as a step list's function model.
- `SECURITY.md` and the spend page no longer say a crashed call's estimate stays counted: a call in a run stops counting when its lease runs out, unless the run is started again. The docs also state that a wrapped loop checks no permissions without a policy, that whitespace around a tenant id is dropped, what a failed paid tool is charged, and the 1,024-token estimate for a call with no output limit.

### Changed

- OpenAI Agents SDK: an error from a `guarded_tool` ends the run instead of going to the model as "An error occurred while running the tool." A tool used outside `with guarded_model(...)`, and an error the tool's function raises, now raise (`run_agent` raises the error itself, `Runner.run` the SDK's `UserError` around it) and the run reads `failed`, as under Pydantic AI and LangGraph. A tool with `retry=True` runs again on the next start. To let the model see a failure, catch it in the function and return the text.
- On Temporal, an error from a write step whose `Tool` has no `reconcile` fails the workflow after the one call. Before, Temporal called the tool again on every attempt, 10 by default. A read, a model step and a write with a `reconcile` are retried as before.
- `FakeMessages` and `FakeOpenAI` give a request that does not extend the one before it (a trimmed history, a helper call with its own conversation) the next scripted turn in call order. Before, it got the turn its assistant messages counted to, which an earlier request already had.
- `wrap_messages`, `wrap_openai`, `wrap` and `durable_tool` refuse a `tenant_id` with `|` or a control character inside it, as `run()` does.
- `POST /runs` refuses a field it does not know with `400`, where it used to ignore it.
- With `--queue`, the same id and body posted again is accepted with `202` after a worker has started the run too (`"status": "running"`), where it was `409` `LeaseHeld`. Another task, input or tenant for a run that is queued or running is `409` `Conflict`.
- `PauseRefused` over HTTP has `detail` like every other error, not `message`. `Conflict`, `Busy`, `Finished` and a `LeaseHeld` from the server's own lock have a `detail` that says what to do.
- Every HTTP reply has `Cache-Control: no-store`.
- `keel temporal worker` and `build_worker` refuse to start when a task's store is Postgres and the `postgres` extra is not installed.
- The agent SDK adapters raise `StreamRefused` (a `KeelError` and a `NotImplementedError`) for a streamed run, as the wrapped clients do, and `UnknownPrice` (also a `ValueError`) for a model with no name and no `priced_as=`.
- `StepMismatch` says what to do: give new work a new run id.
- Dashboard wording: `Hit` and `Miss` say what they mean, a wrapped loop reads "run by its own program", "no cap on record" reads "no spend cap known to this page", and the spend line reads "held for calls in flight" and "charged". A failed run's banner gives the step and the error's text before the error's name, and the run list tells a run the allow list refused from one a person denied.

### Added

- `retry_from`, `keel runs retry` and `POST /runs/<id>/retry` store why the run had stopped in the retry's `operator_action` event as `was` (`{status, step, error, message, at}`). The report, `keel runs report` and the dashboard's banner, trace, Events and Report show it: "Until then the run had failed at tool:send:0 with MailDown: the mail server answered 503".
- A refused start of a finished run is a `start_refused` event that `keel runs show` and the report list.
- Each `pending_approvals` entry has a `cut` list that names the values not shown whole, and `waiting_on.call` carries it in `keel runs show --json` and `GET /runs/<id>`.
- `POST /runs` takes `"tenant"`: the tenant id the run is for, which a task function reads as `call.tenant` and passes to `run(tenant_id=call.tenant)`, so the policy checks the run as it checks one started from code. A body that names another tenant than the run started with is `409` `InputMismatch`, and one that names another tenant than an `App` task's is `400`.
- `GET /healthz` is the probe for a load balancer: `200` while the server answers and its store can be read, `503` when the store cannot be read. The health body adds `store`, `queued_runs` and `unserved_runs`.
- `GET /runs/<id>`, `keel runs show --json` and `keel runs list --json` give each run's `task` and `tenant`. `keel runs list --status paused` lists the runs a pause holds.
- `keel runs show` says what holds a run that reads `running` and until when, and that a run a spend cap stopped goes on when started again with a higher cap.
- `FakeOpenAI` and `FakeMessages`, and a wrapped client's reply for them, answer with `keel.llm.types.Reply` objects that have `model_dump()`, `model_dump_json()`, `to_dict()` and `to_json()` as the SDKs' own replies do, so `messages.append(message.model_dump(exclude_none=True))` works against a fake. A chat reply's `usage` has `total_tokens`, a Responses reply has `output_text`, and a Messages reply has `role`.
- The dashboard's **Retry from** asks before it sends, naming the step and what runs again.
- The dashboard has a banner for an interrupted, queued, denied or cancelled run that says what happened and who starts the run again. A long call in the approval banner has "Show all of it".
- The production guide has an "Operating it" section: what there is for probes, alerts, logs, metrics, backups and upgrades, and what there is not (no access log, no metrics route, no rate limit, no backup command). The HTTP reference lists what the API does not do: no route lists runs, approvals or spend.
- The docs say how to move from SQLite to Postgres (there is no copy tool), that Keel does not convert a store between catalog versions, what Postgres setup `keel migrate` needs, how a wrapped loop runs in your own Temporal activity, and what Temporal retries.

## 0.1.0 - 2026-12-22

The first public version. It is alpha: the API can still change.

### Added

- **Guardrails on your own loop.** `wrap_messages`, `wrap_openai` and `durable_tool` put an Anthropic or OpenAI tool loop under Keel without changing it. [Add Keel to your agent](https://hwennnn.github.io/keel/docs/add-keel)
- **Spend caps and loop limits.** Spend is reserved before each model or priced tool call against the run's, the tenant's, the account's and the provider's caps, across workers; `max_turns`, `max_tool_calls` and `max_repeats` stop a loop that repeats itself. A reservation a crash left behind counts in every window for an hour, then shows as a stuck hold in `keel runs health` until `keel runs release-hold` frees it. [Spend](https://hwennnn.github.io/keel/docs/add-keel/spend)
- **Writes that happen once.** A tool's `reconcile` is asked whether a write is already there before the tool runs again. [Safe retries](https://hwennnn.github.io/keel/docs/add-keel/retries)
- **Permissions and tenants.** Each tool names the system it touches; a `Policy` allow list per tenant (each customer you run the agent for) decides before it runs. A wrapped loop is checked when a `policy=` is passed, or the operator sets `KEEL_TOOL_ALLOW` or `KEEL_POLICY`. [Permissions](https://hwennnn.github.io/keel/docs/add-keel/permissions)
- **Approvals.** A tool call or step waits for a person, with a deadline; who decided, and when, is stored. An approval is bound to the arguments and earlier outputs it showed, and a rerun or a changed input asks again. Each request has an id, and every decision names the request its approver read: one without an id, or with another request's, is refused. `pending_approvals` and `keel runs show` list what waits with its id and arguments. [Approval](https://hwennnn.github.io/keel/docs/add-keel/approval)
- **Show the approver what is decided.** `wait_for_approval(..., shows={...})`, `wait_for_approval_async(..., shows=)` and `Step(approval=True, shows=)` (a dict, or a function of `prior` and `input`) give an approval with no tool something to show. It is listed as `shows` in `pending_approvals`, `keel runs show`, `waiting_on.call` in `GET /runs/<id>`, the report and the dashboard, and it is part of the request: when it changes, the approval asks again. The dashboard's waiting banner shows the call next to Approve and Deny, and "Needs a person" lists the tool and a short summary of its arguments. [Approval](https://hwennnn.github.io/keel/docs/add-keel/approval#show-what-is-decided)
- **Masking.** A tenant's credentials and the provider keys Keel holds are removed before a result is stored. Everything Keel shows also masks the secrets you register in `KEEL_SECRET_ENV`, whole tokens of a known key format, values under a secret name such as `password`, the token after `Bearer` and a URL's password. The approval view masks only registered secrets and whole known tokens, so the approver sees what will run. The store keeps other values as the run produced them: restrict access to it, encrypt it at rest and prune it. [Masking](https://hwennnn.github.io/keel/docs/reference/masking), [SECURITY.md](SECURITY.md)
- **The record.** Each model call, tool call, charge, approval and refusal is stored, and read with `run_report`, `keel runs report` and the `keel serve` dashboard. [The run record](https://hwennnn.github.io/keel/docs/add-keel/record)
- **Crash recovery.** A run started again after a crash reads its finished steps from the store and does not pay for them again. [Survive a crash](https://hwennnn.github.io/keel/docs/add-keel/crash)
- **Step lists.** `run()` and `App` run a list of steps when you would rather Keel run them. [Steps](https://hwennnn.github.io/keel/docs/add-keel/steps)
- **Agent SDKs and tracing.** Adapters for the OpenAI Agents SDK, LangGraph and Pydantic AI, and OpenTelemetry spans and metrics that follow OpenTelemetry's GenAI semantic conventions. [Integrations](https://hwennnn.github.io/keel/docs/guides/integrations), [Telemetry](https://hwennnn.github.io/keel/docs/guides/telemetry)
- **Production.** SQLite or Postgres stores, many workers, `keel runs tick` for cron, `keel serve` for the HTTP API and the dashboard, and Temporal as a host. `keel serve` needs the `serve` extra (`pip install "keel-runtime[serve]"`), which adds Jinja2. [Run in production](https://hwennnn.github.io/keel/docs/guides/production), [Temporal](https://hwennnn.github.io/keel/docs/guides/temporal)
- **Packaging.** `pip install keel-runtime`, on Python 3.11 to 3.14. The core needs only `httpx`; each integration is an extra.
