# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
