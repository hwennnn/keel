# Runtime guarantees

Keel makes ten promises about a run. The table gives each one, its status and the test file
that proves it. A section per guarantee then says what holds, where it stops, and which test
proves an edge case that needs one.

The tests drive an operations workflow: onboarding a new employee. One run reads the hire from
an HR system, creates accounts, opens an equipment ticket, messages the manager, waits days
for a laptop, gets a human approval for admin access, and then checks each system to confirm
the work is done. The fake HR, ticket and chat systems are `tests/fake_systems.py`. Each keeps
its state in a JSON file, so a test can crash a run, start it again, and read what the system
really holds. No onboarding code lives in `src/`.

A guarantee is **Met** when a test proves it, **Partial** when part of it is proved and the gap
is named, and **Missing** when no test proves any of it. `tests/docs/test_docs.py` fails when a
test file or a test named on this page does not exist.

| | Guarantee | Status | Proved by |
| --- | --- | --- | --- |
| R1 | Durable steps. A crash at any point resumes the run. A finished step is replayed, not run or billed again; an operator retry runs it again on purpose. | Met | `tests/crash/test_crash_matrix.py` |
| R2 | Per-system permissions. Every tool declares a system, and the operator's allow list decides. A run that lacks a grant is refused before its first step, and a denial sticks. | Met | `tests/guarantees/test_r2_access.py` |
| R3 | Safe external writes. Each tool call has a stable idempotency key. After a crash between a write and its checkpoint, a `reconcile` hook asks the real system before writing again. | Met | `tests/guarantees/test_r3_reconcile.py` |
| R4 | Long waits. A wait or timer survives restarts, can last days, has a timeout path and holds no worker. | Met | `tests/guarantees/test_r4_wait.py` |
| R5 | Human approval. A step pauses until a person approves or denies it from Python, the CLI or HTTP. Who decided and when is recorded, an approval expires, and a denial stops the run. | Met | `tests/guarantees/test_r5_approval.py` |
| R6 | Verified done. A run can end with a check in code that reads the real system. A failed check means the run is not done, and its reason is stored. The model's claim never counts. | Met | `tests/guarantees/test_r6_check.py` |
| R7 | Tenant isolation. Allow lists, spend caps and credentials are per tenant. Credentials are resolved inside tools and never reach the model, the logs or the event log. | Met | `tests/guarantees/test_r7_tenants.py` |
| R8 | Evidence. A run report from the event log covers every step, tool call, check, approval, cost and error, in words a non-engineer can read. | Met | `tests/guarantees/test_r8_report.py` |
| R9 | Operator control. Status, cancel, approve, deny and retry from a step, over HTTP and the CLI, each one audited. | Met | `tests/guarantees/test_r9_operator.py` |
| R10 | Learning loop. A hit or miss label attaches to a run or a step. A recorded run can be replayed after a change, with the model steps you name run again. | Met | `tests/guarantees/test_r10_learning.py` |

The same guarantees hold for `run()`, `App`, `keel serve`, `keel.temporal` (which runs the
same `App`), the wrapped loop (`wrap_messages`, `wrap_openai`, `wrap`, `durable_tool`) and the
agent SDK adapters in `keel.integrations` (Pydantic AI, LangGraph and the OpenAI Agents SDK,
in `tests/loop/test_integrations.py`). The adapters are tested offline with a scripted model;
a real provider's model and the SDKs' own session resume are not covered.

## R1. Durable steps

- Every step's result is stored before the run moves on. A restart replays finished steps
  from the store: the model and the tool are not called again, and nothing is billed again. A
  run killed anywhere finishes once
  (`tests/crash/test_crash_matrix.py::test_a_whole_run_survives_a_crash_anywhere`).
- A step a killed process was running is held by its lease. The next start raises `LeaseHeld`
  until the lease runs out (30 seconds by default), then takes the step
  (`tests/crash/test_crash_matrix.py::test_a_killed_tool_waits_out_the_lease`).
  `keel serve --queue` keeps such a job and starts it again later; it does not fail the run.
- A call a crash interrupted is billed once. Its result and its charge are stored in one
  transaction. Keel 0.1 stored them one after the other, and a wrapped turn it left between the
  two is settled from the checkpoint on replay
  (`tests/money/test_billed_once.py::test_a_turn_killed_before_its_settle_is_billed_once_on_replay`).
  A reservation claimed back after its lease ran out is checked against the caps again.
- When two workers race for a step, the run keeps one result. A worker whose step was taken over
  stores nothing and does not touch the new owner's row. The call it made is billed on a row
  keyed `{step}#late`, and it raises `Fenced` or `HoldLost`
  (`tests/store/test_taken_over_worker.py::test_a_worker_taken_over_after_its_call_stores_nothing_and_is_billed_apart`).
  A result whose lease ran out while nobody took the step is kept. A stored reply is handed only to a call that asked the same
  request; any other raises `StepMismatch`, and every call made stays billed.
- A model step that starts again gets a stored reply only for a question it asked before, of the
  same model. This holds when the step asks in another order, from threads, or skips a question
  because a `durable_tool` replays its result
  (`tests/run/test_live_replies.py::test_threads_that_ask_in_another_order_get_their_own_replies`).
  Keel knows a model by the `model` name of its client: two clients with no such name, or with the
  same name and other settings, count as the same, and one can get the other's reply. Give them
  different model names, or ask from them in separate steps.
  A question that changed is asked and charged again, where a wrapped loop raises `StepMismatch`.
  One that changes with every start, such as a prompt with the time in it, is paid by each start, so
  a run near its cap can stop there. Keep such a value out of the prompt, or make it in an earlier
  step.
- A `durable_tool` call that raises stores its failure and frees its spend row in one
  transaction. The next call raises the failure again without calling the function.
- A run that reads `done` stays `done`. A start that a later start overtook, and that wakes
  after the run finished, writes nothing the status is read from: it replays the finished
  steps, raises `Fenced` at its first other write and sends no further paid call. This holds
  for a failing check, a dropped connection after the outcome is stored, a drain and a queue
  task that raises afterwards; `tests/crash/test_done_stays_done.py` has a case for each.
  Only an operator's `retry_from` changes a done run.
- A run never reads `done` while the newest start's step list has a step that has not run. A
  start whose list adds a step reopens the done run and appends a `run_reopened` event.
- A `Step(when=...)` answer is stored before the step starts and holds across a crash and
  across two workers
  (`tests/run/test_steps.py::test_two_workers_keep_one_answer`).
- On `SIGTERM` a worker finishes its in-flight step within the drain grace
  (`KEEL_DRAIN_SECONDS`). A call that returns after the grace is still stored and billed, and
  the next worker replays it. Once the grace is over no `durable_tool` call starts: it raises
  `Drained`, calls nothing and reserves nothing.
- A tool function that noted a cost with `note_tool_cost` and then failed, or asked for a wait
  or an approval, is billed that cost, on a row keyed `{step}#billed`
  (`tests/money/test_holds.py::test_a_cost_noted_before_a_wait_is_billed_on_every_start_that_spent_it`).

Limits:

- A tool with no `reconcile` runs again after a crash between its write and its checkpoint.
  That is R3.
- A process killed before its call returns leaves the reservation until the lease runs out.
  After that it counts toward no cap unless the run is started again, which claims it back.
  The provider may still bill that call, and Keel does not see the bill: each crashed call
  whose run is never started again can leave up to its estimate outside every cap.
- A `when` with side effects, or one that reads anything but `prior` and `input`, is not
  covered.

## R2. Per-system permissions

- Every tool step declares a system and an access, `read` or `write`. A grant of `hr:read`
  allows reads only, and a bare `hr` allows both. A step that names no access is checked as a
  write.
- Each start checks every tool step the run still has to run, before any step runs. When one
  lacks a grant, the start raises `PermissionDenied`, names every missing grant, stores a
  denial for each refused step and calls no tool, so a run is never stopped half way with
  writes made
  (`tests/tools/test_permissions.py::test_a_missing_grant_refuses_the_start_before_any_tool_is_called`).
- A step with a `when` is checked when it runs, not at the start. A finished step is not
  checked again, so a resumed run needs only the grants of the steps it has left, and a grant
  taken away while a run waits refuses the next start.
- A denial sticks. It stays after the allow list grows, until `retry_from` opens the step again
  (`tests/tools/test_permissions.py::test_a_stored_denial_refuses_the_start_until_the_step_is_retried`).
- The operator's lists only narrow. A policy passed in code cannot widen `KEEL_TOOL_ALLOW`.
  `keel serve` answers a refusal with `403`, and under `keel.temporal` the workflow fails and
  the tool never runs.
- A refused `durable_tool` call runs no function and reserves no spend: on a first call and a
  replay, sync or async, with or without `Retry`, inside a wrapper or nested in a `run()` tool
  step
  (`tests/loop/test_wrapped_loop.py::test_a_refused_priced_tool_runs_nothing_and_reserves_nothing`).
  A tool that declares no `system` is refused. An `access` other than `read` or `write` is
  refused when the tool is made. The tool hands out no bare function that skips the check.
- A run has one policy. A `durable_tool` built with a `policy=` of its own and called in a run
  with a different policy raises `PolicyError` and does not run, in a wrapped block and nested
  in a `run()` tool step, so a tool's policy never replaces the run's tenant grants or caps
  (`tests/tools/test_permissions.py::test_a_tool_with_a_policy_of_its_own_cannot_replace_the_blocks`).
- A refusal the loop catches is listed in the report as a refused call, and the run ends as the
  loop ends it, `done` or `failed`. A refusal that leaves the loop stops the run as `denied`.
- Pydantic AI and the OpenAI Agents SDK leave the block on a refusal without waiting for the
  tool calls they started beside it. A call already running finishes and is stored and billed
  once, and the run still reads `denied`
  (`tests/loop/test_integrations.py::test_a_refused_run_reads_denied_while_a_tool_beside_the_refusal_still_runs`).
  A call that only begins after the block ended raises `BlockClosed`: it does not run, and
  nothing is sent or billed
  (`tests/loop/test_integrations.py::test_a_tool_call_that_begins_after_the_refusal_ended_the_run_does_not_start`).

Limits:

- The wrapped loop checks nothing by default. A step list (`run()`, `App`, `keel serve`,
  `keel.temporal`) denies every declared system when no list grants it. A wrapped loop
  (`wrap_messages`, `wrap_openai`, `wrap`, `durable_tool`) is checked only when it is given a
  `policy=`, or the operator set `KEEL_TOOL_ALLOW` or `KEEL_POLICY`. With none of them every
  `durable_tool` runs.
- LangGraph's tool node waits for its calls inside the block, so calls it started beside a
  refused one run and are billed, as in a loop that caught the refusal.

## R3. Safe external writes

- Each tool call has a stable key. `current_step_key()` returns the same value after a crash
  and across `Retry` attempts, and a tool function with an `idempotency_key` parameter is
  passed it
  (`tests/crash/test_crash_matrix.py::test_the_step_key_is_the_same_after_a_crash`).
- `Tool(reconcile=...)` on a step and `durable_tool(reconcile=...)` in a loop ask the real
  system first after a crash between the write and the checkpoint. What `reconcile` finds is
  the result, and the write is not made again
  (`tests/guarantees/test_r3_reconcile.py::test_a_crash_after_creating_the_account_leaves_exactly_one_account`).
  In a loop a priced call is also charged once
  (`tests/loop/test_wrapped_loop.py::test_a_crash_after_the_write_ends_with_one_account_charged_once`).
- A store that is away when the tool returns does not cost the result. The write that stores
  it waits for a locked SQLite file or a restarting Postgres server and is made again for up
  to `KEEL_STORE_WAIT_SECONDS` (30 unset)
  (`tests/store/test_store_away.py::test_a_finished_tools_result_is_stored_once_a_locked_store_is_free_again`).
  Past that the step raises `StoreUnavailable`, no `Retry` calls the tool again in that
  start, and the next start asks `reconcile` first
  (`tests/store/test_store_away.py::test_a_store_locked_past_the_wait_fails_the_step_and_the_next_start_reconciles`).
- A Postgres connection lost at any statement after the call, the commit included, keeps the
  result and charges the call once, for tools, `run()` steps and model calls
  (`tests/store/test_cut_connection.py::test_a_cut_at_any_statement_after_the_call_keeps_its_result`).
  A lost write is made again from its start, so it decides on what is in the store by then, and a
  result another worker stored meanwhile stands
  (`tests/store/test_cut_connection.py::test_a_cut_call_does_not_write_over_the_worker_that_took_it_over`).
- A start paused between `reconcile` and the write does not write after another worker took
  the step over: it renews its lease before the call, finds the step taken and raises `Fenced`.
- A step that raises is not called again in the same `run()` unless it sets
  `Step(retry=...)`, and a write step without a `reconcile` cannot set one
  (`tests/run/test_steps.py::test_a_write_step_without_reconcile_cannot_ask_for_a_retry`). A
  cancel, a drain or `SIGTERM` ends the tries before the next one.
- A deploy that renames or removes a step with stored work is refused with `TaskChanged` and
  changes nothing, so the write is not made again under a new name
  (`tests/run/test_task_changed.py::test_a_start_that_drops_a_step_with_stored_work_is_refused_and_changes_nothing`).
  Finish the run with the step list it started with.

Limits:

- After a failover or a crash of the Postgres server it cannot be told whether the last commit
  landed. The write raises `StoreUnavailable`, which says that the outcome is not known, and is
  not made again
  (`tests/store/test_lost_transaction.py::test_another_server_cannot_say_whether_a_commit_landed`,
  `::test_a_server_that_crashed_cannot_say_whether_a_commit_landed`).
- SQL of your own in `Store.transaction()` or an `Idempotency.once` callback is never made again.
  A connection lost there raises `StoreUnavailable` and stores nothing of the block
  (`tests/store/test_lost_transaction.py::test_nothing_after_a_loss_the_caller_caught_is_stored`).
- With spend in a second database (`Policy(ledger=...)`) no transaction covers a wrapped turn's
  reply and its charge. A turn whose row another worker takes between the two is charged twice,
  never less than it cost, and three times for two calls when that worker called too. The row is
  renewed just before the reply is stored, so this needs that one write to outlast a whole lease.
- Without a `reconcile`, a tool whose process died after the write and before the checkpoint
  writes again. Send `current_step_key()` to a system that dedupes on it.
- A lease is a promise about time, and a stopped process does not see time pass. A worker
  stopped between the start of its write call and the write still sends that write when it
  wakes. If its lease ran out meanwhile, another worker may already have checked, found
  nothing and written. Keel keeps one result and one bill, but cannot take the second write
  back. Use a system that dedupes on the key, or keep the lease longer than any pause a worker
  can have.

## R4. Long waits

- `Step(wait=True, timeout=..., on_timeout=...)` parks a run for as long as it takes. A parked
  run holds no worker and no process, and a signal resumes it from any process
  (`tests/guarantees/test_r4_wait.py::test_the_run_parks_for_days_and_resumes_on_the_shipping_signal`).
  Past its deadline the wait stops the run or moves on, as `on_timeout` says.
- A second start with no signal runs nothing again
  (`tests/run/test_waits.py::test_a_second_start_without_a_signal_does_not_rerun`).
- `Step(until=fn)` gives a wait or an approval its deadline as a date. `fn` is called once, by
  the start that opens the wait, and the deadline is stored in UTC, so a restart reads the
  stored one
  (`tests/run/test_steps.py::test_the_deadline_is_computed_once_and_survives_restarts`). A
  value that is not an aware `datetime` stores nothing, and the next start asks again. Only
  `retry_from` over the step drops a stored deadline.
- `run_status(...).ready` says a run can move, and `keel runs tick` (or `tick(tasks)`) starts
  each ready run once, also when two ticks run at the same moment
  (`tests/ops/test_cli.py::test_two_ticks_at_once_run_a_step_once`).

Limits:

- Keel runs no scheduler of its own. Something has to call the tick, such as cron, and a
  deadline is acted on at the first tick or start after it.

## R5. Human approval

- `Step(approval=True)` parks the run until `approve` or `deny` arrives from Python, the CLI or
  `POST /runs/<id>/approve` and `/deny`. The decision records who and when. A denial stops the
  run as `denied` before the gated step runs
  (`tests/guarantees/test_r5_approval.py::test_a_denial_stops_the_run_before_the_grant_and_stays_stopped`),
  and an approval nobody answers expires
  (`tests/guarantees/test_r5_approval.py::test_an_approval_nobody_answers_expires`).
- A plain `signal` cannot decide an approval, before or after the run reaches it.
- Each request has an id, and every decision names the one its approver read. A decision
  without the id, or with the id of another request, run or tenant, is refused and stores
  nothing, from Python, the CLI, HTTP, the dashboard and Temporal
  (`tests/tools/test_approvals.py::test_no_surface_takes_a_decision_without_the_exact_current_id`).
- An approval holds only for what its approver was shown. A tool step that runs again, or a
  changed earlier output the tool reads, asks its approval again (`Tool(approval=)`), and a
  decision on a request asked again meanwhile is refused. An approval step whose `shows=`
  changed asks again while a step after it is left to run.
- An approval step that was approved keeps its decision once every step after it is finished
  and kept, also when what it shows changed since: a decision could stop nothing. After
  `retry_from` it is asked again when a step after it runs again or never finished. When it
  keeps its decision, an `approval_kept` event names the earlier steps that ran again since,
  and naming the step in the retry is refused. One that was denied, timed out or never
  decided is asked again when the retry names it. An approval that is asked takes a yes or a
  no, and a no after a retry names the later steps that had already run
  (`tests/run/test_retry_from.py::test_an_approval_keeps_its_decision_when_every_step_behind_it_is_kept`).
- `durable_tool(approval=)` and `wait_for_approval` in a loop ask once per call, and bind the
  decision to the exact arguments the call runs with, defaults filled in. A value with no exact
  form is refused before anything is asked. A value its own type leaves out or changes
  (pydantic's `exclude=True`, a subclass's fields, a serializer) is covered too: the approver
  sees its name, not its value, and the store keeps only a hash
  (`tests/tools/test_hidden_fields.py::test_an_approval_holds_for_a_value_its_type_hides`).
  The request lists each by place in `hidden`, apart from the arguments, so text in an
  argument cannot pass for one (`::test_every_view_names_the_marks_that_are_real`).
  Not covered: an attribute that is not a field, such as a private one, and what a serializer
  leaves out of a class Keel cannot write, which the request says at that value. The arguments are stored as the call runs with them,
  less the secrets Keel knows.
- The approval view (`pending_approvals`, `keel runs show`, `waiting_on` in
  `GET /runs/<id>`, the run page's approval panel) shows the arguments as the call will run
  them, less exact registered secrets and whole tokens of a known credential format. It parses
  no text
  (`tests/masking/test_approval_view.py::test_the_approver_sees_what_will_run_and_every_other_way_out_masks_it`).
- Nothing but a credential is hidden from the approver, and what is hidden is counted. The
  view masks a span only when all of it is a token's own alphabet and shape, so text between a
  PEM BEGIN and END line that is no key body is shown. Each request says how many values the
  view masked, by argument (`masked`), and `keel runs show` and the run page say `Masked`
  before the call
  (`tests/masking/test_approval_view.py::test_an_approver_is_shown_text_a_model_wrapped_in_a_key_block`,
  `::test_every_approval_view_says_how_many_values_it_hid_and_where`).
- A value too long to show is marked, never cut silently. A text longer than 65,536 characters
  is shown as `{"$cut": ..., "sha256": ..., "text": ...}`: its first 65,536 characters, its
  full length and the SHA-256 of all of it. The request's `cut` list names it, and `keel runs
  show` and the run page say `Not shown whole` before the call. The decision is bound to the
  whole value, which is what runs
  (`tests/tools/test_approvals.py::test_an_argument_too_long_to_show_is_marked_cut_on_every_surface`).

Limits:

- `by` is the name the person gives. The HTTP service has one shared token (R9).

## R6. Verified done

- `Step(check=True)` runs code against the real systems. A check passes with `True` and fails
  with `False` or a list of reasons. A failure stops the run as `failed` and stores the
  reasons, whatever the model said
  (`tests/guarantees/test_r6_check.py::test_a_failed_check_keeps_the_run_from_being_done_whatever_the_model_said`),
  and a later start checks again.
- A pass is kept only when every check that ends the task passed, so a pass from a failed run
  is never replayed, and a crash between two closing checks keeps no pass
  (`tests/run/test_checks.py::test_a_crash_between_trailing_checks_keeps_no_pass`).
- A check that raises is a failed check, and the checks after it still run
  (`tests/run/test_checks.py::test_a_check_that_raises_is_a_failed_check_and_the_rest_run`).
- The stored reasons are the check's own. A store error after a failed verdict raises as that
  error and stores no failure, and the next start reads the system again
  (`tests/run/test_checks.py::test_a_dropped_connection_after_a_failed_verdict_does_not_replace_its_reasons`).
- A check must be code and must return a verdict. One that returns none fails and runs once.

Limits:

- Nothing forces a task to end with a check, and Keel cannot tell whether a check reads the
  real system.

## R7. Tenant isolation

- The policy gives each tenant its own tool list
  (`tests/guarantees/test_r7_tenants.py::test_the_policy_gives_each_tenant_its_own_systems`)
  and a spend cap across all of its runs
  (`tests/guarantees/test_r7_tenants.py::test_a_tenant_spend_cap_covers_all_of_that_tenants_runs`).
  A policy passed in code narrows the same way. A priced `durable_tool` call and a wrapped
  model turn count toward the tenant's cap too.
- A tool reads its tenant's credential for its own system with `current_credential()`,
  inside the tool. It never goes into a prompt. A start for another tenant's run is refused and
  changes nothing, a tool in a wrapper cannot run as another tenant, and two tenants on two
  threads each get their own secret.
- The store keeps exact values with known secrets removed. A result, a model reply, an error,
  a check reason and a `durable_tool` error's arguments lose each value `current_credential()`
  returned to the tenant in this process (the 256 it resolved most recently) and each provider
  key a Keel wrapper holds or sends, as given and in base64, percent-encoded, hex and
  JSON-escaped form
  (`tests/masking/test_store_keeps_exact.py::test_a_credential_fetched_in_one_step_is_redacted_in_a_later_steps_error`).
  A wrapped turn's reply in a run with a tenant loses them too, in the reply handed back and
  in the stored one
  (`tests/guarantees/test_r7_tenants.py::test_a_wrapped_reply_loses_the_credential_its_tenant_resolved`).
  No pattern runs over stored data, so a replay returns and raises what the live call did: the
  same error class when its module is loaded, else `ReplayedError`, with the same message and
  arguments.
- Every way out masks with one function, `mask_secrets`: the report, the run page, every HTTP
  body, every `keel runs` command, `keel traces`, what `keel serve` logs, telemetry content
  capture and Temporal payloads
  (`tests/masking/test_ways_out.py::test_no_route_or_command_shows_a_secret`). It masks the
  exact values above, whole tokens of a known format (the table in [Masking](https://hwennnn.github.io/keel/docs/reference/masking), PEM blocks,
  JWTs), any value under a name with a strong secret word (`password`, `secret`, `api_key`,
  `token` and the rest, plus `KEEL_SECRET_NAMES`), and in text the token after `Bearer`, a
  URL's password and the value after such a name. A text that leaves the process is cut to
  64 KB, and a secret the cut splits is masked whole.
- An HTTP refusal and the error text of `keel runs tick` and `keel runs start` use only the
  secrets of the run's own tenant, and return the run id as sent, so an answer never tells
  whether a string is another tenant's secret.

Limits:

- Step arguments, run input and approval arguments are stored as given. A credential the
  caller copies into them stays in the store, and is masked only where it is shown.
- A secret Keel never saw, such as a key a provider echoes in an error, is stored as raised and
  shown unless a rule above matches it. `SECURITY.md` lists the known masking gaps. Restrict
  access to the store, encrypt it at rest and prune it.
- A `durable_tool` or wrapped turn in a run with no tenant loses provider keys only.
- Whitespace around a tenant id is dropped (`str.strip`: spaces, tabs, a newline, a no-break
  space), so `"north"` and `"north "` are one tenant. An id is otherwise exact. Normalize ids
  that come from customer-chosen names before they reach Keel.
- The exception a model step raises to your code is not edited.
- A cap can be passed by a provider's bill above its estimate, once per call in flight. See
  [how far a cap can be passed](https://hwennnn.github.io/keel/docs/add-keel/spend#how-far-a-cap-can-be-passed).
- Tenant isolation covers what runs inside a run, not the callers of `keel serve`. Its one
  shared token reads and drives every tenant's runs. Put a service with its own access control
  in front of it.

## R8. Evidence

- `keel runs report` and `run_report` export every step with its result, waits, approvals,
  checks, refusals, errors and spend, in plain words
  (`tests/guarantees/test_r8_report.py::test_the_report_tells_the_whole_run_in_plain_words`).
  A denied run says who refused and that it stopped.
- Every try of a step has its own entry, in time order, with its cause, outcome and charge
  (`tests/run/test_steps.py::test_a_step_run_twice_has_two_entries_in_time_order`). An error
  shows its step, type and message, credentials removed and long text cut. A try stopped
  because a provider billed a failed call past a cap keeps the provider's error as
  `provider_error`.
- A try whose worker died after the step's checkpoint is recorded by the next start, marked
  `recovered`, with its charge, once even when two workers resume together. A late bill is
  listed by the try that made the call. A bill that no try lists yet shows on a try of its own,
  with cause and outcome `unrecorded`.
- The tries add up to the run's settled spend, and every view agrees: `run_status`,
  `keel runs show`, `keel runs list`, the report and `GET /runs/<id>`
  (`tests/money/test_spend_property.py::test_every_view_of_a_runs_spend_agrees_and_its_tries_add_up_to_it`).
  The report reads the run as it was at one moment, so a bill settled while it reads is in all
  of it or none of it.
- A parent and its child runs get the same `own` and `with_children` totals in every view,
  written as `$0.12 own, $0.40 with 3 child runs`
  (`tests/money/test_spend_property.py::test_every_view_gives_a_parent_and_its_child_runs_the_same_totals`).
- A wrapped run lists each step it stored and the cap its calls were held to. A replay never
  stores a cap the run did not run under, and a run with no cap reads `no cap`.
- Every line of the report is one Keel wrote. Text the run stored (a model's reply, a tool's
  arguments and result, an error's message, a note) is printed inside its line with each
  control character written out (a newline as `\n`, ESC as `\u001b`), so it cannot add a
  section or a bullet to the report, and cannot erase or hide a line in a terminal. Every
  `keel` command that prints text does the same, and letters of every script print as written
  (`tests/ops/test_printed_text.py::test_stored_text_cannot_add_a_line_or_a_section_to_the_report`,
  `::test_no_command_prints_a_character_a_terminal_acts_on`).

Limits:

- Step arguments are not shown.
- Stored text is on one line, so a result of several lines reads with `\n` between them. Inside
  its line it is not quoted: a result can still hold `**bold**` or a sentence that reads like
  Keel's. It cannot start a line.
- `RunStatus` and `GET /runs/<id>` count a root run's child runs in its spend; `keel runs` and
  the report count the run's own rows, and give the total with its child runs beside it.

## R9. Operator control

- Status, report, cancel, approve, deny, retry from a step and label work over HTTP, the CLI and
  Python. Each change appends an `operator_action` event with who and when, and every operator
  route needs the token
  (`tests/guarantees/test_r9_operator.py::test_approve_then_retry_from_a_step_over_http_with_an_audit_trail`).
- Cancel refuses only a `done` run; a `failed` or `denied` run takes it and reads `cancelled`
  (`tests/run/test_pause_cancel.py::test_http_cancels_a_failed_run_and_refuses_a_done_one`).
  A cancel and the end of a run are decided in one transaction each: a cancel stored before the
  run records its outcome makes it `cancelled`, also while the last step or check runs
  (`tests/crash/test_done_stays_done.py::test_a_cancel_stored_before_the_run_ends_makes_it_cancelled`).
  The step in flight is not interrupted, so its write happened.
- A status read judges the run at one moment: a read taken while an attempt opens or stops
  gives the status before or after, and a `failed` answer carries the failure the run stored
  (`tests/ops/test_status_and_report.py::test_a_write_during_a_status_read_is_seen_whole_or_not_at_all`).
- `retry_from(only=)` is refused when it leaves out the step whose denial or timeout stopped
  the run.
- A retried model turn of a wrapped loop is a new call. What the first one cost stays in the run's
  cap, the account cap and the reports
  (`tests/loop/test_retry_wrapped_turn.py::test_a_retried_turn_is_sent_again_and_both_calls_count`).
  A turn that has later calls is refused until `only=` names them all, so no tool acts again
  unasked
  (`tests/loop/test_retry_wrapped_turn.py::test_no_tool_acts_again_unless_the_retry_names_it`).
  That holds for a tool call that was killed or that raised too
  (`tests/loop/test_retry_lost_calls.py::test_a_tool_that_may_have_acted_is_named`), and for
  each kind of call a stored reply asks for
  (`tests/loop/test_retry_asked_calls.py::test_a_tool_a_responses_reply_asked_for_and_that_raised_is_named`).
  Not for a call that stored nothing and that no stored reply asks for, as when the loop itself
  chose a `retry=True` tool that raised.
- A pause stops a run at a step boundary without ending it. Signals and decisions sent while
  paused are taken on resume, and a tenant pause stops its runs and new starts.
- `keel serve --queue` never drops an accepted job without a word: a job refused before its run
  opened reads `failed`, with the reason, secrets removed
  (`tests/serve/test_serve_queue.py::test_a_job_refused_before_its_run_opened_reads_failed_with_why`).
  A store that fails before the task starts does not end the job: it stays queued, the log and
  `GET /runs/<id>` say why, and it is tried again after a pause that grows to 30 seconds
  (`tests/serve/test_serve_store_errors.py::test_a_queued_job_outlives_a_store_error_before_its_task_starts`).
  A server does not repeat a task function it already called, because Keel has no record of
  its code before `run()`: the run says that the store failed and how to start it again
  (`tests/serve/test_serve_store_errors.py::test_a_task_function_that_met_the_lock_is_not_called_again`).
  With more than one `--queue` server, one of them claims a job in the store before it calls the
  task function, and renews the claim while the function runs, so the others do not call it
  (`tests/serve/test_serve_claims.py::test_two_servers_call_a_task_function_once`). The claim ends
  by itself within 5 seconds of its server's death, when the servers' clocks agree. The function's
  own code before `run()` can still run again: after its server died or stalled for longer than the
  claim, or when `keel runs tick` or another server takes a job before the end of the first start is
  stored. Put effects in a step of `run()`, a `durable_tool` or an `App`: those are not repeated so.
  Any other job is dropped only once the run says why it ended
  (`tests/serve/test_serve_store_errors.py::test_a_job_stays_until_why_it_ended_is_stored`).
  Under Temporal, a delivery that cannot apply never blocks the ones behind it.
- `/healthz` answers without a token or an allowed `Host`, also over the connection cap.
  Clients that have not sent a whole request hold at most half the connection cap: one over
  that half has a second to finish, and gives its place to a new connection when the cap is full
  (`tests/serve/test_serve_security.py::test_sockets_that_never_finish_a_request_cannot_fill_the_cap`).
- A pruned run id cannot be started again, and a pruned run's late bill still counts toward its
  tenant.
- On a store at another catalog version, `run`, `signal`, `cancel_run`, `keel runs`,
  `keel serve` (`503`) and `keel migrate` refuse with `SchemaMismatch` and change nothing. A
  queued job stays queued.

Limits:

- The service has one shared token, not per-person accounts, and `by` is the name the operator
  gives. It has no per-tenant access control (R7).

## R10. Learning loop

- `label` (Python, CLI, HTTP) stores hit or miss on a run or a step. A label on a run that does
  not exist, or on a step the run never had, is refused everywhere.
- `replay` reruns new code on a run's recorded model replies, tool outputs and decisions, in a
  scratch store
  (`tests/guarantees/test_r10_learning.py::test_a_miss_label_and_a_replay_that_shows_the_fix_holds`).
  Only the tools and model steps named `live` run. A recorded step plays back free, and a tool
  step that is neither recorded nor live is refused.
- A live model step is capped and charged in the scratch store, and the recorded run's store is
  only read
  (`tests/tools/test_replay.py::test_the_charge_lands_in_the_scratch_store_and_never_in_the_source`).
  Before it writes anything else, a replay commits a probe row to its scratch store and is
  refused when the run's store can read it. So the run's own store reached through another URL,
  another role or a link to the file is refused
  (`tests/tools/test_replay.py::test_one_database_reached_through_two_roles_is_refused`), and a
  copy of the file is another store.

Limits:

- A crashed replay is not resumed: run it again under a new `replay_id`.
- A recording in a store at another catalog version is refused before it is read.
