# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

### Fixed

- **After a kill, prompts that were out at the same time are told apart, so a stored reply's write is not sent again.** This concerns you if one run under an agent SDK or a wrapped client asks several prompts at once, for example with `asyncio.gather`. When the process died with only a later prompt's reply stored, and the restart asked that prompt first or with another text, it was asked and paid for again, and its tool ran again: a second email. The run could end `done` with no error. Every version since 0.1.1 has the fault.
  - Before a prompt goes out while another one still waits for its reply, Keel now stores which prompts are out, also when earlier prompts of the run have finished. After a crash each prompt gets its own first reply, whichever is asked first. One order can still be refused: when one prompt had stored its second reply and the other had not, ask that one first ([the crash cases](https://hwennnn.github.io/keel/docs/reference/crash-cases#a-wrapped-loop)). One prompt at a time stores nothing more. There is no new table.
  - After such an overlap, a prompt that the run does not know raises `StepMismatch`, and nothing is sent, until the restart has asked the prompts below that have a stored reply. It may be one of them with another text. Before, it was asked, and its tool could act a second time.
    - These hold up an unknown prompt: the first prompt, those that were out at the same time, and those first asked after the overlap, also when the run had finished.
    - These do not: another prompt that was asked alone before the overlap, and one that a model's own client asked, once the turn it belongs to is stored.
  - So ask all of those again before a new or changed one. The first prompt is one of them, and it need not come first: a prompt that got further than the others does ([Troubleshooting](https://hwennnn.github.io/keel/docs/reference/troubleshooting#starting-a-run-again)).
  - Two limits stay. In a run whose prompts never waited at the same time, only the first one is protected: a later one with another text is a new prompt, and its tools act, also after a turn whose client asked a prompt of its own. And a write whose result was not stored before the kill is called again under the same key, so give the tool a `reconcile` or pass `current_step_key()` on.
  - **A run that 0.6.1 or earlier started, and that was killed at this point, can stop with that error too,** because those versions did not store which prompts were out. A prompt with a stored reply still gets it. Ask those first, then the others: [Troubleshooting](https://hwennnn.github.io/keel/docs/reference/troubleshooting#starting-a-run-again) has the steps. When both first replies were stored, such a run looks as if it asked one at a time, and the first of the two limits holds.
  - Upgrade every worker on the store. An older one still asks again.

## 0.6.1 - 2026-12-26

Queue servers now agree on a second start, and reports list the calls a wrapped loop paid for outside its steps. The store stays on catalog 19. There is nothing to migrate.

Before you upgrade, check [approvals, signals and queue retries](https://hwennnn.github.io/keel/docs/guides/upgrade#from-060-to-061). For SQLite backups, keep the [journal beside the real file](https://hwennnn.github.io/keel/docs/guides/production#back-up-and-restore).

### Added

- **The `live_complete` calls of a wrapped loop are listed beside its steps.** They were in the run's total and on no step, so the steps added up to less. `run_report`, `GET /runs/<id>` and `keel runs show --json` have them as `other_calls`, with the time, the model and the cost of each. The report and `keel runs show` print them, and the run page has them on the run's own panel.
  - Keel's estimate for a call that lost its connection is one of them, and so is a turn that a retry sent back, until it runs again.

### Fixed

- **A run posted again to another queue server is started once more.** This concerns you if two or more `keel serve --queue` servers share a store, for example behind a load balancer. When one server ran the run and the same `POST /runs` came to another, the answer was `queued`, but no start followed: a run that then failed stayed `failed`. The answer is now `running`, and the run is started once more after that start, as on the server that runs it.
  - A client that sends its request again after a timeout can cause that second start too. Finished steps are not run or paid for again, but a task function's own code outside `run()` runs again. Put every effect in a step or a `durable_tool`.
  - Upgrade every queue server on the store. An older one still answers `queued` for a run that another server runs, and starts nothing.
- **`GET /runs/<id>` on every server, `keel runs show`, `keel runs list` and the dashboard read `running` as soon as a queue worker has the run.** Another server and the lists read `queued` while the task's own code before `run()` ran, and the server that ran it read the word of an earlier start, such as `failed`.
- **A wrong `schema=` creates no tables.** `cancel_run`, `retry_from`, `pause_run`, `resume_run`, `label`, `signal` and `keel runs prune` made a new, empty store in a Postgres schema with a typing mistake, and a signal was stored there, where no run reads it. They now raise `UnknownStore`, as `approve` and `deny` do. So does an SQLite file with no Keel tables, or with an empty list of catalog versions, except for `signal`.
  - This concerns you if you send a signal with `schema=` before the first run has made that schema. Create it first: `keel migrate --mode create --schema NAME`.
- **A store in a folder this user may not read raises `StoreUnavailable`, which says what to check.** It was a bare `PermissionError`. `keel runs tick` said that there was nothing to tick, and exited 0.
- For a store behind a symbolic link, the message about a write that a killed process left half done names the journal where it is, beside the real file.
- **`live_complete` inside the client of a model whose ledger is `SpendLedger(":memory:")` is charged to that ledger**, and so it is with `store=":memory:"`. The call was sent and paid, no cap counted it, and it raised `UnknownStore`. With `KEEL_LEDGER_PATH=":memory:"`, `live_complete` outside a run now says that it needs a file or a Postgres URL. It named `keel migrate`, which could not help.
- `retry_from` takes a tool name with half of a surrogate pair, which a model's reply can hold, and the command that a refusal prints works. It raised `UnicodeEncodeError`.
- A retried turn of a wrapped loop keeps a signal of its name, which was lost, so the run waited for it once more. It also keeps an approval of its name that the run took before every call that runs again. Any other approval of that name is asked again, as before, also one given under Keel 0.6.0 or earlier.
- **A signal never stands in for an approval.** When a name was a wait for a signal and is an approval now, the approval is asked. The run took the signal as the decision when it looked like one, and raised `ValueError` when it did not.
- **An approval never stands in for a signal.** `wait_for`, or a wait step, with the name of an approval of the same run raises `SignalConflict`. It returned the decision, with the approver's name and note, so the run went on without its signal. The approval and its decision stay as they are. This concerns you if a run uses one name for both: give the wait a name of its own.
- **A start that is held up does not go on with an answer to another request.** After a start stored what a wait got, another one can open that wait or approval again, for example with `retry_from` once the lease of the first has lapsed. The first start then took the new row for its own: a decision as a signal, a new request as a timeout, another signal or another `on_timeout`, or a yes to other arguments or another `shows`. It could also record its old decision on the new request. It now reads `waiting`, or raises `SignalConflict` where a wait's name became an approval, and the next start reads what is there.
- `retry_from` finds an approval that was asked after the reply it replaces also when the clock of the machine that asked was behind. It kept that approval without a word.
  - It names every approval given under Keel 0.6.0 or earlier too, unless it is the one of a tool call that finished: those do not say which came first. Name them in `only=`, or `--only`, and they are asked again.
- The run page and the overview's table of stuck holds mask a secret in the name of a provider or a model, as the reports and the API do.

## 0.6.0 - 2026-12-26

A run now pays for two more kinds of model call, and its spend cap holds them: `live_complete` on a thread or a pool job of a wrapped loop, and a second wrapped model or a `run()` inside a model's own client. It is 0.6.0 and not 0.5.2 because some runs now reach their cap sooner, and some threads that outlive their block get an error. The store does not change: catalog 19, no new table, nothing to migrate.

You have nothing to do if no thread or pool job of a wrapped loop or a `durable_tool` calls `live_complete`, no model client of your own calls a wrapped model or `run()`, and no loop with `max_turns` calls `live_complete`. Otherwise read [Upgrade](https://hwennnn.github.io/keel/docs/guides/upgrade#from-05-to-06) first: it lists what to change before you install.

### Fixed

- **Breaking. A second wrapped model, or a `run()`, inside a model's own client is charged to its own run, and held to that run's cap.** This concerns you if the client you pass to `keel.wrap` or `run(model=)` calls another wrapped model or `run()`, as a router, a guard or a fallback does. Those calls were charged to nobody, and no cap held them: a `run()` with a cap of $0.10 made a $0.30 call and ended `done` at $0. Keel 0.4.2 has the same fault. [Spend accounting](https://hwennnn.github.io/keel/docs/reference/spend-accounting#a-model-call-inside-a-models-client) has every case.
  - Runs with such a client show more spend than before, and can stop at a cap they used to pass. Raise `spend_cap` by what the inner calls cost.
  - The cap needs room for both estimates, as the turn stays held at its own while the client asks. A tight cap can refuse a call that costs far less.
  - A reply that your client only hands on is charged once, when both wrappers have the same run id. With two run ids it counts on each run, and twice under an account cap.
  - An adapter that changes the text of a reply and copies its usage is charged twice. Report only what the client's own part used: `input_tokens=0` and `output_tokens=0` in a `Completion`.
  - These calls are no turns, so `max_turns` does not count them. One case is counted: when one asyncio task of the client asks a guard with the run id of the loop for every turn, each call after the first turn counts as a turn. A program that 0.5.1 finished can then stop with `LoopLimit`. Give that guard a run id of its own.
  - A guard with the run id of the turn around it no longer has its reply stored as the turn's. A restart that made that turn again raised `StepMismatch`. A guard that asks something new in each turn still needs a run id per turn.
- **Breaking. `live_complete` on a thread of a wrapped loop counts toward the loop.** This concerns you if the `with` block of a wrapped loop, or a `durable_tool`, starts a `threading.Thread` or gives a job to a `ThreadPoolExecutor`, and that work calls `live_complete`. The call was charged to `KEEL_LEDGER_PATH`, so the run could pass its cap. In a pool it was charged to the run only if the process had run a tool step of `run()` before. It is now charged to the run and held to its cap, and to the caps of its tenant and account. So is a call on a thread that a model's own client starts while it answers a turn of the loop.
  - Such a run reaches its cap sooner. Check that its cap has room for these calls.
  - A thread or a pool job that is still running after its block has ended, or after a `durable_tool` outside a block has returned, gets a `RuntimeError` from `live_complete`, and the call is not made. Wait for your threads inside the block.
  - A worker thread that you start in a block and that takes jobs from a queue belongs to that block, also for the jobs of others: `multiprocessing.pool.ThreadPool` is one. Use `ThreadPoolExecutor`, where each job belongs to the block that submitted it. You can also start the worker before the block, but its calls then go to `KEEL_LEDGER_PATH`, and the run's cap does not hold them.
  - A cap that stops a call on a plain thread raises there, not in the tool that started the thread. Read the thread's result, or the tool returns without that reply and its short answer is stored.
  - With `KEEL_THREAD_HOOK=0`, `live_complete` on such a thread raises `RuntimeError`, as it does in a step. It was charged to `KEEL_LEDGER_PATH` before. A worker or event loop thread first started in a block then refuses the calls of other work too.
  - When a cap stops the block while a tool of it still runs, for example beside others in `asyncio.gather`, a `live_complete` in that tool raises the same stop and makes no call. The next start runs the tool again. If the block ended without a stop, the call is charged to the run.
  - To do this, a wrapped loop or a `durable_tool` now wraps `threading.Thread` and `ThreadPoolExecutor.submit`, as a tool step does, and only in a process that imports `keel.llm.factory`.
- **`max_turns` no longer counts `live_complete`.** The changelog and the pages of 0.5 said so, but a wrapped loop with `live_complete` in its block, a tool or its client reached `max_turns` too soon. Such a loop can now make more turns: set a lower `max_turns` if you raised it for this. Calls that 0.5 stored are still counted.

## 0.5.1 - 2026-12-26

A model turn of a wrapped loop can be retried, and a run that such a retry left stuck can go on. The store does not change: catalog 19, no new table, nothing to migrate.

There is nothing to do before you upgrade. [Upgrade](https://hwennnn.github.io/keel/docs/guides/upgrade#from-050-to-051) says how to free a stuck run.

### Fixed

- **A model turn of a wrapped loop can be retried.** This concerns you if you use `keel runs retry`, `retry_from` or the dashboard's retry on a run of `wrap_openai`, `wrap_messages`, `wrap` or an agent SDK adapter. The retry dropped the paid reply and left its charge in the way, so every later start stopped with `WrapError: ... already charged and has no stored completion`. The turn is now sent again as a new call, and both calls count toward every cap and in every report.
  - **A run that a retry of 0.5.0 or earlier left stuck** goes on after one more retry of the same step.
  - **A turn that has later calls is refused, and nothing changes.** The later calls were made from the old reply, and a tool could act a second time. The message prints the command that makes them all again, with `--only`. It names every tool call that may have acted, also one that was killed, that raised or that waits for an approval. One kind cannot be named: a call that stored nothing and that no stored reply asks for. [Troubleshooting](https://hwennnn.github.io/keel/docs/reference/troubleshooting) says when that is.
  - With spend in a second database (`Policy.ledger`) the retry is refused and the run stays as it was, also under `run()`. It used to leave the run stuck.
- **A priced `durable_tool` call that you retry in a wrapped loop counts both times.** The first charge was missing from the run, so its cap held less than was spent.
- **A tool that a retry runs again in a wrapped loop asks for its approval again,** also when its call has no id. Such a call kept its old approval.
- **The output schema of a turn under an agent SDK counts toward the cap.** This concerns you if you use Pydantic AI, LangGraph or the OpenAI Agents SDK with an output type. The schema is sent and billed, but Keel reserved nothing for it, so a turn could go past the cap. A turn that does not fit is now refused with `BudgetExceeded` before it is sent, so a run close to its cap can stop there sooner. What a turn is charged does not change.

### Added

- **A warning when a stored reply goes to a request with another output type.** Under an agent SDK, Keel does not compare the output type or `tool_choice` of a turn, because a new reply could call a tool that already ran. That stays so, but Keel's log now names the run and the step, once for each start. A turn that 0.5.0 or earlier stored gives no warning. [The guide](https://hwennnn.github.io/keel/docs/guides/integrations#another-output-type-for-a-run-that-has-already-acted) says what to do when the run has already acted.

## 0.5.0 - 2026-12-26

A run's spend cap now holds the `live_complete` calls in its tools, conditions, wrapped loops and model clients, two queue servers no longer call one task twice, and the dashboard and Postgres stores are faster. It is 0.5.0 and not 0.4.3 because some runs now reach their cap sooner. The store does not change: catalog 19, no new table, nothing to migrate.

Upgrade every worker and server, then restart them. [Upgrade](https://hwennnn.github.io/keel/docs/guides/upgrade#from-04-to-05) lists what to check first.

### Fixed

- **Breaking. `live_complete` is charged to the run around it, and held to that run's cap.** This concerns you if you call it in a tool of `run()`, in `Step(when=)`, `until=`, `shows=` or `approval_when=`, or in the `with` block or a `durable_tool` of a wrapped loop. Those calls went to `KEEL_LEDGER_PATH` under the run id `live`, so the run could pass its cap and its report did not show them.
  - Such a run reaches its cap sooner. Give its cap room for these calls: `KEEL_SPEND_CAP` and `KEEL_OPENAI_CAP` no longer hold them.
  - A tool that starts again asks its questions again and pays again. Raise a stopped run's cap by enough for the whole tool: raised by less each time, the run never ends.
  - If a process is killed during such a call in a wrapped loop, the call's estimate stays on the run, because it may have been billed. A run with a tight cap can then stop before it spent the money. Raise the cap, or free the hold after an hour with `keel runs release-hold`.
  - A plain thread or thread pool you start in a wrapped loop or in a model's client is not covered: its calls can still go to `KEEL_LEDGER_PATH` and pass the run's cap. Use `asyncio.to_thread`, or start the work with `contextvars.copy_context().run`.
  - A refused call stops the loop, as a refused turn does. The call is no turn: `max_turns` does not count it, and a restart makes it again.
  - A process forked inside a tool, and a thread that outlives its tool step, get a `RuntimeError`, as in a model step. The call is not made.
  - As before, a `durable_tool` with `cost=` charges its price or its note and not the call a second time, a loop opened inside a tool pays for its own calls, and a model step pays for every call inside it. A lone `durable_tool` with `store=` and `run_id=` charges its run only if the run has a cap; without one `KEEL_SPEND_CAP` holds the call.
- **Breaking. `live_complete` inside a model's own client counts toward the run too.** This concerns you if the client you pass to a wrapper, `run(model=)` or `live_complete` calls `live_complete` itself, as a router, a guard or a fallback does. Those calls were charged to nobody, and no cap held them. They are now charged to the run whose turn is in flight.
  - Such a run shows more spend, and can stop at a cap it used to pass.
  - **If your client adds the tokens or the price of these calls to its own usage, stop adding them,** or they count twice.
  - A client that reports no usage is charged Keel's estimate for the turn, and these calls come on top. If yours only passes on their reply, report that its own part cost nothing: `input_tokens=0` and `output_tokens=0` in a `Completion`, 1 and 1 in a reply shaped as an SDK's, where Keel takes zeros for a wrong count.
  - Not covered: a second wrapped model or a whole `run()` inside the client. Its model calls are still charged to nobody, whatever its cap. Make them beside the turn, in a `durable_tool` of the loop or in a step, and not from inside the client.
- **A run goes on with a higher cap when the cap stopped it inside a tool.** This concerns you if a `durable_tool` makes paid calls inside it. The outer tool stored the refusal as its own failure, so a higher cap did not help. Now it stores nothing: the next start calls it again from its first line, and the calls inside it that finished replay. Put an action that must not happen twice in a `durable_tool` of its own.
  - A run that 0.4.2 or earlier left this way stays stopped, because the tool may have acted before the refusal. So does a tool that kept a refusal from another run or store. `keel runs show`, the report and the run page say what to do, and `keel runs tick` skips the run. In a wrapped run, `retry_from(only=)` now names tool calls to run again; it did nothing for them before.
  - The same holds for a refusal, a wait or an approval in an `asyncio.TaskGroup`, unless a call in the group failed with an error of its own. A start that meets `LeaseHeld` or `Fenced` for a call inside a tool stores nothing for that tool either.
- **A transcript that changes during a model call no longer gets the reply stored under another request.** This concerns you if your code edits a message in place while a call runs, in another thread or during an `await`, or between two tries under LangGraph or Pydantic AI. The reply to the new text was stored under the old one, and a later start replayed it. Each `create` now works on its own copy of the lists and dicts. Not covered: an SDK object edited in place, and a transcript or message of a class of your own, such as a subclass of `list`.
- **A model step that starts again no longer gets the stored reply to another question.** This concerns you if a step's function calls `live_complete` more than once, from threads or in a `durable_tool`. Replies were replayed by their number in the step, so after a crash a question could get the answer to a different one. A reply now goes only to the same question to the same model.
  - A step that 0.4.2 or earlier left halfway asks its questions again, once, and pays for them. The same holds if you go back to 0.4.2. A run near its cap can stop there: start it with a higher one.
  - A question that changes with every start, such as a prompt with the time in it, is asked and charged again by each start. Make such a value in an earlier step.
  - Keel knows a model by the `model` name of its client. Two clients with the same name, or none, count as one: give them different names, or use separate steps.
  - The `step_key` of such a charge is `<run>:<step>:live:<hash>:<n>`. It was `<run>:<step>:live:<n>`.
- **Two workers that make the same tool call with different arguments no longer share a result.** When both reached a `durable_tool` call of one run at the same moment, the late one got the first one's result or failure, and no error. It now raises `StepMismatch`, as it does a moment later. A priced call that meets a stored failure this way also gives back what it reserved.
- **One start with other arguments no longer ends a tool that asks for its approval inside its function.** The refusal was stored as the tool's result, so the value the approver saw was refused too, on every later start. Now nothing is stored, and a start with that value goes on. A refusal that 0.4.2 or earlier stored stays: start a new run id.
- **Two `keel serve --queue` servers on one store no longer both call the task function of a run.** This concerns you if your task does something of its own before its `run()` or wrapper, such as a mail. Steps were never repeated. A server now claims a queued run in the store first, and `keel runs tick` keeps to the claim.
  - **It holds once every server on the store is upgraded:** 0.4.2 and earlier do not see the claims.
  - A dead server's claim ends within 5 seconds, if the servers' clocks agree. A run whose server was killed before it opened starts up to 5 seconds later than before, also on the same server after a restart. One killed inside a step goes on as soon as the step's lease ends, where it could wait up to `--lease-seconds` longer.
  - A queued run waits while another process is in a `durable_tool` of the same run id.
- **A run that `keel serve --queue` accepted is not lost when the store fails for a moment.** If a SQLite file was locked, or a Postgres connection dropped, before the task started, the run was marked `failed` without running. It now stays queued and is tried again after a pause that grows to 30 seconds. The log, `GET /runs/<id>` and the run page say why it waits.
  - `keel runs tick` dropped such a run too, or stopped before the other runs. A task could also start with an empty `call.input`; it now waits until the input is read.
  - A task function that was already called is not called again by the same server: its run ends `failed` and says how to start it again. A second server or a restart can still call it: [the HTTP page](https://hwennnn.github.io/keel/docs/reference/http) says when, and how to prevent it.
  - A job leaves the queue only once the run says why it ended. If a lock outlasted `KEEL_STORE_WAIT_SECONDS`, the run read `interrupted` with no reason. A waiting run whose accepted start raised an error now shows it as `last_refusal`. For an error that is not Keel's own the run shows the class, and the server log has the words and the run id.
  - A run whose job could not be taken off the queue is not called again by that server. A `POST /runs` sent in that time starts it once more. The page of a run that has not started says that it is queued, not `404`.
- **A child process forked in a task of a plain `keel serve` no longer answers the client.** If the child came back from the task instead of exiting, it sent its own reply, often a `500`, for a run that the parent finished as `done`. The child is now ended there, with one line on stderr. A server with `--queue` was not affected.
- **`keel runs tick` treats a run that a cap stopped by what it needs now.** It starts the run only when the refused call can fit, together with what the tools around that call hold. If not, it prints `skipped` with the reason, and none of your tools runs.
  - It also waits while another call of the run is still held. It cannot see a lower cap that code inside a tool sets: raise that one, then start the run yourself.
  - A run that got past a cap and was then killed is started again. It could be skipped for good.
  - A ready run that meets a cap prints `failed`, not `error`, and `tick` does not exit with 1 for it.
- **Breaking. Keel no longer ends a transaction of yours on a Postgres connection you gave it.** This concerns you if you pass `connection=` and use that connection yourself, for example inside a tool. A lease renewal or another write of Keel's stored rows you then rolled back, or lost rows you had committed.
  - A Keel call that writes inside your open transaction raises `RuntimeError` and writes nothing. That includes `live_complete` in a tool or a model function: commit before you ask the model. A tool that leaves its transaction open fails its step, and the next start runs it again.
  - As before, Keel turns `autocommit` on while it has your connection, so `rollback()` alone undoes nothing. Open a transaction with `BEGIN` or `with conn.transaction():` if you may want to roll back.
  - Leases are renewed over a connection of Keel's own, opened by the store's URL when a renewal is due. So a run needs two sessions, as before. If Keel cannot open it, a warning says so and another start can take the step over when its lease ends.
  - A write inside the transaction of another `Store` or `SpendLedger` on the connection raises `RuntimeError`; it stored half of that one. `Store.close` leaves your open transaction alone, with a warning. A `COMMIT` that Postgres answers with `ROLLBACK` no longer counts as stored: Keel writes again where it can, or raises `StoreUnavailable`.
  - Still yours to do: one run at a time on a connection, and no use of it from another thread while Keel writes.
- **A `durable_tool` call waits for a Postgres server that is restarting.** Outside a `with` block each call opens the store again, and at that moment it raised the driver's `OperationalError`, which an agent loop could hand to the model as the tool's answer. It now waits up to `KEEL_STORE_WAIT_SECONDS` and then raises `StoreUnavailable`. So do `wait_for` and approvals. A server this process has not reached yet still fails at once.
- **A deny sent to a Temporal run can no longer be lost and passed by an approve.** This concerns you if people decide with Temporal signals: look at `refused_decisions` of your open workflows. A deny with no request id or an empty `by`, one that came after 16 early decisions, and one whose write failed or that named a later step could each be passed by a later approve, and the refused tool ran. Such a deny now holds back every later approve of its request, or of its step. The run waits: send the deny again, or approve with `keel runs approve` and send `resume`. **A deny is safe only when the last worker on 0.4 or earlier is gone.** `temporal task-queue describe` lists the workers that are left.
  - A decision that could not be stored is tried again, in the order it was sent, and `refused_decisions` lists each one Keel gives up on.
  - Open workflows replay as before, and you can update workers one by one. An older worker cannot continue a workflow in which a newer one refused a deny, held back an approve or tried a decision again: that run pauses until a new worker takes it.
  - An `approve`, `deny` or `signal` with no payload no longer stops the workflow for good. The first two are refused and listed; a `signal` is logged and dropped.
- **Breaking. `Decision` refuses an empty `step` or `by`** with a `ValueError` where you build it. The run refused such a decision before, and the sender did not learn of it.
- **A run that a cap stopped after its approval says so.** When the cap refused a `durable_tool(approval=)` outside a wrapped block after the yes, the run had no status and its report read `done`. It now reads `failed` with the cap as the reason, until a start with a higher cap goes on.
- **`live_complete` closes the client it builds.** This concerns you if you call it without `client=`. Each call left an SDK client open. It held no connection, but Python closed it later on whichever event loop ran then, and a Temporal worker could log an error for it. A client you pass stays open.
- **A run id or step name with a space works like any other.** A tool of an older start stored `Fenced` as its outcome after a later start had finished the run, and every later call raised it again. `Fenced` and `LeaseHeld` for such a name also said only the key; they now say what happened and what to do.
- A start that repeats a failed call the provider billed past a cap raises the refusal again. In a `durable_tool` inside a step of `run()` it raised `AttributeError` for `provider_error`, which is now `None` on an error a tool replays.
- The record of `retry_from` names every step in `only=`. It named the first step alone.
- `copy.copy` works on `client.chat` and `client.with_options(...)` of a wrapped client. It raised `RecursionError`.

### Changed

- **The dashboard and `keel runs list` read many runs together.** With 5,000 runs on a Postgres server one millisecond away, the overview takes 0.3 seconds instead of 3.4.
- **`GET /runs/<id>` and `keel runs show` take half the time,** and show the status, the spend, the open wait and the steps as they were at one moment. A run of 1,000 steps takes 143 ms on SQLite, where it took 285, and 170 ms on Postgres, where it took 344.
- **The page of a long run is smaller and faster.** The Input tab of a step lists the last ten steps before it and says how many more there are. The trace has them all. Masking short text takes less time too: the run page and `keel runs report` of a long run take about half the processor time. What is masked is the same.
- **Postgres stores make other writers wait less.** Opening a store that is up to date takes about half the time and no longer takes the store's write lock; a `durable_tool` call opens it twice. A statement in a transaction takes two round trips, not three. An index or a column of your own on a Keel table keeps the slower open, and `keel migrate` says so. SQLite does not change.
- **A long loop takes less processor time.** A wrapped `create` reads the transcript once, not three times: at 200 turns, a fifth to a third less for each turn. Stored runs replay as before.
- **A full `keel serve --queue` starts the next job at once.** It waits for a free worker and does not read the queue meanwhile. It listed the whole queue up to 20 times a second, and on SQLite the next job could wait 60 ms.

### Known limit

- **Under an agent SDK, give each output type a run id of its own.** Keel does not compare the output type of a turn, as in 0.4.2. If one run asks the same question for `City` and then for `Age`, the second gets the stored reply to the first, on every restart too. It fails to parse, or passes when it happens to fit. A new run id starts from the beginning, so its tools run again. If a run has already sent an email, keep its run id and its output type, and ask only the new question under a second run id, with an agent that has no tool that writes. [The guide](https://hwennnn.github.io/keel/docs/guides/integrations#what-you-do-not-get) has the details.

## 0.4.2 - 2026-12-26

Fixes, and long run lists read faster. The store does not change: catalog 19, no new table, nothing to migrate.

Upgrade every worker, then restart them. [Upgrade](https://hwennnn.github.io/keel/docs/guides/upgrade#from-041-to-042) lists what to check first.

### Fixed

- **Spend caps hold on a Postgres whose default isolation is `repeatable read`.** This concerns you only if someone changed `default_transaction_isolation`. Postgres's own default is `read committed`, and there nothing was wrong. To see yours, run `SHOW default_transaction_isolation` through the workers' own store URL, in their environment. Every release up to 0.4.1 is affected:
  - In `repeatable read`, calls that started at the same moment did not count each other, so together they could pass an account, tenant or run cap: 8 calls of $1 under a cap of $3 were all let through.
  - In `serializable` the caps held, but workers that wrote at the same moment could stop with the driver's `SerializationFailure`.
  - In both, a store opened while `keel migrate` upgraded it could be used by a version that does not know the new tables. A lease, an approval or a one-time write still went to one worker, but another could stop with a driver error in place of Keel's own answer.

  Keel now asks for `read committed` itself, also for your own statements in a `Store.transaction()` block. **Upgrade every worker:** one that still runs an older version can pass the cap by about a call, and the caps hold once the last one is gone.

  Until you upgrade, add this to the store URL of every worker and restart them all: `?options=-c%20default_transaction_isolation%3Dread%5C%20committed`. Write `&` for `?` if the URL has a query, and if that query has `options`, add `%20-c%20default_transaction_isolation%3Dread%5C%20committed` to its value. On a connection you hand to Keel, run `SET default_transaction_isolation TO 'read committed'` first. `ALTER ROLE` is not enough: other settings can win over it.
- **Tokens written to a prompt cache cost what the provider bills under Pydantic AI and LangGraph.** This concerns you if you use one of them with a prompt cache.
  - Pydantic AI: a write to OpenAI's 12-hour cache, or to Claude's 1-hour cache through a provider other than Anthropic, was charged at the short cache's lower price, so a run could pass its cap. A run can now reach a cap it did not reach before.
  - LangGraph: a write to OpenAI's 30-minute cache was charged twice its price, and the cached tokens of a flex or priority reply were charged as plain input.
  - Neither SDK says which cache a reply wrote to, so Keel reads it from the request. One that asks for the long cache anywhere is charged the long price for all it wrote. Turns already stored do not change.
- **A pickled `BudgetExceeded` no longer carries your provider's API key.** This concerns you if you pickle that error to a file or a queue: one that an earlier version wrote may hold the key, so delete it, or change the key. Its `provider_error` could hold the provider's request, headers included. It is now `None` after `pickle` if it held more than plain values. The message and the cap's fields stay.
- **An error raised in a process pool's worker reaches you as it was raised.** 20 of Keel's 49 error classes, such as `RunSuspended`, `PermissionDenied` and `CheckFailed`, came back from `ProcessPoolExecutor` as a `TypeError`, which also broke the pool for every other job, or with another text. `StoreUnavailable` could not be sent at all. Each now keeps its type, text and attributes through `pickle` and `copy`. An attribute that cannot be sent, such as a client or a lock, is `None` on the other side.
- **A child process forked in a task that `tick` started no longer goes on as a second `tick`.** This concerns you if your code, or a library you use, forks in a task under `keel runs tick` or `tick()` and the child does not exit. The child started other ready runs beside the parent, and could take the parent's job off the queue. No call was made twice. The child now gets its own error, or `ForkedStore` when it has none, and writes and starts nothing.

### Changed

- **`list_runs`, `keel runs tick`, `keel runs health` and a filtered `keel runs list` are much faster on a store with many runs.** They read all runs in a few statements in place of about 8 for each run, and give the same answer. On Postgres 1 ms away, `list_runs` over 300 runs took 4.6 seconds and now takes 0.05. In exchange it holds the status of every run in memory at once, about 20 MB for 5,000 runs. `keel runs list` without a filter or `--limit` still reads each run in full.

## 0.4.1 - 2026-12-25

Fixes only. The store does not change: catalog 19, no new table, nothing to migrate.

**Before you upgrade from 0.4.0** ([Upgrade](https://hwennnn.github.io/keel/docs/guides/upgrade#from-040-to-041) has the same list):

- **Stop every 0.4.0 worker, then start 0.4.1.** Do not run both on one store. If a tool takes a pydantic model with a hidden field and calls `wait_for_approval` inside its function, one start by 0.4.0 after 0.4.1 has asked ends that run for good.
- **Finish open approvals of calls with a hidden field first,** if you can. 0.4.1 asks for them again once, and a tool that pays before it asks then pays once more.
- **Leave room under the cap for a tool that notes a cost and then waits.** Each start of it is now charged, so a run can reach a cap it did not reach before.
- **If a tool notes the sum of its child tasks, and they note their own costs too, remove one of the two.**

**Do not use `keel runs retry` on a turn of a wrapped client.** It ends the run, in 0.4.0 too, and is not fixed here. Start a new run id.

### Fixed

- **A tool that pays and then waits is charged for what it paid.** A `durable_tool` with `cost=` that called `note_tool_cost` and then `wait_for` or `wait_for_approval` in the same function was not charged for that call. The function runs again from its first line on each start, so each start could pay the vendor while the report and every cap saw only the last one. Each call is now charged its note, so the run can reach its cap where it did not before. This concerns you if a priced tool waits inside its own function. Costs that earlier versions missed are not added.
- **A run that a spend cap stops after its wait was answered reads `failed`, with the cap as the reason.** It read `waiting`, with nothing left to answer, so nobody could see why it stood still. `keel runs tick` starts it again once the cap has room, as it does for every run a cap stopped. One case still shows no status: a `durable_tool` with `approval=` outside a wrapped block. Start it again with a higher cap yourself.
- **A `durable_tool` outside a wrapped block goes on when you start it again with a higher `spend_cap=`.** The run kept the lowest cap it was ever given, so a tool that a cap had stopped stayed stopped. A new cap now replaces the one the same call of the tool gave before. A lower cap from another call, another tool or a plain `wrap` still holds. So does a cap that 0.4.0 or earlier stored, because it does not say who gave it. A tool can therefore stay refused at its old cap if you renamed its function, if it is keyed by `call_id` and the next start does another item first, or if several threads call it. Such a run goes on when you call the tool inside `with wrap_messages(..., run_id=..., spend_cap=...)`, and the refusal says so.
- **A cost that a tool notes from a child task or thread is billed.** `note_tool_cost` called from an `asyncio` task, `asyncio.gather` or `asyncio.to_thread` inside a tool with `cost=` was lost without a word: the call was charged its estimate, or nothing when it waited or failed. Each child now has a note of its own and Keel adds them up, so let each one note what it paid. **If your tool also notes the sum of its children, remove one of the two,** or the call is charged twice. A note that cannot be billed is logged: one made after the call ended, in a thread that does not know its call, or in a process forked inside the tool.
- **An approval covers every field of a pydantic argument.** A field with `exclude=True`, a field that a subclass adds, a value that a serializer changes and the class of a value in a `Union` or `Any` field were neither shown to the approver nor covered by the decision. A call could run with another value there than the one that was approved. The approver now reads the name of each such field, not its value, and a changed one raises `ApprovedForOtherArguments`. A request lists them in `hidden` and `partly`, which `pending_approvals`, `keel runs show` and the run page show beside the arguments. This concerns you if a tool with an approval, or `wait_for_approval(shows=)`, takes such a model. Five things to know:
  - A hidden field that is new on each start, such as a `default_factory` id or a token rotated while the run waits, is now refused. Pass a fixed value, or leave the field out of the tool's arguments. When the approval is asked inside the tool's function, one start with another value ends the run for good, even if you pass the old value again.
  - An approval of such a call that an earlier version asked, also one that was given but not used yet, is asked again once. One that was asked here is refused if you go back to 0.4.0.
  - An excluded field that holds a client object is refused with a `TypeError` that names it.
  - A model with an extra field (`extra="allow"`) named like one of its own fields, or like a property, method, class variable or private attribute its class defines, is refused in an approval: the approver could read one while the tool used the other.
  - All other calls keep the hash they have, and finished calls replay as before.
- **A loop wrapped with `schema=` on Postgres goes on after a restart.** Starting it again raised `WrapError` `already charged and has no stored completion` at its first paid step, though the reply was stored, so the run could not finish. The wrapper looked for the reply in the default schema, created Keel's tables there, and kept the notes of failed tries there. This affected `wrap` and `wrap_model` with a `schema=` other than `keel`, in every release up to 0.4.0; `run()` and SQLite were not affected. A run that stopped this way goes on with the same `run_id` and `schema=`, and no finished step is paid again. A run you started, or worked round the error with, without `schema=` keeps its replies in the schema `keel`: finish it without `schema=`, or its paid steps are paid again. Earlier notes of failed tries stay in `keel` too. Drop that schema only when no run or app of yours uses it.
- **A `SpendGuard` built by hand charges the prices you set in the environment.** With `KEEL_PRICE_IN_PER_MTOK` and `KEEL_PRICE_OUT_PER_MTOK` set and no `env=`, it let a model with no listed price pass because of them, and then reserved and charged $15 and $75 per million tokens. A listed model was charged its listed price. So the total and the caps counted the wrong sum. Such a guard now also raises `UnknownPrice` when only one of the two is set, or one is not a number. This concerns you if you call `SpendGuard(...)`, or `cost_usd` and `rates_for` in `keel.spend.pricing`, without `env=`. `SpendGuard.from_env`, `run()` and the wrappers were right.
- **A new SQLite store is readable by its owner only, whichever call creates it.** A store first created by `wrap()`, `SpendGuard.from_env` or a `SpendLedger` got the process umask, so with the usual `022` every user on the host could read it, and the model replies stored in it later. So did a store created through a symbolic link to a missing file, or by a `file:` URI. Now a new store is closed to every other user. If another user reads a new store, such as a dashboard or a second worker, create it first and give the group access: `chmod 660` on the file, in a folder the group may write to. The `-journal`, `-wal` and `-shm` files have the store's mode. A file that exists keeps its mode: check a store an earlier version made with `ls -l`, and `chmod 600` it unless it is shared on purpose.
- **A spend ledger with a writer or reader policy leaves no empty file behind** when its SQLite store does not exist. It raises `NoCatalog`, which says to run `keel migrate`, before it creates anything. With a reader policy it opened the empty file and failed at the first read. A `Store` or a `run()` with a policy raises `NoCatalog` for a missing file too; it is a `SchemaMismatch`, so code that caught that still does.
- **A `Store` with a policy no longer prints a keyword DSN in its error.** Given `host=... password=...` in place of a `postgresql://` URL, it said that this file does not exist, password included. It now raises the `ValueError` that every other way to open a store raises.
- **A child process forked inside a step of `run()` can no longer finish the run.** If a tool of `run()`, `App.run` or `App.async_run` forked and the child returned from the tool instead of exiting, the child went on as the run: it called the next tools and models, and the parent stopped with `Fenced`. The same held for a fork in a step's `when` and a tool's `reconcile` or `approval_when`. The child now gets `ForkedStore`, as in a `durable_tool` and a wrapped block, and the parent finishes the run. You were affected if your code, or a library you use, forks there and the child does not exit. In such a child, a `Store`, a `SpendLedger` or a wrapped client you opened before the fork raises `ForkedStore` too. The same goes for a child forked from any other thread while a `run()` is in progress in the process. Open the store in the child, or start the child with multiprocessing's `spawn`. A store such a child opened itself now also works in a process it forks in turn.
- **`wrap_openai` hands back a Chat Completions reply with a `custom` tool call, and pays for it once.** The reply raised `AttributeError` after OpenAI was paid and before it was stored, so every start paid again and none could finish. It is now stored, billed for the tokens it used and returned as OpenAI sent it, on the first start and on a replay, by `wrap_openai` and `wrap_async_openai` around the `openai` SDK's client. Not covered: in `run()`, `live_complete` and `wrap` on a function of your own such a reply still raises, and the next start pays again. Pydantic AI and LangChain raise in their own code before Keel gets the reply.
- **Cached tokens under the OpenAI Agents SDK cost what the provider bills.** They were charged as plain input: a cache write too little, so a run could pass its cap, and a cache read too much. This holds for the 30-minute cache, and for the 12-hour cache when the SDK passes on its full details. Two things the SDK drops are still charged too little: which part of a write is for 12 hours, in some versions, and that another model than the one you asked for answered. No stored turn changes, and nothing is charged again.

## 0.4.0 - 2026-12-25

Keel is beta. [Compatibility](https://hwennnn.github.io/keel/docs/reference/compatibility) says what later releases may change.

The store does not change: catalog 19, no new table, nothing to migrate, and 0.3.0 continues a store 0.4.0 wrote. [Upgrade](https://hwennnn.github.io/keel/docs/guides/upgrade#from-03-to-04) says what to check first.

What matters most:

- **A tool's result is the same on the first start as after a crash.** Results are stored as JSON, so a tuple is a list and a number used as a dict key is text. The start that ran the tool got the Python value, and a later one the stored form. If a tool of yours returns such a value, read the two lines on `prior` and on a tool's result below.
- **`lease_seconds=0` is refused.** A tool or a paid model call whose process died under it was held for good.
- **A SQLite store can be read after its writer was killed in a commit.** Every read failed until a run was started on the store.
- **Every cost is on its own line in the report.** A `durable_tool` called between two starts of a run, and a charged tool call that failed in a loop, were missing or on another step's line. The totals were right.
- **You can tell a pruned run from one that never ran:** `run_status(store, run_id).pruned_at`.

### Breaking changes

- **Breaking.** `provider_client()` raises `ValueError` for a `KEEL_PROVIDER` it does not know, and names the four it knows. A misspelt name was passed over, and with `ANTHROPIC_API_KEY` set the prompt went to Anthropic. A comma-separated list that names `anthropic` still works, and so does a name of your own beside `KEEL_BASE_URL` when `ANTHROPIC_API_KEY` is not set.
- **Breaking.** `POST /runs/<id>/approve` and `deny`, and `POST /holds/<id>/release`, answer `400` `unknown field` for a field they do not take, as the other run routes do since 0.3.0. A misspelt `note` was dropped.
- **Breaking.** A tool reads the same `prior` on the first start as after a crash: the stored JSON form, in which a tuple is a list and a number used as a key is text. The first start gave it the live Python values. What a tool changes in `prior` no longer reaches the next step.
- **Breaking.** A tool's result is what the store gives back from the first start on, not only on a replay. Results are stored as JSON, so a tuple is a list and a dict key is text (`1` is `"1"`) for the start that ran the tool too. That start got the Python value, and a later one the stored form, so code could pass on its first start and fail after a restart. This holds for a tool step's output (`prior`, `RunResult.outputs`) and for what a `durable_tool` and a `guarded_tool` return. With `encode` and `decode`, every start gets `decode` of what was stored; with `encode` alone, what was stored.
- **Breaking.** `signal` refuses a payload with two dict keys that are one in JSON, such as `1` and `"1"`, with a `ToolResultError` that names the key. One of the two values was lost without a word.
- **Breaking.** `lease_seconds=0` raises `ValueError` in `run()`, `App`, `durable_tool`, `guarded_tool`, `guarded_model` and the `wrap` functions: a lease is above 0, as `keel runs` already asked. With 0, a tool or a paid model call whose process died in it was held for good, and every later start raised `LeaseHeld`. In `run()`, `App`, `wrap` and `wrap_model` a negative or infinite lease is refused too, and everywhere one above a year (31,536,000 seconds). A run that an earlier version left held this way stays held: [Upgrade](https://hwennnn.github.io/keel/docs/guides/upgrade#runs-held-by-lease_seconds0) says what to do.

### Added

- A tool whose result has two dict keys that are one in JSON logs a warning that names the key, and the report and the run page have it on the call. The last value stays, as before, and the call is stored and charged.
- `run_status(store, run_id).pruned_at` says when `keel runs prune` removed a run, and is `None` for a run the store never held. `UnknownRun` has the same `pruned_at`, and `keel runs show`, `report`, `approve` and `deny`, the `404` of `keel serve` and the run page all say that the run was pruned and when.

### Changed

- A SQLite store on a full disk, or one this user may not open, read or write, raises `StoreUnavailable`, which names the file and says what to do. It raised SQLite's own `OperationalError`; the new error is one too, so code that caught that still does. As with a locked store, a step with a `Retry` does not call its tool again in the same start, and a wrapped block stops. The tool was called once more for each try, though no try could store the result.
- `keel serve` refuses a `KEEL_DRAIN_SECONDS`, `KEEL_ACCOUNT_CAP` or `KEEL_STORE_WAIT_SECONDS` it cannot read, in one line and before it listens. `keel temporal worker` does so for `KEEL_DRAIN_SECONDS`. A bad value failed every run, or the drain on SIGTERM with a traceback.
- `keel temporal worker` says in one line that the Temporal server cannot be reached. It ended in a traceback.
- `keel traces` takes `--schema`, so it reads a run in a named Postgres schema.
- `keel runs health` says `it never ran on this store` when tick never ran. It said `nothing ran it for over 10 min`.
- With no provider key set, the error names `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` first. It named `KEEL_API_KEY`, `KEEL_BASE_URL` and `KEEL_MODEL` only.
- A Postgres role that cannot use the store's schema is told to run `keel migrate` and `keel grants --apply`. A `keel` command printed the server's `no schema has been selected to create in`.
- The package no longer claims every operating system. Its classifiers name macOS and Linux, where it is tested. Windows is not tested yet, and the README, the PyPI page and the compatibility page say so.

### Fixed

- A SQLite store whose writer was killed in a commit can be read. `run_status`, `run_report`, `recording`, `due_waits`, the `keel` commands that read and `keel serve` all raised `attempt to write a readonly database` until a run was started on the store. The first read now lets SQLite undo the half-written commit, and leaves a process that is still writing alone. A user who may not write the file, its folder or the journal gets `StoreUnavailable`, which says what to do. [Back up and restore](https://hwennnn.github.io/keel/docs/guides/production#back-up-and-restore) says which files belong together.
- `KEEL_STORE_WAIT_SECONDS` also bounds the wait for a locked SQLite file when a store is opened. Each open waited 30 seconds, whatever the setting, so a run with a wait of 1 took over a minute to give up. One try still waits up to a second for the lock, and the reply of a paid model call is waited for as long as the step's lease.
- A request that Pydantic AI refuses before it sends it is not charged. It was charged at its estimate.
- `GET /health` answers `200` for a store the first run has yet to create when `KEEL_POLICY` or `KEEL_ROLE` is set. It answered `503`, though only an `App` with a `policy` leaves the store to `keel migrate`.
- The dashboard's run list fits a phone screen: up to 600 px wide each run is a block with its whole id, and above that the table scrolls inside its card. The page was wider than the window.
- The run page and the report no longer say `The run goes on after a resume` for a paused run that was cancelled or is done.
- A note, a pause reason or a refusal that ends in a full stop is shown with one, on the run page and in the report. It got a second.
- `python -m examples.integrations.langgraph_email --dir PATH` can be run again in a folder it finished in. It ended in a `ValueError` traceback.
- `python -m examples.research_agent --live` without a key says which to set, `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`, and exits 2. It ended in a traceback that named `KEEL_API_KEY`.
- A Temporal attempt whose worker stood still for longer than the lease (a laptop asleep, a machine with no time for it, one slow read of the store) no longer fails as `LeaseLost` when its lease is fine. It took the time that passed for a lost lease, so a good attempt was tried again, and a workflow with one try failed. An attempt now fails only once the store has read no lease for `lease_seconds` plus 5 seconds, or has left one look at the lease unanswered for 5 minutes.
- On Postgres a `lease_seconds` above 24.8 days works. It raised `invalid value for parameter "lock_timeout"`.
- The report, the run page and `keel traces` list a wrapped loop's `retry=True` tool call that was charged and failed, with its cost and no outcome. The steps added up to less than the run had spent. The run's total was right.
- `run_report`, `keel runs report` and `keel runs show` say that the run is not there for a Postgres database with no Keel tables. They raised `InFailedSqlTransaction`.
- `approve` and `deny` with a `schema=` that has no Keel tables raise `UnknownStore` and create nothing. They created Keel's tables in that schema and then refused.
- A provider key that a tool used as a dict key is masked in the report, on the pages and in every command, as it is when it is a value.
- `keel.testing.fake_clock` keeps going forward when the machine's own clock is set back.
- A `durable_tool` your code calls between two starts of a `run()` has its own line in the report, on the run page and in `keel traces`, with its cost, result and status. Its cost was shown on the step that ran next, and a free or failed call was not shown at all. The totals were right and stay the same. It is read from what is stored already, so a run an earlier release stored reads right too.
- The Approvals table of the run page shows the latest decision on an approval that was asked again. It showed the first.

### Documentation

- The README, the PyPI page and the quickstart install Keel into a virtual environment, and say what pip prints when Python is older than 3.11: `No matching distribution found for keel-runtime`. On a Mac with only its own Python, `pip install keel-runtime` failed with `command not found: pip`. Troubleshooting has a section on installing, and the landing page's command starts with `python3 -m pip`.
- The tutorial pages say what a run and a tenant are where the words first appear, and the approval page names every field an HTTP decision needs: `step`, `by` and `request`.
- The reference pages add what was missing: the exit codes of `keel`, the `--json` failure body, the status codes `411` and `501`, `WrapError` under `422`, the ranges of `--workers` and `--lease-seconds`, and that `KEEL_ROLE` and `KEEL_MIGRATE` are read by `Policy.from_env()` only.
- The guides are corrected in five places. A `run()` or `App` with `policy=` creates no store, and without it the first start creates a SQLite store even with `KEEL_POLICY` set. The migrator role can also prune, and nothing in the database stops it. What refuses a role early is `keel migrate --role` and the `role` of a `policy=`, not `KEEL_ROLE`. `ChatOpenAI` with tools calls the Responses API for a `gpt-6` model. Under Temporal's `TracingInterceptor`, `RunWorkflow` sits beside the activities in the trace.
- Run in production says how many Postgres connections a run opens, and Configuration says when two Postgres URLs count as one database.
- The commands in `examples/README.md` can be pasted into zsh. Four ended in a `# comment`, which zsh passes to the command: `unrecognized arguments`.
- The docs site has a not-found page with the menu, the search and a link back to the docs. Link previews carry Keel's colour and logo, and each page's preview names its own address. A link to a step of the upgrade guide lands on that step.
- The repository has a support page, `SUPPORT.md`, and a form for questions. `SECURITY.md` links the private report form and says there is one maintainer and no promised response time.
- For contributors: `scripts/gate.sh` works with the bash that macOS ships, a change to pages only runs the short `pages` workflow in place of the whole suite, every action is pinned to a commit, and a release is published only from a commit on `main` whose own test runs are green.

## 0.3.0 - 2026-12-24

Keel is beta. [Compatibility](https://hwennnn.github.io/keel/docs/reference/compatibility) says what later releases may change.

The store does not change: catalog 19, no new table, nothing to migrate, and 0.2.0 continues a store 0.3.0 wrote. [Upgrade](https://hwennnn.github.io/keel/docs/guides/upgrade#from-02-to-03) says what to check first.

**If you use `provider_client()` for a run of more than one model step, upgrade.** In 0.2.0 such a run stopped at its second step on OpenAI, and on Claude sent and charged requests more than once. The first line under Fixed says more.

The three changes that matter most:

- **A model reply that was cut at its output limit before any text is now an error,** and `provider_client()` now sends a limit of 4,096 output tokens on OpenAI and compatible endpoints. Set `KEEL_MAX_OUTPUT_TOKENS` if your replies are longer, or your model reasons at length first.
- **Catch `SchemaMismatch` where you read a store another Keel may have written.** Such a store read as empty.
- **If you retry a run to have an approval decided again, check the two approval lines below.** An approval that was approved now keeps its decision when nothing is left for a no to stop.

### Breaking changes

Model calls:

- **Breaking.** A reply that was cut at its output limit and has neither text nor a tool call raises `ValueError`, and the run reads `failed`. It read as an empty answer and the step as `done`. The message says at how many output tokens it was cut and names `KEEL_MAX_OUTPUT_TOKENS`. This holds for Claude (`stop_reason` `max_tokens`), Chat Completions (`finish_reason` `length`) and Responses (`max_output_tokens`), through `provider_client()`, `wrap`, `wrap_messages`, `wrap_openai` and the agent SDK adapters. The call is charged for what it used, once, and is not sent again by itself: started again, the run fails the same way from the stored reply, with no call. Raise the limit, then run the step again with `keel runs retry`. A cut reply that has text is returned as before: read `stop_reason` or `finish_reason` if a cut answer matters to you.
- **Breaking.** `provider_client()` sends an output limit on OpenAI and on a compatible endpoint, as it does on Claude, so a call cannot write more than its estimate reserved. It sent none, so a reply could be any length. **A reply can now be cut at 4,096 output tokens**, and reasoning tokens count toward that. The limit is the request's `max_output_tokens`, else `KEEL_MAX_OUTPUT_TOKENS`, else 4,096 tokens (`max_completion_tokens` on OpenAI, `max_tokens` elsewhere). Such a call also reserves 4,096 output tokens where it reserved 1,024, so a spend cap that only just fit a call can now refuse it. Set `KEEL_MAX_OUTPUT_TOKENS` to reserve less, or to let a reply run longer.

Reading a store:

- **Breaking.** A read of a store that a write refuses raises the same `SchemaMismatch`, and reads nothing. Such a store read as empty: `list_runs` and `pending_approvals` gave `[]`, `run_status` a status of `None`, and `due_waits` raised the database's own error. This holds for every read in Python, for `keel runs` (exit 1) and for the routes and pages of `keel serve` (`503`), on SQLite and Postgres. The stores are: one whose tables carry the `keel_` prefix, one that holds a table of a Keel name with no catalog, one with another tool's `schema_migrations`, and the default Postgres schema while it does not exist and `public` holds a store. Catch `SchemaMismatch` where you read a store another Keel may have written. A SQLite file that is not there still raises `UnknownStore`, and an empty file or a database with no Keel table still reads as empty.
- **Breaking.** On Postgres, a read by a role with no right on the store's schema raises the database's `permission denied for schema`, as a role that may not read `schema_migrations` gets `permission denied for table schema_migrations`. It read a full store as empty. Grant the role its rights with `keel grants --apply`.

Approvals:

- **Breaking.** An approval step that was approved keeps its decision while every step after it is finished and kept: after `retry_from` with `only=`, and also when what it shows (`shows=`) has changed since. Nothing is left for a decision to stop, so the run goes on. It was asked again, and a no then ended the run `denied` beside writes that were done. After `retry_from` it is asked again when a step after it runs again or never finished. A wait step that got its signal counts as finished. The store gets an `approval_kept` event that names the earlier steps that ran again after the decision was made, and the report and the run page show it. `Tool(approval=)` is unchanged.
- **Breaking.** `retry_from` with `only=` that names an approval step, in the step or in `only=`, raises `RetryRefused` when that approval stands approved and every step after it is finished and kept. **If you name an approval step to have it decided again, name the steps to run again in `only=`, or omit `only=`:** the approval is asked before them. An approval that was denied, timed out or never decided is asked again when the retry names it, and so is one with no step after it. A run started by 0.2.0 does not store which steps are approvals: until its next start, an approval the retry names is asked and never refused.

Run ids and `keel serve`:

- **Breaking.** A new run may not be named `.` or `..`: `ValueError`, as for an id with a `:`. In a URL those name the page above, so a browser cannot reach such a run. A run already stored under such a name is still read, listed, labelled, approved, denied, cancelled, retried, started again and pruned from Python and with `keel runs`. No browser can open it, because a browser folds the dots away: `POST /runs` starts none, and the dashboard lists it without a link. Use Python or `keel runs` for it. A client that sends the path as written, `/runs/%2E%2E`, still reaches it.
- **Breaking.** `POST /runs/<id>/label`, `retry`, `cancel`, `pause` and `resume` answer `400` `unknown field` for a field they do not take. A misspelt `step` labelled the whole run, a misspelt `only` ran every later step again, and a misspelt `note` was dropped.

### Changed

- An approval that is asked takes a yes or a no. A no after a retry ends the run `denied` with the later steps that had already run in the reason, `<step> denied by <who>: <note>. Already run and not undone: <steps>`, and in the new `ApprovalDenied.ran_before`. Nothing after the approval runs.
- `due_waits` returns `[]` for a store with no Keel tables yet, as `list_runs` does. It raised `sqlite3.OperationalError`.
- `keel runs list` ends each line with how long ago the run last did something, such as `last 3 h ago`, and `--json` has it as `last`, a UTC time.
- `keel runs prune --dry-run` names the runs it would remove, the first 50 of them.
- `keel serve` answers `400` and closes the connection when a request does not say its body's length plainly: `Content-Length` twice, with a space before the colon, as `Content_Length`, or after a header folded over two lines. The answer names what was wrong. Such a request was answered, and its body was then read as a second request on the same connection.

### Fixed

- **`provider_client()` can serve every model step of a run.** With several steps, a run on OpenAI stopped at its second step with `Event loop is closed`, and on Claude requests were sent and charged more than once. Each call now opens its own connection and closes it. A client you build yourself and wrap is not changed.
- **A credential under a secret name is masked however often the text around it was turned into text again.** A value such as `private_key_id` or `password` in a JSON document that was kept as text inside text inside text, three levels or more, was shown in the approval view and stored in a record, because its quotes then carry three or more backslashes and only one was read. Up to seven levels are read now, for JSON and for a Python `repr`. The same held from two levels on for an `Authorization` header with quoted parameters, such as `Digest ... response="..."`, and is fixed too.
- A replay of a model step settles the row a dead worker left only while the reply is still stored. A replay that read the reply just before `retry_from` dropped it settled the new try's row: that try was paid for, lost its row, stored nothing and had to call again.
- With spend in a second database (`Policy(ledger=...)`), a wrapped call whose row was settled by a replay of its own stored reply is told by the call's mark on that reply. It was told by equal token counts, so another call's reply of the same size passed for it and this call was not billed. The row is still renewed just before the reply is stored and settled after, with no lock held across the two databases. A row another worker takes between the two is charged twice, as before.
- `Policy(ledger=...)` that names the store itself by another spelling is treated as the one database it is: a relative path, a link, or a Postgres URL that writes the same host, port and database with another user, other TLS options or the default port. Two Postgres URLs count as one database only when each writes its host, port and database itself and they are equal. Everything else is two databases, and the reply goes into the store's own, never into the ledger's: two socket directories, a socket and a port, `localhost` beside `127.0.0.1`, and any URL whose target something else decides, such as `service=`, `PGSERVICE`, `PGHOST` and the other `PG*` variables for a part it leaves out, `hostaddr` beside `host`, several hosts, `target_session_attrs` or `load_balance_hosts`. An account cap still holds every local name of the server.
- `cancel_run` and `keel runs cancel` take a finished run that still reads `waiting`. Such a run is held open by an approval 0.1 asked under another name. The cancel was refused because the run was finished, so the run read `waiting` for good and `keel runs tick` started it every time.
- A provider reply with status 200 that holds no message raises `ValueError` with the start of what came back, and the run reads `failed`. That is a body that is not JSON, such as a gateway's error page, and a JSON body that is an error object or lacks the field the message is in. On Claude and Responses each read as an empty message and the run as `done`; on Chat Completions only the first did, and a choice with no message raised `AttributeError`. The call stays charged at its estimate, as before.
- The overview page of a store that is not there says so: "No store yet: the first run creates it", or "The store was not read" under the fault it shows. It said "0 runs in this store".
- A run id too long for the dashboard's run tables is cut there with `…`, and whole in its tooltip and on its own page. It widened the table past the window. In the Latest runs card the id column now shrinks to the room the other columns leave.
- On Postgres, a write that opens its own store, such as `cancel_run`, `approve` or `retry_from`, and loses its connection before the save waits for a server that is restarting, for up to `KEEL_STORE_WAIT_SECONDS` as every other write does. It raised the driver's `OperationalError` at once when its new connection was refused. A write that starts while the server is already down still fails at once, as before.
- On Postgres, a connection attempt with less than two seconds of its wait left does not pass the end of the wait when the host does not answer. The driver waits two seconds at least, so the attempt ended one to two seconds late; each host of the URL is now first asked whether it takes a connection, within the time that is left. A URL whose address a service or `PGHOSTADDR` can give is left to the driver. A host that takes the connection and then says nothing can still take the driver's two seconds, and so can each silent host listed before one that answers.
- A spend ledger forgets a reservation once it settles or releases it. A row another worker took over stays remembered until the ledger closes. It kept two entries for every row it ever reserved, so a process that ran for long grew without end.

## 0.2.0 - 2026-12-24

Keel is beta. [Compatibility](https://hwennnn.github.io/keel/docs/reference/compatibility) says what later releases may change.

The store keeps catalog 19 and gets a table of spend totals, and on SQLite a helper table for it. On Postgres, run `keel migrate` as the owner, then `keel grants --apply`. [Upgrade from 0.1](https://hwennnn.github.io/keel/docs/guides/upgrade) says what to check first and what to do about each change below. The three that matter most:

- **Set an account cap if the store may spend more than $10 a day,** such as `KEEL_ACCOUNT_CAP`. With none given, all the runs of a store together may be charged $10 per UTC day, model calls included.
- **Cancel any unfinished run where one approval could cover two calls** (the first item under Fixed), and start the work under a new run id. An approval 0.1.x stored still lets the second call run without being asked. Tools the old run already ran would run again.
- **Finish, on 0.1.x, any run that waits on the approval of a tool call whose id is only digits, or of a step whose name starts with `id-`.** `keel runs list --status waiting --store PATH` lists what waits, such as `review.send.7`. After the upgrade such a run is asked again and finishes, but goes on reading `waiting`. `keel runs cancel RUN --by NAME` clears the first kind. Nothing clears the second once it has run on 0.2.0.

### Changed

Spend:

- **Breaking.** The account cap holds every wrapped model call and every `run()`, not only priced tools. With none given, a store may be charged $10 per UTC day. Give your own if it spends more.
- The built-in account cap, $10 per UTC day, holds only when no account cap is given. In 0.1.x it was $10 in total and held priced tools only. One given in the environment, a policy, `account_cap=` or `keel serve --account-cap` replaces it, and the smallest given cap refuses. A cap you give without a window counts all spend, as before. A refusal names the cap, where it was given and how to change it; for the built-in one it also says when it resets.
- **Breaking.** `KEEL_ACCOUNT_CAP` replaces the amount of `account_cap` in the `KEEL_POLICY` file, larger or smaller, and keeps the file's window. Unset the variable to use the file's amount.
- **Breaking.** A model id is priced only when the price table lists it, with or without its snapshot date. An id that only starts like a listed one raises `UnknownPrice` before the call. Give its price with `rates=`, `priced_as=` or `KEEL_PRICE_IN_PER_MTOK` and `KEEL_PRICE_OUT_PER_MTOK`.
- **Breaking.** `run()`, `wrap` and `live_complete` raise `UnknownPrice` before the call for a client whose `model` is an id with no price, as `wrap_messages` does. They held it at $15 and $75 per million tokens, less than some models cost. Set the two `KEEL_PRICE_*` variables. A function, a fake and a replayed step need no price.
- **Breaking.** `SpendGuard.authorize` and `authorized` raise `UnknownPrice` for a model id with no price. They held it at $15 and $75 per million tokens.
- **Breaking.** `BudgetExceeded` from a priced `durable_tool` stops the wrapped block, as one from a model call does. Do not catch it to go on in the same block.
- **Breaking.** A cap that is `nan`, `inf`, negative or not a number is refused wherever it is given. Fix the value.
- **Breaking.** The default OpenAI model of `provider_client()`, `wrap_openai` and `FakeOpenAI` is `gpt-6-luna`. OpenAI shut down the old default, `gpt-5-mini`, on 2026-12-11. A turn stored with it replays as it was, and new turns use the new default. `GPT5_MINI` can still be imported, and Keel logs one line when a call to it goes to OpenAI.
- A Chat Completions request with tools on `gpt-6-luna` or `gpt-6-sol` is sent with `reasoning_effort="none"` unless you set one, because OpenAI takes tools there no other way. On `gpt-6.1-terra` and `gpt-6.1-sol` it raises `ToolsRefused` before it is sent: use the Responses API. Both rules are for OpenAI's own host. A request to another `OPENAI_BASE_URL` or `base_url` is sent as you made it.
- Prices for OpenAI text models and current Claude models, with each model's own cached-input price, OpenAI cache writes and long-prompt rates. OpenAI cached input is no longer charged at the full price.
- Anthropic cache writes are charged at the provider's rates: 1.25 times the input price (5 minutes) or 2 times (1 hour). Nothing to do.
- The estimate a model call reserves counts the whole request: `system=`, `instructions=`, tool schemas, documents, and 5,000 tokens a picture. Raise a run's cap if a large request is now refused. What a URL, a file id or `previous_response_id` points to is still not counted.
- The estimate is made from the request that is sent. It counts `n` replies, and `extra_body` as the SDK merges it: the model, the output limit, the prompt and the tools. A policy's `models`, the tool rules and `StreamRefused` read the same request. It held for one reply of the plain arguments, so `n=64` or an `extra_body` could cost many times the cap. The agent SDK adapters do the same for their own settings. Raise a run's cap if such a call is now refused.
- **Breaking.** A call that asks for a faster mode at a higher price (`speed="fast"`; `service_tier="priority"`, `"fast"` or `"ultrafast"`) raises `UnknownPrice` before it is sent. It was charged at the standard rates, less than it cost. Give the mode's price with `rates=` or the two `KEEL_PRICE_*` variables.
- **Breaking.** `n` or an output limit that is not a whole number raises `WrapError` before the call.
- A call that sets no output limit reserves `KEEL_MAX_OUTPUT_TOKENS`, as documented. It reserved 1,024 output tokens whatever the variable said.
- Fees for a provider's own tools, such as web search, are not charged to a run. [How far a cap can be passed](https://hwennnn.github.io/keel/docs/add-keel/spend#how-far-a-cap-can-be-passed) lists what no cap counts and what to do about it.
- Caps add up whole billionths of a dollar. Below that, a charge is rounded up and a cap down, so an exact fit passes and nothing over the cap does.
- An amount or a cap over $9 billion raises `ValueError` before anything is reserved.
- A cap window counts a charge in its UTC day, whatever offset its time was written with.

Approvals:

- **Breaking.** The approval of a tool call with an all-digit id is named `{approval}.{tool}.id-{id}`, and that of a step keeps an `id-` its name starts with. A request pending under the old name is asked again: finish it on 0.1.x, as above.
- The approval view shows text 0.1.x masked because it only looked like a credential: a private key block that is cut short or holds other text, and three dotted parts that are no JWT. Every other view masks it as before. Register a real secret with `KEEL_SECRET_ENV`.

Commands and files:

- **Breaking.** An unknown key in the `KEEL_POLICY` file raises `PolicyError` in a wrapped client, `run()` and `keel serve`, which dropped it. Fix the key.
- **Breaking.** `keel serve --policy FILE` exits 1 when the file is missing, is not JSON or has an unknown key. Fix the file.
- **Breaking.** `keel runs tick`, `list`, `due` and `health` exit 1 on a store with no Keel tables. Fix `--store` or `--schema`, or run `keel migrate` first. `tick` on a SQLite file that does not exist yet exits 0.
- **Breaking.** `keel runs tick` skips a run a Temporal workflow hosts. Send the workflow `resume`; the command says how.
- **Breaking.** `SAVEPOINT`, `RELEASE` and `ROLLBACK TO` in a Keel transaction raise `ValueError` on Postgres. A rollback to one failed there, after the work was done. A failed statement is already undone on its own: catch its error and go on.
- Your own SQL in `Store.transaction()` or an `Idempotency.once` callback is not made again when the Postgres connection is lost. It raises `StoreUnavailable`, and nothing of the block is stored. Run the block again. A lone `SELECT` may be sent twice, so do not call a function that writes from one.
- **Breaking.** A task that drives a wrapped loop, a `durable_tool` or a wait outside `run()` is refused with `WrapError` in a named Postgres schema, before anything is sent. Keep it in the default schema.
- A new SQLite store is readable by its owner only (`0600`). An existing file keeps its mode. `chmod` it if another user reads it.
- Store: a cap check no longer reads the whole ledger. Triggers keep spend totals in a new table, `spend_total`. On SQLite they also use `spend_total_replaced`. SQLite stores upgrade on open; on Postgres run `keel migrate` as the owner, then `keel grants --apply`. Until then caps are right but slower. Keel 0.1 can keep using an upgraded store.
- `keel migrate` prints `catalog 19, nothing to do` or `catalog 19 verified, nothing changed` when it changed nothing.
- `keel migrate --mode verify` exits 1 on a store with no spend totals and says that `keel migrate` adds them.
- A report prints a result of several lines on one line, with `\n` between them. Read `--json` in a script.

Python:

- **Breaking.** `run()` refuses an `async def` model, tool, `reconcile`, `approval_when` or `when` function with `AsyncFunctionError`. It stored the coroutine's repr as the reply. Use `async_run()` for an `async def` model or tool.
- A client method Keel does not guard raises `NotGuarded`, which names it. It is an `AttributeError` too, so `hasattr` behaves as before.
- An Anthropic call that could run past 10 minutes raises `TimeoutRequired`, a `ValueError`. Pass `timeout=`.
- `UnknownPrice`, `SchemaMismatch`, `NoCatalog`, `StreamRefused`, `ScriptExhausted`, `MissingProviderConfig` and `ApprovedForOtherArguments` are defined in `keel.errors`. The old import paths work.
- The `postgres` extra needs `psycopg` 3.2.4 or newer. Older ones hide the error a timed-out transaction raises.

### Fixed

- **One approval could let a second call run without anyone being asked.** On 0.1.x this happened when a run made two calls with the same tool and the same arguments, and one had an all-digit call id or was a step named `id-X`, while the other had no id or was the step `X`. Each call is now asked for. An approval 0.1.x already stored keeps the fault: see the top of this release.

Spend:

- A reply's token counts that no call can have (negative, a fraction, past a billion, or zero for a real reply) settle at Keel's estimate, and the report says so. A gateway that reported zeros made every call free. With `rates=` the estimate is at your rates.
- A call that took over a crashed one kept the old model name and estimate on its spend row, and caps were checked against the old estimate. The same held for a priced tool whose cost had changed. The row and the caps now follow the call that is made.
- A `run()` step made cheaper since a crash was refused at its old cost. It is checked at its new one.
- A claim could pass a cap when another call's reservation ran out during the check. The check and the claim now read one time, under the lock.
- A worker that stopped past its lease between the reservation and the call could pass a cap: it renewed its reservation although another call had taken the room. The renewal before a call or a new attempt now asks the caps again. With no room it raises `BudgetExceeded`, sends nothing and frees the reservation. A new attempt whose reservation another worker took over raises `HoldLost` and sends nothing.
- A model call that ended before the model was called, because its lease was lost or the store was away, was charged at its estimate. It is not charged.
- A reply never settles below the price of the model the request named.
- The LangGraph adapter makes the retries itself, so a provider that times out gets 3 requests, each charged, not 9 with 3 charged. Your model object is not changed.
- A failed try charged at Keel's estimate shows its spend row id, so `keel runs void-charge` has an id to take.

Runs and tools:

- A finished tool's result survives a store that is briefly away. Every write waits and is sent again for up to `KEEL_STORE_WAIT_SECONDS` (30), then raises `StoreUnavailable`, and the next start asks `reconcile` first.
- A Postgres connection cut in the middle of a write or its commit no longer loses the result of a finished tool, `run()` step or model call. Keel opens a new connection and asks the server whether the write landed. If not, the whole write is made again, and it decides on what is in the store by then. `KEEL_STORE_WAIT_SECONDS` limits the whole recovery, and a standby that is not promoted yet is waited for. After a failover or a crash of the server it cannot be told whether the last commit landed: `StoreUnavailable` then says that the outcome is not known. A store error is never stored as the tool's own failure.
- Two workers that reach the same model step at once no longer leave a second charge for its one call.
- A finished tool or model call no longer loses its result because its lease ran out behind another process that held the store's write lock. If nobody took the call over, the result is stored and the call is charged once.
- A worker whose call another worker took over stores nothing. It could store its result over the new owner's call and settle the new owner's spend row. Its own call is billed on a `#late` row, and it raises `HoldLost` (`Fenced` in `run()`). The result, the charge and the check of the owner are now one transaction.
- A model call that timed out after another worker took it over is billed at its estimate. It was not billed at all.
- On Postgres a lease renewed after a wait for the write lock lasts its full length. It was counted from before the wait.
- A Postgres write lock that stays busy raises `StoreUnavailable`. It is still the driver's `LockNotAvailable` too.
- `keel runs retry` on a wrapped loop no longer leaves the run `queued` for good.
- A wrapped loop drained by `SIGTERM` reads `interrupted`, not `failed`, stops before its next call, and `tick` continues it.
- A run killed while its `with` block was opening no longer reads `done`.
- A `durable_tool` call killed after its write is listed as `started`.
- `wrap_messages(lease_seconds=)` is also the lease of the tools called in the block.
- `keel runs tick` takes a run it finishes off the queue, so the run reads `done`.
- Upgrading the `anthropic` SDK no longer makes a stored wrapped run raise `StepMismatch`.

Secrets and output:

- A model can no longer hide text from an approver inside a fake private key, JWT or base64 key. The approval view masks only what decodes to a real one.
- Stored text can no longer add a section or a line to a report, or print a terminal control character from any `keel` command. Both are written out (`\n`, `\u001b`).
- A `durable_tool` error no longer keeps the credential reachable through `__context__`, and a `SystemExit` that holds it is cleaned too.
- A CLI error line no longer prints `sslpassword`, a URL password that holds a space, or the password of a keyword DSN.
- `keel migrate`, `keel runs signal` and the library refuse a keyword DSN (`host=... password=...`) given as the store. It made a SQLite file whose name held the password.
- `keel runs`, `keel traces` and `keel migrate` no longer print a copy of the store's password that another part of its URL holds, such as `?options=`.
- `keel traces` keeps a try's error message on its own line.

Server and commands:

- The dashboard reads every run of the store. Past 2,000 runs it missed waiting approvals and new runs, and showed a tenant's spend too low.
- A store the CLI cannot use is one line, not a traceback: not a database, read-only, locked, or a Postgres role that may not do it. So are a bad `--port` and a closed pipe.
- `GET /health` is `503` when the store is gone, has no Keel tables or cannot be written. Other routes answer `503 StoreUnavailable` with `Retry-After: 5`, not `500`.
- `--lease-seconds` of `keel runs start` and `tick` refuses 0, a negative number, `nan` and `inf`.
- `keel runs signal` says so when no run waits for that name now. It still stores the signal, which may come first.
- `--json` prints one `{"error", "detail"}` object when a `keel runs` command fails.
- Sockets that never finish a request can no longer fill `keel serve`'s connection cap.
- The banner after an approval names what starts the run: `keel runs tick` or a `POST /runs`.

Testing and docs:

- A new `FakeMessages` or `FakeOpenAI` with the same whole script goes on from the right turn when a loop is started again.
- A fake's reply has the fields a tool loop reads on the SDK's, such as `id`, `usage.total_tokens` and `refusal`.
- `ScriptExhausted` says which call had no turn left.
- LangGraph's `guarded_tool` takes a function with no docstring.
- `typing.get_type_hints` works on every public name, `wrap`, `Step`, `ReplayResult`, `durable_tool` and `signal` included, so pydantic and FastAPI can read them.
- On Python 3.14 a bare `durable_tool` works in LangChain and Pydantic AI. It raised `NameError: name 'Callable' is not defined`.
- `typing.get_type_hints` works on a `durable_tool` whose function is in a module with `from __future__ import annotations`, or is a `functools.partial` or an object with `__call__`.
- On Python 3.14 a tool or step function may name a type that is imported under `TYPE_CHECKING` only. It raised `NameError`.
- The production guide's SQLite backup command works while the server runs, and the guide says which Postgres role prunes.
- The Integrations and Telemetry guides install all that their samples need.

### Added

- `StoreUnavailable`, which is also the driver's `OperationalError`, and `KEEL_STORE_WAIT_SECONDS`.
- `async_run()` and `App.async_run` await an `async def` model or tool function.
- `with_options(...)` and `copy(...)` on a wrapped client return a wrapped client of the same run. They take `timeout`, `max_retries`, `default_headers` and `default_query`.
- `messages.count_tokens`, `responses.input_tokens` and `models` on a wrapped client go to the provider as they are. They are free, so nothing is reserved.
- An approval request says how many values the view masked, by argument: `masked` in `pending_approvals`, `keel runs show` and `GET /runs/<id>`, and on the run page.
- `keel runs approve`, `deny`, `signal`, `cancel`, `retry` and `resume` print the `temporal workflow signal` command for a run Temporal hosts.
- `Completion.usage_problem`, and `usage_problem` and `estimate_rows` on a try in the report.
- `store_detail` in the `GET /health` body, and the `store` values `no catalog` and `read-only`.
- `keel.policy.check_operator_policy()` raises `PolicyError` when the `KEEL_POLICY` file cannot be used.
- `from keel import` has `AsyncFunctionError`, `UnknownPrice`, `StreamRefused`, `SchemaMismatch`, `RunPruned`, `ScriptExhausted`, `NoCatalog`, `MissingProviderConfig`, `ApprovedForOtherArguments`, `NotGuarded`, `TimeoutRequired` and `ToolsRefused`.
- `keel.testing` has the fakes: `FakeLLM`, `FakeMessages`, `FakeOpenAI`, `ScriptedTurn`, `ToolCall` and `ScriptExhausted`.
- Second spellings, so one word works everywhere: `pause_run(tenant_id=)`, `resume_run(tenant_id=)`, `list_runs(task=)`, `Cap(...).usd`, and `lease_seconds=` on the OpenAI wrappers.
- The schema page lists every event `field` Keel writes.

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
