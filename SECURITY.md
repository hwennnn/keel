# Security policy

## Supported versions

| Version | Supported |
| --- | --- |
| 0.6.x | Yes |
| 0.5.x | No. Upgrade to 0.6: the store carries over. |
| 0.4.x | No. Upgrade to 0.6: the store carries over. |
| 0.3.x | No. Upgrade to 0.6: the store carries over. |
| 0.2.x | No. Upgrade to 0.6: the store carries over. |
| 0.1.x | No. Upgrade to 0.6: the store carries over. |

Fixes land on `main` and ship in the next 0.6.x release. Only the newest minor gets
fixes. What a release may change is on the
[Compatibility](https://hwennnn.github.io/keel/docs/reference/compatibility) page.

## Report a vulnerability

Do not open a public issue for a security problem.

Use GitHub's private vulnerability reporting:
[open a private report](https://github.com/hwennnn/keel/security/advisories/new),
or click **Report a vulnerability** in the repository's **Security** tab. You
need a GitHub account. Only you and the maintainer can read the report. If the
form does not open, open an issue that asks for a private contact and says
nothing about the problem.

Say what you found, how to reproduce it, and what an attacker gains.
A failing test or a short script helps most. Do not put a real API key
or a real credential in the report.

Keel has one maintainer, so there is no promised response time and no bug
bounty. The reply comes in the advisory thread. There we agree a fix and a
disclosure date with you, and you are credited in the advisory unless you ask
not to be.

## Security model

This section says what the code does today. It is not a promise about
code you write on top of it.

### The HTTP service

`keel serve` (`src/keel/serve/`) is an operator
service, not a public API.

- It binds to `127.0.0.1` unless `--host` names another address.
  `localhost` counts as loopback.
- Off loopback, a bearer token and at least one `--allowed-host` are
  required. Without both the process exits 1 and does not listen. The token comes from `--token-file`,
  `--token`, or `KEEL_SERVE_TOKEN`. If more than one is set,
  they must agree. An empty, non-ASCII, spaced, or control-character
  token is refused.
- When a token is set, every request except `GET /healthz` needs
  `Authorization: Bearer <token>`. The compare is constant time
  (`hmac.compare_digest`). A missing or wrong token gets `401` before
  the body is read.
- A request whose `Host` header is not `127.0.0.1`, `localhost`,
  `[::1]`, or a name given with `--allowed-host` (or
  `KEEL_SERVE_ALLOWED_HOSTS`) gets `403`. The port is not compared.
  This stops DNS rebinding: a page that points its
  own host name at the loopback address still sends that name as
  `Host`. It does not stop a page on another site from sending a
  request straight to `http://127.0.0.1:<port>`, which carries the
  right `Host`. The next check does.
- A `POST` that a browser sent from another site gets `403`: one whose
  `Origin` header is present and is not the server's own origin
  (`http://` or `https://` plus the `Host` it was sent to), or whose
  `Sec-Fetch-Site` is `cross-site` or `same-site`. A `POST` with a body
  must have `Content-Type: application/json` or it gets `415`. A page
  cannot send that type to another origin without a preflight, and the
  service answers no preflight. Both checks apply with and without a
  token. A client that sends neither header, such as curl, passes. `GET`
  routes are not checked: they change nothing, and a page on another
  site cannot read their replies.
- A client has `--request-seconds` (default 10) to send a whole
  request, or it gets `408` and the connection closes. At most
  `--max-requests` connections (default 32) are served at once; one
  more gets `503`. Connections that have not sent a whole request hold at
  most half of them: one over that half has a second to finish, and is
  answered `503` and closed when the cap is full and a new connection
  arrives. After `SIGTERM`, a connection still sending its
  request when the drain grace ends is closed.
- A request body over 65536 bytes gets `413`. A body without
  `Content-Length` gets `411`. `Transfer-Encoding` gets `501`.
- A body nested deeper than 64 levels, `NaN` or `Infinity`, and text
  that is not valid UTF-8 get `400` before any run is created.
- `HEAD`, `OPTIONS`, `PUT`, `PATCH` and `DELETE` get `405` after the
  `Host` and token checks. The `Server` header is `keel` and does not
  name the Python version.
- An unexpected error is a generic `500` `{"error": "InternalError"}`.
  The traceback goes to stderr. A password in a Postgres store URL is
  removed from the banner and from stderr.
- There is no TLS. Off loopback, the token crosses the network in
  clear text. The service prints a warning when it listens off loopback.
- There is no per-tenant access control. Whoever holds the token can
  read, start, approve, deny, pause, resume, cancel, retry and
  label every tenant's runs, and `GET /` lists them all. Tenant isolation covers allow
  lists, spend caps and credentials inside a run, not the callers of
  this service. Do not put it in front of tenants.
- There is one shared token, not per-person accounts. The `by` field
  on approve, deny, pause, resume, cancel, retry and label is the
  name the caller gives, and nothing checks it. Each of those writes an
  `operator_action` or `label` event, but the token, not `by`, is what
  authorises the call.

### The token model

- One bearer token per `keel serve` process. It authorises everything
  the service does: reading every page and run, starting runs, and every
  operator action. There are no scopes, roles or expiry. To revoke it,
  restart the service with a new token.
- Keel does not store the token. It is read at start-up from
  `--token-file`, `--token` or `KEEL_SERVE_TOKEN`. Prefer the file:
  `--token` shows in the process list, and an environment variable is
  readable by the same user's other processes.
- On loopback a token is optional. Without one, any process on the
  machine that can reach the port can act on every run.
- With a token set, the pages need it too, so a plain browser tab gets
  `401`. Reach the dashboard through a proxy that adds the
  `Authorization` header. When a button gets `401`, the page asks for the
  token and keeps it in the tab's `sessionStorage`, where a script
  running in that tab could read it. The page's own CSP allows no other
  script. The name typed into the page is kept in `localStorage`.

### The dashboard

`GET /`, `GET /ui`, `GET /ui/runs` and `GET /ui/runs/<id>` are HTML
pages with one inline script and one inline style block. They load
nothing from another host.

The dashboard changes runs. A run's page has buttons that approve, deny,
pause, resume, cancel and retry from a step. Each button sends the
same `POST /runs/<id>/<action>` as the HTTP API, with the typed name as
`by`, and gets the same checks: the token, the `Host` allow list, the
cross-site refusal and the JSON content type. Deny and cancel ask
the person to confirm first. Anyone who can load the page with the token
can press them.

The pages are sent with:

- `Content-Security-Policy`: `default-src 'none'`, the SHA-256 of that
  script as the only `script-src`, the SHA-256 of that style block as
  the only `style-src`, `connect-src 'self'` so the buttons can call
  this server and no other, `form-action 'self'` for the run list's
  filter form, and `base-uri` and `frame-ancestors` set to `'none'`;
- `Referrer-Policy: no-referrer`.

Every response carries `X-Content-Type-Options: nosniff`.

### Credentials inside tools

`current_credential()` (`src/keel/runtime/credentials.py`) returns the
secret for this run's tenant and this tool step's system. The `App`'s
`credentials(tenant_id, system)` function resolves it. Keel does not
store it.

Inside a tool step, every copy of a resolved secret is replaced with
`[redacted]`. A copy is the secret as given, the secret with
surrounding whitespace stripped, or either one base64-encoded (standard
or URL-safe, also inside a longer encoded string), hex-encoded,
percent-encoded or JSON-escaped. Copies are replaced:

- in the tool's return value, and in a `reconcile` result, before it
  is stored, passed to a later step, or written to a span;
- in an exception the tool raises and every exception chained to it
  (arguments, `OSError` message and file names, plain attributes,
  notes), before the exception leaves the step. One that still shows
  the secret is replaced by `CredentialInError`.

A blank or whitespace-only secret is refused with `RuntimeError`.

A stored result also loses each registered provider key, by exact value
and with no pattern: a tool step's result, a model step's reply, a
`durable_tool` result and a wrapped turn. In a run with a tenant
(`tenant_id=` on `run()`, on the wrapper or on the tool), a
`durable_tool` result and a wrapped turn's reply also lose each value
`current_credential()` returned to that tenant in this process. In a
run with no tenant they lose provider keys only. Both are secrets by
how Keel got them, so the value passed
on (to a later step, back from a wrapped call) loses them as the stored
copy does, and a replay sees what the live call saw. A value
`KEEL_SECRET_ENV` names is not removed: see "Masking on display".

Stored error messages, check reasons, reconcile errors and approval
arguments lose the same exact values, and nothing else: no pattern and
no name rule runs before a value is stored. A replay then raises the
error the live call raised: the same `str()` and `repr()`, always, and
the same class when its module is loaded (else a `keel.ReplayedError`
that also subclasses the nearest loaded base), so a loop that hands the
error to a model sends the same request again after a crash. A replay
never imports a module: a row in the store cannot make a resume import
an arbitrary module. A secret Keel never saw, such as a key echoed in a
provider's error or an argument named `password`, is stored as given.

Limits:

- Copies are found inside strings, dicts, lists and tuples. Any other
  encoding or change is not recognised: base32, an encoding applied
  twice, compression, a hash, a reversed or split secret.
- Only secrets that `current_credential()` returned in this process are
  known. A secret the tool read some other way is stored as returned.
- A process remembers the 256 secrets a tenant resolved most recently.
  Resolving one again makes it the newest. One resolved once is dropped
  after 256 newer ones, and a copy of it is then stored as returned.
- Step arguments, approval arguments and the run's `input` are stored
  as given. A credential the caller puts into any of them is stored.

### Masking on display

The model, plainly:

- **The store keeps exact values, so protect it.** Outputs, errors,
  check reasons, inputs and approval arguments are stored as the run
  produced them, less a tenant's credentials and the provider keys Keel
  holds, so a replay is identical to the live call. The values of the
  env vars `KEEL_SECRET_ENV` names are stored as produced too: removing
  them would change what a later step, a model reply or a replayed
  error's class sees, and turn different values into one. Every way out
  masks them. Treat the store as you treat the secrets your tools use.
- **An error raised to your code is your own.** A `durable_tool` error
  loses a tenant's credentials and the provider keys in place, so the
  replay raises the same text. A `run()` step's error reaches the
  caller of `run()` as the tool raised it, less the tenant's
  credentials; its stored copy also loses the provider keys. A
  `KEEL_SECRET_ENV` value stays in both. Keel's own logs, reports and
  Temporal messages mask it; what your code logs is yours to mask.
- **Approvers see what will run, less registered secrets and known
  tokens, so register your secrets.** The approval view masks only an
  exact registered secret and a whole token of a known credential
  format. It parses no text and never hides a value by its name:
  `{"password": "Welcome1"}` and `postgres://app:Welcome1@db` are shown
  to the person who approves the call, because they decide on what
  will run. Approvers are trusted operators. Register every secret you
  know with `KEEL_SECRET_ENV`, and pass your provider keys to Keel, so
  they are masked there too.
- **Nothing but a credential is hidden from an approver, and what is
  hidden is counted.** A model writes the arguments of the call it
  asks for, so it can write text that looks like a credential. The
  approval view masks a span only when all of it is the token's own
  alphabet and shape: a vendor key's letters and digits; a PEM private
  key block whose body between the BEGIN and END lines is base64 in
  lines of one length (64 characters or more in all), with an
  encrypted key's two headers or a PGP checksum line; a JWT whose
  header and payload decode to JSON objects. Any other text between a
  BEGIN and an END line is shown, all of it. Each request says how
  many values the view masked, by argument: `masked` in
  `pending_approvals` and in `waiting_on.call` (`keel runs show
  --json`, `GET /runs/<id>`), and `Masked: NAME (1 value)` before the
  call in `keel runs show` and on the run page. A `***` that is not
  counted is the text itself. What remains: text made only of a
  token's own characters, such as a made-up `ghp_` and 36 letters, is
  masked as that token would be, and is counted. Deny a request that
  says `Masked` where you expect no credential. In 0.1.1 and earlier,
  any text between a BEGIN and an END line was masked and nothing said
  so. This rule is the approval view's only: broad masking still masks
  a closed PEM block whatever it holds, so the approval view shows a
  key block cut short or with a comment inside, and a signed session
  cookie that is no JWT, where broad masking hides them.
- **A value too long to show is marked, never cut silently.** An
  approval request keeps the first 65,536 characters of a text. A
  longer one is shown as an object, `{"$cut": ..., "sha256": ...,
  "text": ...}`: its first characters, its full length, and the
  SHA-256 of the whole text. The request's `cut` list names each such
  value (`pending_approvals`, and `waiting_on.call` in `keel runs show
  --json` and `GET /runs/<id>`), and `keel runs show` and the run page
  say `Not shown whole: NAME` before the call. The decision is bound
  to the whole value, so an approved call runs with the part nobody
  was shown. Deny such a request unless you know what the rest holds,
  or have the tool take a reference (a file, an id) in place of the
  text. A request 0.1.0 stored carries no mark.
- **Text a run stored is printed inside Keel's own lines.** A model's
  reply, a tool's arguments and result, an error's message and a note
  are not Keel's words. Every `keel` command that prints text,
  `render_report` and `TraceLog.render` print each on the line Keel
  put it on, with every control character written out: a newline as
  `\n`, ESC as `\u001b`, and so on for every C0 and C1 control, DEL,
  a line or paragraph separator and a bidirectional override,
  embedding or isolate. So stored text cannot add a section to
  `keel runs report`, erase or hide a line in a terminal, or reorder
  what an approver reads. The run page writes out the same characters
  in its panels. Letters of every script are printed as written. JSON
  output (`--json`, the HTTP API) is JSON: it escapes control
  characters as JSON does.
- **Everything else is masked broadly, as a best-effort second
  layer.** Logs, telemetry, the report, list pages, traces, Temporal
  payloads, other CLI and HTTP output and stored errors also mask a
  short list of secret names and three text shapes. It is there so a screen, a log or a trace does
  not show a credential by accident. It is not what keeps your secrets
  safe: protecting the store is.
- **Keep content capture off unless you need it.** Telemetry content
  capture (`capture_content=True`) sends prompts, replies and tool
  arguments to your telemetry backend, masked broadly, with the same
  limits.

The rules in full, the table of known key formats and the known gaps
are in [Masking](https://hwennnn.github.io/keel/docs/reference/masking).

#### Known masking gaps

Masking reads a fixed set of rules, so it misses some secrets: a value
under a name of your own (`db_pass`), a secret in a command line or in
prose, and a key format Keel does not know. The approval view also
shows a URL's password. [Masking](https://hwennnn.github.io/keel/docs/reference/masking#known-gaps)
lists every gap. A registered secret is masked everywhere, so register
yours.

### The store holds secrets

The store keeps these as given, in plain rows, until the run is pruned
(`keel runs prune --older-than 30d`):

- the run's `input`, each step's arguments, and each approval's
  arguments and reads;
- each model step's reply, and each wrapped turn's reply. A model
  step's prompt is not stored, but it is built from the input and the
  earlier steps' outputs, which are;
- each tool step's result, apart from the credential and provider key
  copies described above;
- error messages, check reasons and their arguments, apart from those
  same copies;
- the names and notes operators type for approvals, denials and other
  actions, and label notes.

Masking happens on the way out, not on the way in, so the store can hold
any secret a tool, a provider or a caller put in a value. Keel does not
encrypt the store. Whoever can read the SQLite file or the Postgres
tables can read all of this, for every tenant. Treat the store as you
treat the systems your runs touch:

- restrict access to the database, its backups and its replicas to the
  workers and the operators who need it. Keel creates a new SQLite
  store file with mode `0600` and leaves the mode of an existing file
  alone;
- encrypt it at rest: an encrypted volume for SQLite, the managed
  database's storage encryption for Postgres;
- prune finished runs on a schedule (`keel runs prune --older-than
  30d`), so old secrets do not stay.

### Spend caps

A model call reserves its estimated cost in the spend ledger before the
HTTP call (`src/keel/spend/ledger.py`). The cap check and the
reservation are one transaction: `BEGIN IMMEDIATE` on SQLite and an
advisory lock on Postgres. Two callers cannot both pass the cap.

A crash after the reservation leaves the estimate counted only while
the call's lease lasts (`lease_seconds`, 30 by default). After that the
reservation counts toward no cap until its run is started again, which
claims it back and checks the caps again. The provider may have billed
the crashed call, and Keel does not see that bill. So each call that a
crash interrupts, and whose run is never started again, can leave real
spend of up to its estimate outside every cap; a worker that crashes
on a new run id each time repeats that. Start crashed runs again
(`keel runs tick`, `keel serve --queue`), and keep the provider's own
spend limit as the hard stop. A reservation with no lease
(`SpendGuard`'s, a wrapped model call with no step, a `live_complete`
call in a wrapped loop) is different: it stays counted in lifetime caps
until it is settled or, an hour after the crash, an operator releases it
(`keel runs release-hold`).

`Policy` (`src/keel/policy.py`) holds a spend cap, an account
cap, per-provider caps, and per-tenant caps. A tenant cap covers every
run with that `tenant_id` in the store, together, also when `run()` is
called from inside a running event loop, when a model step calls
`live_complete` on a plain thread it started, and when a resumed run
reclaims an expired reservation. A child run (`parent_run_id`)
with no `tenant_id` of its own is outside the tenant cap: it counts
toward its parent's spend cap, not the tenant's. Pass the tenant to the
child to cap it. A nested run for another tenant is held to that
tenant's cap, or to none, not to the outer run's. A task's `spend_cap`
defaults to $1.00.

Three kinds of model call are not held by the run's caps. A
`live_complete` call on a plain thread or thread pool that a model's
client starts, for a turn with no `with` block around it, is charged to
`KEEL_LEDGER_PATH` and held to `KEEL_SPEND_CAP` instead. So is one on a
worker thread that was started before the block and takes the block's
jobs from a queue, as `multiprocessing.pool.ThreadPool` does. And when a
model's client asks a wrapped model, then makes a call of its own that
gets the very same answer, token counts and price, that call is taken
for the first reply handed on and is not charged.
[Spend accounting](https://hwennnn.github.io/keel/docs/reference/spend-accounting#a-model-call-inside-a-models-client)
says how to avoid all three.

A tenant id must not contain `|` or a control character: `run()`, the
wrappers and `durable_tool` refuse one. Whitespace around an id is
dropped first, in `tenant_id=` and in a policy's tenant names, as
Python's `str.strip` drops it: spaces, tabs, a trailing newline, a
no-break space. So `"north"`, `" north"` and `"north\n"` are one
tenant, with one set of grants, one cap and one set of credentials.
An id is otherwise exact, and `North` is another tenant. If your ids
come from names a customer chooses, normalize them before they reach
Keel.

How far a cap can be passed, and by what, is in
[Spend](https://hwennnn.github.io/keel/docs/add-keel/spend#how-far-a-cap-can-be-passed).

### Changes to the standard library

A model step whose `model=` is a function of the caller's wraps
`threading.Thread.__init__`, `threading.Thread._bootstrap_inner` and
`concurrent.futures.ThreadPoolExecutor.submit` (`src/keel/llm/step_bind.py`),
once, for the rest of the process. So does a tool step, a wrapped loop
or a `durable_tool`, in a process that has imported `keel.llm.factory`
or imports it later. A run with none of them wraps nothing, and neither
does `import keel`.

The wrappers record which step or wrapped loop a thread was started in,
so that a `live_complete` call on that thread is charged to its run and
its caps, or refused. Each wrapper calls the function it replaced. A
`_bootstrap_inner` that is not a plain function, such as one another
library already replaced with a builtin, is left alone, and threads
started inside a step are then refused, not billed elsewhere.

`thread_hook=False` on `run()` or `App`, or `KEEL_THREAD_HOOK=0`, stops
threads from inheriting the step; the variable also stops it for a
wrapped loop. The wrappers stay installed. With
inheriting off:

- a `live_complete` call from a thread the step or loop started is refused with
  `RuntimeError` and is not sent;
- a job handed to a thread pool that existed before the step is not tied
  to the step. Its `live_complete` call is charged to the process ledger
  (`KEEL_LEDGER_PATH`) under `KEEL_SPEND_CAP`, not to the run.

### Keel dials out only when asked

The default model is `FakeLLM`, which makes no network call. Keel builds
a provider client (`provider_client()`) only when a key is set and
`KEEL_ALLOW_NETWORK=1`; a key alone is a configuration error. A client
you build yourself and pass to `wrap_messages` or `wrap_openai` is
yours: Keel does not gate its network calls. The test
suite never sets the flag, and `tests/conftest.py` fails any test that
constructs an HTTP client.

### Per-system permissions

A tool step declares the system id it touches and whether it reads or
writes. The operator allow list (`Policy.tools`, and per tenant
`Policy.tenant_tools`) decides. A denial stays denied after the list
grows.

Under `run()`, `App`, `keel serve` and `keel.temporal` (which runs the
same `App`), an absent or empty list denies every declared system.

A wrapped loop (`wrap_messages`, `wrap_openai`, `durable_tool`) is
checked only when a `policy=` is passed, or the operator sets
`KEEL_TOOL_ALLOW` or `KEEL_POLICY`. With none of them, every
`durable_tool` runs. Pass a `Policy` to turn the check on.

A run has one policy. A `durable_tool` built with a `policy=` of its
own, called in a run that has a different policy, raises `PolicyError`
and does not run, in a wrapped block and inside a `run()` tool step
alike. A tool's policy never replaces the run's, so it cannot widen
what the run's tenant may call or spend. On a run with no policy, a
tool's own policy applies to that tool's calls.
