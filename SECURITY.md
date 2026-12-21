# Security policy

## Supported versions

| Version | Supported |
| --- | --- |
| 0.1.x | Yes |

Fixes land on `main` and ship in the next 0.1.x release.

## Report a vulnerability

Do not open a public issue for a security problem.

Use GitHub's private vulnerability reporting. Open the repository's
**Security** tab, then click **Report a vulnerability**. Only the
maintainers can read the report. If the button is missing, open an issue
that asks for a private contact and says nothing about the problem.

Say what you found, how to reproduce it, and what an attacker gains.
A failing test or a short script helps most. Do not put a real API key
or a real credential in the report.

We will reply in the advisory thread, agree a fix and a disclosure date
with you, and credit you in the advisory unless you ask us not to.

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
  more gets `503`. After `SIGTERM`, a connection still sending its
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
`durable_tool` result and a wrapped turn. A `durable_tool` or a wrapped
turn outside a `run()` tool step knows no tenant and loses provider
keys only. Both are secrets by how Keel got them, so the value passed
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
- **Everything else is masked broadly, as a best-effort second
  layer.** Logs, telemetry, the report, list pages, traces, Temporal
  payloads, other CLI and HTTP output and stored errors also mask a
  short list of secret names and three text shapes. It is there so a screen, a log or a trace does
  not show a credential by accident. It is not what keeps your secrets
  safe: protecting the store is. The known gaps of both views are
  listed under "Known masking gaps" below.
- **Keep content capture off unless you need it.** Telemetry content
  capture (`capture_content=True`) sends prompts, replies and tool
  arguments to your telemetry backend, masked broadly, with the same
  limits.

**The approval view** (`mask_for_approval` in
`src/keel/runtime/secret_names.py`) is decided in one place,
`src/keel/ops/approval_view.py`, and covers these ways out and no
others, each only for a request that waits for a decision now:
`pending_approvals`, `keel runs show` (text and `--json`),
`GET /runs/<id>`'s `waiting_on`, the dashboard's approval panel and
that request's Input tab on the run page, and the approval-request
telemetry event. `keel runs start`, `keel runs tick` and every other
command print a waiting request masked broadly, since a scheduler's
or a CI job's log keeps their output; `keel runs start` names the
`keel runs show` command that shows the approver's view. A request
that was decided is shown masked broadly everywhere. It masks two
things, and changes no other character:

- exact registered secrets, in values and in dict keys: the provider
  keys Keel holds, the values of the env vars `KEEL_SECRET_ENV` names,
  and a tenant's credentials, which are scrubbed before they are
  stored. A registered value is matched exactly, anywhere, as given and
  in the encodings Keel knows (stripped, `repr`- and JSON-escaped,
  percent-encoded, hex, base64), and every way out masks it. A
  `KEEL_SECRET_ENV` value shorter than 8 characters is refused: it is
  ignored, with one `UserWarning` per name, since so short a value
  (`admin`, `1234`) also matches ordinary text. It is refused and not
  fatal because the list is read on every display, and an error there
  would hide the error being shown;
- whole tokens of a known credential format (`known_tokens`): the
  formats in the table below, under any name. A token counts only as a
  whole: the start or end of the text, whitespace, a quote, a bracket,
  `,`, `;`, `=`, `&`, `:` or a JSON escape (`\n`, `\"`, `\u000a`) on
  each side. It is replaced where it stands, and the mask never runs
  past it.

The approval view does no text parsing: no URL password, no percent or
`+` decoding, no form body and no header. So it shows a URL password,
and any other secret inside text that is neither an exact registered
value nor a whole known token.

**Known credential formats.** Both views read these, by shape. Each
needs its vendor's documented prefix, length and character mix, so an
ordinary id that only starts like one is shown (`sk-learn-pipeline`, an
md5 after `key-` or `fc-`, a UUID after `sk-<word>-`, a dotted host
after `dp.ct.`, a public key such as `pk_live_` or `phc_`). The
approval view matches each only as a whole token. Broad masking
(`known_formats` in `src/keel/runtime/secret_names.py`) also finds a
key after any non-word character, a percent-escape (`%0A`, `%3D`) or a
terminal colour code, and masks the whole word a key starts. The row
marked "broad masking only" is found by reading text, so the approval
view shows it. Each row has a corpus case
(`tests/data/masking_corpus.json`), and a test holds this table, the
corpus and the detectors in step. **A format not in this table is
outside the guarantee**: the approval view shows it, and broad masking
hides it only under a secret name.

<!-- known-formats:start -->
| Format | Vendor and shape |
| --- | --- |
| `sk-provider` | OpenAI `sk-proj-`, `sk-svcacct-`, `sk-admin-`, `sk-None-` and older `sk-` keys, Anthropic `sk-ant-`, OpenRouter `sk-or-v1-`, a LiteLLM virtual key |
| `langfuse` | Langfuse `sk-lf-` and a UUID |
| `sk-<tag>-` | `sk-<tag>-` and 20+ letters and digits that mix cases and digits, or 32+ lowercase hex |
| `groq` | Groq `gsk_` |
| `xai` | xAI `xai-` |
| `elevenlabs` | ElevenLabs `sk_` and 48 hex digits |
| `stripe` | Stripe `sk_live_`, `sk_test_`, `rk_live_`, `rk_test_` |
| `stripe-webhook` | Stripe webhook secret `whsec_` |
| `aws` | AWS access key id `AKIA`, `ASIA` |
| `google` | Google `AIza`, `ya29.`, `GOCSPX-` |
| `azure-entra` | Azure Entra client secret (`…8Q~…`) |
| `meta` | Meta Graph `EAA…` access tokens |
| `github` | GitHub `ghp_`, `gho_`, `ghs_`, `ghu_`, `ghr_`, `github_pat_` |
| `gitlab` | GitLab `glpat-`, `glcbt-`, `gldt-`, `glrt-`, `glptt-`, `glft-`, `glsoat-`, `glimt-`, `glagent-`, `gloas-` |
| `docker` | Docker `dckr_pat_`, `dckr_oat_` |
| `npm` | npm `npm_` |
| `pypi` | PyPI `pypi-` |
| `huggingface` | Hugging Face `hf_`, `api_org_` |
| `shopify` | Shopify `shpat_`, `shpca_`, `shppa_`, `shpss_` |
| `slack` | Slack `xoxb-`, `xoxp-`, `xoxa-`, `xoxr-`, `xoxe-`, `xoxs-`, `xoxc-`, `xoxd-`, `xapp-` |
| `slack-webhook` | A Slack webhook URL's secret path |
| `discord-webhook` | A Discord webhook URL's secret path |
| `discord-bot` | A Discord bot token (an id in base64, a timestamp, an HMAC) |
| `telegram-bot` | A Telegram bot token on its own (`<id>:A…`) |
| `sendgrid` | SendGrid `SG.` |
| `brevo` | Brevo `xkeysib-` |
| `vault` | HashiCorp Vault `hvs.`, `hvb.` |
| `doppler` | Doppler `dp.st.`, `dp.pt.`, `dp.sa.`, `dp.ct.`, `dp.scim.`, `dp.audit.` |
| `1password` | 1Password service account `ops_eyJ` |
| `heroku` | Heroku `HRKU-` |
| `digitalocean` | DigitalOcean `dop_v1_`, `doo_v1_`, `dor_v1_` |
| `databricks` | Databricks `dapi` |
| `supabase` | Supabase `sbp_`, `sb_secret_` |
| `planetscale` | PlanetScale `pscale_tkn_`, `pscale_pw_`, `pscale_oauth_` |
| `neon` | Neon `napi_` |
| `atlassian` | Atlassian `ATATT` |
| `notion` | Notion `ntn_`, `secret_` |
| `linear` | Linear `lin_api_` |
| `airtable` | Airtable personal access token (`pat…`, a dot, 64 hex digits) |
| `hubspot` | HubSpot private app token `pat-na1-` (and `eu`, `ap`) and a UUID |
| `square` | Square `sq0csp-`, `sq0atp-` and `EAAA` access tokens (letters, digits, `-` and `_`) |
| `postman` | Postman `PMAK-` |
| `figma` | Figma `figd_` |
| `mapbox` | Mapbox secret token `sk.eyJ` |
| `sentry` | Sentry `sntrys_`, `sntryu_` |
| `grafana` | Grafana `glc_`, `glsa_` |
| `posthog` | PostHog personal key `phx_` |
| `newrelic` | New Relic `NRAK-`, `NRII-` |
| `dynatrace` | Dynatrace `dt0c01.` |
| `replicate` | Replicate `r8_` |
| `perplexity` | Perplexity `pplx-` |
| `tavily` | Tavily `tvly-` |
| `langsmith` | LangSmith `lsv2_pt_`, `lsv2_sk_` |
| `pinecone` | Pinecone `pcsk_` |
| `e2b` | E2B `e2b_` |
| `age` | age `AGE-SECRET-KEY-1` |
| `jwt` | A JWT (`eyJ…` in three parts) |
| `pem` | A PEM private key block (RSA, EC, OpenSSH, PKCS#8, PGP) |
| `pem-base64` | A PEM private key in base64 (a kubeconfig's `client-key-data`) |
| `url-password` | The password in `scheme://user:password@host`, broad masking only |
<!-- known-formats:end -->

Broad masking reads a URL password from the first `:` after `://` to
the last `@` before the host: the first `@`, and each later one that
only host characters lead to. It may hold a raw backslash, a JSON `\uXXXX` or a
`repr` `\xNN` escape, a `,` or a `'`. A comma, a quote or a backslash
after the first `@` ends the search, so a CSV row's next field keeps
its host. A port, then a comma and a list item that holds an `@`,
reads as a password and is masked (`http://db:5432,admin@example.com`
shows `http://db:***@example.com`).

The approval view masks nothing else: a value of no known format, a
URL password and a known key glued to other text (`/repos/ghp_…`,
`%0Aghp_…`) are shown verbatim, under any name. Two property tests
(`tests/masking/test_approval_view.py`) hold it to this: generated payloads
of every shape, with passwords, opaque tokens and values under secret
names, come back unchanged, and ordinary text (URL passwords, form
bodies with `+`, percent-encoded DSNs, headers) with whole tokens in it
comes back equal but for each token's span.

**Broad masking** (`mask_secrets`) is every other way out: the run
page's other panels and its JSON, every other HTTP body, every other
`keel runs` command, `keel traces`, the run report, logs, telemetry
content capture and Temporal payloads. It masks what the approval view
masks, then a value by its name and three shapes in text (below).
`tests/masking/test_approval_view.py` lists every function that masks and
checks each uses exactly one of the two, follows the calls to
`approval_view` and fails on a function that reaches it and is not on
the documented list, and runs every `keel` and `keel runs` command and
every HTTP route against runs that wait on `{"password": ...}`: the
password shows on the approval view and nowhere else.

**Masking hides the credential and nothing else.** In text a mask
replaces the credential token itself (in a header, up to whitespace, a
quote, a comma, `;`, `}` or the end of the line) and never what follows
it, so an `Authorization` header first in a curl command or a JSON body
cannot hide the amount and the recipient after it. In a structure only
the value at a secret key is replaced. Text inside JSON text (a header
after an escaped newline, a value quoted `\"...\"`) is read the same
way, and the JSON still parses after masking. A property test
(`tests/masking/test_approval_view.py`, 3,000 generated payloads) holds
broad masking to this. `tests/data/masking_corpus.json` lists what
each masker hides and shows, row by row. Each row has a stable `id`,
and a changed expectation gives its reason (`accepted_change`). Every
row tagged with a known
`format` is checked to be masked broadly in every setting a key is
written in: alone, in prose, after a JSON escape, in a percent-escaped
query, in a Python repr, in quotes and brackets, and after a terminal
colour code. The approval view is checked to mask it in each of these
where it stands as a whole token, and to show it glued to a
percent-escape or a colour code.

Broad masking reads three things beyond the approval view's, and
nothing else:

- **A secret name.** A value under a dict key, or after a name in text,
  whose name holds a strong word in any part is masked, whatever it
  looks like: `password`, `passwd`, `passphrase`, `secret`, `apikey`
  (`api_key`, `X-API-Key`), `privatekey`, `accesskey`, `signingkey`,
  `encryptionkey`, `credential`, `cookie`, `authorization`, and `token`
  at the end of the last part (`access_token`, `x-auth-token`,
  `GITHUB_TOKEN`, not `token_count`). Names split at any character that
  is not a letter or a digit, and at case changes; digits are dropped
  and a plural `s` is read too. `KEEL_SECRET_NAMES` adds words (comma-separated). `None`, a
  bool and an empty value are shown.
- **A text that is one JSON document** is read as the data it holds, so
  a secret name in it masks its value whole, a list or an object too,
  and the text is written back as JSON when something is masked.
- **Three shapes in text**: the token after `Bearer` (8 or more
  characters, with one that is not a letter); the password in
  `scheme://user:password@host`; and the value after a secret name
  written `name=value`, `name: value`, `"name": "value"` or
  `'name': 'value'`. A scheme word is kept (`Authorization: Bearer
  ***`); after `Authorization` any other scheme word goes with the
  value. A value stops at whitespace, a quote, `&`, and a `,` or `;`
  that starts the next field.

The rule reads a text in one pass, so its cost grows with the text's
length and no more.

Temporal: every payload Keel writes is masked broadly, since
Temporal history is a way out of Keel that other people and tools
read: the `attempt` activity's outcome (a check's reason, a
refusal, the step names), every `ApplicationError` message
and its details, the workflow's own failure and the
`refused_decisions` query. `tests/masking/test_ways_out.py` finds
these by parsing `keel/temporal` and fails on a new one that is not
masked. The workflow replays the activity outcomes its history
recorded, so masking does not change a Temporal replay. Keel's own
replay reads the store, which keeps the value as produced. Step
outputs are not written to the history. Signal and start arguments
(a decision's `note` and `by`, the run's input) are written into the
history by whoever sends them, so Keel cannot mask them.

#### Known masking gaps

Masking is frozen: these gaps are known, and Keel does not add rules
to close them. Do this instead:

- **Register your exact secrets.** Put every secret your tools see in
  `KEEL_SECRET_ENV` (8 characters or more), pass your provider keys to
  Keel and give tenant credentials as credentials. An exact registered
  value is masked by both views wherever it appears, in values and in
  dict keys, as given and in the encodings listed above.
- **Keep content capture off** unless you need it.
- **Protect the store** (below): it keeps every value as produced, and
  masking is only a second layer over it.

The approval view does no text parsing. It shows a URL password, a
password in a form body, a header or a command, a known key glued to
other text, and every other text-embedded secret that is neither an
exact registered value nor a whole known token. Approvers are trusted
operators: they see what will run.

Both views:

- **Third-party encodings of a registered value are shown.** A value
  is matched in Python's own encodings only. PHP's `json_encode` (`/`
  written `\/`), JavaScript's `encodeURIComponent` (`!'()*` left raw)
  and .NET's `System.Text.Json` (`+`, `&`, `<`, `>`, `'` written
  `+` and the like) spell it differently, so both views show it
  there; broad masking still hides it under a secret name.
- **A registered value of 8 characters that is also a word over-masks.**
  With `DB_PASSWORD=postgres`, `{"engine": "postgres"}`, `postgres:16`
  and `postgresql://…` show `[redacted]` in place of the word, in both
  views. The dashboard's Approve and Deny buttons send the step name
  and request as stored, so a masked step name still decides; register
  a longer, generated value where you can.
- **A registered value held as a number** (`{"pin": 40817265}`) is
  shown: only text is matched.
- **Formats not in the table are outside the guarantee.** Both views
  show these under an ordinary name: Fireworks `fw_`, Cerebras `csk-`,
  Together `tgp_v1_` (model providers); Resend `re_`, Mailchimp
  `<hex>-us<N>` (email); Buildkite `bkua_`, CircleCI `CCIPAT_`,
  Bitbucket `ATBB`, SonarQube `squ_`, Terraform Cloud `.atlasv1.`,
  Pulumi `pul-`, Netlify `nfp_`, Fly.io `fo1_`, RubyGems `rubygems_`
  (CI and infrastructure); Plaid `access-production-`, Braintree
  `access_token$production$`, Flutterwave `FLWSECK-`, Contentful
  `CFPAT-`, Dropbox `sl.` (payments and SaaS); Honeycomb `hcaik_`,
  Axiom `xaat-` (observability).

Broad masking reads only the names, shapes and formats above. **The
fix for every gap below is to register the secret** (`current_credential`
for a tenant's credentials, `remember_key` or a wrapped client for a
provider key, `KEEL_SECRET_ENV` for anything else): a registered value
is masked everywhere, in every encoding. It shows:

- a value under a name with no strong word: `db_pass`, `smtp_pin`,
  `pwd`, `pin`, `otp`, `session`, `sid`, `signature`, `auth`, `X-Auth`,
  `key`, or any other name of your own;
- a secret in a command line: `mysql -pSecret`, `curl -u user:password`,
  `--password VALUE` with a space, `sshpass -p`, `redis-cli -a`,
  `docker login -p`, and a password a command takes by position
  (`htpasswd -b FILE USER PASSWORD`);
- a secret in a name/value pair or a tuple: `{"name": "DB_PASSWORD",
  "value": ...}` (a Kubernetes env list, an SSM parameter), a list of
  header pairs, `auth=(user, password)`;
- a list or an object after a secret name in text that is not one
  whole JSON document (`token: ["..."]`, a Python `repr` such as
  `{'password': ['...']}` inside a message);
- a layout: SQL `IDENTIFIED BY`, XML and SOAP password elements,
  multipart form fields, Terraform defaults, SMTP `AUTH PLAIN` and
  `AUTH LOGIN`, Redis `AUTH`, every cookie of a `Cookie:` line after
  the first, a `Basic` value with no `Authorization` name before it,
  `?code=` on an OAuth callback;
- a URL credential percent-encoded or `\/`-escaped in text that is not
  one JSON document (a form body, a query value), and a Telegram bot
  token inside its API URL (`/bot<id>:…`);
- a token of letters only after `Bearer`, a credential in prose ("the
  password is hunter2"), and the rest of a value after a character a
  value usually ends at (`password=Tr0ub&4dor` keeps `4dor`);
- an `sk-` word that is no provider key's shape (fewer than 20
  characters after `sk-`), and Mailgun's `key-` and Firecrawl's `fc-`
  keys under an ordinary name: each is a short word and 32 hex digits,
  as an md5 cache key is, so neither is a known format.

Its URL password rule has these limits:

- **A form body with `+` spaces, a query value, and JSON text after an
  escaped `\n` or `\t` over-mask.** After a URL in them, a later `:`
  and `@` can read as a URL password, and the ordinary text between
  them is hidden: `text=Deploy+https%3A%2F%2Fci.example.com+done.+Note%3A+ping+ops%40example.com`
  loses `+ping+ops`. The approval view shows these as they are.
- **A URL password that holds an `@` and then a `,` or a `'`** shows
  its tail after that `@`
  (`mongodb://admin:p@ss,w0rd99@db` becomes
  `mongodb://admin:***@ss,w0rd99@db`), since a CSV row's next field
  ends the search there.
- **A `DOMAIN\user` URL** (`http://CORP\alice:Winter2024!@proxy:3128`,
  raw or JSON-escaped, as Windows proxy settings and NTLM services
  write it) is no URL to it, and its password is shown.
- **A port followed by `;`, `|` or `<br>` and an email**
  (`http://db.example.com:5432;admin@example.com`) hides the text
  between them.

It also over-masks: any value under a name whose last part ends in
`token` (`{"token": "USDC"}`, a Stripe object id after `No such token:`),
a name that only holds a strong word (`secret_name`, `password_length`,
`google_credentials_file`), and a whole `sk-` word that holds a key
(`sk-<key>_expired`). The approval view shows all of these.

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
  workers and the operators who need it;
- encrypt it at rest: an encrypted volume for SQLite, the managed
  database's storage encryption for Postgres;
- prune finished runs on a schedule (`keel runs prune --older-than
  30d`), so old secrets do not stay.

### Spend caps

A model call reserves its estimated cost in the spend ledger before the
HTTP call (`src/keel/spend/ledger.py`). The cap check and the
reservation are one transaction: `BEGIN IMMEDIATE` on SQLite and an
advisory lock on Postgres. Two callers cannot both pass the cap. A crash
after the reservation leaves the estimate in place, so the cap is
spent early rather than forgotten.

`Policy` (`src/keel/policy.py`) holds a spend cap, an account
cap, per-provider caps, and per-tenant caps. A tenant cap covers every
run with that `tenant_id` in the store, together, also when `run()` is
called from inside a running event loop, when a model step calls
`live_complete` on a plain thread it started, and when a resumed run
reclaims an expired reservation. A child run (`parent_run_id`)
with no `tenant_id` of its own is outside the tenant cap: it counts
toward its parent's spend cap, not the tenant's. Pass the tenant to the
child to cap it. A nested run for another tenant is held to that
tenant's cap, or to none, not to the outer run's. A tenant id must not
contain `|` or a control character. A task's `spend_cap`
defaults to $1.00.

How far a cap can be passed, and by what, is in
[Spend](https://hwennnn.github.io/keel/docs/add-keel/spend#how-far-a-cap-can-be-passed).

### Changes to the standard library

A model step whose `model=` is a function of the caller's wraps
`threading.Thread.__init__`, `threading.Thread._bootstrap_inner` and
`concurrent.futures.ThreadPoolExecutor.submit` (`src/keel/llm/step_bind.py`),
once, for the rest of the process. A run whose `model=` is a client
object, or that has no model step, wraps nothing, and neither does
`import keel`.

The wrappers record which model step a thread was started in, so that a
`live_complete` call on that thread is charged to that step and its
caps, or refused. Each wrapper calls the function it replaced. A
`_bootstrap_inner` that is not a plain function, such as one another
library already replaced with a builtin, is left alone, and threads
started inside a step are then refused, not billed elsewhere.

`thread_hook=False` on `run()` or `App`, or `KEEL_THREAD_HOOK=0`, stops
threads from inheriting the step. The wrappers stay installed. With
inheriting off:

- a `live_complete` call from a thread the step started is refused with
  `RuntimeError` and is not sent;
- a job handed to a thread pool that existed before the step is not tied
  to the step. Its `live_complete` call is charged to the process ledger
  (`KEEL_LEDGER_PATH`) under `KEEL_SPEND_CAP`, not to the run.

### Network calls are opt-in

The default model is `FakeLLM`, which makes no network call. A provider
client is used only when a key is set and `KEEL_ALLOW_NETWORK=1`.
A key alone is a configuration error, not a cue to dial out. The test
suite never sets the flag, and `tests/conftest.py` fails any test that
constructs an HTTP client.

### Per-system permissions

A tool step declares the system id it touches and whether it reads or
writes. The operator allow list (`Policy.tools`, and per tenant
`Policy.tenant_tools`) decides. An absent or empty list denies every
declared system. A denial stays denied after the list grows. This is
enforced by `run()`, `App`, `keel serve`, and
`keel.temporal`, which runs the same `App`.
