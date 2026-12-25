#!/usr/bin/env bash
# Local stand-in for CI.
#
# A shell script, not nox or tox: those are another package to install
# before the gate can run. This uses interpreters already on PATH (or
# uv's). uv makes the environments when it is installed, in seconds;
# without it the stdlib venv module and pip do.
#
# For each of Python 3.11, 3.12, 3.13, and 3.14 that is installed, it
# builds an isolated venv, installs the test extras, and runs pytest.
# ruff check, ruff format --check and mypy run once, from the first venv.
# On 3.14, tests/money/test_provider_calls.py also runs with
# -X thread_inherit_context=1.
#
# HOME and KEEL_LEDGER_PATH are temp directories, so a run
# cannot write the real home spend file. KEEL_TEST_POSTGRES
# and KEEL_TEST_PACKAGING are passed through only when they
# are non-blank. A blank value is not exported: tests treat unset and
# blank as "skip Postgres", even when a server is listening on 5432.
# The wheel install skips when packaging is
# unset. The work directory is removed when the gate passes and kept,
# with its path printed, when something fails.
#
# Usage, from a checkout:
#   bash scripts/gate.sh
# Exit status is non-zero when ruff, mypy or any pytest run fails.

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

REAL_HOME="${HOME}"
UV=""
if command -v uv >/dev/null 2>&1; then
  UV="$(command -v uv)"
elif [[ -x "${REAL_HOME}/.local/bin/uv" ]]; then
  UV="${REAL_HOME}/.local/bin/uv"
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/keel-gate.XXXXXX")"
STATUS=0
RUFF_DONE=0
FIRST_PY=""

cleanup() {
  if [[ "${STATUS}" -eq 0 ]]; then
    rm -rf "$WORK"
    echo "removed work directory $WORK"
  else
    echo "kept work directory $WORK"
  fi
}
trap cleanup EXIT

find_python() {
  local ver="$1"
  local candidate=""
  if command -v "python${ver}" >/dev/null 2>&1; then
    command -v "python${ver}"
    return 0
  fi
  if [[ -n "$UV" ]]; then
    candidate="$("$UV" python find "$ver" 2>/dev/null || true)"
    if [[ -n "$candidate" && -x "$candidate" ]]; then
      printf '%s\n' "$candidate"
      return 0
    fi
  fi
  return 1
}

make_venv() {
  if [[ -n "$UV" ]]; then
    "$UV" venv -q --python "$1" "$2"
  else
    "$1" -m venv "$2" && "$2/bin/pip" install -q -U pip
  fi
}

install() {
  local venv="$1"
  shift
  if [[ -n "$UV" ]]; then
    "$UV" pip install -q --python "$venv/bin/python" "$@"
  else
    "$venv/bin/pip" install -q "$@"
  fi
}

parse_log() {
  local log="$1"
  local out="$2"
  python3 - "$log" "$out" <<'PY'
import re
import sys

text = open(sys.argv[1], encoding="utf-8", errors="replace").read()
summary = ""
for line in text.splitlines():
    if re.search(r"\d+ (passed|failed|skipped|error)", line) and " in " in line:
        summary = line

def grab(word: str) -> int:
    match = re.search(rf"(\d+) {word}", summary)
    return int(match.group(1)) if match else 0

passed = grab("passed")
failed = grab("failed") + grab("error")
skipped = grab("skipped")
if not summary:
    failed = 1

reasons: dict[str, int] = {}
for match in re.finditer(r"^SKIPPED \[(\d+)\] \S+:\d+: (.*)$", text, re.M):
    reason = " ".join(match.group(2).split())
    if len(reason) > 90:
        reason = reason[:87] + "..."
    reasons[reason] = reasons.get(reason, 0) + int(match.group(1))
summary_reasons = "; ".join(f"{reason} ({count})" for reason, count in reasons.items())
open(sys.argv[2], "w", encoding="utf-8").write(
    f"{passed}\t{skipped}\t{failed}\t{summary_reasons}\n"
)
PY
}

run_pytest() {
  local py="$1"
  local label="$2"
  local log="$3"
  shift 3
  local home="$WORK/home-${label// /-}"
  mkdir -p "$home"
  local rc=0
  # env requires -u before any NAME=VALUE. A blank value is not passed:
  # os.environ.get(name, default) would treat "" as set.
  local -a unset_args=()
  local -a set_args=(
    HOME="$home"
    USERPROFILE="$home"
    KEEL_LEDGER_PATH="$home/ledger.sqlite"
  )
  if [[ -n "${KEEL_TEST_POSTGRES:-}" ]]; then
    set_args+=(KEEL_TEST_POSTGRES="$KEEL_TEST_POSTGRES")
  else
    unset_args+=(-u KEEL_TEST_POSTGRES)
  fi
  if [[ -n "${KEEL_TEST_PACKAGING:-}" ]]; then
    set_args+=(KEEL_TEST_PACKAGING="$KEEL_TEST_PACKAGING")
  else
    unset_args+=(-u KEEL_TEST_PACKAGING)
  fi
  # The + form: bash 3.2, which macOS ships, calls an empty array unbound under set -u.
  env ${unset_args[@]+"${unset_args[@]}"} "${set_args[@]}" "$py" "$@" >"$log" 2>&1 || rc=$?
  local parsed="$log.counts"
  parse_log "$log" "$parsed"
  local passed skipped failed reasons
  IFS=$'\t' read -r passed skipped failed reasons <"$parsed"
  if [[ "$rc" -ne 0 && "$failed" -eq 0 ]]; then
    failed=1
  fi
  printf '%s\t%s\t%s\t%s\t%s\n' "$label" "$passed" "$skipped" "$failed" "$reasons" >>"$WORK/rows.tsv"
  # A zero exit with no parseable summary is still a failure. parse_log
  # marks that row failed.
  if [[ "$failed" != "0" || "$rc" -ne 0 ]]; then
    STATUS=1
    echo "failed: $label (log $log)" >&2
    tail -n 40 "$log" >&2 || true
  fi
}

: >"$WORK/rows.tsv"
echo "gate work directory: $WORK"

for ver in 3.11 3.12 3.13 3.14; do
  py=""
  if ! py="$(find_python "$ver")"; then
    printf '%s\t%s\t%s\t%s\t%s\n' "$ver" "-" "-" "-" "interpreter not installed" >>"$WORK/rows.tsv"
    continue
  fi
  shown="$("$py" -c 'import sys; print(".".join(map(str, sys.version_info[:3])))')"
  venv="$WORK/venv-${ver}"
  echo "installing $shown into $venv"
  if ! make_venv "$py" "$venv"; then
    printf '%s\t%s\t%s\t%s\t%s\n' "$shown" "0" "0" "1" "venv creation failed" >>"$WORK/rows.tsv"
    STATUS=1
    continue
  fi
  if ! install "$venv" -e ".[dev,serve,temporal,postgres,anthropic,openai,otel]"; then
    printf '%s\t%s\t%s\t%s\t%s\n' "$shown" "0" "0" "1" "install failed" >>"$WORK/rows.tsv"
    STATUS=1
    continue
  fi
  if [[ "$RUFF_DONE" -eq 0 ]]; then
    echo "ruff (once, from $shown)"
    ruff_check=0
    ruff_fmt=0
    ruff_note=""
    "$venv/bin/ruff" check . || ruff_check=1
    "$venv/bin/ruff" format --check . || ruff_fmt=1
    if [[ "$ruff_check" -ne 0 ]]; then
      ruff_note="ruff check failed"
    fi
    if [[ "$ruff_fmt" -ne 0 ]]; then
      ruff_note="${ruff_note:+$ruff_note; }ruff format --check failed"
    fi
    if [[ -n "$ruff_note" ]]; then
      STATUS=1
      printf 'ruff\t0\t0\t1\t%s\n' "$ruff_note" >"$WORK/ruff.tsv"
      echo "ruff failed: $ruff_note" >&2
    else
      printf 'ruff\t1\t0\t0\tcheck and format --check (%s)\n' "$shown" >"$WORK/ruff.tsv"
    fi
    echo "mypy (once, from $shown)"
    if "$venv/bin/mypy"; then
      printf 'mypy\t1\t0\t0\tconfigured in pyproject.toml (%s)\n' "$shown" >"$WORK/mypy.tsv"
    else
      STATUS=1
      printf 'mypy\t0\t0\t1\tmypy failed\n' >"$WORK/mypy.tsv"
      echo "mypy failed" >&2
    fi
    RUFF_DONE=1
    FIRST_PY="$shown"
  fi
  echo "pytest $shown"
  run_pytest "$venv/bin/python" "$shown" "$WORK/${ver}.log" -m pytest --strict-markers -q --tb=line -rs
  if [[ "$ver" == "3.14" ]]; then
    echo "pytest $shown -X thread_inherit_context=1 tests/money/test_provider_calls.py"
    run_pytest \
      "$venv/bin/python" \
      "${shown} -X thread_inherit_context=1" \
      "$WORK/${ver}-inherit.log" \
      -X thread_inherit_context=1 \
      -m pytest tests/money/test_provider_calls.py --strict-markers -q --tb=line -rs
  fi
done

if [[ "$RUFF_DONE" -eq 0 ]]; then
  echo "no interpreter available for ruff" >&2
  printf 'ruff\t0\t0\t1\tno interpreter\n' >"$WORK/ruff.tsv"
  printf 'mypy\t0\t0\t1\tno interpreter\n' >"$WORK/mypy.tsv"
  STATUS=1
fi

echo
echo "gate work directory: $WORK"
echo "interpreter                          passed  skipped  failed  skips"
echo "-----------------------------------  ------  -------  ------  -----"
while IFS=$'\t' read -r label passed skipped failed reasons; do
  printf '%-35s  %6s  %7s  %6s  %s\n' "$label" "$passed" "$skipped" "$failed" "$reasons"
done <"$WORK/ruff.tsv"
while IFS=$'\t' read -r label passed skipped failed reasons; do
  printf '%-35s  %6s  %7s  %6s  %s\n' "$label" "$passed" "$skipped" "$failed" "$reasons"
done <"$WORK/mypy.tsv"
while IFS=$'\t' read -r label passed skipped failed reasons; do
  printf '%-35s  %6s  %7s  %6s  %s\n' "$label" "$passed" "$skipped" "$failed" "$reasons"
done <"$WORK/rows.tsv"

exit "$STATUS"
