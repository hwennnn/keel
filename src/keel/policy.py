"""One policy for caps, allowlists, and which migrate modes may run.

Build it in code, from a JSON file, or from the ``KEEL_*`` environment. Precedence, highest
first: a set environment variable, the selected environment block of the file, the file's top
level, SDK defaults.

A ``Policy`` has no default account cap: with none given here or anywhere else, the built-in one
holds (``keel.spend.guard.account_cap_for``). A writer or migrator must name a spend cap; a reader,
including the dashboard, may omit it.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from keel._checks import dollars
from keel.errors import PolicyError
from keel.spend.caps import Cap, cap_window, no_window

V = TypeVar("V")

_MODES = frozenset({"create", "verify", "off"})
_ROLES = frozenset({"reader", "writer", "migrator"})
_FILE_KEYS = frozenset(
    {
        "spend_cap",
        "account_cap",
        "account_cap_per",
        "provider_caps",
        "providers",
        "models",
        "migrate",
        "role",
        "network",
        "store",
        "ledger",
        "tools",
        "tenants",
        "environment",
        "environments",
    }
)
_ENV_KEYS = frozenset(
    {
        "spend_cap",
        "account_cap",
        "account_cap_per",
        "provider_caps",
        "providers",
        "models",
        "migrate",
        "role",
        "network",
        "store",
        "ledger",
        "tools",
        "tenants",
    }
)


class _FrozenGrants(Mapping[str, frozenset[str] | None]):
    """Hashable copy of tenant grants; ``None`` names a tenant without narrowing it."""

    __slots__ = ("_pairs",)

    def __init__(self, source: Mapping[str, frozenset[str] | None]) -> None:
        pairs = [
            (key, None if value is None else frozenset(value)) for key, value in source.items()
        ]
        self._pairs = tuple(sorted(pairs, key=lambda pair: pair[0]))

    def __getitem__(self, key: str) -> frozenset[str] | None:
        for name, grants in self._pairs:
            if name == key:
                return grants
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return (name for name, _grants in self._pairs)

    def __len__(self) -> int:
        return len(self._pairs)

    def __hash__(self) -> int:
        return hash(self._pairs)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Mapping) and dict(self) == dict(other)


def _cap_value(amount: float) -> float:
    """A cap as a frozen policy keeps it: a ``Cap`` as it is, anything else as a float."""

    return amount if isinstance(amount, Cap) else float(amount)


class _FrozenCaps(Mapping[str, float]):
    """Hashable copy of provider caps (``MappingProxyType`` is read-only but unhashable)."""

    __slots__ = ("_pairs", "_windows")

    def __init__(self, source: Mapping[str, float]) -> None:
        # A ``Cap`` keeps its window; the window is part of equality and the hash, so a
        # policy with a daily cap is not the same policy as one with a lifetime cap.
        self._pairs = tuple(sorted((key, _cap_value(amount)) for key, amount in source.items()))
        self._windows = tuple(cap_window(amount) for _key, amount in self._pairs)

    def __getitem__(self, key: str) -> float:
        for name, amount in self._pairs:
            if name == key:
                return amount
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return (name for name, _amount in self._pairs)

    def __len__(self) -> int:
        return len(self._pairs)

    def __hash__(self) -> int:
        return hash((self._pairs, self._windows))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _FrozenCaps):
            return self._pairs == other._pairs and self._windows == other._windows
        if isinstance(other, Mapping):
            return dict(self._pairs) == dict(other)
        return NotImplemented

    def __repr__(self) -> str:
        return repr(dict(self._pairs))


@dataclass(frozen=True)
class Policy:
    """Hold the caps and permissions for one process; frozen and hashable.

    ``providers``/``models`` set to ``None`` do not restrict, while an empty set refuses every
    name; providers compare in lowercase, models keep their case. An unset ``ledger`` puts
    spend in the ``store`` database, and setting it deliberately picks a second database.
    ``tools`` lists the system ids a tool step may touch (absent or empty denies all): a bare
    id grants read and write, ``id:read``/``id:write`` grants one. ``tenant_tools`` narrows a
    run to its tenant's grants as well, so an unnamed tenant gets nothing and one mapped to
    ``None`` is not narrowed. ``tenant_caps`` caps the combined spend of every run with
    that ``tenant_id`` in this store.
    """

    spend_cap: float | None = None
    account_cap: float | None = None
    provider_caps: Mapping[str, float] = field(default_factory=dict)
    providers: frozenset[str] | None = None
    models: frozenset[str] | None = None
    migrate: frozenset[str] = field(default_factory=lambda: frozenset(_MODES))
    role: str = "writer"
    network: bool = False
    store: str | None = None
    ledger: str | None = None
    tools: frozenset[str] = field(default_factory=frozenset)
    tenant_tools: Mapping[str, frozenset[str] | None] | None = None
    tenant_caps: Mapping[str, float] | None = None

    def __post_init__(self) -> None:
        if self.role not in _ROLES:
            raise PolicyError(
                f"role {self.role!r} is not one of {', '.join(sorted(_ROLES))}. "
                "Set role in the policy file or KEEL_ROLE."
            )
        unknown = set(self.migrate) - _MODES
        if unknown:
            raise PolicyError(_migrate_mode_message(sorted(unknown)[0]))
        if self.role != "reader" and self.spend_cap is None:
            raise PolicyError(
                "a spend cap is required. Set spend_cap in the policy file or "
                "KEEL_SPEND_CAP. The SDK does not supply one."
            )
        _check_money("spend_cap", self.spend_cap, required=False)
        no_window(self.spend_cap, "spend_cap", PolicyError)
        _check_money("account_cap", self.account_cap, required=False)
        object.__setattr__(self, "provider_caps", _frozen_caps(self.provider_caps))
        if self.providers is not None:
            object.__setattr__(
                self,
                "providers",
                frozenset(_fold_provider(name) for name in self.providers),
            )
        if self.models is not None:
            object.__setattr__(self, "models", frozenset(self.models))
        object.__setattr__(self, "tools", _direct_tools(self.tools))
        if self.tenant_tools is not None:
            object.__setattr__(
                self,
                "tenant_tools",
                _FrozenGrants(
                    {
                        _tenant_id(tenant, "tenant_tools"): (
                            None if grants is None else _direct_tools(grants)
                        )
                        for tenant, grants in dict(self.tenant_tools).items()
                    }
                ),
            )
        if self.tenant_caps is not None:
            caps = {}
            for tenant, amount in dict(self.tenant_caps).items():
                name = _tenant_id(tenant, "tenant_caps")
                _check_money(f"tenant_caps[{name}]", amount, required=True)
                caps[name] = _cap_value(amount)
            object.__setattr__(self, "tenant_caps", _FrozenCaps(caps))
        object.__setattr__(self, "migrate", frozenset(self.migrate))

    @classmethod
    def dashboard(cls) -> Policy:
        """Return the read-only dashboard policy, which never migrates or reserves."""

        return cls(role="reader", migrate=frozenset({"off"}), network=False)

    @classmethod
    def from_file(cls, path: str | Path) -> Policy:
        """Load one JSON file without reading the environment.

        The file's ``environment`` name selects a block that overrides its top level.
        """

        return cls.from_mapping(_select_environment(_read_file(path), None, path), source=str(path))

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        path: str | Path | None = None,
    ) -> Policy:
        """Overlay the environment on an optional policy file.

        ``path`` wins over ``KEEL_POLICY``, and only set variables override the file.
        """

        source = os.environ if env is None else env
        file_path = path if path is not None else _optional(source, "KEEL_POLICY")
        base: dict[str, object] = {}
        origin = "the environment"
        if file_path:
            base = _select_environment(
                _read_file(file_path),
                _optional(source, "KEEL_ENV"),
                file_path,
            )
            origin = str(file_path)
        overlaid = _overlay_env(base, source)
        return cls.from_mapping(overlaid, source=origin)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object], *, source: str = "the policy") -> Policy:
        """Build a policy from a loaded mapping, refusing unknown fields."""

        if not isinstance(raw, Mapping):
            raise PolicyError(f"{source} must be an object.")
        _check_known(raw, source)
        role = _text(raw.get("role")) or "writer"
        spend_cap = _optional_money(raw.get("spend_cap"), "spend_cap", source)
        if role != "reader" and spend_cap is None and "spend_cap" not in raw:
            raise PolicyError(
                "a spend cap is required. Set spend_cap in the policy file or "
                "KEEL_SPEND_CAP. The SDK does not supply one."
            )
        return cls(
            spend_cap=spend_cap,
            account_cap=_windowed(
                _optional_money(raw.get("account_cap"), "account_cap", source),
                raw.get("account_cap_per"),
                "account_cap_per",
                source,
            ),
            provider_caps=_provider_caps(raw.get("provider_caps"), source),
            providers=_names(raw.get("providers"), "providers", source, lower=True),
            models=_names(raw.get("models"), "models", source, lower=False),
            migrate=_modes(raw.get("migrate"), source),
            role=role,
            network=_bool(raw.get("network"), source) if "network" in raw else False,
            store=_text(raw.get("store")),
            ledger=_text(raw.get("ledger")),
            tools=_tool_ids(raw.get("tools"), source),
            tenant_tools=_tenants(raw.get("tenants"), source),
            tenant_caps=_tenant_caps(raw.get("tenants"), source),
        )

    def require_model(self, *, provider: str, model: str) -> None:
        """Raise ``PolicyError`` for an unlisted provider or model; call it before reserving."""

        if self.providers is not None and _fold_provider(provider) not in self.providers:
            allowed = ", ".join(sorted(self.providers)) or "(none)"
            raise PolicyError(
                f"provider {provider!r} is not allowed. Allowed providers: {allowed}. "
                "Refusing before a reservation. "
                "Add it to providers in the policy file or set KEEL_PROVIDER."
            )
        if self.models is not None and model not in self.models:
            allowed = ", ".join(sorted(self.models)) or "(none)"
            raise PolicyError(
                f"model {model!r} is not allowed. Allowed models: {allowed}. "
                "Refusing before a reservation. "
                "Add it to models in the policy file or set KEEL_MODEL."
            )

    def require_write(self) -> None:
        """Raise ``PolicyError`` unless the role is ``writer``, which reserves, settles,
        checkpoints and writes spans."""

        if self.role == "writer":
            return
        raise PolicyError(
            f"role {self.role!r} cannot write. "
            "Reserving, settling, checkpointing, and writing spans need "
            "permission to insert and update, which is role 'writer'. "
            "Set role in the policy file or KEEL_ROLE."
        )

    def require_migrate(self, mode: str) -> None:
        """Raise ``PolicyError`` for a migrate mode this policy or role does not permit.

        ``create`` alters the catalog and needs a migrator; ``verify`` reads it without DDL and
        needs a writer or migrator; ``off`` never looks at the schema, so a reader stays there.
        ``init``, which creates a missing catalog, is permitted as ``create`` is.
        """

        if mode == "init":
            mode = "create"
        if mode not in _MODES:
            raise PolicyError(_migrate_mode_message(mode))
        if mode not in self.migrate:
            allowed = ", ".join(sorted(self.migrate)) or "(none)"
            raise PolicyError(
                f"migrate mode {mode!r} is not permitted. This policy allows: {allowed}. "
                "Add it under migrate in the policy file or set KEEL_MIGRATE."
            )
        if mode == "off":
            return
        if mode == "verify":
            if self.role == "reader":
                raise PolicyError(
                    "role 'reader' cannot migrate. "
                    "Verifying the catalog needs permission to read the schema, "
                    "which is role 'writer' or 'migrator'. "
                    "Set role in the policy file or KEEL_ROLE, "
                    "or open with migrate 'off'."
                )
            return
        if self.role != "migrator":
            raise PolicyError(
                f"role {self.role!r} cannot migrate. "
                "Creating or altering tables needs permission to create and alter "
                "the catalog, which is role 'migrator'. "
                "Set role in the policy file or KEEL_ROLE, "
                "or open with migrate 'verify' or 'off'."
            )


def _select_environment(
    raw: dict[str, object], selected: str | None, path: str | Path
) -> dict[str, object]:
    """Apply one environment block; ``selected`` wins over the file's own name."""

    name = selected or _text(raw.get("environment"))
    if not name:
        return raw
    blocks = raw.get("environments") or {}
    if not isinstance(blocks, dict) or name not in blocks:
        known = ", ".join(sorted(blocks)) if isinstance(blocks, dict) else ""
        raise PolicyError(
            f"environment {name!r} is not in {path}. "
            f"Known environments: {known or '(none)'}. "
            "Set KEEL_ENV to one of them, or add the block."
        )
    block = blocks[name]
    if not isinstance(block, dict):
        raise PolicyError(f"environment {name!r} in {path} must be an object.")
    unknown = set(block) - (_ENV_KEYS)
    if unknown:
        field_name = sorted(unknown)[0]
        raise PolicyError(
            f"unknown policy field {field_name!r} in environment {name!r}. "
            f"Known fields: {', '.join(sorted(_ENV_KEYS))}."
        )
    merged = {**raw, **block}
    if "provider_caps" in raw and "provider_caps" in block:
        base_caps = raw["provider_caps"]
        over_caps = block["provider_caps"]
        if isinstance(base_caps, dict) and isinstance(over_caps, dict):
            merged["provider_caps"] = {
                **_fold_cap_keys(base_caps),
                **_fold_cap_keys(over_caps),
            }
    return merged


def _check_known(raw: Mapping[str, object], source: str) -> None:
    """Raise ``PolicyError`` naming the first field of ``raw`` a policy does not have."""

    unknown = sorted(str(key) for key in set(raw) - _FILE_KEYS)
    if unknown:
        raise PolicyError(
            f"unknown policy field {unknown[0]!r} in {source}. "
            f"Known fields: {', '.join(sorted(_FILE_KEYS))}."
        )


def _operator_file(env: Mapping[str, str]) -> tuple[dict[str, object], str] | None:
    """The ``KEEL_POLICY`` file with its ``KEEL_ENV`` block applied, and its path; None when
    the variable is unset.

    The file is checked as ``Policy.from_file`` checks it, whichever part the caller reads: a
    field the policy does not have raises ``PolicyError`` naming it, so a misspelt
    ``tenants`` cannot drop every tenant's cap, and a cap that is no finite number of
    dollars above 0 is refused too.
    """

    path = _optional(env, "KEEL_POLICY")
    if path is None:
        return None
    selected = _select_environment(_read_file(path), _optional(env, "KEEL_ENV"), path)
    _check_known(selected, path)
    try:
        for name in ("spend_cap", "account_cap"):
            _check_money(name, _optional_money(selected.get(name), name, path), required=False)
        _windowed(1.0, selected.get("account_cap_per"), "account_cap_per", path)
        _frozen_caps(_provider_caps(selected.get("provider_caps"), path))
    except PolicyError as err:
        if path in str(err):
            raise
        raise PolicyError(f"{err} ({path})") from None
    return selected, path


def check_operator_policy(env: Mapping[str, str] | None = None) -> None:
    """Raise ``PolicyError`` when the ``KEEL_POLICY`` file cannot be used: it is missing, is
    not a JSON object, has a field a policy does not have, or a value that does not fit its
    field. Does nothing when the variable is unset. ``keel serve`` calls it before it binds.
    """

    source = os.environ if env is None else env
    found = _operator_file(source)
    if found is None:
        return
    selected, path = found
    _tool_ids(selected.get("tools"), path)
    _tenant_caps(selected.get("tenants"), path)


def _read_file(path: str | Path) -> dict[str, object]:
    file = Path(path)
    if not file.is_file():
        raise PolicyError(
            f"policy file {file} does not exist. "
            "Pass a JSON file to Policy.from_file or set KEEL_POLICY."
        )
    try:
        loaded = json.loads(file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as err:
        raise PolicyError(
            f"policy file {file} is not valid JSON ({err.msg} at line {err.lineno}). "
            "Fix the file or point KEEL_POLICY at a different one."
        ) from err
    if not isinstance(loaded, dict):
        raise PolicyError(f"policy file {file} must contain a JSON object.")
    return loaded


def _overlay_env(base: Mapping[str, object], env: Mapping[str, str]) -> dict[str, object]:
    out = {key: value for key, value in base.items() if key in _ENV_KEYS}
    if _optional(env, "KEEL_SPEND_CAP") is not None:
        out["spend_cap"] = _env_money(env, "KEEL_SPEND_CAP")
    if _optional(env, "KEEL_ACCOUNT_CAP") is not None:
        out["account_cap"] = _env_money(env, "KEEL_ACCOUNT_CAP")
    if _optional(env, "KEEL_OPENAI_CAP") is not None:
        raw_caps = out.get("provider_caps") or {}
        caps = _fold_cap_keys(raw_caps) if isinstance(raw_caps, dict) else {}
        caps["openai"] = _env_money(env, "KEEL_OPENAI_CAP")
        out["provider_caps"] = caps
    if _optional(env, "KEEL_PROVIDER") is not None:
        out["providers"] = _split(_optional(env, "KEEL_PROVIDER") or "")
    if _optional(env, "KEEL_MODEL") is not None:
        out["models"] = _split(_optional(env, "KEEL_MODEL") or "")
    if _optional(env, "KEEL_MIGRATE") is not None:
        out["migrate"] = _split(_optional(env, "KEEL_MIGRATE") or "")
    if _optional(env, "KEEL_ROLE") is not None:
        out["role"] = _optional(env, "KEEL_ROLE")
    if "KEEL_ALLOW_NETWORK" in env and env.get("KEEL_ALLOW_NETWORK", "") != "":
        out["network"] = env.get("KEEL_ALLOW_NETWORK") == "1"
    store = _optional(env, "KEEL_STORE")
    if store is not None:
        out["store"] = store
    if _optional(env, "KEEL_LEDGER_PATH") is not None:
        out["ledger"] = _optional(env, "KEEL_LEDGER_PATH")
    if _optional(env, "KEEL_TOOL_ALLOW") is not None:
        out["tools"] = _split(_optional(env, "KEEL_TOOL_ALLOW") or "")
    return out


def _optional(env: Mapping[str, str], name: str) -> str | None:
    raw = env.get(name)
    if raw is None:
        return None
    text = str(raw).strip()
    return text or None


def _split(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def _env_money(env: Mapping[str, str], name: str) -> float:
    raw = _optional(env, name)
    if raw is None:
        raise PolicyError(f"{name} is empty. Set it to a number of dollars, or unset it.")
    try:
        amount = float(raw)
    except ValueError as err:
        raise PolicyError(
            f"{name} must be a number of dollars, got {raw!r}. Use a value such as 5 or 0.50."
        ) from err
    if not math.isfinite(amount):
        raise PolicyError(
            f"{name} must be a finite number of dollars, got {raw!r}. "
            "Use a value such as 5 or 0.50."
        )
    return amount


def _optional_money(value: object, name: str, source: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PolicyError(
            f"{name} in {source} must be a number of dollars, got {value!r}. "
            "Use a value such as 5 or 0.50."
        )
    return float(value)


def _windowed(amount: float | None, per: object, name: str, source: str) -> Any:
    """``amount`` as a ``Cap`` over ``per`` (``"day"`` or ``"month"``), or as it is."""

    if per is None or per == "lifetime" or amount is None:
        return amount
    if per not in ("day", "month"):
        raise PolicyError(
            f"{name} in {source} must be day, month or lifetime, got {per!r}. "
            "A window counts spend since midnight UTC or since the first of the month."
        )
    return Cap(amount, per=str(per))


def _check_money(name: str, value: float | None, *, required: bool) -> None:
    if value is None:
        if required:
            raise PolicyError(f"{name} is required and must be greater than 0.")
        return
    dollars(value, name, error=PolicyError, hint="Use a value such as 5 or 0.50.")


def _fold_provider(name: object) -> str:
    if not isinstance(name, str):
        raise PolicyError(f"provider {name!r} must be a string. Use a name such as anthropic.")
    folded = name.strip().lower()
    if not folded:
        raise PolicyError("a provider name is empty. Use a name such as anthropic.")
    return folded


def _fold_cap_keys(source: Mapping[str, V]) -> dict[str, V]:
    folded: dict[str, V] = {}
    for provider, amount in source.items():
        key = _fold_provider(provider)
        previous = folded.get(key)
        if previous is not None and previous != amount:
            raise PolicyError(
                f"provider_caps lists {key!r} more than once with different amounts. "
                "Use one cap per provider. Names are compared in lowercase."
            )
        folded[key] = amount
    return folded


def _frozen_caps(source: Mapping[str, float]) -> _FrozenCaps:
    folded = _fold_cap_keys(source)
    for provider, amount in folded.items():
        _check_money(f"provider_caps.{provider}", amount, required=True)
        no_window(amount, f"provider_caps.{provider}", PolicyError)
    return _FrozenCaps(folded)


def _provider_caps(value: object, source: str) -> dict[str, float]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise PolicyError(f"provider_caps in {source} must be an object of provider to dollars.")
    # A null amount stays None here; ``Policy.__post_init__`` refuses it by name.
    caps: dict[str, Any] = {}
    for provider, amount in value.items():
        caps[provider] = _optional_money(amount, f"provider_caps.{provider}", source)
    return caps


def _direct_tools(value: object) -> frozenset[str]:
    if value is None:
        return frozenset()
    if isinstance(value, str):
        value = _split(value)
    if not isinstance(value, (set, frozenset, list, tuple)):
        raise PolicyError(
            f'tools must be a list of system ids, got {value!r}. Example: ["calendar"].'
        )
    names = []
    for name in value:
        if not isinstance(name, str) or not name.strip():
            raise PolicyError(
                f"tools {name!r} must be a non-empty string. Use a system id such as calendar."
            )
        names.append(_grant(name.strip(), "tools"))
    return frozenset(names)


def operator_tools(env: Mapping[str, str] | None = None) -> frozenset[str] | None:
    """Return the operator allow list, or None to let the caller name it.

    ``KEEL_TOOL_ALLOW`` wins, else the ``tools`` key of the ``KEEL_POLICY``
    file (with its ``KEEL_ENV`` block); neither needs a spend cap. A set list, even an
    empty one, is binding.
    """

    source = os.environ if env is None else env
    if "KEEL_TOOL_ALLOW" in source:
        names = _split(str(source.get("KEEL_TOOL_ALLOW") or ""))
        return frozenset(_grant(name, "KEEL_TOOL_ALLOW") for name in names)
    found = _operator_file(source)
    if found is None:
        return None
    selected, path = found
    return _tool_ids(selected.get("tools"), str(path))


def _tool_ids(value: object, source: str) -> frozenset[str]:
    if value is None:
        return frozenset()
    names = _names(value, "tools", source, lower=False)
    if names is None:
        return frozenset()
    return frozenset(_grant(name, f"tools in {source}") for name in names)


def operator_tenants(
    env: Mapping[str, str] | None = None,
) -> Mapping[str, frozenset[str] | None] | None:
    """The ``tenants`` block of the ``KEEL_POLICY`` file, or None."""

    source = os.environ if env is None else env
    found = _operator_file(source)
    if found is None:
        return None
    selected, path = found
    return _tenants(selected.get("tenants"), str(path))


def operator_account_cap(
    env: Mapping[str, str] | None = None, *, variable: float | None = None
) -> float | None:
    """``account_cap`` from the ``KEEL_POLICY`` file (with its ``KEEL_ENV`` block), or None.

    ``variable`` is what ``KEEL_ACCOUNT_CAP`` gives, when it is set: it replaces the file's
    amount, as every variable wins over the file, and keeps the file's ``account_cap_per``.
    """

    source = os.environ if env is None else env
    found = _operator_file(source)
    if found is None:
        return variable
    selected, path = found
    amount = _optional_money(selected.get("account_cap"), "account_cap", path)
    amount = amount if variable is None else variable
    held: float | None = _windowed(amount, selected.get("account_cap_per"), "account_cap_per", path)
    return held


def operator_tenant_caps(env: Mapping[str, str] | None = None) -> Mapping[str, float] | None:
    """Each tenant's ``tenant_cap`` from the ``KEEL_POLICY`` file, or None."""

    source = os.environ if env is None else env
    found = _operator_file(source)
    if found is None:
        return None
    selected, path = found
    return _tenant_caps(selected.get("tenants"), str(path))


# ``value`` is the file's ``tenants`` field: ``_tenants`` checks it is an object of objects.
def _tenant_caps(value: Any, source: str) -> Mapping[str, float] | None:
    """``{"tenant-a": {"tenant_cap": 5}}``. Tenants without a cap are left out."""

    if _tenants(value, source) is None:
        return None
    caps: dict[str, float] = {}
    for tenant, block in value.items():
        if "tenant_cap" in block:
            name = _tenant_id(tenant, f"tenants in {source}")
            amount = block["tenant_cap"]
            try:
                _check_money(f"tenants.{name}.tenant_cap", amount, required=True)
            except PolicyError as err:
                raise PolicyError(f"{err} ({source})") from None
            caps[name] = _windowed(
                float(amount), block.get("tenant_cap_per"), f"tenants.{name}.tenant_cap_per", source
            )
    return _FrozenCaps(caps) if caps else None


def _tenants(value: object, source: str) -> Mapping[str, frozenset[str] | None] | None:
    """Parse ``{"tenant-a": {"tools": ["hr:read"]}}``; an entry without ``tools`` maps to None
    (no narrowing), while ``"tools": []`` denies every system."""

    if value is None:
        return None
    if not isinstance(value, dict):
        raise PolicyError(
            f"tenants in {source} must be an object. "
            'Example: {"tenant-a": {"tools": ["hr:read"]}}.'
        )
    out: dict[str, frozenset[str] | None] = {}
    for tenant, block in value.items():
        name = _tenant_id(tenant, f"tenants in {source}")
        if not isinstance(block, dict) or set(block) - {"tools", "tenant_cap", "tenant_cap_per"}:
            raise PolicyError(
                f"tenants.{name} in {source} must be an object with only tools, tenant_cap and "
                "tenant_cap_per."
            )
        out[name] = _tool_ids(block["tools"], source) if "tools" in block else None
    return _FrozenGrants(out)


def unsafe_tenant_id(tenant_id: str) -> bool:
    """Flag a ``|`` anywhere or a control character inside the stripped id.

    The ledger key ``keel|tenant|{tenant}|{run}`` would let a ``|`` make one tenant's key read as
    another's run, and a control character makes the id print as something it is not.
    """

    return "|" in tenant_id or any(ord(ch) < 32 or ord(ch) == 127 for ch in tenant_id.strip())


def _tenant_id(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PolicyError(f"{where}: a tenant id must be a non-empty string.")
    if unsafe_tenant_id(value):
        raise PolicyError(
            f"{where}: tenant id {value.strip()!r} must not contain '|' or a control character."
        )
    return value.strip()


ACCESS = ("read", "write")


def split_grant(name: str) -> tuple[str, str | None]:
    """Split ``hr:read`` into ``("hr", "read")`` and bare ``hr`` into ``("hr", None)`` (both).

    Raises ``ValueError`` for an empty id or a suffix other than read or write.
    """

    system, sep, access = name.strip().partition(":")
    system = system.strip()
    access = access.strip()
    if not system or (sep and access not in ACCESS):
        raise ValueError(
            f"tool grant {name!r} must be a system id, or id:read or id:write. Example: hr:read."
        )
    return system, (access if sep else None)


def expand_grants(names: Iterable[str]) -> frozenset[tuple[str, str]]:
    """Expand grants to ``(id, access)`` pairs so lists can be intersected."""

    out: set[tuple[str, str]] = set()
    for name in names:
        system, access = split_grant(name)
        for kind in (access,) if access else ACCESS:
            out.add((system, kind))
    return frozenset(out)


def _grant(name: str, where: str) -> str:
    try:
        split_grant(name)
    except ValueError as exc:
        raise PolicyError(f"{where}: {exc}") from None
    return name.strip()


# ``value`` is a field of the loaded file: ``names_ok`` checks it is a list of text.
def _names(value: Any, name: str, source: str, *, lower: bool) -> frozenset[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        value = _split(value)
    names_ok = isinstance(value, list) and all(
        isinstance(item, str) and item.strip() for item in value
    )
    if not names_ok:
        raise PolicyError(
            f'{name} in {source} must be a list of names. Example: ["anthropic", "openai"].'
        )
    items = [item.strip() for item in value]
    if lower:
        items = [item.lower() for item in items]
    return frozenset(items)


def _modes(value: object, source: str) -> frozenset[str]:
    if value is None:
        return frozenset(_MODES)
    if isinstance(value, str):
        value = _split(value)
    if not isinstance(value, list):
        raise PolicyError(f"migrate in {source} must be a list of create, verify, off.")
    if not value:
        raise PolicyError(
            "migrate is empty. Set migrate in the policy file or KEEL_MIGRATE "
            "to one or more of create, verify, off. "
            f"The value in {source} did not name a mode."
        )
    for mode in value:
        if mode not in _MODES:
            raise PolicyError(_migrate_mode_message(str(mode)))
    return frozenset(str(mode) for mode in value)


def _bool(value: object, source: str) -> bool:
    if not isinstance(value, bool):
        raise PolicyError(f"network in {source} must be true or false, got {value!r}.")
    return value


def _text(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise PolicyError(f"expected a string, got {value!r}.")
    text = value.strip()
    return text or None


def _migrate_mode_message(mode: str) -> str:
    return (
        f"migrate mode {mode!r} is not one of create, verify, off. "
        "Set migrate in the policy file or KEEL_MIGRATE to those names."
    )
