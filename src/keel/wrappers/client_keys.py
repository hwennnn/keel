"""Register the keys a wrapped SDK client sends, so a stored message never holds one.

``wrap_messages`` and ``wrap_openai`` call ``remember_client_keys`` around every call the
client makes, not once when it is wrapped: a key can be rotated on the client, set on a
``with_options`` copy, fetched by the SDK on its first request, or passed in a call's
``extra_headers``. A token the SDK fetched for one request only, such as an Azure Entra ID
token, is read from the request headers on the error the call raised. Each value found goes
to ``remember_key``, which redacts it by value from every message this process stores
afterwards.

No SDK is imported. The attributes are read by name from whatever client was given, so a
client that has none of them costs a few ``getattr`` calls.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from keel.runtime.credentials import remember_key
from keel.runtime.secret_names import is_secret

# Where the SDK clients keep what they authenticate with:
# ``api_key``            Anthropic, OpenAI, Azure OpenAI, Foundry, and a Bedrock API key;
# ``auth_token``         Anthropic's bearer token;
# ``access_token``       Anthropic on Vertex;
# ``aws_secret_key``     Anthropic on Bedrock, with ``aws_session_token``;
# ``_azure_ad_token``    Azure OpenAI's Entra ID token;
# ``webhook_secret``     OpenAI's webhook signing secret.
# An AWS access key id names the key and is no secret, so it is left alone.
_KEY_ATTRIBUTES = (
    "api_key",
    "auth_token",
    "access_token",
    "aws_secret_key",
    "aws_session_token",
    "_azure_ad_token",
    "webhook_secret",
)
# Google credentials (Vertex) keep the current access token here once they have one.
_CREDENTIALS_ATTRIBUTE = "credentials"
# Headers set for every request, on the client or on a ``with_options`` copy.
_HEADER_ATTRIBUTES = ("_custom_headers",)
_SCHEMES = ("bearer ", "basic ", "token ")


def remember_client_keys(
    client: object,
    kwargs: Mapping[str, object] | None = None,
    *,
    resource: object = None,
    error: BaseException | None = None,
) -> None:
    """Register every key ``client`` would send now, and those in the call's ``extra_headers``.

    Called when a client is wrapped, before each request and after it: an SDK that fetches
    its key on the first request has it on the client only then, and the error that request
    raised is stored later. ``error`` is that error: the request headers the SDK sent, which
    it keeps on the error as ``request``, are read too. That is how a token from a provider,
    such as Azure's ``azure_ad_token_provider``, is registered: Keel never calls a provider.

    ``resource`` is the object whose ``create`` is called. The SDK keeps the client it
    belongs to on it as ``_client``, which is read too, so a resource taken from a
    ``with_options`` copy registers the copy's key. This never raises and never changes the
    client: each source is read on its own, and one that raises is skipped.
    """

    for holder in _holders(client, resource):
        _quietly(_remember_holder, holder)
    if kwargs is not None:
        _quietly(_remember_extra_headers, kwargs)
    if error is not None:
        _quietly(_remember_sent, error)


def _quietly(remember: Callable[[Any], None], source: object) -> None:
    # Registering is a precaution; it must not fail the model call it comes with.
    try:
        remember(source)
    except Exception:
        return


def _remember_extra_headers(kwargs: Mapping[str, object]) -> None:
    _remember_headers(kwargs.get("extra_headers"))


def _remember_sent(error: BaseException) -> None:
    """Register the secret headers of the request ``error`` holds, as the SDK sent them."""

    for request in (_read(error, "request"), _read(_read(error, "response"), "request")):
        _quietly(_remember_request, request)


def _remember_request(request: object) -> None:
    _remember_headers(_read(request, "headers"))


def _holders(client: object, resource: object) -> list[object]:
    found: list[object] = []
    for holder in (client, _read(resource, "_client"), _read(_read(client, "messages"), "_client")):
        if holder is not None and not any(holder is seen for seen in found):
            found.append(holder)
    return found


def _read(holder: object, name: str) -> object:
    if holder is None:
        return None
    try:
        return getattr(holder, name, None)
    except Exception:
        return None


def _remember_holder(holder: object) -> None:
    for name in _KEY_ATTRIBUTES:
        # A callable here is not a key, and the SDK does not call one stored under these
        # names, so it is not called.
        remember_key(_read(holder, name))
    remember_key(_read(_read(holder, _CREDENTIALS_ATTRIBUTE), "token"))
    for name in _HEADER_ATTRIBUTES:
        _remember_headers(_read(holder, name))


def _remember_headers(headers: object) -> None:
    """Register the value of each header that names a secret, less a scheme such as ``Bearer``."""

    if not isinstance(headers, Mapping):
        return
    for name, value in headers.items():
        if not isinstance(value, str) or not is_secret(name, value):
            continue
        bare = value.strip()
        for scheme in _SCHEMES:
            if bare.lower().startswith(scheme):
                bare = bare[len(scheme) :].strip()
                break
        remember_key(bare)
