"""A minimal xAI (Grok) client built on the Python standard library.

xAI exposes an OpenAI-compatible chat-completions endpoint at
``https://api.x.ai/v1``. Keeping the client on ``urllib.request`` means the
whole project installs with zero third-party dependencies and still runs if a
reviewer only has a bare Python interpreter.

Typical use::

    client = XaiClient(model="grok-3-mini")     # key from XAI_API_KEY
    result, usage = client.chat_json([
        {"role": "system", "content": "Reply with JSON only."},
        {"role": "user", "content": "Return {\\"ok\\": true}."},
    ])

Retries cover HTTP 408/409/429/5xx and transient network errors. Authentication,
malformed requests and other 4xx errors fail immediately with :class:`XaiError`.
"""

from __future__ import annotations

import json
import os
import re
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

DEFAULT_BASE_URL = "https://api.x.ai/v1"
DEFAULT_MODEL = "grok-3-mini"
USER_AGENT = "reg-intel-grok/0.1.0"

RETRY_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504, 529})
_KEY_ENV_VARS = ("XAI_API_KEY", "XAI_KEY", "GROK_API_KEY")

_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)


class XaiError(RuntimeError):
    """Raised when the xAI API cannot be reached or returns an unusable answer."""

    def __init__(self, message: str, status: Optional[int] = None, body: Optional[str] = None):
        super().__init__(message)
        self.status = status
        self.body = body


@dataclass
class ChatResult:
    """One assistant message plus the metadata the CLI reports."""

    content: str
    model: str
    usage: Dict[str, Any] = field(default_factory=dict)
    finish_reason: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict, repr=False)


def env_api_key() -> Optional[str]:
    """Return the first non-empty xAI key found in the environment."""
    for name in _KEY_ENV_VARS:
        value = os.environ.get(name)
        if value and value.strip():
            return value.strip()
    return None


def extract_json(text: str) -> Any:
    """Parse a JSON value from a model response.

    Models occasionally wrap JSON in a markdown fence or add a sentence before
    it. This walks the first balanced ``{...}`` (or ``[...]``) block instead of
    assuming the whole message is clean JSON.
    """
    if not text or not text.strip():
        raise ValueError("empty model response")

    fenced = _FENCE_RE.search(text)
    candidates = []
    if fenced:
        candidates.append(fenced.group(1))
    candidates.append(text)

    for candidate in candidates:
        candidate = candidate.strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    source = candidates[0]
    start = min((i for i in (source.find("{"), source.find("[")) if i != -1), default=-1)
    if start == -1:
        raise ValueError("no JSON object found in model response")

    opener = source[start]
    closer = "}" if opener == "{" else "]"
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(source)):
        char = source[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == opener:
            depth += 1
        elif char == closer:
            depth -= 1
            if depth == 0:
                return json.loads(source[start : index + 1])

    raise ValueError("unterminated JSON object in model response")


def _error_message(body: str) -> str:
    """Pull a human-readable message out of an xAI error body."""
    try:
        payload = json.loads(body)
    except (json.JSONDecodeError, TypeError):
        return (body or "").strip()[:300]
    if isinstance(payload, Mapping):
        error = payload.get("error")
        if isinstance(error, Mapping) and error.get("message"):
            return str(error["message"])[:300]
        if isinstance(error, str):
            return error[:300]
        if payload.get("message"):
            return str(payload["message"])[:300]
    return json.dumps(payload)[:300]


@dataclass
class XaiClient:
    """Small, dependency-free client for the xAI chat-completions API."""

    api_key: Optional[str] = None
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    timeout: float = 90.0
    max_retries: int = 2
    backoff: float = 1.5

    def __post_init__(self) -> None:
        self.api_key = self.api_key or env_api_key()
        self.base_url = self.base_url.rstrip("/")

    @property
    def available(self) -> bool:
        """True when an API key is configured."""
        return bool(self.api_key)

    def _post(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        if not self.available:
            raise XaiError(
                "No xAI API key found. Set XAI_API_KEY (or pass api_key=...) "
                "or run with --demo for the offline engine."
            )

        url = f"{self.base_url}/chat/completions"
        data = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        }

        last_error: Optional[XaiError] = None
        for attempt in range(self.max_retries + 1):
            request = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    body = response.read().decode("utf-8", "replace")
                try:
                    return json.loads(body)
                except json.JSONDecodeError as exc:
                    raise XaiError(f"xAI returned a non-JSON response: {exc}", body=body[:2000])
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")
                last_error = XaiError(
                    f"xAI API HTTP {exc.code}: {_error_message(detail)}",
                    status=exc.code,
                    body=detail[:2000],
                )
                if exc.code in RETRY_STATUS and attempt < self.max_retries:
                    time.sleep(self.backoff * (2 ** attempt))
                    continue
                raise last_error
            except (urllib.error.URLError, socket.timeout, TimeoutError) as exc:
                last_error = XaiError(f"Could not reach the xAI API: {exc}")
                if attempt < self.max_retries:
                    time.sleep(self.backoff * (2 ** attempt))
                    continue
                raise last_error

        raise last_error or XaiError("xAI request failed")

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        temperature: float = 0.2,
        response_format: Optional[Mapping[str, str]] = None,
        max_tokens: Optional[int] = None,
    ) -> ChatResult:
        """Send one chat-completions request and return the assistant message."""
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "temperature": temperature,
        }
        if response_format:
            payload["response_format"] = dict(response_format)
        if max_tokens:
            payload["max_tokens"] = int(max_tokens)

        raw = self._post(payload)
        try:
            choice = raw["choices"][0]
            content = choice["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise XaiError("Unexpected response shape from the xAI API", body=json.dumps(raw)[:2000]) from exc

        return ChatResult(
            content=content,
            model=str(raw.get("model") or self.model),
            usage=dict(raw.get("usage") or {}),
            finish_reason=choice.get("finish_reason"),
            raw=raw,
        )

    def chat_json(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
    ) -> Tuple[Any, Dict[str, Any]]:
        """Send a request in JSON mode and return ``(parsed_json, usage)``."""
        result = self.chat(
            messages,
            temperature=temperature,
            response_format={"type": "json_object"},
            max_tokens=max_tokens,
        )
        try:
            parsed = extract_json(result.content)
        except ValueError as exc:
            raise XaiError(
                f"Model did not return valid JSON ({exc}). First 400 chars: "
                f"{result.content[:400]!r}"
            ) from exc

        usage = dict(result.usage)
        usage.setdefault("model", result.model)
        return parsed, usage


def as_messages(system: str, user: str) -> List[Dict[str, str]]:
    """Convenience helper for a two-message conversation."""
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
