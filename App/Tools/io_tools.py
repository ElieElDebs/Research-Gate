"""Disk and network helpers shared by the exploratory workflow."""

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import requests

USER_AGENT = "literature-review-bot/1.0 (python-requests)"
SECRET_VARIABLES = (
    "GEMINI_API_KEY",
    "AZURE_OPENAI_API_KEY",
    "OPENALEX_API_KEY",
)


class PipelineError(RuntimeError):
    """Expected failure of a step, with a message that is safe to log."""


def user_agent() -> str:
    """Returns the User-Agent, with a contact address only if CONTACT_EMAIL is set."""
    email = os.getenv("CONTACT_EMAIL", "").strip()
    return f"{USER_AGENT[:-1]}; mailto:{email})" if email else USER_AGENT


def safe_message(error: BaseException, limit: int = 400) -> str:
    """Describes an error without API keys. Network errors only give their type."""
    if isinstance(error, requests.RequestException):
        return type(error).__name__  # the message may contain the URL, hence a key
    text = f"{type(error).__name__}: {error}"
    for name in SECRET_VARIABLES:
        if secret := os.getenv(name, "").strip():
            text = text.replace(secret, "***")
    return text[:limit]


def write_atomic(path: Path, data: bytes | str) -> None:
    """Writes a file so that an interruption never leaves a truncated version."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.tmp")
    tmp.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)
    try:
        os.replace(tmp, path)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise


def sha256(data: bytes | str) -> str:
    return hashlib.sha256(
        data.encode("utf-8") if isinstance(data, str) else data
    ).hexdigest()


class RateLimiter:
    """Enforces a minimum delay between calls, across all threads."""

    def __init__(self, min_interval: float):
        self.min_interval = min_interval
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next)
            self._next = slot + self.min_interval
        time.sleep(max(0.0, slot - now))


def http_get(
    url: str,
    limiter: RateLimiter,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 60,
    attempts: int = 3,
) -> tuple[requests.Response, int]:
    """GET with rate limiting, and retries on network errors, HTTP 429 and 5xx.

    Returns:
        A tuple `(response, retries)`. Other HTTP errors are returned, not raised.

    Raises:
        PipelineError: If every attempt failed.
    """
    reason = ""
    for attempt in range(attempts):
        limiter.wait()
        delay = 2.0 * 2**attempt
        try:
            response = requests.get(
                url,
                params=params,
                headers={"User-Agent": user_agent(), **(headers or {})},
                timeout=timeout,
            )
            if response.status_code != 429 and response.status_code < 500:
                return response, attempt
            reason = f"HTTP {response.status_code}"
            retry_after = response.headers.get("Retry-After", "")
            if retry_after.isdigit():
                delay = min(60.0, float(retry_after))
        except requests.RequestException as e:
            reason = type(e).__name__
        if attempt + 1 < attempts:
            time.sleep(delay)
    host = url.split("/")[2]
    raise PipelineError(f"{host} : {reason} après {attempts} tentatives")


def cached_json(
    cache_dir: Path,
    url: str,
    limiter: RateLimiter,
    params: dict[str, Any] | None = None,
    secret_params: dict[str, str] | None = None,
) -> Any | None:
    """GET returning JSON, cached on disk. None if the resource does not exist.

    `secret_params` are sent but never written to the cache key.
    """
    key = sha256(json.dumps([url, params], sort_keys=True))
    path = cache_dir / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    response, _ = http_get(
        url, limiter, {**(params or {}), **(secret_params or {})}, timeout=30
    )
    if response.status_code == 404:
        data = None
    elif not response.ok:
        raise PipelineError(f"{url.split('/')[2]} : HTTP {response.status_code}")
    else:
        try:
            data = response.json()
        except ValueError as e:
            raise PipelineError(f"{url.split('/')[2]} : réponse non JSON") from e
    write_atomic(path, json.dumps(data, ensure_ascii=False))
    return data
