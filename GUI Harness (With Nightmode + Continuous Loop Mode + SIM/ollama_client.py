"""Shared Ollama HTTP transport.

Provides a streaming line iterator (used by chat and multi-file mode) and a
non-streaming helper (used by SIM retrospectives and project summarization).
Standard library only.

The server is expected to be started separately -- typically an elevated
(admin) command window running `ollama serve`. The base URL it is reached at
can be pointed at a custom host/port via the OLLAMA_HOST environment variable
or the persisted `ollama_host` setting (see configure_ollama_host). It defaults
to the standard local endpoint, which is what a plain `ollama serve` uses.
"""
import json
import os
import socket
import time
import urllib.request
import urllib.error

DEFAULT_OLLAMA_BASE = "http://localhost:11434"

# Set by configure_ollama_host() so callers that do not pass a cfg (the
# streaming iterator) can still target a non-default server. None means "use
# the OLLAMA_HOST environment variable, then the default local endpoint".
_base_override = None


def _normalize_base(value):
    value = (value or "").strip().rstrip("/")
    return value or DEFAULT_OLLAMA_BASE


def configure_ollama_host(url=None):
    """Point all Ollama calls at a custom base URL.

    Pass None to fall back to the OLLAMA_HOST environment variable and then the
    default local endpoint. Returns the base URL now in effect.
    """
    global _base_override
    _base_override = None if url is None else _normalize_base(url)
    return ollama_base()


def ollama_base():
    """The Ollama base URL currently in effect (host + port, no path)."""
    if _base_override:
        return _base_override
    return _normalize_base(os.environ.get("OLLAMA_HOST"))


def chat_url():
    return ollama_base() + "/api/chat"


def show_url():
    return ollama_base() + "/api/show"


def tags_url():
    return ollama_base() + "/api/tags"


def _post(url, payload, timeout):
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(request, timeout=timeout)


class _OllamaLineStream:
    """Closeable response iterator; close() can interrupt a blocked reader thread."""

    def __init__(self, response):
        self._response = response
        self._iterator = iter(response)
        self._closed = False

    def __iter__(self):
        return self

    def __next__(self):
        if self._closed:
            raise StopIteration
        try:
            return next(self._iterator)
        except StopIteration:
            self.close()
            raise
        except Exception:
            if self._closed:
                raise StopIteration
            self.close()
            raise

    def close(self):
        if self._closed:
            return
        self._closed = True
        # urllib's response.close() alone may not wake a thread blocked in a
        # socket read. Shut down the underlying socket first when available.
        try:
            sock = self._response.fp.raw._sock
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()
        except (AttributeError, OSError):
            pass
        try:
            self._response.close()
        except OSError:
            pass


def iter_ollama_lines(payload, timeout=3600):
    """Return a closeable iterator yielding raw streaming response lines."""
    return _OllamaLineStream(_post(chat_url(), payload, timeout))


def call_ollama_nonstream(messages, cfg, num_predict=None, json_mode=False,
                          timeout=900):
    """Run a single non-streaming chat request and return the message content."""
    options = {key: cfg[key] for key in
               ("num_ctx", "temperature", "top_p", "repeat_penalty")
               if key in cfg}
    if num_predict is not None:
        options["num_predict"] = num_predict
    payload = {
        "model": cfg.get("model"),
        "messages": messages,
        "stream": False,
        "options": options,
    }
    if json_mode:
        payload["format"] = "json"
    response = _post(chat_url(), payload, timeout)
    try:
        data = json.loads(response.read().decode("utf-8", "replace"))
    finally:
        response.close()
    return (data.get("message") or {}).get("content", "")


def server_status(timeout=3):
    """Probe the Ollama server. Returns a dict and never raises.

    Shape: {"reachable": bool, "detail": str}. When the server cannot be
    reached -- the common case when the admin CMD window running `ollama serve`
    has not been started (or was closed) -- `detail` is an actionable message.
    """
    try:
        with urllib.request.urlopen(tags_url(), timeout=timeout) as response:
            if getattr(response, "status", 200) == 200:
                return {"reachable": True, "detail": ollama_base()}
            return {
                "reachable": False,
                "detail": (f"Ollama answered with an unexpected status "
                           f"({getattr(response, 'status', '?')})."),
            }
    except Exception as exc:  # noqa: BLE001 - report any probe failure uniformly
        return {
            "reachable": False,
            "detail": (f"Cannot reach Ollama at {ollama_base()}. Start it in "
                       f"your admin CMD window with: ollama serve "
                       f"({type(exc).__name__})"),
        }


def is_connection_error(exc):
    """True if an exception looks like 'the Ollama server is not reachable'.

    Walks the cause/context chain so a wrapped urllib.error.URLError (which is
    what a refused/reset/timed-out local connection surfaces as) is recognised.
    """
    current = exc
    seen = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (ConnectionRefusedError, ConnectionResetError,
                                TimeoutError)):
            return True
        if isinstance(current, urllib.error.URLError):
            reason = getattr(current, "reason", None)
            if isinstance(reason, BaseException):
                if is_connection_error(reason):
                    return True
            elif isinstance(reason, str):
                lowered = reason.lower()
                if any(key in lowered for key in
                       ("refused", "timed out", "unreachable", "reset",
                        "no connection")):
                    return True
        current = current.__cause__ or current.__context__
    return False


def unload_model(model, stop_event, timeout=90):
    """Unload the selected runner and wait for /api/ps confirmation.

    No inference, server restart or background polling. Return False on Stop.
    Raise on failure so the caller cannot automatically start another context.
    """
    def canonical(name):
        name = name.strip().lower()
        return name if ":" in name.rsplit("/", 1)[-1] else name + ":latest"

    if stop_event.is_set():
        return False
    deadline = time.monotonic() + timeout
    with _post(ollama_base() + "/api/generate",
               {"model": model, "keep_alive": 0, "stream": False},
               timeout=min(30, timeout)) as response:
        result = json.load(response)
    if result.get("error") or result.get("done") is not True:
        raise RuntimeError("Ollama did not acknowledge model unload.")
    while not stop_event.is_set():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError("Timed out waiting for Ollama model unload.")
        with urllib.request.urlopen(ollama_base() + "/api/ps",
                                    timeout=min(5, remaining)) as response:
            result = json.load(response)
        models = result.get("models")
        if not isinstance(models, list) or any(
                not isinstance(item, dict) or not (item.get("name") or item.get("model"))
                for item in models):
            raise RuntimeError("Invalid Ollama /api/ps response; unload unverified.")
        if not any(canonical(name) == canonical(model)
                   for item in models for name in (item.get("name"), item.get("model"))
                   if isinstance(name, str) and name):
            return not stop_event.is_set()
        stop_event.wait(min(0.5, max(0, deadline - time.monotonic())))
    return False
