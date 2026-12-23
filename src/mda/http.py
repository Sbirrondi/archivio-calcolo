"""GET with retries: 429 and 202 wait longer, 5xx and network errors are retried, 404 is the caller's to judge."""
from __future__ import annotations

import re
import time

import requests

BROWSER_UA = {"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                             "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")}


_SECRET = re.compile(r"((?:api_key|apikey|token)=)[^&\s'\")]+", re.IGNORECASE)


def redact(text: str | None) -> str | None:
    """The text with every api_key=... value hidden: requests puts whole URLs, query string included, in the text of
    its errors, and error texts end up in health.json and in the probe report."""
    return None if text is None else _SECRET.sub(r"\1***", text)


class HttpError(RuntimeError):
    def __init__(self, message: str, status: int | None):
        super().__init__(message)
        self.status = status


def get(url: str, *, params: dict | None = None, headers: dict | None = None, session=None,
        timeout: float = 30.0, retries: int = 4, sleep=time.sleep) -> requests.Response:
    """The response for 200, 404 and any other 4xx but 429; retries 429, 202 (accepted, no content yet), 5xx and
    network errors."""
    session = session or requests.Session()
    status: int | None = None
    error = ""
    for attempt in range(retries):
        wait = 2 * (attempt + 1)
        try:
            resp = session.get(url, params=params, headers=headers, timeout=timeout)
        except Exception as exc:  # noqa: BLE001 - any network failure is retried
            status, error = None, redact(f"{type(exc).__name__}: {exc}")
        else:
            status = resp.status_code
            if status in (202, 429):
                wait = min(12 * 2 ** attempt, 240)
                error = "429 Too Many Requests" if status == 429 else "HTTP 202"
            elif status >= 500:
                error = f"HTTP {status}"
            else:
                return resp
        if attempt < retries - 1:
            sleep(wait)
    raise HttpError(redact(f"{url}: nessuna risposta valida dopo {retries} tentativi ({error})"), status)
