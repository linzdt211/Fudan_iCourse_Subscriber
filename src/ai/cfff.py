"""Fudan CFFF chat completions over the current WebVPN session."""

import requests

from src.api.webvpn import WebVPNSession
from src.runtime import config

# WebVPNSession.post wraps this fixed campus target in the HTTPS WebVPN URL.
# Never route this credential via a user-configurable external provider.
_CHAT_URL = "http://console.cfff.fudan.edu.cn/token/v1/chat/completions"
MODEL = "deepseek-v4-flash"


class CFFFError(RuntimeError):
    """Safe to log. Do not include server bodies, credentials or prompts."""


def complete(vpn: WebVPNSession | None, messages: list[dict]) -> str:
    if not config.CFFF_API_KEY:
        raise CFFFError("Missing CFFF_API_KEY")
    if not vpn or not vpn.logged_in:
        raise CFFFError("No active WebVPN session")

    try:
        # Per-request headers only. The same session also serves iCourse.
        response = vpn.post(
            _CHAT_URL,
            headers={"Authorization": f"Bearer {config.CFFF_API_KEY}"},
            json={"model": MODEL, "messages": messages, "stream": False},
            allow_redirects=False,
            timeout=(15, 180),
        )
    except requests.RequestException as exc:
        raise CFFFError(f"WebVPN request failed ({type(exc).__name__})") from None

    status = response.status_code
    if 300 <= status < 400:
        raise CFFFError(f"WebVPN redirect (HTTP {status}), check login")
    if status != 200:
        raise CFFFError(f"CFFF HTTP {status}")
    try:
        choice = response.json()["choices"][0]
        text = choice["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        raise CFFFError("Invalid chat response (login page or missing choices)") from None
    if choice.get("finish_reason") in ("length", "content_filter"):
        raise CFFFError("Incomplete model response")
    if not isinstance(text, str) or not text.strip():
        raise CFFFError("Empty model response")
    return text.strip()
