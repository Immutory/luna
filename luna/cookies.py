# Copyright (C) 2026 Miqdad
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# This file is part of Luna. See LICENSE and NOTICE at the repository root.

"""YouTube Netscape cookie validation and safe fallback helpers.

Inspects Netscape format validity, domain/auth cookie names, and expiry
timestamps without exposing or logging raw cookie values.
"""
import os
import time
from typing import Any, Callable, Dict, Optional, TypeVar

T = TypeVar("T")

_YOUTUBE_AUTH_COOKIE_NAMES = frozenset({
    "SAPISID",
    "SID",
    "__Secure-3PSID",
    "__Secure-1PSID",
    "__Secure-3PAPISID",
    "__Secure-1PAPISID",
    "LOGIN_INFO",
    "HSID",
    "SSID",
    "APISID",
})


def _empty_cookie_status(name: str = "cookies.txt") -> Dict[str, Any]:
    return {
        "exists": False,
        "name": name,
        "size": "0 KB",
        "valid_format": False,
        "has_youtube_auth": False,
        "youtube_auth_expired": False,
        "status": "empty",
    }


def _is_youtube_domain(domain: str) -> bool:
    host = domain.strip().lower().lstrip(".")
    return host == "youtube.com" or host.endswith(".youtube.com")


def inspect_cookies_file(cookie_path: str, now: Optional[float] = None) -> Dict[str, Any]:
    """Inspect a Netscape cookies.txt file for YouTube login presence and expiry."""
    filename = os.path.basename(cookie_path) or "cookies.txt"
    if not cookie_path or not os.path.isfile(cookie_path):
        return _empty_cookie_status(filename)

    try:
        size_bytes = os.path.getsize(cookie_path)
    except OSError:
        return _empty_cookie_status(filename)
    if size_bytes <= 0:
        return _empty_cookie_status(filename)

    size_kb = f"{size_bytes / 1024:.1f} KB"
    current_now = time.time() if now is None else float(now)

    valid_lines = 0
    has_valid_yt_auth = False
    has_expired_yt_auth = False

    try:
        with open(cookie_path, "r", encoding="utf-8", errors="replace") as fh:
            for raw_line in fh:
                line = raw_line.rstrip("\r\n")
                stripped = line.strip()
                if not stripped:
                    continue
                if stripped.startswith("#HttpOnly_"):
                    line = line.lstrip()[len("#HttpOnly_"):]
                elif stripped.startswith("#"):
                    continue

                parts = line.split("\t")
                if len(parts) < 7:
                    continue

                domain = parts[0].strip().lower()
                exp_raw = parts[4].strip()
                cookie_name = parts[5].strip()
                if not domain or not cookie_name or not exp_raw:
                    continue

                try:
                    exp_ts = int(float(exp_raw))
                except ValueError:
                    continue

                valid_lines += 1
                if _is_youtube_domain(domain) and cookie_name in _YOUTUBE_AUTH_COOKIE_NAMES:
                    if exp_ts > 0 and exp_ts < current_now:
                        has_expired_yt_auth = True
                    else:
                        has_valid_yt_auth = True
    except OSError:
        return {
            "exists": True,
            "name": filename,
            "size": size_kb,
            "valid_format": False,
            "has_youtube_auth": False,
            "youtube_auth_expired": False,
            "status": "invalid",
        }

    valid_format = valid_lines > 0
    youtube_auth_expired = bool(not has_valid_yt_auth and has_expired_yt_auth)

    if not valid_format:
        status = "invalid"
    elif has_valid_yt_auth:
        status = "ready"
    elif youtube_auth_expired:
        status = "expired"
    else:
        status = "no_youtube_login"

    return {
        "exists": True,
        "name": filename,
        "size": size_kb,
        "valid_format": valid_format,
        "has_youtube_auth": has_valid_yt_auth,
        "youtube_auth_expired": youtube_auth_expired,
        "status": status,
    }


def youtube_cookie_file(cookie_path: str, now: Optional[float] = None) -> Optional[str]:
    """Return cookie_path only when it carries non-expired YouTube auth cookies."""
    info = inspect_cookies_file(cookie_path, now=now)
    return cookie_path if info.get("has_youtube_auth") else None


def is_age_restricted_error(exc: BaseException) -> bool:
    """Return True when yt-dlp rejected the video due to age verification."""
    text = str(exc).lower()
    return any(
        marker in text
        for marker in ("confirm your age", "age-restricted", "inappropriate for some users")
    )


def is_cookie_retryable_youtube_error(exc: BaseException) -> bool:
    """Return True when a failing YouTube request with cookies should retry without cookies."""
    text = str(exc).lower()
    if is_age_restricted_error(exc) or any(
        hard_block in text
        for hard_block in (
            "private video",
            "members-only",
            "join this channel",
            "livestream",
            "live event will begin",
            "premieres in",
            "still in progress",
        )
    ):
        return False
    return any(
        retry_hint in text
        for retry_hint in (
            "not a bot",
            "sign in",
            "http error 403",
            "forbidden",
            "cookies",
            "requested format is not available",
        )
    )


def run_ydl_with_cookie_fallback(
    opts: Dict[str, Any],
    runner: Callable[[Dict[str, Any]], T],
) -> T:
    """Run a yt-dlp operation and retry once without cookiefile on stale-cookie failures."""
    try:
        return runner(opts)
    except Exception as exc:
        if not opts.get("cookiefile") or not is_cookie_retryable_youtube_error(exc):
            raise
        print("[youtube/cookies] Request with cookies failed; retrying without cookies...", flush=True)
        fallback_opts = dict(opts)
        fallback_opts.pop("cookiefile", None)
        return runner(fallback_opts)
