"""Server-configured OpenAI-compatible chat endpoints for the Xinference API."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx


@dataclass(frozen=True)
class GatewayModel:
    url: str
    model: str
    api_key: str = field(repr=False)
    provider_name: str | None = None

    def info(self, uid: str) -> dict[str, Any]:
        # Only the display name is public. Keep the endpoint, upstream model
        # and credential out of model listings and descriptions.
        return {
            "model_name": uid,
            "model_type": "LLM",
            "model_engine": "openai_compatible",
            "model_ability": ["chat"],
            "model_kind": "virtual",
            "virtual_model_type": "external",
            **({"provider_name": self.provider_name} if self.provider_name else {}),
        }

    def request(self, payload: dict[str, Any]) -> httpx.Request:
        # Build from scratch, including headers. Client.build_request would
        # merge the connection pool's cookies into a different user's call.
        body = {**payload, "model": self.model}
        body.pop("request_id", None)
        body.pop("_xinference_cache_session", None)
        return httpx.Request(
            "POST",
            self.url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Accept": (
                    "text/event-stream" if body.get("stream") else "application/json"
                ),
                "Accept-Encoding": "identity",
            },
            json=body,
        )


def valid_alias(alias: Any) -> bool:
    return (
        isinstance(alias, str)
        and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,90}", alias) is not None
    )


def valid_api_key(key: Any) -> bool:
    return isinstance(key, str) and re.fullmatch(r"[!-~]{1,8192}", key) is not None


def normalize_base_url(value: Any) -> str:
    error = "Expected HTTPS or loopback base_url without credentials, query or fragment"
    if (
        not isinstance(value, str)
        or len(value) > 2048
        or any(c.isspace() or c in "?#\\" for c in value)
    ):
        raise ValueError(error)
    try:
        url = httpx.URL(value)
    except (httpx.InvalidURL, UnicodeError, ValueError):
        raise ValueError(error) from None
    if (
        not url.host
        or url.userinfo
        or not (
            url.scheme == "https"
            or (url.scheme == "http" and url.host in {"localhost", "127.0.0.1", "::1"})
        )
    ):
        raise ValueError(error)
    return str(url).rstrip("/")


def _unique_keys(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate key in XINFERENCE_GATEWAY_CONFIG")
    return result


def load_gateway_models() -> dict[str, GatewayModel]:
    path = os.getenv("XINFERENCE_GATEWAY_CONFIG")
    if not path:
        return {}
    config = json.loads(
        Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique_keys
    )
    if not isinstance(config, dict) or not config:
        raise ValueError("XINFERENCE_GATEWAY_CONFIG must map aliases to providers")
    models = {}
    for alias, entry in config.items():
        if not valid_alias(alias):
            raise ValueError("Invalid gateway model alias")
        if (
            not isinstance(entry, dict)
            or set(entry) - {"provider_name"} != {"base_url", "model", "api_key_env"}
            or not all(
                isinstance(v, str) and v.strip() == v and v for v in entry.values()
            )
        ):
            raise ValueError(f"Expected base_url, model and api_key_env for {alias}")
        provider_name = entry.get("provider_name")
        if provider_name and (
            len(provider_name) > 80 or not provider_name.isprintable()
        ):
            raise ValueError(f"Invalid provider_name for {alias}")
        url = normalize_base_url(entry["base_url"])
        key = os.environ.get(entry["api_key_env"], "")
        if not valid_api_key(key):
            raise ValueError(f"Missing or invalid gateway API key for {alias}")
        models[f"external:{alias}"] = GatewayModel(
            f"{url}/chat/completions", entry["model"], key, provider_name=provider_name
        )
    return models
