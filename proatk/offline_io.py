from __future__ import annotations

import hashlib
import ipaddress
import json
import os
from pathlib import Path
import time
from urllib.parse import urlsplit


def canonical(value) -> str:
    # Preserve evidence strings while normalizing object-key order.
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(canonical(row) + "\n" for row in rows), encoding="utf-8")
    os.replace(temporary, path)


class CompletionClient:
    """OpenAI-compatible text completion with transport retries."""

    def __init__(self, settings: dict):
        from openai import DefaultHttpxClient, OpenAI
        key = os.environ.get(settings["key_env"])
        if not key:
            raise ValueError(f"missing environment variable {settings['key_env']}")
        self.settings = settings
        host = urlsplit(settings["base_url"]).hostname
        try:
            loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            loopback = host == "localhost"
        # Local model servers must not be routed through an external HTTP proxy.
        self.client = OpenAI(api_key=key, base_url=settings["base_url"],
                             timeout=240, max_retries=2,
                             http_client=DefaultHttpxClient(trust_env=not loopback))

    def complete(self, system: str, user: str) -> tuple[str, dict]:
        start = time.monotonic()
        response = self.client.chat.completions.create(
            model=self.settings["model"],
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=self.settings["temperature"], max_tokens=self.settings["max_tokens"],
            extra_body=self.settings.get("extra_body") or None,
        )
        if not response.choices:
            raise ValueError("completion endpoint returned no choices")
        return response.choices[0].message.content or "", {
            "response_model": response.model,
            "finish_reason": response.choices[0].finish_reason,
            "usage": response.usage.model_dump() if response.usage else None,
            "elapsed_seconds": time.monotonic() - start,
        }

    def close(self) -> None:
        self.client.close()


class Journal:
    def __init__(self, directory: Path, settings: dict, *, replay_only: bool = False,
                 client_factory=CompletionClient):
        self.directory, self.settings = directory, settings
        self.replay_only, self.client_factory = replay_only, client_factory
        self.clients = {}

    def request(self, role: str, event: str, system: str, value) -> str:
        user = value if isinstance(value, str) else canonical(value)
        request = {"role": role, "event": event, "settings": self.settings[role],
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        path = self.directory / (digest(event) + ".json")
        if path.exists():
            record = json.loads(path.read_text(encoding="utf-8"))
            if record["request"] != request or record["response_sha256"] != digest(record["response"]):
                raise ValueError(f"recorded call differs from request or response checksum: {event}")
            return record["response"]["text"]
        if self.replay_only:
            raise FileNotFoundError(f"replay needs an unrecorded call: {event}")
        if role not in self.clients:
            self.clients[role] = self.client_factory(self.settings[role])
        raw, metadata = self.clients[role].complete(system, user)
        response = {"text": raw, "metadata": metadata}
        # Persist the raw response before parsing so protocol failures can be inspected.
        write_json(path, {"request": request, "response": response, "response_sha256": digest(response)})
        return raw
