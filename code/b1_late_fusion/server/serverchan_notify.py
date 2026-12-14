"""ServerChan Turbo notifications with a credential-free, persistent retry outbox.

Only an HTTPS response with a successful status AND JSON integer code=0 is
accepted. A timeout can occur after the provider has accepted a message, so
retries provide at-least-once delivery rather than strict exactly-once delivery.
Each producer first publishes a separate durable message, so a busy shared
outbox cannot discard a newly requested notification.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
import uuid
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_CREDENTIAL_FILE = PROJECT / "server" / "secrets" / "serverchan_sendkey.txt"
DEFAULT_STATE_FILE = PROJECT / "outputs" / "b1_queue" / "serverchan_outbox.json"
BACKOFF_SECONDS = (60, 300, 900, 3600)
KEY_PATTERN = re.compile(r"SCT[A-Za-z0-9_-]{8,256}\Z")
EVENT_PATTERN = re.compile(r"[A-Za-z0-9_.:-]{1,200}\Z")


class DeliveryFailure(Exception):
    """A safe diagnostic containing no request URL, credential or provider body."""
    def __init__(self, kind, *, http_status=None, provider_code=None):
        super().__init__(kind)
        self.kind = kind
        self.http_status = http_status
        self.provider_code = provider_code


def _public_failure(kind, *, http_status=None, provider_code=None):
    result = {"kind": kind}
    if isinstance(http_status, int) and not isinstance(http_status, bool):
        result["http_status"] = http_status
    if isinstance(provider_code, int) and not isinstance(provider_code, bool):
        result["provider_code"] = provider_code
    return result


def _sanitize_text(value, key=None):
    text = str(value)
    if key:
        text = text.replace(key, "[REDACTED_SENDKEY]")
    text = re.sub(r"https://sctapi\.ftqq\.com/[^\s]+", "[REDACTED_PROVIDER_URL]", text)
    return re.sub(r"\bSCT[A-Za-z0-9_-]{8,256}\b", "[REDACTED_SENDKEY]", text)


def read_credential(path):
    """Return a supported key or None, without exposing read/format errors."""
    try:
        key = Path(path).read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return None
    return key if KEY_PATTERN.fullmatch(key) else None


def credential_status(path):
    key = read_credential(path)
    return {"configured": key is not None, "key_type": "SCT_Turbo" if key else None}


def send_via_https(key, title, desp):
    """Send once. Never return raw provider responses or include URLs in errors."""
    if not isinstance(key, str) or not KEY_PATTERN.fullmatch(key):
        raise DeliveryFailure("invalid_credential")
    request = Request(
        "https://sctapi.ftqq.com/" + key + ".send",
        data=urlencode({"title": title, "desp": desp}).encode("utf-8"),
        headers={"Content-Type": "application/x-www-form-urlencoded; charset=utf-8", "User-Agent": "OATF-Training-Notifier/1"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=15) as response:
            status = getattr(response, "status", None)
            if status is None:
                status = response.getcode()
            if not isinstance(status, int) or not 200 <= status < 300:
                raise DeliveryFailure("http_error", http_status=status)
            payload = response.read(65537)
            if len(payload) > 65536:
                raise DeliveryFailure("invalid_provider_response", http_status=status)
        try:
            parsed = json.loads(payload.decode("utf-8"))
        except (UnicodeError, ValueError):
            raise DeliveryFailure("invalid_provider_response", http_status=status) from None
        code = parsed.get("code") if isinstance(parsed, dict) else None
        if not isinstance(code, int) or isinstance(code, bool):
            raise DeliveryFailure("invalid_provider_response", http_status=status)
        return {"code": code, "http_status": status}
    except DeliveryFailure:
        raise
    except HTTPError as exc:
        raise DeliveryFailure("http_error", http_status=exc.code) from None
    except (URLError, TimeoutError, OSError):
        raise DeliveryFailure("network_error") from None


@contextmanager
def _state_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    stream = os.fdopen(descriptor, "r+b")
    try:
        if os.name == "nt":
            import msvcrt
            if stream.read(1) == b"":
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            # Use bounded acquisition; another notifier can be waiting for its
            # HTTPS timeout, but must not prevent GPU queue progress forever.
            deadline = time.monotonic() + 20
            while True:
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise DeliveryFailure("outbox_busy") from None
                    time.sleep(0.05)
        else:
            import fcntl
            deadline = time.monotonic() + 20
            while True:
                try:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise DeliveryFailure("outbox_busy") from None
                    time.sleep(0.05)
        yield
    finally:
        stream.close()


def _atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    if os.name != "nt":
        os.chmod(temporary, 0o600)
    os.replace(temporary, path)


class ServerChanNotifier:
    def __init__(self, credential_file=DEFAULT_CREDENTIAL_FILE, state_file=DEFAULT_STATE_FILE, sender=None, clock=None):
        self.credential_file = Path(credential_file)
        self.state_file = Path(state_file)
        self.producer_dir = self.state_file.with_name(self.state_file.name + ".producers")
        self.sender = sender or send_via_https
        self.clock = clock or time.time

    def _read_state(self):
        if not self.state_file.exists():
            return {"schema_version": 1, "provider_cooldown_until": 0.0, "events": {}}
        state = json.loads(self.state_file.read_text(encoding="utf-8"))
        if not isinstance(state, dict) or state.get("schema_version") != 1 or not isinstance(state.get("events"), dict):
            raise DeliveryFailure("invalid_outbox")
        return state

    def _save_state(self, state):
        _atomic_json(self.state_file, state)

    def _stage_producer(self, event_id, title, desp):
        """Publish an immutable, credential-free message without the outbox lock.

        A unique filename per invocation also prevents threads/processes sending
        the same event from overwriting a file another worker is importing.
        The importer deduplicates by event_id, not by this filename.
        """
        self.producer_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        if os.name != "nt":
            os.chmod(self.producer_dir, 0o700)
        key = read_credential(self.credential_file)
        message = {
            "schema_version": 1, "event_id": event_id,
            "title": _sanitize_text(title, key), "desp": _sanitize_text(desp, key),
            "created_at": float(self.clock()),
        }
        name = hashlib.sha256(event_id.encode("utf-8")).hexdigest() + "-" + uuid.uuid4().hex + ".json"
        path = self.producer_dir / name
        _atomic_json(path, message)
        return path

    def _import_producers(self, state):
        """Import under the common lock; commit before removing source files.

        A crash before the commit leaves the producer to retry. A crash after
        the commit leaves an existing event, which is deduplicated on restart.
        Files published after this directory snapshot remain for the next poll.
        """
        if not self.producer_dir.is_dir():
            return 0
        imported = []
        changed = False
        invalid = 0
        key = read_credential(self.credential_file)
        for path in sorted(self.producer_dir.glob("*.json")):
            try:
                message = json.loads(path.read_text(encoding="utf-8"))
                event_id = message.get("event_id") if isinstance(message, dict) else None
                created = message.get("created_at") if isinstance(message, dict) else None
                if (message.get("schema_version") != 1
                        or not isinstance(event_id, str) or not EVENT_PATTERN.fullmatch(event_id)
                        or _sanitize_text(event_id) != event_id
                        or not isinstance(message.get("title"), str) or not isinstance(message.get("desp"), str)
                        or isinstance(created, bool) or not isinstance(created, (int, float)) or not math.isfinite(created)):
                    invalid += 1
                    continue
            except (OSError, UnicodeError, ValueError, AttributeError, OverflowError):
                # Do not let an unrelated damaged producer suppress good events.
                # Keep the damaged file for inspection, without printing its body.
                invalid += 1
                continue
            if event_id not in state["events"]:
                state["events"][event_id] = {
                    "title": _sanitize_text(message["title"], key), "desp": _sanitize_text(message["desp"], key),
                    "stage": "pending", "attempts": 0, "created_at": float(created),
                    "updated_at": float(self.clock()), "next_retry_at": 0.0,
                }
                changed = True
            imported.append(path)
        if changed:
            # If this write fails, no producer has been removed.
            self._save_state(state)
        for path in imported:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass  # Already committed; leftover source is harmless on retry.
        return invalid

    def _attempt(self, state, event_id, *, force=False):
        event = state["events"][event_id]
        if event["stage"] == "sent":
            return {"status": "already_sent", "event_id": event_id, "attempts": event["attempts"]}
        now = float(self.clock())
        key = read_credential(self.credential_file)
        if key is None:
            event.update(stage="not_configured", updated_at=now)
            self._save_state(state)
            return {"status": "not_configured", "event_id": event_id, "attempts": event["attempts"]}
        due = max(float(event.get("next_retry_at") or 0), float(state.get("provider_cooldown_until") or 0))
        if not force and now < due:
            return {"status": "pending", "event_id": event_id, "attempts": event["attempts"], "next_retry_at": due}
        event["title"] = _sanitize_text(event["title"], key)
        event["desp"] = _sanitize_text(event["desp"], key)
        event["attempts"] += 1
        delay = BACKOFF_SECONDS[min(event["attempts"] - 1, len(BACKOFF_SECONDS) - 1)]
        # Persist before networking. A killed process will not hammer the
        # provider immediately on restart; a timeout can still cause a duplicate.
        event.update(stage="pending", updated_at=now, last_attempt_at=now, next_retry_at=now + delay)
        self._save_state(state)
        error = None
        try:
            response = self.sender(key, event["title"], event["desp"])
            code = response.get("code") if isinstance(response, dict) else None
            status = response.get("http_status", 200) if isinstance(response, dict) else None
            if isinstance(code, int) and not isinstance(code, bool) and code == 0 and isinstance(status, int) and 200 <= status < 300:
                event.update(stage="sent", accepted_at=float(self.clock()), updated_at=float(self.clock()), next_retry_at=None)
                event.pop("last_error", None)
                self._save_state(state)
                return {"status": "sent", "event_id": event_id, "attempts": event["attempts"], "accepted_by_provider": True}
            error = _public_failure("provider_rejected", http_status=status, provider_code=code)
        except DeliveryFailure as exc:
            error = _public_failure(exc.kind, http_status=exc.http_status, provider_code=exc.provider_code)
        except HTTPError as exc:
            error = _public_failure("http_error", http_status=exc.code)
        except Exception:
            # URLError/TimeoutError messages can contain the full keyed URL.
            # Do not inspect, format, return or persist arbitrary exception text.
            error = _public_failure("network_or_sender_error")
        if error["kind"] in ("provider_rejected", "invalid_provider_response") or error.get("http_status") == 429:
            delay = max(delay, 300)
        now = float(self.clock())
        event.update(stage="pending", updated_at=now, next_retry_at=now + delay, last_error=error)
        state["provider_cooldown_until"] = now + delay
        self._save_state(state)
        return {"status": "pending", "event_id": event_id, "attempts": event["attempts"], "next_retry_at": now + delay, "error": error}

    def notify(self, event_id, title, desp):
        if not isinstance(event_id, str) or not EVENT_PATTERN.fullmatch(event_id) or _sanitize_text(event_id) != event_id:
            return {"status": "pending", "error": {"kind": "invalid_event_id"}}
        if not isinstance(title, str) or not isinstance(desp, str):
            return {"status": "pending", "event_id": event_id, "error": {"kind": "invalid_message"}}
        try:
            self._stage_producer(event_id, title, desp)
        except Exception:
            return {"status": "pending", "event_id": event_id, "error": {"kind": "producer_unavailable"}}
        try:
            with _state_lock(self.state_file.with_suffix(self.state_file.suffix + ".lock")):
                state = self._read_state()
                self._import_producers(state)
                return self._attempt(state, event_id)
        except Exception:
            return {"status": "pending", "event_id": event_id, "durably_queued": True,
                    "error": {"kind": "outbox_unavailable"}}

    def flush_pending(self, force=False):
        results = []
        try:
            with _state_lock(self.state_file.with_suffix(self.state_file.suffix + ".lock")):
                state = self._read_state()
                invalid_producers = self._import_producers(state)
                for event_id, event in state["events"].items():
                    if event["stage"] == "sent":
                        continue
                    result = self._attempt(state, event_id, force=force)
                    results.append(result)
                    if result["status"] == "pending" or len(results) >= 4:
                        break
                count = sum(event["stage"] != "sent" for event in state["events"].values())
                report = {"results": results, "pending_count": count}
                if invalid_producers:
                    report["invalid_producer_files"] = invalid_producers
                return report
        except Exception:
            return {"results": results, "pending_count": None, "error": {"kind": "outbox_unavailable"}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--title", required=True)
    parser.add_argument("--desp-file", type=Path, required=True)
    parser.add_argument("--event-id", required=True)
    parser.add_argument("--credential-file", type=Path, default=DEFAULT_CREDENTIAL_FILE)
    parser.add_argument("--state-file", type=Path, default=DEFAULT_STATE_FILE)
    args = parser.parse_args(argv)
    notifier = ServerChanNotifier(args.credential_file, args.state_file)
    try:
        description = args.desp_file.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        print(json.dumps({"status": "pending", "error": {"kind": "description_file_unreadable"}}))
        return 1
    result = notifier.notify(args.event_id, args.title, description)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["status"] in ("sent", "already_sent") else 1


if __name__ == "__main__":
    raise SystemExit(main())
