"""Offline ServerChan contracts: durable retry, deduplication and key isolation."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import URLError
from urllib.parse import parse_qs

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "server"))
import configure_serverchan as configure
import serverchan_notify as notifications

# Synthetic credential for format/log-redaction tests only; never a real SendKey.
FAKE_KEY = "SCT" + "x" * 32


class FakeResponse:
    def __init__(self, payload, status=200):
        self.payload = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.status = status

    def read(self, amount=None):
        return self.payload if amount is None else self.payload[:amount]

    def getcode(self):
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class ServerChanOfflineTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="oatf_b2_m1_notify_test_")
        self.root = Path(self.directory.name)
        self.credential = self.root / "credential" / "sendkey"
        self.state = self.root / "results" / "queue" / "b2" / "notification_outbox.json"
        self.now = 1000.0

    def tearDown(self):
        self.directory.cleanup()

    def configured(self, sender=None, state=None):
        configure.write_credential(self.credential, FAKE_KEY)
        return notifications.ServerChanNotifier(
            self.credential, state or self.state, sender=sender, clock=lambda: self.now,
        )

    def assert_no_secret(self, *values):
        for value in values:
            self.assertNotIn(FAKE_KEY, json.dumps(value, ensure_ascii=False))
        if self.state.exists():
            self.assertNotIn(FAKE_KEY, self.state.read_text(encoding="utf-8"))

    def test_default_sender_uses_https_post_and_preserves_chinese_and_markdown(self):
        requests = []

        def fake_urlopen(request, timeout=None, **kwargs):
            requests.append(request)
            self.assertTrue(request.full_url.startswith("https://sctapi.ftqq.com/"))
            self.assertTrue(request.full_url.endswith(f"/{FAKE_KEY}.send"))
            self.assertEqual(request.get_method(), "POST")
            fields = parse_qs(request.data.decode("utf-8"))
            self.assertEqual(fields["title"], ["B2第二折训练完成"])
            self.assertEqual(fields["desp"], ["**验证成功**\n测试mIoU：65.2%"])
            self.assertGreater(timeout, 0)
            self.assertLessEqual(timeout, 60)
            return FakeResponse({"code": 0, "data": {"errno": 0}})

        notifier = self.configured()
        with patch.object(notifications, "urlopen", side_effect=fake_urlopen):
            result = notifier.notify("run.fold2.complete", "B2第二折训练完成", "**验证成功**\n测试mIoU：65.2%")
        self.assertEqual(result["status"], "sent")
        self.assertEqual(len(requests), 1)
        self.assert_no_secret(result)

    def test_success_is_durable_and_restart_does_not_duplicate_event(self):
        calls = []

        def sender(key, title, desp):
            calls.append((title, desp))
            return {"code": 0}

        notifier = self.configured(sender)
        self.assertEqual(notifier.notify("fold2-complete", "done", "original")["status"], "sent")
        restarted = notifications.ServerChanNotifier(self.credential, self.state, sender=sender, clock=lambda: self.now)
        result = restarted.notify("fold2-complete", "changed", "must not resend")
        self.assertEqual(result["status"], "already_sent")
        restarted.flush_pending(force=True)
        self.assertEqual(calls, [("done", "original")])
        self.assert_no_secret(result)

    def test_network_failure_is_deferred_with_backoff_without_raw_error_leak(self):
        calls = []

        def failing(key, title, desp):
            calls.append(title)
            raise URLError(f"provider failed for {key} at https://sctapi.ftqq.com/{key}.send")

        notifier = self.configured(failing)
        console = io.StringIO()
        with redirect_stdout(console), redirect_stderr(console):
            result = notifier.notify("fold4-complete", "第四折", "done")
            due = notifier.flush_pending()
        self.assertEqual(result["status"], "pending")
        self.assertEqual(len(calls), 1)
        event = json.loads(self.state.read_text(encoding="utf-8"))["events"]["fold4-complete"]
        self.assertGreater(event["next_retry_at"], self.now)
        self.assert_no_secret(result, due, console.getvalue())
        self.assertNotIn("https://sctapi.ftqq.com/", self.state.read_text(encoding="utf-8"))

    def test_failed_event_retries_at_least_once_then_success_is_deduplicated(self):
        calls = []

        def sender(key, title, desp):
            calls.append(title)
            if len(calls) == 1:
                raise TimeoutError("offline")
            return {"code": 0}

        notifier = self.configured(sender)
        self.assertEqual(notifier.notify("fold5-complete", "第五折", "done")["status"], "pending")
        result = notifier.flush_pending(force=True)
        self.assertTrue(any(item["status"] == "sent" for item in result["results"]))
        notifier.flush_pending(force=True)
        self.assertEqual(notifier.notify("fold5-complete", "第五折", "done")["status"], "already_sent")
        self.assertEqual(len(calls), 2)
        self.assert_no_secret(result)

    def test_missing_key_keeps_event_until_credentials_are_added(self):
        calls = []

        def sender(key, title, desp):
            calls.append(title)
            return {"code": 0}

        notifier = notifications.ServerChanNotifier(self.credential, self.state, sender=sender, clock=lambda: self.now)
        result = notifier.notify("run-failed", "训练中断", "OOM")
        self.assertEqual(result["status"], "not_configured")
        self.assertEqual(calls, [])
        self.assertTrue(self.state.exists())
        configure.write_credential(self.credential, FAKE_KEY)
        result = notifier.flush_pending(force=True)
        self.assertTrue(any(item["status"] == "sent" for item in result["results"]))
        self.assertEqual(calls, ["训练中断"])
        self.assert_no_secret(result)

    def test_http_failure_provider_rejection_and_timeout_remain_pending(self):
        cases = [
            ("http", FakeResponse({"code": 0}, status=503)),
            ("provider", FakeResponse({"code": 40001, "message": "provider detail must not persist"})),
            ("boolean_code", FakeResponse({"code": False})),
            ("timeout", TimeoutError("offline timeout")),
        ]
        for name, response in cases:
            with self.subTest(case=name):
                path = self.root / name / "outbox.json"
                notifier = self.configured(state=path)
                kwargs = {"side_effect": response} if isinstance(response, BaseException) else {"return_value": response}
                with patch.object(notifications, "urlopen", **kwargs):
                    result = notifier.notify(f"{name}-event", "event", "body")
                self.assertEqual(result["status"], "pending")
                self.assertNotIn(FAKE_KEY, path.read_text(encoding="utf-8"))
                self.assert_no_secret(result)

    def test_lock_failure_keeps_sanitized_producer_for_restarted_worker(self):
        calls = []

        def sender(key, title, desp):
            calls.append((title, desp))
            return {"code": 0}

        notifier = self.configured(sender)
        with patch.object(notifications, "_state_lock", side_effect=notifications.DeliveryFailure("outbox_busy")):
            result = notifier.notify("fold2-complete", f"done {FAKE_KEY}",
                                     f"https://sctapi.ftqq.com/{FAKE_KEY}.send\ncomplete")
        self.assertEqual(result["status"], "pending")
        self.assertTrue(result["durably_queued"])
        self.assertFalse(self.state.exists())
        producers = list(notifier.producer_dir.glob("*.json"))
        self.assertEqual(len(producers), 1)
        payload = producers[0].read_text(encoding="utf-8")
        self.assertNotIn(FAKE_KEY, payload)
        self.assertNotIn("https://sctapi.ftqq.com/", payload)
        restarted = notifications.ServerChanNotifier(self.credential, self.state, sender=sender, clock=lambda: self.now)
        flushed = restarted.flush_pending(force=True)
        self.assertTrue(any(item["status"] == "sent" for item in flushed["results"]))
        self.assertEqual(len(calls), 1)
        self.assertEqual(list(notifier.producer_dir.glob("*.json")), [])
        self.assertEqual(restarted.notify("fold2-complete", "changed", "no duplicate")["status"], "already_sent")
        self.assertEqual(len(calls), 1)
        self.assert_no_secret(result, flushed, calls)

    def test_initial_outbox_commit_failure_does_not_remove_producer(self):
        calls = []

        def sender(key, title, desp):
            calls.append(title)
            return {"code": 0}

        notifier = self.configured(sender)
        with patch.object(notifier, "_save_state", side_effect=OSError("temporary offline write failure")):
            result = notifier.notify("fold4-complete", "fourth", "done")
        self.assertEqual(result["status"], "pending")
        self.assertTrue(result["durably_queued"])
        self.assertEqual(len(list(notifier.producer_dir.glob("*.json"))), 1)
        self.assertEqual(calls, [])
        restarted = notifications.ServerChanNotifier(self.credential, self.state, sender=sender, clock=lambda: self.now)
        flushed = restarted.flush_pending(force=True)
        self.assertTrue(any(item["status"] == "sent" for item in flushed["results"]))
        self.assertEqual(calls, ["fourth"])
        self.assertEqual(list(notifier.producer_dir.glob("*.json")), [])
        self.assert_no_secret(result, flushed)

    def test_competing_producers_are_unique_and_event_ids_deduplicate(self):
        calls = []

        def sender(key, title, desp):
            calls.append(title)
            return {"code": 0}

        notifier = self.configured(sender)

        def produce(item):
            event_id, title = item
            producer = notifications.ServerChanNotifier(self.credential, self.state, sender=sender, clock=lambda: self.now)
            return producer.notify(event_id, title, "done")

        with patch.object(notifications, "_state_lock", side_effect=notifications.DeliveryFailure("outbox_busy")):
            with ThreadPoolExecutor(max_workers=3) as executor:
                results = list(executor.map(produce, [("fold2-complete", "second"),
                                                      ("fold2-complete", "second"),
                                                      ("fold4-complete", "fourth")]))
        self.assertTrue(all(item["status"] == "pending" and item["durably_queued"] for item in results))
        files = list(notifier.producer_dir.glob("*.json"))
        self.assertEqual(len(files), 3)
        self.assertEqual(len({path.name for path in files}), 3)
        flushed = notifier.flush_pending(force=True)
        self.assertCountEqual(calls, ["second", "fourth"])
        self.assertEqual(len(flushed["results"]), 2)
        self.assertEqual(list(notifier.producer_dir.glob("*.json")), [])
        self.assert_no_secret(results, flushed)

    def test_producer_published_during_import_waits_for_next_flush(self):
        calls = []

        def sender(key, title, desp):
            calls.append(title)
            return {"code": 0}

        notifier = self.configured(sender)
        original_save = notifier._save_state
        published = False

        def publish_during_commit(state):
            nonlocal published
            if not published:
                published = True
                notifier._stage_producer("fold4-complete", "fourth", "done")
            original_save(state)

        with patch.object(notifier, "_save_state", side_effect=publish_during_commit):
            self.assertEqual(notifier.notify("fold2-complete", "second", "done")["status"], "sent")
        remaining = list(notifier.producer_dir.glob("*.json"))
        self.assertEqual(len(remaining), 1)
        self.assertEqual(json.loads(remaining[0].read_text(encoding="utf-8"))["event_id"], "fold4-complete")
        notifier.flush_pending(force=True)
        self.assertEqual(calls, ["second", "fourth"])
        self.assertEqual(list(notifier.producer_dir.glob("*.json")), [])

    def test_committed_producer_left_after_crash_cannot_resend_sent_event(self):
        calls = []

        def sender(key, title, desp):
            calls.append(title)
            return {"code": 0}

        notifier = self.configured(sender)
        self.assertEqual(notifier.notify("fold5-complete", "fifth", "done")["status"], "sent")
        notifier._stage_producer("fold5-complete", "changed", "must not resend")
        restarted = notifications.ServerChanNotifier(self.credential, self.state, sender=sender, clock=lambda: self.now)
        restarted.flush_pending(force=True)
        self.assertEqual(calls, ["fifth"])
        self.assertEqual(list(notifier.producer_dir.glob("*.json")), [])

    def test_connection_test_uses_the_explicit_selected_queue_outbox(self):
        calls = []

        def sender(key, title, desp):
            calls.append((title, desp))
            return {"code": 0}

        notifier = self.configured(sender)
        output = io.StringIO()
        with patch.object(configure, "ServerChanNotifier", return_value=notifier) as factory:
            with redirect_stdout(output):
                code = configure.main(["--credential-file", str(self.credential),
                                       "--state-file", str(self.state), "--test"])
        self.assertEqual(code, 0)
        factory.assert_called_once_with(self.credential, self.state)
        payload = json.loads(self.state.read_text(encoding="utf-8"))
        self.assertIn("oatf_b2_m1_serverchan_connection_test_v1", payload["events"])
        self.assertEqual(len(calls), 1)
        self.assert_no_secret(json.loads(output.getvalue()), calls)

    def test_connection_test_requires_queue_state_file(self):
        output = io.StringIO()
        with patch.object(configure, "ServerChanNotifier") as factory:
            with redirect_stdout(output):
                code = configure.main(["--credential-file", str(self.credential), "--test"])
        self.assertEqual(code, 2)
        factory.assert_not_called()
        self.assertIn("queue_state_file_required", output.getvalue())

    @unittest.skipUnless(os.name == "posix", "POSIX owner-only permission semantics")
    def test_credentials_are_owner_only_on_posix(self):
        configure.write_credential(self.credential, FAKE_KEY)
        self.assertEqual(stat.S_IMODE(self.credential.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(self.credential.parent.stat().st_mode), 0o700)


if __name__ == "__main__":
    unittest.main(verbosity=2)
