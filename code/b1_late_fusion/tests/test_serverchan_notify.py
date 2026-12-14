"""Offline ServerChan contracts: HTTPS encoding, durable retry and secret isolation."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from concurrent.futures import ThreadPoolExecutor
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

import serverchan_notify as notifications
from configure_serverchan import write_credential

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
        self.directory = tempfile.TemporaryDirectory(prefix="oatf_notify_test_")
        self.root = Path(self.directory.name)
        self.credential = self.root / "credential" / "sendkey"
        self.state = self.root / "queue" / "outbox.json"
        self.now = 1000.0

    def tearDown(self):
        self.directory.cleanup()

    def configured(self, sender=None, state=None):
        write_credential(self.credential, FAKE_KEY)
        return notifications.ServerChanNotifier(self.credential, state or self.state,
                                               sender=sender, clock=lambda: self.now)

    def assert_no_secret(self, *values):
        for value in values:
            self.assertNotIn(FAKE_KEY, json.dumps(value, ensure_ascii=False))
        if self.state.exists():
            self.assertNotIn(FAKE_KEY, self.state.read_text(encoding="utf-8"))

    def test_default_sender_uses_https_post_and_preserves_chinese_title_and_markdown(self):
        requests = []

        def fake_urlopen(request, timeout=None, **kwargs):
            requests.append(request)
            self.assertTrue(request.full_url.startswith("https://sctapi.ftqq.com/"))
            self.assertTrue(request.full_url.endswith(f"/{FAKE_KEY}.send"))
            self.assertEqual(request.get_method(), "POST")
            fields = parse_qs(request.data.decode("utf-8"))
            self.assertEqual(fields["title"], ["第二折训练完成"])
            self.assertEqual(fields["desp"], ["**验证成功**\n测试mIoU：65.2%"])
            self.assertIsNotNone(timeout)
            self.assertGreater(timeout, 0)
            self.assertLessEqual(timeout, 60)
            return FakeResponse({"code": 0, "data": {"errno": 0}})

        notifier = self.configured()
        with patch.object(notifications, "urlopen", side_effect=fake_urlopen):
            result = notifier.notify("run.fold2.complete", "第二折训练完成", "**验证成功**\n测试mIoU：65.2%")
        self.assertEqual(result["status"], "sent")
        self.assertEqual(len(requests), 1)
        self.assert_no_secret(result)

    def test_success_is_durable_and_restarting_does_not_duplicate_an_event(self):
        calls = []
        sender = lambda key, title, desp: calls.append((title, desp)) or {"code": 0}
        notifier = self.configured(sender)
        self.assertEqual(notifier.notify("fold2-complete", "done", "original")["status"], "sent")
        restarted = notifications.ServerChanNotifier(self.credential, self.state, sender=sender, clock=lambda: self.now)
        result = restarted.notify("fold2-complete", "changed", "must not resend")
        self.assertEqual(result["status"], "already_sent")
        restarted.flush_pending(force=True)
        self.assertEqual(calls, [("done", "original")])
        self.assert_no_secret(result)

    def test_network_failure_is_deferred_with_backoff_and_does_not_leak_raw_errors(self):
        calls = []

        def failing(key, title, desp):
            calls.append(title)
            raise URLError(f"provider failed for secret {key} at https://sctapi.ftqq.com/{key}.send")

        notifier = self.configured(failing)
        console = io.StringIO()
        with redirect_stdout(console), redirect_stderr(console):
            result = notifier.notify("fold4-complete", "第四折", "done")
            due = notifier.flush_pending()
        self.assertEqual(result["status"], "pending")
        self.assertEqual(len(calls), 1, "Do not repeatedly hit the provider during backoff")
        event = json.loads(self.state.read_text(encoding="utf-8"))["events"]["fold4-complete"]
        self.assertGreater(event["next_retry_at"], self.now)
        self.assert_no_secret(result, due, console.getvalue())
        self.assertNotIn("https://sctapi.ftqq.com/", self.state.read_text(encoding="utf-8"))

    def test_failed_event_can_be_retried_once_and_success_is_then_deduplicated(self):
        calls = []

        def sender(key, title, desp):
            calls.append(title)
            if len(calls) == 1:
                raise TimeoutError("offline")
            return {"code": 0}

        notifier = self.configured(sender)
        self.assertEqual(notifier.notify("fold5-complete", "第五折", "done")["status"], "pending")
        result = notifier.flush_pending(force=True)
        self.assertTrue(any(r["status"] == "sent" for r in result["results"]))
        notifier.flush_pending(force=True)
        self.assertEqual(notifier.notify("fold5-complete", "第五折", "done")["status"], "already_sent")
        self.assertEqual(len(calls), 2)
        self.assert_no_secret(result)

    def test_missing_key_keeps_event_until_credentials_are_added(self):
        calls = []
        sender = lambda key, title, desp: calls.append(title) or {"code": 0}
        notifier = notifications.ServerChanNotifier(self.credential, self.state, sender=sender, clock=lambda: self.now)
        result = notifier.notify("run-failed", "训练中断", "OOM")
        self.assertIn(result["status"], ("not_configured", "pending"))
        self.assertEqual(calls, [])
        self.assertTrue(self.state.exists())
        write_credential(self.credential, FAKE_KEY)
        result = notifier.flush_pending(force=True)
        self.assertTrue(any(r["status"] == "sent" for r in result["results"]))
        self.assertEqual(calls, ["训练中断"])
        self.assert_no_secret(result)

    def test_http_failure_provider_rejection_and_timeout_all_remain_pending(self):
        cases = [
            ("http", FakeResponse({"code": 0}, status=503)),
            ("provider", FakeResponse({"code": 40001, "message": f"bad credential {FAKE_KEY}"})),
            ("boolean_code", FakeResponse({"code": False})),
            ("timeout", TimeoutError(f"timed out with {FAKE_KEY}")),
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

    def test_lock_failure_keeps_sanitized_producer_for_a_restarted_worker(self):
        calls = []
        sender = lambda key, title, desp: calls.append((title, desp)) or {"code": 0}
        notifier = self.configured(sender)
        with patch.object(notifications, "_state_lock", side_effect=notifications.DeliveryFailure("outbox_busy")):
            result = notifier.notify("fold2-complete", f"done {FAKE_KEY}",
                                     f"https://sctapi.ftqq.com/{FAKE_KEY}.send\ncomplete")
        self.assertEqual(result["status"], "pending")
        self.assertTrue(result["durably_queued"])
        self.assertFalse(self.state.exists(), "This failure happened before the public outbox existed")
        producers = list(notifier.producer_dir.glob("*.json"))
        self.assertEqual(len(producers), 1)
        payload = producers[0].read_text(encoding="utf-8")
        self.assertNotIn(FAKE_KEY, payload)
        self.assertNotIn("https://sctapi.ftqq.com/", payload)
        restarted = notifications.ServerChanNotifier(self.credential, self.state, sender=sender, clock=lambda: self.now)
        flushed = restarted.flush_pending(force=True)
        self.assertTrue(any(r["status"] == "sent" for r in flushed["results"]))
        self.assertEqual(len(calls), 1)
        self.assertEqual(list(notifier.producer_dir.glob("*.json")), [])
        self.assertEqual(restarted.notify("fold2-complete", "changed", "no duplicate")["status"], "already_sent")
        self.assertEqual(len(calls), 1)
        self.assert_no_secret(result, flushed, calls)

    def test_initial_outbox_commit_failure_does_not_remove_the_producer(self):
        calls = []
        sender = lambda key, title, desp: calls.append(title) or {"code": 0}
        notifier = self.configured(sender)
        with patch.object(notifier, "_save_state", side_effect=OSError(f"temporary write failure {FAKE_KEY}")):
            result = notifier.notify("fold4-complete", "fourth", "done")
        self.assertEqual(result["status"], "pending")
        self.assertTrue(result["durably_queued"])
        self.assertEqual(len(list(notifier.producer_dir.glob("*.json"))), 1)
        self.assertEqual(calls, [])
        restarted = notifications.ServerChanNotifier(self.credential, self.state, sender=sender, clock=lambda: self.now)
        flushed = restarted.flush_pending(force=True)
        self.assertTrue(any(r["status"] == "sent" for r in flushed["results"]))
        self.assertEqual(calls, ["fourth"])
        self.assertEqual(list(notifier.producer_dir.glob("*.json")), [])
        self.assert_no_secret(result, flushed)

    def test_competing_producers_have_unique_atomic_files_and_deduplicate_event_ids(self):
        calls = []
        sender = lambda key, title, desp: calls.append(title) or {"code": 0}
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
        self.assertTrue(all(r["status"] == "pending" and r["durably_queued"] for r in results))
        files = list(notifier.producer_dir.glob("*.json"))
        self.assertEqual(len(files), 3)
        self.assertEqual(len({f.name for f in files}), 3)
        for path in files:
            self.assertIsInstance(json.loads(path.read_text(encoding="utf-8")), dict)
        flushed = notifier.flush_pending(force=True)
        self.assertCountEqual(calls, ["second", "fourth"])
        self.assertEqual(len(flushed["results"]), 2)
        self.assertEqual(list(notifier.producer_dir.glob("*.json")), [])
        self.assert_no_secret(results, flushed)

    def test_producer_published_during_import_is_left_for_the_next_flush(self):
        calls = []
        sender = lambda key, title, desp: calls.append(title) or {"code": 0}
        notifier = self.configured(sender)
        original_save = notifier._save_state
        published = False

        def publish_during_commit(state):
            nonlocal published
            if not published:
                published = True
                # Simulate another producer after the importer's directory
                # snapshot. This path never takes the shared outbox lock.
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

    def test_a_committed_producer_left_after_crash_cannot_resend_a_sent_event(self):
        calls = []
        sender = lambda key, title, desp: calls.append(title) or {"code": 0}
        notifier = self.configured(sender)
        self.assertEqual(notifier.notify("fold5-complete", "fifth", "done")["status"], "sent")
        # A stale immutable source can remain if the process dies after the
        # outbox commit but before cleanup. Its event is already durable/sent.
        notifier._stage_producer("fold5-complete", "changed", "must not resend")
        restarted = notifications.ServerChanNotifier(self.credential, self.state, sender=sender, clock=lambda: self.now)
        restarted.flush_pending(force=True)
        self.assertEqual(calls, ["fifth"])
        self.assertEqual(list(notifier.producer_dir.glob("*.json")), [])

    @unittest.skipUnless(os.name == "posix", "POSIX owner-only permission semantics")
    def test_credentials_are_owner_only_on_posix(self):
        write_credential(self.credential, FAKE_KEY)
        self.assertEqual(stat.S_IMODE(self.credential.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(self.credential.parent.stat().st_mode), 0o700)


if __name__ == "__main__":
    unittest.main(verbosity=2)
