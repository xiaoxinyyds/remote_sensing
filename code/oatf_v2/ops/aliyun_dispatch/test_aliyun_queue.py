"""Test the overlay in temporary fixture directories without GPU or network."""

import errno
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

import queue_aliyun as queue


DIRECTORY = Path(__file__).resolve().parent
STOCK = DIRECTORY.parent / "oatf_maestro_lr_fix_20261130" / "repro_new" / "queue_earlystop.py"
MODEL = "utae_segmask"


def job(fold):
    return {"id": f"{MODEL}-f{fold}", "model": MODEL, "fold": fold, "status": "queued"}


def full_result(fold):
    return {"model": MODEL, "formal_result": True, "experiment_fold": fold,
            "scenarios": {"none": {"complete_coverage": True}}}


class QueueDelegationTest(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory(prefix="queue-fixture-", dir=DIRECTORY)
        self.addCleanup(self.work.cleanup)
        self.root = Path(self.work.name).resolve()
        self.shared = self.root / "shared"
        self.mirror = self.shared / "west_b"
        self.jobs = [job(fold) for fold in range(1, 5)]
        self.assignments = {self.jobs[fold - 1]["id"]: queue.OWNER for fold in (2, 3)}
        queue.save(self.shared / "aliyun_dispatch.json", self.assignments)
        queue.save(self.shared / "adapters" / f"{MODEL}.json", {"status": "ready"})
        queue.save(self.shared / "completed_fold_1" / MODEL, {"id": job(1)["id"]})

    def receipt(self, fold, payload):
        queue.save(self.shared / "aliyun_a10_receipts" / f"{job(fold)['id']}.json", payload)

    def test_order_is_preserved_and_release_requeues_unstarted(self):
        self.jobs[0]["status"] = "complete"
        queue.reconcile(self.jobs, self.assignments, self.shared)
        self.assertEqual([item["status"] for item in self.jobs], ["complete", "delegated", "delegated", "queued"])
        self.assertIs(queue.next_job(self.jobs, self.shared), self.jobs[3])
        assignments = {job(2)["id"]: queue.OWNER}
        queue.reconcile(self.jobs, assignments, self.shared)
        self.assertIs(queue.next_job(self.jobs, self.shared), self.jobs[2])
        self.assertNotIn("owner", self.jobs[2])

    def test_only_matching_formal_receipt_counts_as_complete(self):
        self.receipt(2, {**full_result(3), "id": job(2)["id"]})
        self.receipt(3, {**full_result(3), "scenarios": {"none": {"complete_coverage": False}}})
        queue.reconcile(self.jobs, self.assignments, self.shared)
        self.assertEqual([item["status"] for item in self.jobs[1:3]], ["delegated", "delegated"])
        self.receipt(2, full_result(2))
        queue.reconcile(self.jobs, self.assignments, self.shared)
        self.assertEqual(self.jobs[1]["status"], "complete")
        queue.reconcile(self.jobs, {}, self.shared)
        self.assertEqual(self.jobs[1]["status"], "complete")

    def test_publish_refreshes_pending_assignments_and_protects_current(self):
        current = self.jobs[1]
        current["status"] = "running"
        queue.publish(self.root, self.mirror, self.jobs, "running", current)
        output = queue.read(self.mirror / "queue_state.json")
        self.assertEqual(output["dispatch_conflict"], current["id"])
        self.assertEqual(output["current"]["status"], "running")
        self.assertEqual(output["jobs"][2]["status"], "delegated")
        queue.save(self.shared / "aliyun_dispatch.json", {})
        queue.publish(self.root, self.mirror, self.jobs, "running", current)
        output = queue.read(self.mirror / "queue_state.json")
        self.assertNotIn("dispatch_conflict", output)
        self.assertEqual(output["jobs"][2]["status"], "queued")

    @unittest.skipUnless(STOCK.is_file() and sys.platform == "linux", "Linux fixture and pidfd required")
    def test_stock_handoff_keeps_active_trainer_alive_until_it_finishes(self):
        self.run_stock_handoff()

    @unittest.skipUnless(STOCK.is_file() and sys.platform == "linux", "Linux fixture and pidfd required")
    def test_stock_handoff_with_legacy_python_pidfd_syscall(self):
        self.run_stock_handoff(force_fallback=True)

    def run_stock_handoff(self, force_fallback=False):
        root = self.root
        shared = self.shared
        data = root / "data"
        data.mkdir()
        project = root / "project_earlystop"
        project.mkdir()
        (root / "project").mkdir()
        (project / "train_v2.py").write_text(
            "import json, os, sys, time\n"
            "from pathlib import Path\n"
            "run = Path(sys.argv[sys.argv.index('--run-dir')+1])\n"
            "fold = int(sys.argv[sys.argv.index('--fold')+1])\n"
            "(run / 'worker_pid').write_text(str(os.getpid()))\n"
            "deadline = time.monotonic() + 30\n"
            "while fold == 1 and not (run / 'finish').exists():\n"
            "    if time.monotonic() >= deadline:\n"
            "        raise TimeoutError('Fake trainer was not released')\n"
            "    time.sleep(0.1)\n"
            "payload = {'formal_result': True, 'experiment_fold': fold, "
            "'scenarios': {'none': {'complete_coverage': True}}}\n"
            "(run / 'test_results.json').write_text(json.dumps(payload))\n",
            encoding="ascii",
        )
        for path in (STOCK, DIRECTORY / "queue_aliyun.py", DIRECTORY / "rollout_aliyun_queue.py"):
            shutil.copyfile(path, root / ("queue_earlystop.py" if path == STOCK else path.name))
        rows = [job(fold) for fold in (1, 2, 4)]
        queue.save(shared / "queue_plan.json", {"west_b": rows})
        queue.save(shared / "aliyun_dispatch.json", {job(2)["id"]: queue.OWNER})
        argv = ["--root", str(root), "--shared", str(shared), "--host", "west_b", "--data-root", str(data)]
        old = subprocess.Popen([sys.executable, "-B", "-u", str(root / "queue_earlystop.py"), *argv],
                               cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        new_pid = None
        active_worker = None
        try:
            first = queue.result_path(root, job(1))
            worker_path = first / "worker_pid"
            self.wait_for(lambda: worker_path.exists() and worker_path.stat().st_size > 0)
            active_worker = int(worker_path.read_text())
            ticks = queue.process_stat(active_worker)[2]
            command = [sys.executable, "-B", "-u"]
            if force_fallback:
                command += ["-c", "import os, runpy, signal, sys\n"
                            "for module, name in ((os,'pidfd_open'),(signal,'pidfd_send_signal')):\n"
                            "    if hasattr(module,name): delattr(module,name)\n"
                            "sys.argv = sys.argv[1:]\n"
                            "runpy.run_path(sys.argv[0], run_name='__main__')\n"]
            reply = subprocess.run(
                [*command, str(root / "rollout_aliyun_queue.py"), *argv],
                cwd=root, capture_output=True, text=True, timeout=25,
            )
            self.assertEqual(reply.returncode, 0, reply.stderr)
            receipt = json.loads(reply.stdout)
            new_pid = receipt["new_pid"]
            self.assertEqual(receipt["delegated"], [job(2)["id"]])
            self.assertEqual(receipt["adopted_trainer"],
                             {"pid": active_worker, "start_ticks": ticks, "job_id": job(1)["id"]})
            self.assertEqual(old.wait(timeout=5), -signal.SIGKILL)
            stat = queue.process_stat(active_worker)
            self.assertEqual(stat[2], ticks)
            self.assertNotEqual(stat[1], old.pid)
            self.assertEqual((first / "worker_pid").read_text(), str(active_worker))
            (first / "finish").touch()
            self.wait_for(lambda: (queue.result_path(root, job(4)) / "test_results.json").exists(), timeout=20)
            self.assertFalse(queue.result_path(root, job(2)).exists())
            self.receipt(2, full_result(2))
            self.wait_for(lambda: queue.read(root / "queue_state.json", {}).get("status") == "complete", timeout=20)
            self.assertFalse((root / queue.ADOPTION_FILE).exists())
        finally:
            if old.poll() is None:
                old.kill()
                old.wait(timeout=5)
            for pid in (active_worker, new_pid):
                if pid:
                    try:
                        os.kill(pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass

    def wait_for(self, predicate, timeout=8):
        deadline = time.monotonic() + timeout
        while True:
            try:
                if predicate():
                    return
            except OSError as exc:
                # WSL DrvFS readers can observe ENODATA while a path is atomically replaced.
                if exc.errno != errno.ENODATA:
                    raise
            if time.monotonic() >= deadline:
                self.fail("Fixture condition was not reached")
            time.sleep(0.1)


if __name__ == "__main__":
    unittest.main()

