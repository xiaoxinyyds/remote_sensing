"""Inspect or gracefully stop one verified pilot controller on Linux."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot_queue import read_json
from pilot_transition import process_info, _option

PROJECT = Path(__file__).resolve().parents[1]


def verified_pid(folder, kind="queue", *, inspector=process_info):
    folder = Path(folder).resolve()
    path = folder / ("queue.pid" if kind == "queue" else "transition.pid")
    if not path.exists():
        return None
    try:
        pid = int(path.read_text().strip())
    except ValueError as exc:
        raise RuntimeError("Invalid controller PID file") from exc
    info = inspector(pid)
    if info is None or info["state"] in {"Z", "X", "x"}:
        return None
    target = PROJECT / "server" / ("pilot_queue.py" if kind == "queue" else "pilot_transition.py")
    args = info["argv"]
    if str(target.resolve()) not in args:
        raise RuntimeError("PID now belongs to another command; refusing to signal")
    state_path = folder / "state.json"
    if not state_path.is_file():
        raise RuntimeError("Cannot verify controller without state.json")
    state = read_json(state_path)
    pid_key = "queue_pid" if kind == "queue" else "transition_pid"
    if state.get(pid_key) != pid:
        raise RuntimeError("State and PID file identify different controllers")
    if kind == "queue":
        result = Path(_option(args, "--result-root")).resolve()
        suite = _option(args, "--suite")
        expected = Path(_option(args, "--queue-dir")).resolve() if "--queue-dir" in args else result / "queue" / (suite + "_pilot")
        if folder != expected or Path(state["result_root"]).resolve() != result or state.get("suite") != suite:
            raise RuntimeError("PID belongs to another pilot queue")
    else:
        config_path = Path(_option(args, "--config")).resolve()
        config = read_json(config_path)
        expected = Path(config.get("state_dir", config_path.parent / "transition")).resolve()
        if folder != expected or Path(state["config_path"]).resolve() != config_path:
            raise RuntimeError("PID belongs to another transition")
    recorded_ticks = state.get("controller_start_ticks")
    if recorded_ticks is not None and recorded_ticks != info["start_ticks"]:
        raise RuntimeError("Controller PID has been reused; refusing to signal")
    return pid


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["status", "stop", "is-running"])
    parser.add_argument("--kind", choices=["queue", "transition"], default="queue")
    parser.add_argument("--queue-dir", "--state-dir", dest="folder", type=Path, required=True)
    args = parser.parse_args(argv)
    pid = verified_pid(args.folder, args.kind)
    if args.action == "is-running":
        return 0 if pid is not None else 1
    if args.action == "stop":
        if pid is not None:
            os.kill(pid, signal.SIGTERM)
        print(json.dumps({"verified_pid": pid, "stop_requested": pid is not None,
                          "message": "Graceful controller stop; the old training child is never signalled."}))
        return 0
    state_path = args.folder / "state.json"
    print(json.dumps({"verified_running_pid": pid, "state": read_json(state_path) if state_path.exists() else None}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
