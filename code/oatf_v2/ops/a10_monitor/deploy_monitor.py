"""Add the A10 to the existing West E ServerChan reporter without changing its cadence."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import shlex
import sys

import paramiko


sys.dont_write_bytecode = True
TASK = Path(__file__).resolve().parent
TRANSFER = TASK.parent / "pastis_aliyun_transfer_20261130"
sys.path.insert(0, str(TRANSFER))
from transfer_access import execute, origin, PY


A10_IP = "47.102.219.94"
A10_USER = "ecs-user"
A10_ROOT = "/home/ecs-user/oatf_v2_a10_20261201"
A10_BRIDGE = f"{A10_ROOT}/monitor_bridge.py"
WEST_E_ROOT = "/root/autodl-tmp/oatf_v2_pastis_r_20261129"
WEST_E_CREDENTIALS = f"{WEST_E_ROOT}/credentials"
WEST_E_IDENTITY = f"{WEST_E_CREDENTIALS}/aliyun_a10_monitor"
WEST_E_KNOWN = f"{WEST_E_CREDENTIALS}/aliyun_a10_monitor_known_hosts"
WEST_E_MONITOR = f"{WEST_E_ROOT}/monitor_earlystop_a10_v2.py"
TAG = "oatf-v2-a10-monitor-west-e-20261201"
CODE = TASK / "monitor_earlystop_a10.py"


def checked(client, command, timeout=35):
    outcome = execute(client, command, timeout)
    if outcome["rc"]:
        detail = outcome["error"].strip()[:450]
        raise RuntimeError(f"Remote step failed (exit {outcome['rc']}): {detail}")
    return outcome["out"]


def python(client, interpreter, code, timeout=35):
    return checked(client, shlex.join([interpreter, "-B", "-c", code]), timeout)


def connect_a10():
    client = paramiko.SSHClient()
    client.load_host_keys(str(TRANSFER / "gpu_known_hosts"))
    key = paramiko.RSAKey.from_private_key_file("E:/remote_sensing/_pastis-transfer-shanghai.pem")
    client.connect(A10_IP, username=A10_USER, pkey=key, look_for_keys=False, allow_agent=False, timeout=10)
    return client


def put_atomic(client, local, path, mode=0o600):
    with client.open_sftp() as sftp:
        temporary = path + ".deploy-tmp"
        sftp.put(str(local), temporary)
        sftp.chmod(temporary, mode)
        sftp.posix_rename(temporary, path)


def west_key(west):
    checked(west, f"umask 077; test -s {WEST_E_IDENTITY} || "
                  f"ssh-keygen -q -t ed25519 -N '' -C {TAG} -f {WEST_E_IDENTITY}")
    public = checked(west, f"ssh-keygen -y -f {WEST_E_IDENTITY}").strip()
    algorithm, body, *_ = public.split()
    if algorithm != "ssh-ed25519":
        raise ValueError("Expected an ED25519 monitor read credential.")
    return f"{algorithm} {body} {TAG}"


def authorize(a10, public):
    forced = shlex.join(["/usr/bin/python3", "-B", A10_BRIDGE, "--root", A10_ROOT,
                         "--snapshot", "--prepare-if-missing", "--include-completed-results"])
    entry = f'restrict,command="{forced}" {public}'
    code = f"""
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

path = Path.home() / ".ssh" / "authorized_keys"
path.parent.mkdir(mode=0o700, exist_ok=True)
lines = path.read_text().splitlines() if path.exists() else []
updated = [line for line in lines if not line.endswith(" " + {TAG!r})]
updated.append({entry!r})
if updated != lines:
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as stream:
        name = stream.name
        stream.write(chr(10).join(updated) + chr(10))
        stream.flush()
        os.fsync(stream.fileno())
    os.chmod(name, 0o600)
    os.replace(name, path)
"""
    python(a10, "/usr/bin/python3", code)


def check_route(west):
    args = [
        "ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
        "-o", "IdentitiesOnly=yes", "-o", "ConnectTimeout=12", "-o", "ClearAllForwardings=yes",
        "-o", f"UserKnownHostsFile={WEST_E_KNOWN}", "-i", WEST_E_IDENTITY, "--",
        f"{A10_USER}@{A10_IP}", "printf unexpected",
    ]
    snapshot = json.loads(checked(west, shlex.join(args)))
    if snapshot.get("version") != 1 or not isinstance(snapshot.get("completed_results"), dict):
        raise ValueError("A10 restricted status endpoint returned an unsupported schema.")
    return snapshot


def deploy_reporter(west):
    extra = ["--aliyun-host", f"{A10_USER}@{A10_IP}", "--aliyun-identity", WEST_E_IDENTITY,
             "--aliyun-known-hosts", WEST_E_KNOWN]
    pidfd = (TASK.parent / "oatf_maestro_lr_fix_20261130" / "linux_pidfd.py").read_text(encoding="utf-8")
    code = f"""
from pathlib import Path
import fcntl
import json
import os
import signal
import subprocess
import sys
import time

{pidfd}

root = Path({WEST_E_ROOT!r})
monitor = root / "monitor"
state_file = monitor / "state.json"
replacement = {WEST_E_MONITOR!r}
old = json.loads(state_file.read_text())
pid = old["pid"]
with (monitor / "a10_reporter_deploy.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    handle = open_pidfd(pid)
    process = Path("/proc") / str(pid)
    argv = (process / "cmdline").read_bytes().decode().strip(chr(0)).split(chr(0))
    scripts = {{"monitor_earlystop.py", "monitor_earlystop_a10.py", Path(replacement).name}}
    script_index = next((index for index, arg in enumerate(argv[1:5], 1) if Path(arg).name in scripts), None)
    if script_index is None:
        raise RuntimeError("The saved reporter PID is not the expected ServerChan reporter.")
    original_script = argv[script_index]
    interpreter_args = [sys.executable, *argv[1:script_index]]
    args = argv[script_index + 1:]
    state_dir = args[args.index("--state-dir") + 1] if "--state-dir" in args else None
    if state_dir != str(monitor) or "--loop" not in args:
        raise RuntimeError("The saved reporter PID does not own the expected live schedule.")
    name = Path(original_script).name
    if name == Path(replacement).name:
        print(json.dumps({{"already_deployed": True, "state": old}}, ensure_ascii=False))
        raise SystemExit(0)
    full_args = list(args)
    extra_args = {extra!r}
    for flag, configured in zip(extra_args[::2], extra_args[1::2]):
        if flag in args:
            if args[args.index(flag) + 1] != configured:
                raise RuntimeError("The reporter already has a different A10 status endpoint.")
        else:
            full_args.extend((flag, configured))
    preview_args = ["--dry-run" if arg == "--loop" else arg for arg in full_args]
    env = dict(os.environ, PYTHONUTF8="1")
    preview = subprocess.check_output(
        [*interpreter_args, replacement, *preview_args],
        cwd=root, env=env, text=True, encoding="utf-8", timeout=32,
    )
    if "阿里云 A10" not in preview or "无法读取该队列" in preview:
        raise RuntimeError("Combined reporter preview did not read A10.")
    terminate_pidfd(handle)
    os.close(handle)
    with (monitor / "monitor.lock").open("a") as run_lock:
        for attempt in range(80):
            try:
                fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(0.25)
            else:
                break
        else:
            raise RuntimeError("The previous reporter has not released its schedule lock.")
    with (root / "monitor.log").open("a", encoding="utf-8") as log:
        proc = subprocess.Popen(
            [*interpreter_args, replacement, *full_args], cwd=root, env=env,
            stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True,
        )
        for attempt in range(40):
            time.sleep(0.25)
            state = json.loads(state_file.read_text())
            if (state.get("pid") == proc.pid and state.get("active")
                    and state.get("reporter_revision") == "queue_dispatch_v2"):
                print(json.dumps({{"before": old, "state": state, "preview": preview}}, ensure_ascii=False))
                break
            if proc.poll() is not None:
                break
        else:
            raise RuntimeError("Reporter started, but heartbeat is not visible yet.")
        if proc.poll() is not None:
            subprocess.Popen([*interpreter_args, original_script, *args], cwd=root, env=env,
                             stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
            raise RuntimeError("Replacement exited early. Previous reporter was restarted.")
"""
    return json.loads(python(west, PY, code, 70))


def main():
    with origin("west_e") as west, connect_a10() as a10:
        checked(a10, f"mkdir -p {A10_ROOT}")
        put_atomic(a10, CODE, A10_BRIDGE, mode=0o644)
        put_atomic(west, TRANSFER / "gpu_known_hosts", WEST_E_KNOWN)
        put_atomic(west, CODE, WEST_E_MONITOR)
        authorize(a10, west_key(west))
        peer = check_route(west)
        print(json.dumps({"a10_snapshot_interface": "ready", "status": peer.get("status")}), flush=True)
        receipt = deploy_reporter(west)
    receipt["a10_snapshot"] = peer
    state = receipt.get("state", {})
    due = state.get("next_due_at")
    if isinstance(due, (int, float)):
        receipt["next_due_beijing"] = datetime.fromtimestamp(due, timezone(timedelta(hours=8))).isoformat()
    path = TASK / "outputs" / "monitor_refinement_receipt.json"
    path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"reporter_hosts": state.get("reporter_hosts"), "pid": state.get("pid"),
                      "interval_seconds": state.get("interval_seconds"), "next_due": receipt.get("next_due_beijing")},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
