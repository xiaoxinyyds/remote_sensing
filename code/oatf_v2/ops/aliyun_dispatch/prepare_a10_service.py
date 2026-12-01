"""Persist the verified read-only data mount and register the A10 queue service."""

import os
from pathlib import Path
import shutil
import subprocess


UUID = "0a929e3d-6d16-4dc1-abd3-f4fa73e19607"
ROOT = "/home/ecs-user/oatf_v2_a10_20261201"
UNIT = "oatf-v2-a10-queue.service"


def run(*args):
    subprocess.run(args, check=True)


def replace(path, content, mode):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("x", encoding="utf-8") as handle:
        os.fchmod(handle.fileno(), mode)
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def main():
    mounted = subprocess.check_output(
        ["findmnt", "-n", "-M", "/data", "-o", "UUID,OPTIONS"], text=True,
    ).split()
    if mounted[0] != UUID or "ro" not in mounted[1].split(","):
        raise RuntimeError("Expected the verified read-only /data mount")
    fstab = Path("/etc/fstab")
    content = fstab.read_text(encoding="utf-8")
    entry = f"UUID={UUID} /data ext4 ro,noload,noatime,nofail,x-systemd.device-timeout=10s 0 0"
    entries = [line.split() for line in content.splitlines()
               if line.strip() and not line.lstrip().startswith("#")]
    data_entries = [line for line in entries if line[1] == "/data" or line[0] == f"UUID={UUID}"]
    if data_entries and data_entries != [entry.split()]:
        raise RuntimeError("Existing PASTIS-R fstab entry must be reviewed")
    if not data_entries:
        backup = fstab.with_name("fstab.before-oatf-a10-20261201")
        if not backup.exists():
            shutil.copy2(fstab, backup)
        replace(fstab, f"{content.rstrip()}\n{entry}\n", fstab.stat().st_mode & 0o777)

    unit = Path("/etc/systemd/system") / UNIT
    unit_content = f"""[Unit]
Description=OATF PASTIS-R reserved folds on Aliyun A10
After=network.target
RequiresMountsFor=/data
ConditionPathExists={ROOT}/dispatch_authorized.json

[Service]
Type=simple
User=ecs-user
WorkingDirectory={ROOT}
ExecStart={ROOT}/.venv/bin/python -B -u {ROOT}/aliyun_runner.py --root {ROOT}
Restart=on-failure
RestartSec=30
TimeoutStopSec=150
KillMode=mixed

[Install]
WantedBy=multi-user.target
"""
    if unit.exists() and unit.read_text(encoding="utf-8") != unit_content:
        raise RuntimeError(f"An independent {UNIT} already exists")
    if not unit.exists():
        replace(unit, unit_content, 0o644)
    run("findmnt", "--verify", "--tab-file", str(fstab))
    run("systemctl", "daemon-reload")
    run("systemctl", "enable", UNIT)


if __name__ == "__main__":
    main()
