"""Configure ServerChan without putting the SendKey in argv or logs."""
from __future__ import annotations

import argparse
from getpass import getpass
import json
import os
from pathlib import Path
import sys

from serverchan_notify import (DEFAULT_CREDENTIAL_FILE, DEFAULT_STATE_FILE, KEY_PATTERN,
                               ServerChanNotifier, credential_status)


def write_credential(path, key):
    path = Path(path)
    key = key.strip()
    if not KEY_PATTERN.fullmatch(key):
        raise ValueError("Only a valid-format SCT Turbo SendKey is supported")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name != "nt":
        os.chmod(path.parent, 0o700)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        stream.write(key + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    if os.name != "nt":
        os.chmod(temporary, 0o600)
    os.replace(temporary, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--credential-file", type=Path, default=DEFAULT_CREDENTIAL_FILE)
    parser.add_argument("--state-file", type=Path,
                        help="The selected variant's queue/VARIANT/notification_outbox.json")
    parser.add_argument("--read-stdin", action="store_true", help="Read one key line without echoing it")
    parser.add_argument("--status", action="store_true", help="Show configured state and key type only")
    parser.add_argument("--test", action="store_true", help="Queue/send the fixed connection-test event once")
    args = parser.parse_args(argv)
    if args.test and args.state_file is None:
        print(json.dumps({"status": "pending", "error": {"kind": "queue_state_file_required"}}))
        return 2
    if args.read_stdin or not (args.status or args.test):
        try:
            key = sys.stdin.readline().strip() if args.read_stdin else getpass("ServerChan SCT SendKey (hidden): ")
            write_credential(args.credential_file, key)
            del key
        except (OSError, UnicodeError, ValueError):
            print(json.dumps({"configured": False, "error": "credential_write_or_format_error"}))
            return 1
        print(json.dumps({"configured": True, "key_type": "SCT_Turbo", "credential_saved": True}))
    if args.status:
        print(json.dumps(credential_status(args.credential_file)))
    if args.test:
        notifier = ServerChanNotifier(args.credential_file, args.state_file or DEFAULT_STATE_FILE)
        result = notifier.notify(
            "oatf_b2_m1_serverchan_connection_test_v1", "OATF B2/M1 训练通知连接测试",
            "Server酱通知已连接。本测试与所选变体队列共用持久化 outbox；后续推送第2、4、5折及异常通知。",
        )
        print(json.dumps(result, ensure_ascii=False))
        return 0 if result["status"] in ("sent", "already_sent") else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
