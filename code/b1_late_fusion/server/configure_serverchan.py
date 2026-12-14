"""Configure a ServerChan SendKey without putting it in argv or logs."""

from __future__ import annotations

import argparse
from getpass import getpass
import json
import os
from pathlib import Path
import sys

from serverchan_notify import DEFAULT_CREDENTIAL_FILE, DEFAULT_STATE_FILE, KEY_PATTERN, ServerChanNotifier, credential_status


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
    parser.add_argument("--state-file", type=Path, default=DEFAULT_STATE_FILE)
    parser.add_argument("--read-stdin", action="store_true", help="Read one key line from stdin without printing it")
    parser.add_argument("--status", action="store_true", help="Show configured state and key type only")
    parser.add_argument("--test", action="store_true", help="Explicitly send the fixed connection-test event once")
    args = parser.parse_args(argv)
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
        notifier = ServerChanNotifier(args.credential_file, args.state_file)
        result = notifier.notify(
            "serverchan_connection_test_v1", "OATF训练通知连接测试",
            "Server酱通知已连接。后续将推送B1训练第2折、第4折和全部5折完成通知。",
        )
        print(json.dumps(result, ensure_ascii=False))
        return 0 if result["status"] in ("sent", "already_sent") else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
