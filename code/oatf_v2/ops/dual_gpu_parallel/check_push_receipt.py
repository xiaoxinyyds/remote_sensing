"""Query the latest real push delivery receipt from west_e's monitor state."""
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent / "oatf_aliyun_dispatch_20261201"))
from deploy_dispatch import AUTODL_ROOT, command, origin

with origin("west_e") as client:
    raw = command(client, ["cat", f"{AUTODL_ROOT}/monitor/state.json"])

state = json.loads(raw)
print(json.dumps({
    "sender_pid": state.get("pid"),
    "interval_seconds": state.get("interval_seconds"),
    "last_attempt_at_utc": state.get("last_attempt_at_utc"),
    "last_delivery": state.get("last_delivery"),
    "next_due_at": state.get("next_due_at"),
}, ensure_ascii=False, indent=2))
