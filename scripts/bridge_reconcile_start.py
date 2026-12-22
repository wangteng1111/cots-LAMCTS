#!/usr/bin/env python3
"""Run one normal recovery cycle for an outstanding Bridge startup record.
Never remove queue files or change the service. Use the serial job queue.
"""
import fcntl
import hashlib
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "infra"))
import cots_bridge_git_policy_v02 as policy


def reconcile(root, wait=465):
    state = root / "state" / policy.STATE
    key = hashlib.sha256(policy.START_PATH.encode()).hexdigest()
    target = root / "state/outbox_v06" / (key + ".json")
    if target.is_symlink():
        raise ValueError("unexpected queue link")
    if not target.exists():
        print("No outstanding Bridge startup record.")
        return 0
    with (state / "recovery.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.exists():
            print("Startup already acknowledged by publisher.")
            return 0
        record = policy.batch.strict_json(target.read_bytes())
        if record.get("path") != policy.START_PATH:
            raise ValueError("unexpected destination")
        # Only recheck a stale receipt when the synchronized canonical bytes match.
        # All pushes and acknowledgements belong to the running service.
        policy.recheck_start(root,state)
    if os.environ.get("COTS_BRIDGE_PUBLICATION")=="service-v063":
        policy.request_publication(root,"recovery")
    deadline = time.monotonic() + wait
    while target.exists() and time.monotonic() < deadline:
        time.sleep(2)
    if target.exists():
        print("Startup still pending. No acknowledgement inferred.")
        return 2
    print("Startup acknowledged by the live publisher.")
    return 0


if __name__ == "__main__":
    if os.geteuid() == 0:
        raise SystemExit("Use the non-root Bridge worker account.")
    raise SystemExit(reconcile(Path("/var/lib/cots-lamcts")))
