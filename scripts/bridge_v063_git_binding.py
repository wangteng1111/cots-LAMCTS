"""Bind the existing service identity to this mirror's exact GitHub URL.
No credential is read by the installer, stored in Git config, or written to logs.
Only Git's get operation in the service context may use the existing environment.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path("/var/lib/cots-lamcts")
REPO = ROOT / "repo"
URL = "https://github.com/wangteng1111/cots-LAMCTS.git"
SCOPE = "credential." + URL
SERVICE = "0.6.3-git-primary"
# Inline Git credential protocol. No file or executable from a checkout is run.
# The environment reference stays literal in the local config. Git receives
# a response over its private helper pipe, never through argv or the job log.
HELPER = r"""!bridge_github() {
    set +x
    [ "$1" = get ] || return 0
    [ "${COTS_BRIDGE_PUBLICATION:-}" = service-v063 ] || return 0
    [ -z "${COTS_JOB_ID:-}" ] || return 0
    [ -n "${COTS_GITHUB_TOKEN:-}" ] || return 0
    proto= host= path=
    while IFS= read -r field && [ -n "$field" ]; do
        case "$field" in
            protocol=*) proto=${field#protocol=} ;;
            host=*) host=${field#host=} ;;
            path=*) path=${field#path=} ;;
        esac
    done
    [ "$proto" = https ] && [ "$host" = github.com ] && [ "$path" = wangteng1111/cots-LAMCTS.git ] || return 0
    case "$COTS_GITHUB_TOKEN" in *[!A-Za-z0-9_.-]*) return 0 ;; esac
    printf 'username=x-access-token\npassword=%s\n\n' "$COTS_GITHUB_TOKEN"
}; bridge_github"""


def git(*args, allowed=(0,)):
    result = subprocess.run(["/usr/bin/git", "--no-replace-objects", "-C", str(REPO), *args],
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            timeout=15, check=False)
    if result.returncode not in allowed:
        raise RuntimeError("repository operation failed: "+args[0])
    return result.stdout.decode().rstrip("\n")


def local(key):
    return git("config","--local","--get-all",key,allowed=(0,1))


def validate():
    if (git("remote","get-url","--push","--all","origin")!=URL
        or git("remote","get-url","--all","origin")!=URL):
        raise RuntimeError("unexpected remote")
    if git("config","--name-only","--get-regexp",r"^http(\..+)?\.extraheader$",allowed=(0,1)):
        raise RuntimeError("existing HTTP authentication settings require review")
    helpers=git("config","--name-only","--get-regexp",r"^credential(\..+)?\.helper$",allowed=(0,1))
    if helpers and (helpers.lower()!=(SCOPE+".helper").lower() or local(SCOPE+".helper")!=HELPER):
        raise RuntimeError("existing helper must be preserved")


def configure(remove=False):
    validate()
    path_key,helper_key=SCOPE+".useHttpPath",SCOPE+".helper"
    if local(helper_key)==HELPER:
        if local(path_key)!="true":
            raise RuntimeError("unexpected scope settings")
        if remove:
            git("config","--local","--fixed-value","--unset",helper_key,HELPER)
            git("config","--local","--fixed-value","--unset",path_key,"true")
            return "reverted"
        return "unchanged"
    if remove:
        return "already absent"
    if local(path_key):
        raise RuntimeError("path scope already customized")
    git("config","--local","--add",path_key,"true")
    try:
        git("config","--local","--add",helper_key,HELPER)
        if local(helper_key)!=HELPER or local(path_key)!="true":
            raise RuntimeError("local configuration readback failed")
        validate()
    except Exception:
        git("config","--local","--fixed-value","--unset",helper_key,HELPER,allowed=(0,5))
        git("config","--local","--fixed-value","--unset",path_key,"true",allowed=(0,5))
        raise
    return "installed"


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--revert",action="store_true")
    args=parser.parse_args()
    if os.geteuid()==0 or os.environ.get("COTS_BRIDGE_PUBLICATION")!="service-v063":
        raise SystemExit("requires Bridge 0.6.3 service account")
    state=ROOT/"state"
    health=json.loads((state/"publisher_health_v06.json").read_bytes())
    if health.get("version")!=SERVICE or time.time()-health["observed_at"]>180:
        raise RuntimeError("missing current 0.6.3 heartbeat")
    with (state/"bridge-v063-git-binding.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        outcome=configure(args.revert)
    report={"action":outcome,"scope":"repository-local","version":SERVICE,"time":time.time(),
            "requires_publication_readback":True,"git_ack_before":health.get("git_ack_total")}
    (Path(os.environ["COTS_JOB_ARTIFACT_DIR"])/"binding.json").write_text(json.dumps(report)+"\n")
    print(json.dumps(report))


if __name__=="__main__":
    main()
