"""Read-only checks for the Bridge publisher. No Git push or access to secret values."""
import json
import os
import subprocess
from pathlib import Path

ROOT = Path('/var/lib/cots-lamcts')
REPO = ROOT/'repo'
EXPECTED = "https://github.com/wangteng1111/cots-LAMCTS"


def git(*args):
    result = subprocess.run(['/usr/bin/git','-C',str(REPO),*args],stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL,timeout=15)
    return result.returncode, result.stdout.decode(errors="replace").splitlines()


def check():
    urls = git('remote','get-url','--push','--all','origin')[1]
    safe = urls in ([EXPECTED],[EXPECTED+'.git'])
    direct = bool(safe and git('remote','get-url','origin')[1] == urls)
    gh = Path('/usr/bin/gh')
    def configured(key):
        return git('config','--name-only','--get-regexp',key)[0]==0
    status = json.loads((ROOT/'state/publisher_health_v06.json').read_bytes())
    return dict(direct=direct,exact_github_https=safe,
                suffix_git=bool(safe and urls[0].endswith('.git')),
                system_gh=gh.is_file() and os.access(gh,os.X_OK) and gh.stat().st_uid==0,
                configured_helper=configured(r'^credential(\..+)?\.helper$'),
                extra_header_configured=configured(r'^http(\..+)?\.extraheader$'),
                git_version=git('--version')[1][:1],
                publication_mode=os.environ.get('COTS_BRIDGE_PUBLICATION')=='service-v063',
                version=status.get('version'),error=status.get('error_type'),
                git_acks=status.get('git_ack_total'),rest_acks=status.get('rest_ack_total'),
                inventory_pending=status.get('audit_pending'))


if __name__ == '__main__':
    report = check()
    (Path(os.environ['COTS_JOB_ARTIFACT_DIR'])/'transport_check.json').write_text(json.dumps(report,sort_keys=True)+'\n')
    print(json.dumps(report,sort_keys=True))
