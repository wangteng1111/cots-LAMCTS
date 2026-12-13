#!/usr/bin/env python3
"""Reconstruct archived research files and verify byte-identical SHA-256."""
import argparse,hashlib,json,os
from pathlib import Path,PurePosixPath
def sha(data):return hashlib.sha256(data).hexdigest()
def safe(root,rel):
    p=PurePosixPath(rel)
    if p.is_absolute() or not p.parts or any(x in ("..",".") for x in p.parts):
        raise ValueError("unsafe path")
    out=root.joinpath(*p.parts)
    if not out.resolve().is_relative_to(root.resolve()):raise ValueError("path escape")
    return out
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("checkout",type=Path,help="checkout of workstation-et-archive")
    ap.add_argument("destination",type=Path,help="new empty destination")
    args=ap.parse_args()
    root=args.checkout.resolve();dest=args.destination.resolve()
    if dest.exists() and any(dest.iterdir()):raise ValueError("destination must be empty")
    dest.mkdir(parents=True,exist_ok=True)
    latest=root/"archive/latest"
    index=json.loads((latest/"index.json").read_text())
    data=(latest/"manifest.json").read_bytes()
    if sha(data)!=index["manifest_sha256"]:raise RuntimeError("manifest hash mismatch")
    manifest=json.loads(data);seen=set()
    for f in manifest["files"]:
        if f["source"] in seen:raise RuntimeError("duplicate destination")
        seen.add(f["source"]);p=safe(dest,f["source"]);p.parent.mkdir(parents=True,exist_ok=True)
        tmp=p.with_name(p.name+".restore-tmp");h=hashlib.sha256();n=0
        try:
            with tmp.open("xb") as out:
                for part in f["chunks"]:
                    block=safe(root,part["path"]).read_bytes()
                    if len(block)!=part["bytes"] or sha(block)!=part["sha256"]:raise RuntimeError("chunk hash mismatch")
                    out.write(block);h.update(block);n+=len(block)
            if n!=f["bytes"] or h.hexdigest()!=f["sha256"]:raise RuntimeError("file hash mismatch")
            os.replace(tmp,p)
        finally:
            if tmp.exists():tmp.unlink()
    print("RESTORE_VERIFIED",len(seen),"files; snapshot tails excluded as recorded in manifest")
if __name__=="__main__":main()
