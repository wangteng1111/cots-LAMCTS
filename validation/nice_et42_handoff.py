#!/usr/bin/env python3
"""Read-only Linux verification of one et_prepare.py stage or handoff.

No network, credentials, model library or deserialization. Pass --hub the parent
of models--... . Compare the SHA-256 emitted on the source with --expect on the
recipient. This is a copy check, not an independent attestation of provenance.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import sys

# Mirror et_prepare.py. None requires the exact revision captured by the operator.
REPOS = {
    'llama1': ('meta-llama/Llama-3.2-1B','4e20de362430cd3b72f300e6b0f18e50e7166e08'),
    'llama3': ('meta-llama/Llama-3.2-3B','13afe5124825b4f3751f836b40dafda64c1ed062'),
    'llama8': ('meta-llama/Llama-3.1-8B','d04e592bb4f6aa9cfee91e2e20afa771667e1d4b'),
    'gemma2b': ('google/gemma-2-2b','c5ebcd40d208330abc697524c919956e692655cf'),
    'gemma9b': ('google/gemma-2-9b','33c193028431c2fde6c6e51f29e6f17b60cbfac6'),
    'gemma4b': ('google/gemma-3-4b-pt',None),
    'gemma12b': ('google/gemma-3-12b-pt',None),
    'dino': ('facebook/dinov3-vitb16-pretrain-lvd1689m',None)
}
INDEX = 'model.safetensors.index.json'
SINGLE = 'model.safetensors'
SHARD = r'(model(?:\.safetensors)?)-(\d{5})-of-(\d{5})\.safetensors'
WIDTH = dict(BOOL=1, I8=1, U8=1, F16=2, BF16=2, I16=2, U16=2,
             F32=4, I32=4, U32=4, I64=8, U64=8, F64=8)


class Stop(Exception):
    pass


def need(condition, code):
    if not condition:
        raise Stop(code)


def document(raw):
    def unique(pairs):
        obj = dict(pairs)
        need(len(obj)==len(pairs),'DUPLICATE_KEY')
        return obj
    def invalid(_):
        raise Stop('INVALID_NUMBER')
    obj = json.loads(raw.decode('utf-8'), object_pairs_hook=unique, parse_constant=invalid)
    need(isinstance(obj,dict),'BAD_JSON')
    return obj


def tensor_header(stream, size):
    n = int.from_bytes(stream.read(8),'little')
    need(2 <= n <= min(16*1024**2, size-8),'HEADER_LENGTH')
    obj = document(stream.read(n))
    meta = obj.pop('__metadata__',{})
    need(isinstance(meta,dict) and all(isinstance(x,str) for x in meta.values()),'HEADER_METADATA')
    ranges = []
    for k,entry in obj.items():
        need(k and isinstance(entry,dict) and entry.get('dtype') in WIDTH,'TENSOR_ENTRY')
        dims = entry.get('shape')
        offsets = entry.get('data_offsets')
        need(isinstance(dims,list) and len(dims)<=16 and
             all(type(x) is int and 0<=x<2**48 for x in dims),'TENSOR_SHAPE')
        need(isinstance(offsets,list) and len(offsets)==2 and
             all(type(x) is int and x>=0 for x in offsets),'TENSOR_RANGE')
        start,end = offsets
        need(end-start==math.prod(dims)*WIDTH[entry['dtype']],'TENSOR_SIZE')
        ranges.append((start,end))
    cursor = 0
    for start,end in sorted(ranges):
        need(start==cursor,'TENSOR_GAP_OR_OVERLAP')
        cursor = end
    need(cursor>0 and cursor==size-8-n,'PAYLOAD_SIZE')
    return set(obj),cursor


def signature(s):
    return (s.st_dev,s.st_ino,s.st_mode,s.st_size,s.st_mtime_ns,s.st_ctime_ns)


def verify(hub, tag, revision):
    repo,pin = REPOS[tag]
    need(re.fullmatch('[0-9a-f]{40}',revision) and (not pin or pin==revision),'CHECK_REVISION')
    root = Path(hub)/('models--'+repo.replace('/','--'))
    blobs = root/'blobs'
    snap = root/'snapshots'/revision
    dirs = (Path(hub),root,blobs,snap.parent,snap)
    need(all(p.is_dir() and not p.is_symlink() for p in dirs),'DIRECTORY_LAYOUT')
    names = sorted(p.name for p in snap.iterdir())
    weights = [k for k in names if k.endswith('.safetensors')]
    need('config.json' in names and 1 <= len(weights) <= len(names) <= 256,'MISSING_FILES')
    if tag=='dino':
        need(names==['config.json',SINGLE],'DINO_FILES')
    else:
        need({'tokenizer.json','tokenizer.model'}.intersection(names),'MISSING_TOKENIZER')
    if INDEX in names:
        matched = re.fullmatch(SHARD,weights[0])
        need(matched and weights==['%s-%05d-of-%05d.safetensors'%(matched[1],i,len(weights))
                                   for i in range(1,len(weights)+1)],'SHARD_SEQUENCE')
    else:
        need(weights==[SINGLE],'INDEX_REQUIRED')

    records, actual, stamps = {}, {}, {}
    total = payload = 0
    for name in names:
        need(name in weights or re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]*\.(json|txt|model|tiktoken)',name),
             'UNEXPECTED_FILE')
        link = snap/name
        need(link.is_symlink(),'CACHE_LAYOUT')
        target = os.readlink(link)
        match = re.fullmatch(r'\.\./\.\./blobs/([a-f0-9]{40}|[a-f0-9]{64})',target)
        need(match,'FOREIGN_LINK')
        key = match[1]
        blob = blobs/key
        st = blob.lstat()
        need(stat.S_ISREG(st.st_mode) and st.st_size>0 and blob.samefile(link),'BLOB_LAYOUT')
        stamps[link],stamps[blob] = signature(link.lstat()),signature(st)
        sha = hashlib.sha256()
        git = hashlib.sha1(('blob %d\0'%st.st_size).encode()) if len(key)==40 else None
        with os.fdopen(os.open(blob, os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK),'rb') as stream:
            need(signature(os.fstat(stream.fileno()))==stamps[blob],'CACHE_CHANGED')
            for chunk in iter(lambda:stream.read(8*1024**2),b''):
                sha.update(chunk)
                if git:
                    git.update(chunk)
            need((git or sha).hexdigest()==key,'HASH_FAIL')
            stream.seek(0)
            if name in weights:
                keys,n = tensor_header(stream,st.st_size)
                need(not keys.intersection(actual),'DUPLICATE_TENSOR')
                actual.update(dict.fromkeys(keys,name))
                payload += n
            elif name in ('config.json',INDEX):
                need(st.st_size<=16*1024**2,'METADATA_TOO_LARGE')
                obj = document(stream.read())
                if name==INDEX:
                    index = obj
                else:
                    family = ('llama' if tag.startswith('llama') else 'dinov3_vit' if tag=='dino'
                              else 'gemma2' if tag in ('gemma2b','gemma9b') else 'gemma3')
                    need(obj.get('model_type')==family and not obj.get('auto_map'),'MODEL_CONFIG')
        total += st.st_size
        records[name] = dict(bytes=st.st_size,sha256=sha.hexdigest(),blob=key)
    if INDEX in names:
        need(index.get('weight_map')==actual,'INDEX_TENSOR_MISMATCH')
        meta = index.get('metadata',{})
        need(isinstance(meta,dict) and meta.get('total_size',payload)==payload,'INDEX_SIZE')
    need(names==sorted(p.name for p in snap.iterdir()) and
         all(signature(p.lstat())==v for p,v in stamps.items()),'CACHE_CHANGED')
    return dict(format='ET-handoff-v1',model=tag,repo=repo,revision=revision,files=records,
                bytes=total,shards=len(weights),tensors=len(actual),payload_bytes=payload)


def digest(manifest):
    return hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def tar_names(manifest):
    root = 'models--'+manifest['repo'].replace('/','--')
    names = {root+'/blobs/'+entry['blob'] for entry in manifest['files'].values()}
    names.update(root+'/snapshots/'+manifest['revision']+'/'+name for name in manifest['files'])
    return b''.join(k.encode('ascii')+b'\0' for k in sorted(names))


def main():
    ap = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    ap.add_argument('--hub',required=True,type=Path)
    ap.add_argument('--model',required=True,choices=REPOS)
    ap.add_argument('--revision',required=True)
    ap.add_argument('--expect',help='source digest, required with --tar-list')
    output = ap.add_mutually_exclusive_group()
    output.add_argument('--digest-only',action='store_true')
    output.add_argument('--json',action='store_true')
    output.add_argument('--tar-list',action='store_true',help='NUL-separated exact relative file names')
    args = ap.parse_args()
    need(os.geteuid()!=0,'DO_NOT_RUN_AS_ROOT')
    need(not args.tar_list or args.expect,'EXPECT_REQUIRED')
    need(args.expect is None or re.fullmatch('[0-9a-f]{64}',args.expect),'EXPECT_FORMAT')
    m = verify(args.hub,args.model,args.revision)
    h = digest(m)
    need(args.expect is None or h==args.expect,'HANDOFF_DIFFERS')
    if args.tar_list:
        sys.stdout.buffer.write(tar_names(m))
    elif args.digest_only:
        print(h)
    elif args.json:
        print(json.dumps(dict(manifest=m,sha256=h),sort_keys=True,separators=(',',':')))
    else:
        print('HANDOFF_OK',m['model'],m['repo'],m['revision'],'FILES',len(m['files']),
              'BYTES',m['bytes'],'SHARDS',m['shards'],'TENSORS',m['tensors'],'SHA256',h)


if __name__=='__main__':
    try:
        main()
    except Exception as e:
        print('STOP',str(e) if isinstance(e,Stop) else type(e).__name__,file=sys.stderr)
        raise SystemExit(1)
