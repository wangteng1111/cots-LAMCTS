"""Offline transport and admission migration tests. Local Git, no credentials."""
import base64,os,sys,tempfile,unittest,hashlib,json,time,socket,ssl,threading
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError,URLError
sandbox=tempfile.TemporaryDirectory()
os.environ["COTS_BRIDGE_ROOT"]=sandbox.name
os.environ.pop("COTS_GITHUB_TOKEN",None)
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"infra"))
import cots_bridge_v064 as b
from cots_bridge_v064 import bridge,handoff,policy,v3,audit
job="test-models"
path="remote/artifacts/"+job+"/modernbert_admission.json"
def admission(a):
    return policy.batch.encode(dict(sigma=a,seed_replay_verified=True,manifest="1"*64,mask="2"*64,model_hash="3"*64))
def oid(data):
    return hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
def queue(p):
    return bridge.OUTBOX/(audit.SHA(p.encode())+".json")

class Tests(unittest.TestCase):
    def setUp(self):
        for p in bridge.OUTBOX.glob("*.json"):p.unlink()
        handoff.BACKUP.mkdir(parents=True,exist_ok=True)
    def test_version_routing(self):
        for i in range(10,101,10):
            data=admission(i)
            dest=policy.destination(path,data)
            self.assertEqual(dest,path[:-5]+"_s%03d.json"%i)
            b.enqueue(path,data,"test")
            self.assertEqual(handoff.read(queue(dest))["sha256"],audit.SHA(data))
        self.assertEqual(len(list(bridge.OUTBOX.glob("*.json"))),10)
        for bad in (b'null',b'{',admission(101),admission(10).replace(b'true',b'false')):
            self.assertEqual(policy.destination(path,bad),path)
    def test_nonexact_gate_and_archive(self):
        data=admission(20);dest=policy.destination(path,data)
        bridge.enqueue(path,data,"inherited")
        old=queue(path);handoff.ORIGINAL_PATHS.add(old.name)
        row=handoff.read(old);key=policy.receipt_key(row)
        sha=row["sha256"];manifest=policy.PREFIX+"/snapshots/"+"1"*64+".json"
        obj=policy.PREFIX+"/objects/"+sha[:2]+"/"+sha
        bridge.atomic(handoff.RECEIPTS,{key:dict(path=path,sha256=sha,manifest_path=manifest,
            manifest_sha256="1"*64,verified_commit="2"*40,decision="different_version_preserved",canonical_exact=False)})
        tree={manifest:"f"*40,path:oid(admission(10)),obj:oid(data)}
        self.assertEqual(handoff.drain(tree,versioned=True),0)
        self.assertTrue(old.exists() and queue(dest).exists())
        tree[dest]=oid(admission(10))
        self.assertEqual(handoff.drain(tree,versioned=True),0)
        tree[dest]=oid(data)
        self.assertEqual(handoff.drain({dest:oid(data),manifest:"f"*40},versioned=True),0)
        self.assertEqual(handoff.drain(tree),0)
        self.assertEqual(handoff.drain(tree,versioned=True),1)
        self.assertFalse(old.exists())
        self.assertTrue(any(handoff.read(f)==row for f in handoff.BACKUP.glob("*.json")))
        self.assertEqual(handoff.drain(tree,versioned=True),0)
    def test_diagnostics_strict(self):
        with patch.object(policy,"PARTIAL",audit.SHA(b'{"a":0}')),patch.object(policy,"COMPLETE",audit.SHA(b'{"a":0,"b":0}')):
            self.assertEqual(policy.decision(policy.DIAGNOSTIC,b'{"a":0,"b":0}',b'{"a":0}'),"newer_artifact_status")
            for p,d in [(policy.DIAGNOSTIC,b'{"a":1,"b":0}'),(path,b'{"a":0,"b":0}')]:
                self.assertNotEqual(policy.decision(p,d,b'{"a":0}'),"newer_artifact_status")
    def test_redacted_backoff(self):
        f=b.Fallback()
        for i,(error,kind) in enumerate([(socket.gaierror(-3,"private"),"dns"),(ssl.SSLError("private"),"tls"),(TimeoutError("private"),"timeout")]):
            with patch.object(b,"probe",side_effect=URLError(error)):f.attempt(None)
            self.assertEqual(f.report["detail"]["kind"],kind)
            self.assertNotIn("private",str(f.report))
            self.assertEqual(f.report["retry_after_sec"],30*2**i)
        try:
            raise HTTPError("private",429,"private",{"Retry-After":"931"},None)
        except HTTPError as e:
            exc=RuntimeError("private");exc.__cause__=e
            self.assertEqual(b.classify(exc),({"kind":"rate_limit","http_status":429},931))
        with patch.object(b,"probe",return_value=None):f.attempt(None)
        self.assertEqual(f.failures,0)
        self.assertEqual(f.report["state"],"read_verified")
    def test_single_flight(self):
        f=b.Fallback()
        done=threading.Event()
        with patch.object(b,"probe",side_effect=lambda:done.wait(5)) as probe:
            f.tick([],False);t=f.thread;f.tick([],False)
            self.assertIs(t,f.thread)
            self.assertTrue(t.is_alive())
            b.enqueue(path,admission(10),"no publisher stall")
            done.set();t.join(2)
            self.assertEqual(probe.call_count,1)
    def test_readback(self):
        data=b"known"
        item=dict(encoding="base64",content=base64.b64encode(data).decode(),sha=oid(data))
        with patch.object(v3,"gh_content",return_value=item),patch.object(b,"PROBE_HASH",audit.SHA(data)):
            b.probe()
            item["sha"]="a"*40
            with self.assertRaises(ValueError):b.probe()
if __name__=="__main__":unittest.main(verbosity=2)
