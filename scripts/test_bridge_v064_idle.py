"""Offline safety checks. No calls to real systemd, no installed service required."""
import os,sys,subprocess,tempfile,unittest,json
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import activate_bridge_v064_idle as a

class TestIdle(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.p=p=Path(t.name)
        self.job=p/'jobs'/a.JID
        self.m=patch.multiple(a,ROOT=p,STATE=p/'state',DROP=p/'drop')
        self.m.start()
        self.addCleanup(self.m.stop)
        self.d=dict(User="cotslamcts",Type="simple",KillMode="process",ExitType="main",
                    DynamicUser="no",RemoveIPC="no",SendSIGHUP="no",Restart="always",PrivateTmp="yes",
                    KillSignal="15",RootImage="",RootDirectory="",RuntimeDirectory="",
                    ControlGroup="/system.slice/"+a.UNIT,ActiveState="active",SubState="running")
    def save(self,path,data):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(data))
    def test_properties(self):
        a.service(self.d,None)
        for k,bad in [("KillMode","mixed"),("RootDirectory","/srv"),("RemoveIPC","yes"),("KillSignal","9")]:
            with self.assertRaises(RuntimeError):a.service({**self.d,k:bad},None)
    def test_exit_consistency(self):
        req=dict(job_id=a.JID,code_commit=a.EXPECTED,request_sha256=a.REQ)
        self.save(self.job/'worker-request.json',req)
        self.assertFalse(a.terminal())
        end=dict(req,state="finished",returncode=0)
        self.save(self.job/'worker-exit.json',end)
        self.save(self.job/'supervisor-status.json',end)
        self.assertFalse(a.terminal())
        receipt=a.STATE/'receipts_v05'/(a.JID+'.json')
        self.save(receipt,dict(end,returncode=1))
        self.assertFalse(a.terminal())
        self.save(receipt,end)
        self.assertTrue(a.terminal())
        self.save(a.STATE/'adopted_processes_v06.json',dict(processes=[],observed_at=a.time.time()))
        with patch.object(a,'alone',return_value=False):self.assertFalse(a.idle(self.d))
        with patch.object(a,'alone',return_value=True):
            self.assertTrue(a.idle(self.d))
            self.save(a.STATE/'receipts_v05'/'other.json',{"state":"claimed"})
            self.assertFalse(a.idle(self.d))
    def test_busy_never_switch(self):
        with patch.object(a,"props",return_value=self.d),patch.object(a,"service",return_value="old"),patch.object(a,"idle",return_value=False),patch.object(a,"ctl") as ctl:
            with self.assertRaises(RuntimeError):a.switch(self.p,"old")
            ctl.assert_not_called()
    def test_fenced_transition(self):
        # This private dummy child is the only process eligible for a signal.
        fake=self.p/"cots_bridge_v063.py"
        fake.write_text("import time; time.sleep(30)")
        child=subprocess.Popen([sys.executable,str(fake)])
        try:
            old=dict(pid=child.pid,start_ticks=a.proc(child.pid)[0],version=a.OLD)
            self.save(a.STATE/"daemon_identity_v06.json",old)
            d=dict(self.d,MainPID=str(child.pid))
            def props():
                return dict(d,ExecStart=str(self.p/a.ENTRY) if a.DROP.exists() else str(fake))
            def stage(dest):a.DROP.write_text("mock")
            with patch.object(a,"write_drop",stage),patch.object(a,"props",props),patch.object(a,"ctl") as ctl,patch.object(a,"active") as active:
                with patch.object(a,"idle",side_effect=[True,True,False]):
                    self.assertFalse(a.switch(self.p,old))
                    self.assertFalse(a.DROP.exists())
                    self.assertNotIn(unittest.mock.call("restart",a.UNIT),ctl.call_args_list)
                with patch.object(a,"idle",return_value=True):
                    active.side_effect=[RuntimeError('mock activation failure'),None]
                    with self.assertRaises(RuntimeError):a.switch(self.p,old)
                    self.assertFalse(a.DROP.exists())
                    self.assertEqual(active.call_args.args[0],a.OLD)
                    active.side_effect=None
                    self.assertTrue(a.switch(self.p,old))
                    self.assertEqual(active.call_args.args[0],a.VERSION)
            self.assertIsNone(child.poll())
        finally:
            child.kill()
            child.wait()
if __name__=="__main__":unittest.main(verbosity=2)
