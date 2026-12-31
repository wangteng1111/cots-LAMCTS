"""Portable source, permission and frozen-cohort checks."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import nice_et41_dino as d


class DinoTests(unittest.TestCase):
    def test_check_head(self):
        valid=dict(in_features=768,out_features=1000,config_metadata=dict(
            model_name="dinov3_vitb16",image_size=512),trial_params=dict(total_steps=25040))
        d.check_head_config(valid)
        for k,v in [("in_features",384),("out_features",1001),("trial_params",dict(total_steps=0))]:
            with self.assertRaises(ValueError):
                d.check_head_config(dict(valid,**{k:v}))
        for k,v in [("image_size",224),("model_name","dinov3_vits16")]:
            c=copy.deepcopy(valid)
            c["config_metadata"][k]=v
            with self.assertRaises(ValueError):
                d.check_head_config(c)

    def test_no_download_when_credential_missing(self):
        mock=SimpleNamespace(HfApi=lambda *a,**kw:self.fail("unexpected gated request"))
        with patch.dict(sys.modules,huggingface_hub=mock):
            self.assertEqual(d.backbone(None,None,False)[1]["state"],"no_cache_or_credential")

    def test_no_unapproved_download(self):
        mock=SimpleNamespace(hf_hub_download=lambda *a,**kw:self.fail("unexpected download"))
        with patch.dict(sys.modules,huggingface_hub=mock):
            for repo,rev,auth in [(d.HEAD,d.REV,True),(d.HEAD,"a"*40,False),
                                  (d.BACK,d.REV,False),("unverified",d.REV,True)]:
                with self.assertRaises(ValueError):
                    d.download(None,repo,rev,auth)

    def test_frozen_labels(self):
        class Data:
            def __len__(self):
                return len(self.samples)
        ds=Data()
        ds.classes=["n%08d"%k for k in range(1000)]
        ds.class_to_idx={x:i for i,x in enumerate(ds.classes)}
        ds.targets=[k//50 for k in range(50000)]
        ds.samples=[(str(k),t) for k,t in enumerate(ds.targets)]
        with patch.object(d,"SYNSETS",d.audit.canonical(ds.classes)):
            idx=d.check_classes(ds)
            self.assertEqual(idx,d.check_classes(ds))
            self.assertEqual(len(set(idx)),5000)
            ds.targets[0]=33
            with self.assertRaises(ValueError):
                d.check_classes(ds)
            ds.targets[0]=0
            ds.classes.reverse()
            with self.assertRaises(ValueError):
                d.check_classes(ds)

    def test_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            job=Path(tmp)/(d.PREFIX+"r2")
            job.mkdir()
            req=dict(job_id=job.name,code_commit="f"*40,entrypoint="scripts/cuda_venv_exec.py",
                     args=["validation/nice_et41_dino.py"])
            req["request_sha256"]=d.audit.digest(json.dumps(req,sort_keys=True).encode())
            (job/"worker-request.json").write_text(json.dumps(req))
            env=dict(COTS_JOB_ID=job.name,COTS_JOB_DIR=str(job),
                     COTS_JOB_ARTIFACT_DIR=str(job/"artifacts"),COTS_GIT_COMMIT="f"*40)
            with patch.dict(os.environ,env):
                self.assertEqual(d.identity()[0],job)
                os.environ["COTS_GIT_COMMIT"]="b"*40
                with self.assertRaises(ValueError):
                    d.identity()


if __name__=="__main__":
    unittest.main()
