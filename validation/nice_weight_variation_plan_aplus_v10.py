#!/usr/bin/env python3
"""NICE Plan A+ v1.0; independent static weight perturbation; no training or calibration."""
import os,sys,time,json,math,hashlib,random,subprocess,traceback,contextlib,io,csv,statistics,importlib.util
from pathlib import Path
JOB=Path(os.environ["COTS_JOB_DIR"]); ART=Path(os.environ["COTS_JOB_ARTIFACT_DIR"])
CACHE=JOB/"benchmark-cache"; CACHE.mkdir(exist_ok=True); ART.mkdir(exist_ok=True)
LEVELS=[10,50,100,20,30,70,90,40,60,80]
MODELS={"resnet":5000,"efficientnet":5000,"mobilenet":5000,"convnext":5000,"swin":5000,"distilbert":872,"clip":5000,"dino":5000,"qwen":8192,"yolov8":1000,"yolov10":1000}
PLAN={
"resnet":("resnet50.a1_in1k","ImageNet-1K val","top1"),
"efficientnet":("efficientnet_b0.ra_in1k","ImageNet-1K val","top1"),
"mobilenet":("mobilenetv3_large_100.ra_in1k","ImageNet-1K val","top1"),
"convnext":("convnext_tiny.fb_in1k","ImageNet-1K val","top1"),
"swin":("swin_tiny_patch4_window7_224.ms_in1k","ImageNet-1K val","top1"),
"distilbert":("distilbert/distilbert-base-uncased-finetuned-sst-2-english","GLUE SST-2 validation","accuracy"),
"clip":("openai/clip-vit-base-patch32","ImageNet-1K val","zero-shot top1"),
"dino":("facebookresearch/dinov2:main/dinov2_vits14_lc","ImageNet-1K val","top1"),
"qwen":("Qwen/Qwen2.5-0.5B","WikiText-2 raw test","inverse perplexity"),
"yolov8":("yolov8s.pt","COCO val2017","mAP50-95"),
"yolov10":("yolov10s.pt","COCO val2017","mAP50-95")}
FLOORS={"resnet":.70,"efficientnet":.70,"mobilenet":.65,"convnext":.75,"swin":.75,"distilbert":.85,"clip":.45,"dino":.65,"qwen":0.,"yolov8":.35,"yolov10":.35}
def atom(p,o):
    p=Path(p); t=p.with_name(p.name+".tmp"); t.write_text(json.dumps(o,indent=2,allow_nan=False)+"\n"); os.replace(t,p)
def log(*a):print(*a,flush=True)
def digest(a):return hashlib.sha256(json.dumps(a,sort_keys=True).encode()).hexdigest()
def seed(model,a,k):return int(digest([model,a,k,20261201])[:15],16)
def deadline():return float(os.environ["NICE_DEADLINE"])
def check():
    if time.time()>deadline():raise TimeoutError("experiment wall-clock budget reached")
def download(url,p):
    p=Path(p)
    if not p.exists():
        check(); t=p.with_suffix(p.suffix+".part")
        subprocess.run(["curl","-fL","--retry","2","--connect-timeout","20","--max-time",str(max(1,min(2400,int(deadline()-time.time())))),"-o",str(t),url],check=True)
        os.replace(t,p)
    return p
def setup():
    previous=JOB.parent/"nice-weight-variation-plan-a-20261201-v11"/"nice-venv/bin/python"
    if previous.is_file():
        subprocess.run([str(previous),"-c","import torch,timm,ultralytics,transformers,datasets,pycocotools; assert torch.cuda.is_available()"],check=True)
        return previous
    import site
    v=JOB/"nice-venv"
    subprocess.run([sys.executable,"-m","venv","--system-site-packages",str(v)],check=True)
    py=v/"bin/python"
    paths=[p for p in site.getsitepackages() if Path(p).is_dir()]
    target=subprocess.check_output([str(py),"-c","import sysconfig;print(sysconfig.get_path('purelib'))"],text=True).strip()
    Path(target,"original-cuda-venv.pth").write_text("\n".join(paths)+"\n")
    subprocess.run([str(py),"-c","import torch;print(torch.__version__,torch.cuda.is_available(),torch.cuda.get_device_name(0))"],check=True)
    # Install in isolated environment, never change existing CUDA venv.
    pkgs=["timm==1.0.22","ultralytics==8.3.228","transformers==4.57.3","datasets==4.4.1","pycocotools>=2.0.8"]
    subprocess.run([str(py),"-m","pip","install","--disable-pip-version-check",*pkgs],check=True,timeout=2400)
    return py
def find_imagenet(transform):
    """Read canonical CLS validation data without moving or modifying dataset files."""
    import re
    import xml.etree.ElementTree as ET
    from torchvision.datasets import ImageFolder
    from PIL import Image
    root=Path("/mnt/data/share/datasets/ILSVRC")
    cls=root/"Data/CLS"
    candidates=[cls/"val",cls/"validation",root/"Data/CLS-LOC/val"]
    for env in ("IMAGENET_VAL_DIR","IMAGENET_ROOT"):
        if os.environ.get(env):
            p=Path(os.environ[env]);candidates.extend([p,p/"val"])
    syn=lambda x: bool(re.fullmatch(r"n[0-9]{8}",x))
    for p in candidates:
        if not p.is_dir():continue
        dirs=[x for x in p.iterdir() if x.is_dir() and syn(x.name)]
        if len(dirs)==1000:
            log("ImageNet organized validation:",p)
            return ImageFolder(str(p),transform=transform)
        images=sorted(x for x in p.iterdir() if x.is_file() and x.suffix.lower() in (".jpeg",".jpg",".png"))
        if len(images)!=50000:continue
        labels=None;source=None
        # ILSVRC classification validation XML, not DET annotations.
        for ann in [root/"Annotations/CLS/val",root/"Annotations/CLS-LOC/val",cls/"Annotations/val"]:
            if not ann.is_dir():continue
            try:
                out=[]
                for img in images:
                    node=ET.parse(ann/(img.stem+".xml"))
                    names={e.text.strip() for e in node.findall(".//object/name") if e.text and syn(e.text.strip())}
                    if len(names)!=1:raise ValueError("classification annotation not unambiguous: "+img.name)
                    out.append(next(iter(names)))
                labels=out;source=str(ann);break
            except (OSError,ET.ParseError,ValueError) as e:log("ImageNet XML unavailable:",repr(e))
        if labels is None:
            # Official ILSVRC2012 devkit integer ground truth + meta.mat ID-to-WNID.
            gtfiles=sorted(root.rglob("ILSVRC2012_validation_ground_truth.txt"))
            metafiles=sorted(root.rglob("meta.mat"))
            if gtfiles and metafiles:
                from scipy.io import loadmat
                for gt in gtfiles:
                    for meta in metafiles:
                        try:
                            entries=loadmat(str(meta),squeeze_me=True,struct_as_record=False)["synsets"]
                            ids={int(e.ILSVRC2012_ID):str(e.WNID) for e in entries if int(e.num_children)==0}
                            raw=[int(x) for x in gt.read_text().split()]
                            if len(raw)!=50000:continue
                            indices=[int(re.fullmatch(r"ILSVRC2012_val_([0-9]{8})",im.stem).group(1)) for im in images]
                            if sorted(indices)!=list(range(1,50001)):continue
                            labels=[ids[raw[i-1]] for i in indices];source=str(gt)+" + "+str(meta);break
                        except Exception as e:log("ImageNet devkit mapping unavailable:",repr(e))
                    if labels is not None:break
        if labels is None:raise FileNotFoundError("Flat 50,000-image CLS validation set found but no verified XML or ILSVRC2012 devkit label mapping: "+str(p))
        from collections import Counter
        counts=Counter(labels)
        if len(counts)!=1000 or set(counts.values())!={50} or not all(syn(x) for x in counts):
            raise ValueError("ImageNet validation labels must contain exactly 1000 synsets x 50 images")
        train=p.parent/"train"
        if train.is_dir():
            train_classes={x.name for x in train.iterdir() if x.is_dir() and syn(x.name)}
            if len(train_classes)==1000 and train_classes!=set(counts):raise ValueError("validation/train synset mismatch")
        class FlatValidation:
            def __init__(self):
                self.root=str(p);self.classes=sorted(counts);self.class_to_idx={c:i for i,c in enumerate(self.classes)}
                self.samples=[(str(img),self.class_to_idx[c]) for img,c in zip(images,labels)]
                self.targets=[y for _,y in self.samples]
            def __len__(self):return len(self.samples)
            def __getitem__(self,i):
                path,y=self.samples[i]
                with Image.open(path) as im:return transform(im.convert("RGB")),y
        log("ImageNet flat validation:",p,"labels:",source)
        atom(ART/"imagenet_validation_source.json",{"images":str(p),"labels":source,"samples":50000,"classes":1000})
        return FlatValidation()
    raise FileNotFoundError("No canonical 50,000-image classification validation set under "+str(cls)+"; DET and training data are excluded.")
def init_torch(gpu):
    global torch,np
    import torch,numpy as np
    torch.cuda.set_device(gpu); torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    log("GPU",gpu,torch.cuda.get_device_name(gpu),torch.__version__)
    return torch.device("cuda",gpu)
class Perturb:
    def __init__(self,model):
        from torch import nn
        seen=set(); self.items=[]
        for name,m in model.named_modules():
            if isinstance(m,(nn.Linear,nn.Conv1d,nn.Conv2d,nn.Conv3d)):
                p=m.weight
                if id(p) not in seen: self.items.append((name+".weight",p,p.detach().float().clone()));seen.add(id(p))
            if isinstance(m,nn.MultiheadAttention) and m.in_proj_weight is not None:
                p=m.in_proj_weight
                if id(p) not in seen:self.items.append((name+".in_proj_weight",p,p.detach().float().clone()));seen.add(id(p))
        if not self.items:raise RuntimeError("no eligible weights")
        self.count=sum(p.numel() for _,p,_ in self.items)
    def apply(self,alpha,s):
        with torch.no_grad():
            for i,(name,p,w) in enumerate(self.items):
                if alpha==0:p.copy_(w);continue
                g=torch.Generator(device=w.device);g.manual_seed((s+i)%(2**63-1))
                z=torch.randn(w.shape,device=w.device,dtype=torch.float32,generator=g)
                p.copy_(w*(1+alpha*z))
class Vision:
    def __init__(self,name,dev):
        import timm
        from timm.data import resolve_model_data_config,create_transform
        from torchvision.datasets import ImageFolder
        self.dev=dev;self.name=name
        if name=="dino":
            self.model=torch.hub.load("facebookresearch/dinov2","dinov2_vits14_lc",trust_repo=True).eval().to(dev)
            cfg={"input_size":(3,224,224),"mean":(.485,.456,.406),"std":(.229,.224,.225),"interpolation":"bicubic","crop_pct":.875}
        else:
            self.model=timm.create_model(PLAN[name][0],pretrained=True).eval().to(dev)
            cfg=resolve_model_data_config(self.model)
        tf=create_transform(**cfg,is_training=False)
        self.ds=find_imagenet(tf)
        if len(self.ds)!=50000 or len(self.ds.classes)!=1000:raise ValueError("ImageNet validation layout/count not canonical")
        if any(len(c)!=9 or not c.startswith("n") for c in self.ds.classes):raise ValueError("ImageNet labels not canonical synsets")
        groups=[[] for i in range(1000)]
        for i,y in enumerate(self.ds.targets):groups[y].append(i)
        if any(len(g)!=50 for g in groups):raise ValueError("ImageNet validation class counts not canonical")
        r=random.Random(20261201); self.idx=sorted(i for g in groups for i in r.sample(g,5))
        manifest=[str(Path(self.ds.samples[i][0]).relative_to(self.ds.root)) for i in self.idx]
        self.manifest=digest(manifest);atom(ART/(name+"_manifest.json"),{"samples":manifest,"sha256":self.manifest,"class_to_idx":self.ds.class_to_idx,"data_config":cfg})
        self.pert=Perturb(self.model);self.model.half()
        self.batch=128
        self.cache=None
    def eval(self,full=False):
        from torch.utils.data import DataLoader,Subset
        if not full and self.cache is not None:
            batches=self.cache
        else:
            ds=self.ds if full else Subset(self.ds,self.idx)
            batches=DataLoader(ds,batch_size=self.batch,shuffle=False,num_workers=8,pin_memory=True)
        total=correct=0;cached=[]
        with torch.inference_mode():
            for x,y in batches:
                check()
                x=x.to(self.dev,dtype=torch.float16,non_blocking=True);y=y.to(self.dev,non_blocking=True)
                if not full and self.cache is None:cached.append((x,y))
                pred=self.model(x).argmax(1);correct+=int((pred==y).sum());total+=y.numel()
        if not full and self.cache is None:self.cache=cached
        return correct/total
class Bert:
    def __init__(self,name,dev):
        from transformers import AutoTokenizer,AutoModelForSequenceClassification
        from datasets import load_dataset
        self.dev=dev
        tok=AutoTokenizer.from_pretrained(PLAN[name][0])
        self.model=AutoModelForSequenceClassification.from_pretrained(PLAN[name][0]).eval().to(dev)
        self.pert=Perturb(self.model); self.model.half()
        ds=load_dataset("nyu-mll/glue","sst2",split="validation")
        if len(ds)!=872:raise ValueError("SST-2 validation count mismatch")
        manifest=[{"idx":int(i),"label":int(y),"sentence":s} for i,y,s in zip(ds["idx"],ds["label"],ds["sentence"])]
        self.manifest=digest(manifest);atom(ART/(name+"_manifest.json"),{"samples":manifest,"sha256":self.manifest})
        self.batches=[]
        for i in range(0,len(ds),64):
            p=ds[i:i+64];x=tok(p["sentence"],padding=True,truncation=True,max_length=128,return_tensors="pt")
            self.batches.append(({k:v.to(dev) for k,v in x.items()},torch.tensor(p["label"],device=dev)))
    def eval(self,full=False):
        c=n=0
        with torch.inference_mode():
            for x,y in self.batches:
                check(); c+=int((self.model(**x).logits.argmax(1)==y).sum());n+=y.numel()
        return c/n
class Yolo:
    def __init__(self,name,dev):
        from ultralytics import YOLO
        from pycocotools.coco import COCO
        self.dev=dev; self.name=name; self.model=YOLO(PLAN[name][0]).model.eval().to(dev)
        self.pert=Perturb(self.model);self.model.half()
        root=CACHE/"coco";root.mkdir(exist_ok=True)
        possible=[os.environ.get("COCO_ROOT"),"/mnt/data/share/datasets/coco","/mnt/data/share/datasets/COCO","/data/coco","/datasets/coco","/mnt/data/coco",str(Path.home()/"datasets/coco"),str(Path.home()/"data/coco"),str(Path.home()/".cache/coco")]
        for p in possible:
            if p and (Path(p)/"val2017").is_dir() and (Path(p)/"annotations/instances_val2017.json").is_file():root=Path(p);break
        else:
            raise FileNotFoundError("COCO val2017 and instances_val2017.json must be installed locally; no auto-download")
        self.root=root;self.coco=COCO(str(root/"annotations/instances_val2017.json"))
        self.all=sorted(self.coco.getImgIds());self.cats=sorted(self.coco.getCatIds())
        if len(self.all)!=5000 or len(self.cats)!=80:raise ValueError("COCO validation count mismatch")
        ids=list(self.all);random.Random(20261201).shuffle(ids)
        chosen=[];covered=set()
        for i in ids:
            cats={a["category_id"] for a in self.coco.imgToAnns[i]}
            if cats-covered:chosen.append(i);covered|=cats
        self.idx=sorted(chosen+[i for i in ids if i not in set(chosen)][:1000-len(chosen)])
        if len(covered)!=80:raise ValueError("COCO subset lacks category")
        self.manifest=digest(self.idx);atom(ART/(name+"_manifest.json"),{"image_ids":self.idx,"sha256":self.manifest,"categories":self.cats})
        self.cache=None
    def prep(self,i):
        import cv2
        from ultralytics.data.augment import LetterBox
        info=self.coco.imgs[i];im=cv2.imread(str(self.root/"val2017"/info["file_name"]))
        if im is None:raise FileNotFoundError(info["file_name"])
        h,w=im.shape[:2]; lb=LetterBox(new_shape=(640,640),auto=False,scaleup=True)
        x=lb(image=im);r=min(640/h,640/w); pad=(round((640-round(w*r))/2-0.1),round((640-round(h*r))/2-0.1))
        x=np.ascontiguousarray(x[:,:,::-1].transpose(2,0,1))
        return x,(i,h,w,r,pad)
    def eval(self,full=False):
        from pycocotools.cocoeval import COCOeval
        try:from ultralytics.utils.nms import non_max_suppression
        except ImportError:from ultralytics.utils.ops import non_max_suppression
        from concurrent.futures import ThreadPoolExecutor
        ids=self.all if full else self.idx; predictions=[]
        cache=self.cache if not full else None
        new=[]
        with torch.inference_mode(),ThreadPoolExecutor(8) as pool:
            for offset in range(0,len(ids),32):
                check()
                if cache is not None:x,meta=cache[offset//32]
                else:
                    b=list(pool.map(self.prep,ids[offset:offset+32]));x=torch.from_numpy(np.stack([v[0] for v in b])).to(self.dev);meta=[v[1] for v in b]
                    if not full:new.append((x,meta))
                pred=self.model(x.half()/255)
                if self.name=="yolov10":
                    p=pred[0] if isinstance(pred,(tuple,list)) else pred
                    if p.ndim!=3 or p.shape[-1]!=6:raise RuntimeError("unexpected YOLOv10 end-to-end output shape "+str(p.shape))
                    out=[a[a[:,4]>.001][:300] for a in p]
                else:
                    out=non_max_suppression(pred,conf_thres=0.001,iou_thres=0.7,max_det=300,nc=80,multi_label=True,max_time_img=10.0)
                for detections,(i,h,w,r,(px,py)) in zip(out,meta):
                    if detections.numel()==0:continue
                    a=detections.detach().float().cpu().numpy()
                    a[:,[0,2]]=(a[:,[0,2]]-px)/r;a[:,[1,3]]=(a[:,[1,3]]-py)/r
                    a[:,[0,2]]=np.clip(a[:,[0,2]],0,w);a[:,[1,3]]=np.clip(a[:,[1,3]],0,h)
                    for x1,y1,x2,y2,score,c in a:
                        if np.isfinite([x1,y1,x2,y2,score,c]).all() and x2>x1 and y2>y1 and 0<=int(c)<80:
                            predictions.append({"image_id":i,"category_id":self.cats[int(c)],"bbox":[float(x1),float(y1),float(x2-x1),float(y2-y1)],"score":float(score)})
        if not full and self.cache is None:self.cache=new
        if not predictions:return 0.
        with contextlib.redirect_stdout(io.StringIO()):
            dt=self.coco.loadRes(predictions);e=COCOeval(self.coco,dt,"bbox");e.params.imgIds=ids;e.evaluate();e.accumulate();e.summarize()
        return max(0.,float(e.stats[0]))
class Clip(Vision):
    def __init__(self,name,dev):
        from transformers import CLIPModel,CLIPTokenizerFast,CLIPImageProcessor
        from torchvision.models import ResNet50_Weights
        from torchvision import transforms
        from torchvision.transforms import InterpolationMode
        self.dev=dev;self.name=name
        self.model=CLIPModel.from_pretrained(PLAN[name][0]).eval().to(dev)
        tok=CLIPTokenizerFast.from_pretrained(PLAN[name][0])
        proc=CLIPImageProcessor.from_pretrained(PLAN[name][0])
        cfg={"input_size":[3,224,224],"mean":proc.image_mean,"std":proc.image_std,"prompt":"a photo of a {}."}
        tf=transforms.Compose([transforms.Resize(224,interpolation=InterpolationMode.BICUBIC),transforms.CenterCrop(224),transforms.ToTensor(),transforms.Normalize(proc.image_mean,proc.image_std)])
        self.ds=find_imagenet(tf)
        groups=[[] for _ in range(1000)]
        for i,y in enumerate(self.ds.targets):groups[y].append(i)
        if len(self.ds)!=50000 or any(len(g)!=50 for g in groups):raise ValueError("invalid ImageNet layout")
        r=random.Random(20261201);self.idx=sorted(i for g in groups for i in r.sample(g,5))
        manifest=[str(Path(self.ds.samples[i][0]).relative_to(self.ds.root)) for i in self.idx]
        self.manifest=digest(manifest)
        labels=ResNet50_Weights.IMAGENET1K_V1.meta["categories"]
        prompts=["a photo of a "+x+"." for x in labels]
        atom(ART/(name+"_manifest.json"),{"samples":manifest,"sha256":self.manifest,"class_to_idx":self.ds.class_to_idx,"prompts":prompts,"data_config":cfg})
        self.tokens={k:v.to(dev) for k,v in tok(prompts,padding=True,truncation=True,return_tensors="pt").items()}
        self.pert=Perturb(self.model);self.model.half();self.cache=None;self.batch=128
    def eval(self,full=False):
        from torch.utils.data import DataLoader,Subset
        import torch.nn.functional as F
        batches=self.cache if not full and self.cache is not None else DataLoader(self.ds if full else Subset(self.ds,self.idx),batch_size=self.batch,shuffle=False,num_workers=8,pin_memory=True)
        c=n=0;new=[]
        with torch.inference_mode():
            t=self.model.text_model(**self.tokens).pooler_output
            t=F.normalize(self.model.text_projection(t).float(),dim=-1)
            for x,y in batches:
                check();x=x.to(self.dev,dtype=torch.float16,non_blocking=True);y=y.to(self.dev,non_blocking=True)
                if not full and self.cache is None:new.append((x,y))
                v=self.model.vision_model(pixel_values=x).pooler_output
                v=F.normalize(self.model.visual_projection(v).float(),dim=-1)
                c+=int(((v@t.T).argmax(1)==y).sum());n+=y.numel()
        if not full and self.cache is None:self.cache=new
        return c/n
class Qwen:
    def __init__(self,name,dev):
        from transformers import AutoTokenizer,AutoModelForCausalLM
        from datasets import load_dataset
        self.dev=dev
        tok=AutoTokenizer.from_pretrained(PLAN[name][0])
        self.model=AutoModelForCausalLM.from_pretrained(PLAN[name][0],torch_dtype=torch.float32).eval().to(dev)
        ds=load_dataset("Salesforce/wikitext","wikitext-2-raw-v1",split="test")
        ids=tok("\n\n".join(ds["text"]),add_special_tokens=False,return_tensors="pt")["input_ids"][0]
        if ids.numel()<8192:raise ValueError("WikiText too short")
        self.full=ids;self.sub=ids[:8192];self.manifest=digest(self.sub.tolist())
        atom(ART/(name+"_manifest.json"),{"token_ids":self.sub.tolist(),"sha256":self.manifest,"full_tokens":ids.numel(),"window":512,"metric":"inverse perplexity; disjoint windows; first token per window excluded"})
        self.pert=Perturb(self.model);self.model.half()
    def eval(self,full=False):
        import torch.nn.functional as F
        ids=self.full if full else self.sub
        nll=0.;n=0
        with torch.inference_mode():
            for i in range(0,len(ids),512):
                check();x=ids[i:i+512].to(self.dev).unsqueeze(0)
                if x.shape[1]<2:continue
                logits=self.model(input_ids=x,use_cache=False).logits[:,:-1].float()
                loss=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),x[:,1:].reshape(-1),reduction="sum")
                nll+=float(loss);n+=x.shape[1]-1
        if not math.isfinite(nll):raise RuntimeError("nonfinite NLL")
        return math.exp(-nll/n)

def aggregate(name,rows,p0):
    results={}
    for a in LEVELS:
        v=[r["score"] for r in rows if r["sigma_pct"]==a]
        if not v:continue
        # Incomplete cohorts are clearly marked, never presented as 100-trial minima.
        results[str(a)]={"n":len(v),"complete":len(v)==100,"minimum":min(v),"normalized_minimum":min(v)/p0 if p0 else None,"mean":statistics.mean(v),"median":statistics.median(v),"std":statistics.stdev(v) if len(v)>1 else 0.,"yield":{str(t):sum(x>=p0*t/100 for x in v)/len(v) for t in [90,95,99]}}
    atom(ART/(name+"_summary.json"),{"model":name,"baseline_subset":p0,"levels":results,"timestamp":time.time()})
def run_model(name,dev):
    check();log("PREP",name);t=time.monotonic()
    # Use FP32 pristine weight copies and the same FP16 numerical inference baseline for all trials.
    m=Yolo(name,dev) if name.startswith("yolo") else Bert(name,dev) if name=="distilbert" else Clip(name,dev) if name=="clip" else Qwen(name,dev) if name=="qwen" else Vision(name,dev)
    p0full=m.eval(full=True);p0=m.eval()
    atom(ART/(name+"_baseline.json"),{"model":name,"checkpoint":PLAN[name][0],"dataset":PLAN[name][1],"metric":PLAN[name][2],"full":p0full,"subset":p0,"subset_size":MODELS[name],"manifest_sha256":m.manifest,"perturbed_parameters":m.pert.count,"precision":"FP16 inference; FP32 relative weight variation","parameters":[{"name":n,"shape":list(w.shape)} for n,p,w in m.pert.items],"setup_seconds":time.monotonic()-t})
    floor=FLOORS[name]
    if not math.isfinite(p0full) or p0full<floor or p0<=0:raise RuntimeError("clean baseline below sanity floor; no noisy runs accepted")
    log("BASELINE",name,p0full,p0)
    rows=[];p=ART/(name+"_raw.jsonl")
    if p.exists(): rows=[json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    done={(r["sigma_pct"],r["trial"]) for r in rows}
    for a in [10,50,100]:
        k=0
        if (a,k) in done:continue
        check();s=seed(name,a,k);t=time.monotonic();m.pert.apply(a/100,s);score=m.eval()
        row={"model":name,"sigma_pct":a,"trial":k,"seed":s,"score":score,"seconds":time.monotonic()-t,"manifest_sha256":m.manifest}
        with p.open("a") as f:f.write(json.dumps(row)+"\n");f.flush();os.fsync(f.fileno())
        if not math.isfinite(score):raise RuntimeError("nonfinite evaluation metric")
        rows.append(row);done.add((a,k));aggregate(name,rows,p0)
    pilot=[r for r in rows if r["trial"]==0]
    atom(ART/(name+"_pilot.json"),{"model":name,"trials":pilot,"estimated_gpu_hours":statistics.mean(r["seconds"] for r in pilot)*1000/3600,"timestamp":time.time()})
    yield "pilot"
    for a in LEVELS:
        for k in range(100):
            if (a,k) in done:continue
            check();s=seed(name,a,k);t=time.monotonic();m.pert.apply(a/100,s);score=m.eval()
            if not math.isfinite(score):raise RuntimeError("nonfinite evaluation metric")
            row={"model":name,"sigma_pct":a,"trial":k,"seed":s,"score":score,"seconds":time.monotonic()-t,"manifest_sha256":m.manifest}
            with p.open("a") as f:f.write(json.dumps(row)+"\n");f.flush();os.fsync(f.fileno())
            rows.append(row);done.add((a,k))
            if k%5==0 or k==99:aggregate(name,rows,p0);log("PROGRESS",name,a,k+1,len(rows),score)
        aggregate(name,rows,p0)
        yield str(a)
def worker(gpu,names):
    dev=init_torch(gpu)
    import gc
    for name in names:
        if time.time()>=deadline():break
        try:
            for stage in run_model(name,dev):pass
        except Exception as e:
            log("BLOCKED",name,repr(e));atom(ART/(name+"_error.json"),{"model":name,"error":repr(e),"traceback":traceback.format_exc(),"timestamp":time.time()})
        finally:
            gc.collect();torch.cuda.empty_cache()
def main():
    if len(sys.argv)>1 and sys.argv[1]=="worker":
        worker(int(sys.argv[2]),sys.argv[3:]);return
    os.environ["NICE_DEADLINE"]=str(time.time()+7*3600+45*60)
    os.environ["HF_HOME"]=str(JOB.parent/"nice-weight-variation-plan-a-20261201-v11"/"benchmark-cache/huggingface")
    os.environ["PIP_CACHE_DIR"]=str(CACHE/"pip")
    os.environ["YOLO_CONFIG_DIR"]=str(CACHE/"ultralytics")
    os.environ["XDG_CACHE_HOME"]=str(CACHE/"xdg")
    os.environ["TOKENIZERS_PARALLELISM"]="false"
    atom(ART/"plan.json",{"version":"A+1.0","imagenet_search_root":"/mnt/data/share/datasets/ILSVRC/Data/CLS","models":PLAN,"subset_sizes":MODELS,"levels":LEVELS,"trials_per_level":100,"seed":20261201,"deadline_unix":deadline(),"commit":os.environ.get("COTS_GIT_COMMIT"),"variation":"independent static Gaussian on Conv/Linear/MHA projection weights only"})
    try:py=setup()
    except Exception as e:
        atom(ART/"setup_error.json",{"error":repr(e),"traceback":traceback.format_exc(),"timestamp":time.time()});raise
    procs=[subprocess.Popen([str(py),"-u",__file__,"worker",str(gpu),*names]) for gpu,names in [(0,["resnet","efficientnet","mobilenet","yolov8","yolov10","clip"]),(1,["convnext","swin","distilbert","dino","qwen"])]]
    for p in procs:p.wait()
    complete={}
    for name in MODELS:
        f=ART/(name+"_summary.json")
        complete[name]=sum(int(v["complete"]) for v in json.loads(f.read_text())["levels"].values()) if f.exists() else 0
    atom(ART/"completion.json",{"completed_levels":complete,"all_complete":all(v==10 for v in complete.values()),"timestamp":time.time()})
    log("COMPLETION",complete)
    if not all(v==10 for v in complete.values()):sys.exit(2)
if __name__=="__main__":main()
