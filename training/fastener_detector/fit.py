"""Train from initialised weights. Only train and development roots are accepted."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
from PIL import Image
from safetensors.torch import save_file
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .model import ARCH, HEIGHT_SCALE_M, INPUT_SIZE, SIZE_SCALE_MM, FastenerNet, frame
from .panel import CAMERAS, FAMILIES, PACK_SHA


class Examples(Dataset):
    def __init__(self, source, expected):
        self.rows = []
        manifest = json.loads((source/"manifest.json").read_text())
        if manifest["split"] != expected or manifest["pack"] != PACK_SHA:
            raise ValueError("Wrong training/development data")
        self.parents = {r["seed"] for r in manifest["parents"]}
        obs = json.loads((source/"observations.json").read_text())
        truth = json.loads((source/"truth.json").read_text())
        for row, target in zip(obs,truth,strict=True):
            assert (row["parent"],row["pose"]) == (target["parent"],target["pose"])
            labels = np.zeros((len(target["parts"])+1,7),np.float32)
            for part in target["parts"].values():
                axis = part["axis"]
                a = math.atan2(axis[1],axis[0])
                labels[part["id"]] = [FAMILIES.index(part["kind"])+1,part["size_mm"]/SIZE_SCALE_MM,
                    part["elevation_deg"]/90.,part["xyz"][2]/HEIGHT_SCALE_M,math.cos(2*a),math.sin(2*a),
                    part["elevation_deg"]<70]
            for view in CAMERAS:
                with Image.open(source/row["images"][view]) as image:
                    data = frame(np.asarray(image.convert("RGB")),view)
                with Image.open(source/target["masks"][view]) as image:
                    ids = cv2.resize(np.asarray(image),INPUT_SIZE,interpolation=cv2.INTER_NEAREST)
                self.rows.append((data.astype(np.float16),ids,labels))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,i):
        data,ids,labels = self.rows[i]
        dense = labels[ids].transpose(2,0,1)
        return data,dense


def objective(output, label):
    truth = label[:,0].long()
    target_onehot = F.one_hot(truth,num_classes=4).permute(0,3,1,2)
    ce = F.cross_entropy(output[:,:4],truth,weight=output.new_tensor([.12,1,1,1]))
    probabilities = output[:,:4].softmax(1)[:,1:]
    relevant = target_onehot[:,1:].float()
    overlap = (probabilities*relevant).sum((0,2,3))
    dice = (2*overlap+1)/(probabilities.sum((0,2,3))+relevant.sum((0,2,3))+1)
    fg = truth>0
    errors = F.smooth_l1_loss(output[:,4:],label[:,1:6],reduction="none",beta=.15)
    active = fg.unsqueeze(1) * torch.cat((torch.ones_like(label[:,1:4]),
                                         label[:,6:7].expand(-1,2,-1,-1)),dim=1)
    metrics = (errors*active).sum()/active.sum().clamp(min=1.)
    return ce + .8*(1-dice.mean()) + .9*metrics


@torch.inference_mode()
def validate(model, loader):
    model.eval()
    counts = torch.zeros((3,3),device="cuda")
    for x,label in loader:
        y = model(x.to("cuda",dtype=torch.float32,non_blocking=True))
        y = y[:,:4].argmax(1)
        label = label[:,0].to("cuda",non_blocking=True)
        for i in range(3):
            here,there = y==i+1,label==i+1
            counts[i] += torch.stack(((here&there).sum(),here.sum(),there.sum()))
    return ((2*counts[:,0]+1)/(counts[:,1]+counts[:,2]+1)).tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--epochs",type=int,default=28)
    args=p.parse_args()
    torch.manual_seed(3401)
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(1)
    started = monotonic()
    train = Examples(args.data/"train","train")
    dev = Examples(args.data/"dev","dev")
    if train.parents & dev.parents:
        raise ValueError("Overlapping parent layouts")
    train_batches = DataLoader(train,batch_size=12,shuffle=True,pin_memory=True)
    dev_batches = DataLoader(dev,batch_size=12,pin_memory=True)
    model = FastenerNet().cuda()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.015)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.epochs,eta_min=.00015)
    args.out.mkdir(parents=True,exist_ok=False)
    history = []
    best = -1.
    print("READY",json.dumps(dict(train_views=len(train),dev_views=len(dev),
           params=sum(p.numel() for p in model.parameters()),device=torch.cuda.get_device_name(),
           torch=torch.__version__)),flush=True)
    for epoch in range(1,args.epochs+1):
        t0 = monotonic()
        model.train()
        losses = 0.
        for x,y in train_batches:
            x=x.to("cuda",dtype=torch.float32,non_blocking=True)
            y=y.to("cuda",non_blocking=True)
            strength = (torch.rand((len(x),3,1,1),device="cuda")-.5)*.22 + 1
            x[:,:3] = (x[:,:3]*strength).clamp(0,1)
            optimizer.zero_grad(set_to_none=True)
            out = model(x)
            loss = objective(out,y)
            loss.backward()
            optimizer.step()
            losses += loss.detach().item()
        decay.step()
        validation = validate(model,dev_batches)
        record = dict(epoch=epoch,train_loss=losses/len(train_batches),dev_dice=validation,seconds=monotonic()-t0)
        history.append(record)
        print("EPOCH",json.dumps(record),flush=True)
        value = sum(validation)/len(validation)
        if value > best:
            best = value
            epoch_best = epoch
            path = args.out/"fastener_detector.safetensors"
            save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},
                      path, metadata=dict(architecture=ARCH,seed="3401", epoch=str(epoch)))
    info = dict(architecture=ARCH, seed=3401, best_epoch=epoch_best, fit=history,
        train_parents=len(train.parents),dev_parents=len(dev.parents),train_views=len(train),dev_views=len(dev),
        input_size=INPUT_SIZE, parameter_count=sum(p.numel() for p in model.parameters()),
        elapsed_s=monotonic()-started, peak_gpu_bytes=torch.cuda.max_memory_allocated(),
        weights_sha256=sha256(path.read_bytes()).hexdigest(),
        dataset_manifest_sha256={split:sha256((args.data/split/"manifest.json").read_bytes()).hexdigest()
                                 for split in ("train","dev")})
    (args.out/"training.json").write_text(json.dumps(info,indent=2)+"\n")
    print("RESULT",json.dumps({k:v for k,v in info.items() if k!="fit"}),flush=True)


if __name__=="__main__":
    main()
