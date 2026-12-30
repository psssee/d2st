"""Frozen SSv2 validation diagnostic. No train or test launcher."""
import csv
import json
import os
import time
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from relative_patch_val import (BaseVideoModel, Config, DataLoader,
                                normal_to_sub_bn, validation_data)

NAMES = ["L3", "L6", "L9", "L12", "post"]
COLORS = ["#00e5ff", "#ffd936", "#ff6bb3", "#a9ff54", "#ff6c33"]


def grid(device):
    v = torch.arange(14, device=device, dtype=torch.float32)
    return torch.cartesian_prod(v, v).flip(-1)


def match(tokens, xy, spec):
    x = F.normalize(tokens.float(), dim=-1)
    a = (x[:, :-1] @ x[:, 1:].transpose(-1, -2)) / spec.TEMPERATURE
    mask = (xy[:, None] - xy[None]).abs().amax(-1) > spec.RADIUS
    a.masked_fill_(mask, -torch.inf)
    w = a.softmax(-1) * a.softmax(-2)
    return (w @ xy) / w.sum(-1, keepdim=True).clamp_min(1e-12) - xy


def pixel_reference(rgb, xy):
    # Match local texture directly at 4-pixel intervals. Independent of CLIP.
    # 16x16 zero-mean luminance windows, centered on ViT patch centers.
    b, t = rgb.shape[:2]
    gray = (rgb * rgb.new_tensor([0.299, 0.587, 0.114])[None,None,:,None,None]).sum(2)
    gray = gray.reshape(b*t, 1, 224, 224)
    windows = F.unfold(gray, 16, stride=4).transpose(1, 2)
    texture = windows.std(-1).view(b, t, -1)
    x = F.normalize(windows - windows.mean(-1, keepdim=True), dim=-1).view(b,t,-1,256)
    # Restrict to displacement <= 3 patches, with no reflected boundary pixels.
    v = torch.arange(53, device=x.device)
    centers = torch.cartesian_prod(v, v).flip(-1) / 4
    source = (xy[:, 1]*4*53 + xy[:, 0]*4).long()
    dist = (xy[:, None] - centers[None]).abs().amax(-1)
    corr = x[:, :-1, source] @ x[:, 1:].transpose(-1, -2)
    corr.masked_fill_(dist > 3, -2)
    value, idx = corr.max(-1)
    near = centers[idx]
    # Reject ambiguous texture and check return to the same source center.
    reverse = x[:,1:].gather(2,idx[...,None].expand(-1,-1,-1,256)) @ x[:,:-1].transpose(-1,-2)
    reverse.masked_fill_((near[...,None,:]-centers).abs().amax(-1)>3, -2)
    back = centers[reverse.argmax(-1)]
    for dy in (-1,0,1):
        for dx in (-1,0,1):
            corr.scatter_(-1, (idx + dy*53 + dx).clamp(0,2808)[...,None], -2)
    valid = ((texture[:,:-1,source] > 0.04) & (value >= 0.80) &
             ((value - corr.amax(-1)) >= 0.05) & ((back-xy).norm(dim=-1) <= 0.25))
    return near - xy, valid


def mosaic(rgb, sample_id, k, index, ref, pred, folder):
    # Source plus five destination panels. A white ring marks the image match.
    pics = [Image.fromarray((z.permute(1,2,0).cpu().numpy()*255).round().astype("uint8"))
            for z in rgb[k:k+2]]
    canvas = Image.new("RGB", (3*236+12, 2*258+12), "#132236")
    draw = ImageDraw.Draw(canvas)
    origin = grid("cpu")[index]
    def point(pos):
        return tuple(round(float(v)*16+8) for v in pos)
    x, y = point(origin)
    dest = point(origin + ref)
    for j, label in enumerate(["Source"]+NAMES):
        left, top = 12+(j%3)*236, 12+(j//3)*258
        canvas.paste(pics[int(j>0)], (left,top+21))
        color = COLORS[j-1] if j else "white"
        msg = (f"ID {sample_id}   Frame {k+1}" if j == 0 else
               f"{label}   Frame {k+2}   error {(pred[j-1]-ref).norm():.2f} patches")
        draw.text((left,top), msg, fill=color)
        u, v = left+x, top+21+y
        draw.rectangle((u-8,v-8,u+8,v+8),outline="white",width=1)
        if j:
            a, b = point(origin + pred[j-1])
            a, b = a+left, b+top+21
            draw.line((u,v,a,b),fill=color,width=3)
            draw.ellipse((a-4,b-4,a+4,b+4),fill=color,outline="black")
            a,b = left+dest[0],top+21+dest[1]
            draw.ellipse((a-7,b-7,a+7,b+7),outline="black",width=3)
            draw.ellipse((a-6,b-6,a+6,b+6),outline="white",width=2)
    canvas.save(folder / f"clip_{sample_id}.jpg", quality=94)


@torch.inference_mode()
def main():
    with patch("utils.config.ckp.make_checkpoint_dir"):
        cfg = Config(load=True)
    spec = cfg.PATCH_VAL
    torch.manual_seed(cfg.RANDOM_SEED)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    pre = os.getenv("LAYER_PREFLIGHT") == "1"
    device = "cpu" if pre else "cuda"
    with patch("models.base.adapter.ViT_CLIP.init_weights"):
        model = BaseVideoModel(cfg).eval().requires_grad_(False)
    ck = torch.load(spec.CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(normal_to_sub_bn(ck["model_state"], model.state_dict()), strict=True)
    del ck
    head = model.model.to(device)
    assert head.task_match_enable and head.multi_velocity_enable
    blocks = next(m for m in head.transformer.modules()
                  if isinstance(m, (torch.nn.Sequential, torch.nn.ModuleList)) and len(m)==12)
    saved = {}
    def hook(key):
        def save(_, inputs, output):
            y = output[0] if isinstance(output, tuple) else output
            if y.shape[0] == 197:
                y = y.transpose(0,1)
            assert y.size(1)==197, y.shape
            saved[key] = y[:,1:].reshape(-1,8,196,y.size(-1)).float()
        return save
    for layer in (3,6,9,12):
        blocks[layer-1].register_forward_hook(hook(f"L{layer}"))
    head.ln_post.register_forward_hook(hook("post"))
    xy = grid(device)
    if pre:
        x = torch.rand(1,2,3,224,224)
        x[:,1] = x[:,0].roll(16,-1)
        y, mask = pixel_reference(x,xy)
        assert mask.sum() >= 170 and (y[mask] == torch.tensor([1.,0.])).all()
        head.get_feat(torch.rand(8,3,224,224))
        assert set(saved)==set(NAMES)
        print("preflight OK", mask.sum(), list(saved))
        return
    path = Path(cfg.OUTPUT_DIR)
    path.mkdir(exist_ok=False, parents=True)
    clips, labels = validation_data(cfg,path,spec)
    loader = DataLoader(clips,batch_size=2,num_workers=2,shuffle=False)
    mean = torch.tensor(cfg.DATA.MEAN,device=device).view(1,1,3,1,1)
    std = torch.tensor(cfg.DATA.STD,device=device).view(1,1,3,1,1)
    print("validation only",len(clips),list(blocks._modules.keys()),time.ctime())
    stats = []
    short = {}
    illustrated = []
    with (path/"by_clip.csv").open("x") as f:
        writer = csv.writer(f)
        writer.writerow(["clip","label","region","count","estimator","error_sum","hits_half"])
        for i,(ids,frames,lengths) in enumerate(loader):
            short.update({int(j):int(n) for j,n in zip(ids,lengths) if n})
            frames = frames.to(device)
            saved.clear()
            head.get_feat(frames.flatten(0,1))
            rgb = (frames*std+mean).clamp(0,1)
            ref,valid = pixel_reference(rgb,xy)
            motion = ref.norm(dim=-1)
            groups = torch.stack([valid & (motion>=0.5),valid & (motion==0)],dim=1)
            pred = torch.stack([match(saved[k],xy,spec) for k in NAMES]+[torch.zeros_like(ref)],dim=1)
            error = (pred - ref[:,None]).norm(dim=-1)
            assert torch.isfinite(error).all()
            sums = torch.stack([groups[:,:,None].expand(-1,-1,6,-1,-1).sum((-1,-2)),
                                (groups[:,:,None]*error[:,None]).sum((-1,-2)),
                                (groups[:,:,None]*(error[:,None]<=0.5)).sum((-1,-2))],-1).cpu().double()
            stats.append(sums)
            for j,idx in enumerate(ids.tolist()):
                for g,group in enumerate(["moving","static"]):
                    for m,key in enumerate(NAMES+["zero"]):
                        n,total,hits = sums[j,g,m].tolist()
                        writer.writerow([idx,labels[idx],group,int(n),key,total,int(hits)])
                if len(illustrated)<12 and idx >= 120*len(illustrated) and groups[j,0].any():
                    pick = int((motion[j]*groups[j,0]).flatten().argmax())
                    t,p = divmod(pick,196)
                    mosaic(rgb[j],idx,t,p,ref[j,t,p].cpu(),pred[j,:,t,p].cpu(),path)
                    illustrated.append(idx)
            if i%100==0:
                print("processed",int(ids[-1])+1,"images",illustrated,time.ctime())
    all_stats = torch.cat(stats)
    assert len(all_stats)==len(clips)==1926
    result = {"short":short,"examples":illustrated,"clips":len(all_stats)}
    for g,group in enumerate(["moving","static"]):
        result[group]={}
        for j,key in enumerate(NAMES+["zero"]):
            n,total,hits = all_stats[:,g,j].sum(0).tolist()
            assert n>0
            result[group][key] = dict(n=int(n),epe=total/n,hit=hits/n)
    print(json.dumps(result))
    (path/"summary.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
