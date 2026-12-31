import sys,torch,subprocess,tempfile,random,collections,json,math,time
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from torch.nn import functional as F
def archived(path):
    return subprocess.check_output(["git","show","748cfac:runs/"+path]).decode()
# Reuse the existing val-only data reader, episodic sampler and vectorized dual scorer.
src=archived("relative_patch_val.py")
src=src[:src.index("def evaluate(")].replace("from relative_patch_scores import auxiliary, descriptors, fuse, relations","")
exec(compile(src,"archived_val.py","exec"))
out=Path(sys.argv[1])
torch.set_num_threads(3)
torch.manual_seed(18)
torch.backends.cuda.matmul.allow_tf32=False
with patch("utils.config.ckp.make_checkpoint_dir"):
    ck=torch.load(out/"checkpoints/checkpoint_best.pyth",map_location="cpu",weights_only=True)
    raw=ck['cfg']
    if isinstance(raw,str):raw=json.loads(raw)
    cfg=Config(load=False,cfg_dict=raw)
    cfg.cfg_dict=raw
    with patch("models.base.adapter.ViT_CLIP.init_weights"):
        model=BaseVideoModel(cfg).eval().requires_grad_(False)
    model.load_state_dict(normal_to_sub_bn(ck['model_state'],model.state_dict()),strict=True)
    del ck
head=model.model.cuda()
rel=head.relation_head
print("Strict checkpoint OK",head.get_fusion_weights())
with torch.inference_mode(), tempfile.TemporaryDirectory() as tmp:
    spec=SimpleNamespace(FRAME_SEED=20261211)
    clips,labels=validation_data(cfg,Path(tmp),spec)
    positions=defaultdict(list)
    for i,c in enumerate(labels): positions[c].append(i)
    banks=defaultdict(list)
    g=torch.Generator(device="cuda").manual_seed(7301)
    short={}
    for i,(ids,x,lengths) in enumerate(DataLoader(clips,batch_size=4,num_workers=2,shuffle=False)):
        short.update({int(j):int(n) for j,n in zip(ids,lengths) if n})
        cls,flow=head.get_feat(x.flatten(0,1).cuda(),with_relation=True)
        banks['cls'].append(cls.reshape(len(ids),8,-1))
        banks['flow'].append(flow)
        banks['learned'].append(rel.encode(flow))
        banks['shared'].append(rel.encode(flow,shuffle=True))
        perm=torch.rand(flow.shape[:-1],device='cuda',generator=g).argsort(-1)
        banks['independent'].append(rel.encode(flow.gather(2,perm[...,None].expand_as(flow))))
        # Compare the descriptor before and after its learned residual, no weight changes.
        before=[]
        hook=rel.encoder.register_forward_pre_hook(lambda m,args:before.append(args[0]))
        rel.encode(flow)
        hook.remove()
        banks['pre'].append(before[0])
        if i%150==0:print("encoded",int(ids[-1])+1,time.ctime())
    banks={k:torch.cat(v) for k,v in banks.items()}
    assert all(len(v)==1926 and torch.isfinite(v).all() for v in banks.values())
    print("validation only",len(labels),short)
    gate=head.relation_alpha.sigmoid()
    for shot in (1,5):
        totals=defaultdict(list)
        for offset in (2026,12026,22026):
            s,q,c=map(torch.tensor,zip(*episodes(positions,shot,18+offset,2000)))
            for step,(si,qi) in enumerate(zip(s.split(32),q.split(32))):
                si,qi=si.cuda(),qi.cuda()
                sup=banks['cls'][si]
                query=banks['cls'][qi]
                dual=score(head,sup,query)
                sim=torch.einsum("bqtd,bcsd->bqcts",F.normalize(query,dim=-1),F.normalize(sup.mean(2),dim=-1))
                base=bimhm(sim)
                def match(feat):
                    return (feat[qi].flatten(2)@feat[si].mean(2).flatten(2).transpose(1,2))*(16/7)
                scores={k:match(banks[k]) for k in ['learned','shared','independent','pre']}
                if step==0:
                    native=rel(banks['flow'][si[0]].flatten(0,1),banks['flow'][qi[0]],torch.arange(5,device='cuda').repeat_interleave(shot))
                    torch.testing.assert_close(native,scores['learned'][0],atol=4e-5,rtol=1e-5)
                    with patch.object(head,'get_feat',side_effect=[(sup[0].flatten(0,1),banks['flow'][si[0]].flatten(0,1)),(query[0],banks['flow'][qi[0]])]):
                        ref=head(dict(support_set=None,target_set=None,support_labels=torch.arange(5,device='cuda').repeat_interleave(shot),state_diagnostics=True))
                    torch.testing.assert_close(ref['off_logits'],dual[0],atol=1e-4,rtol=1e-5)
                    torch.testing.assert_close(ref['logits'],dual[0]+gate*(native-base[0]),atol=1e-4,rtol=1e-5)
                scores['off']=dual
                scores['full']=dual+gate*(scores['learned']-base)
                scores['reweight_only']=dual-gate*base
                scores['independent_full']=dual+gate*(scores['independent']-base)
                scores['reverse']=(banks['learned'][qi].flatten(2)@banks['learned'][si].mean(2).flip(2).flatten(2).transpose(1,2))*(16/7)
                for k,v in scores.items():totals[k].append(v.cpu())
        vals={k:torch.cat(v) for k,v in totals.items()}
        true=torch.arange(5).expand(6000,-1)
        print('shot',shot,'queries',true.numel())
        for k,v in vals.items():
            ok=v.argmax(-1)==true
            print(k,round(100*ok.float().mean().item(),4),"by_offset",ok.reshape(3,-1).sum(-1).tolist(),"spread",round(v.std(-1,unbiased=False).mean().item(),5))
        print('ratio',round((gate.item()*vals['learned'].std(-1).mean()/vals['off'].std(-1).mean()).item(),5))
        for k in ('off','reweight_only','independent_full'):
            ref=vals[k].argmax(-1)
            learned=vals['full'].argmax(-1)
            print('vs',k,'changed',int((ref!=learned).sum()),'fixed',int(((ref!=true)&(learned==true)).sum()),'broke',int(((ref==true)&(learned!=true)).sum()))
        spread=vals['learned'].std(-1).mean()
        print('difference_after_independent_shuffle',round(((vals['learned']-vals['independent']).std(-1).mean()/spread).item(),5))
        top=vals['off'].topk(2,dim=-1)
        first,second=top.indices.unbind(-1)
        margin=top.values[...,0]-top.values[...,1]
        for start,end in [(0,0.1),(0.1,0.25),(0.25,1.)]:
            sel=torch.zeros_like(true,dtype=torch.bool)
            sel.view(-1)[margin.flatten().argsort()[int(start*true.numel()):int(end*true.numel())]]=True
            eligible=sel&((first==true)|(second==true))
            print('margin strata',start,end,'eligible',eligible.sum().item(),'mean off margin',round(margin[sel].mean().item(),5))
            for k in ['off','learned','pre','independent','reverse','full']:
                z=vals[k].gather(-1,top.indices)
                swap=z[...,1]>z[...,0]
                final=torch.where(swap,second,first)
                ok=eligible&(final==true)
                fixed=ok&(first!=true)
                broken=eligible&(final!=true)&(first==true)
                print('top2',k,'correct',int(ok.sum()),'accuracy',round((100*ok.sum()/eligible.sum()).item(),3),'fixed',int(fixed.sum()),'broke',int(broken.sum()),'net per offset',(fixed.int()-broken.int()).reshape(3,-1).sum(-1).tolist())
print('probe complete')
