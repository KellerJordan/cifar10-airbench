"""Harmonic-only fast-body fallback; donor is pinned, local copy and license included."""
import hashlib,json,math,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
import torch.nn.functional as F
from sprint import worker as w
from sprint.donor import cifar10_speedrun as donor
from wave2.runtime.training import set_seed,domain_seed
from wave2.runtime.heads import PrototypeHead
assert hashlib.sha256(Path(donor.__file__).read_bytes()).hexdigest()=='6c5a096876586909412ab78ad359712c16dfd39d67faf8a8c8dfb922c73664f9'
MODELS={};BS=1536; WL=7; LR=.0026171875*2000/1536

class SquaredHead(PrototypeHead):
    def forward(self,h):
        h=h.float(); w=self.weight
        sq=h.square().sum(1,keepdim=True)+w.square().sum(1)[None,:]-2*F.linear(h,w)
        return -16*(sq.clamp_min(0)/512+1.e-4).log()

class Net(donor.CifarNet):
    def __init__(self,head):
        super().__init__(); typ={'parent':PrototypeHead,'lift':w.RadiusHead,'radial':SquaredHead}[head]
        self.head=typ(256,10,dict(exponent=16.));assert self.head.weight.dtype==torch.float32
    @torch.no_grad()
    def reset(self):
        for m in self.modules():
            if type(m) in (torch.nn.Conv2d,donor.Conv,donor.BatchNorm): m.reset_parameters()
        self.head.reset_parameters()
    def forward(self,x,whiten_bias_grad=True):
        x=x.to(memory_format=torch.channels_last); b=self.whiten.bias
        h=F.conv2d(x,self.whiten.weight,b if whiten_bias_grad else b.detach())
        if x.shape[-1]==24:
            for layer in self.layers[:-1]: h=layer(h)
            h=F.max_pool2d(h,2).flatten(1)
        else:h=self.layers(h).flatten(1)
        return self.head(h)

def trial(c,d):
    S=c['updates'];seed=c['seed']; phase=c['phase'];head=c['head'];avg=c['avg']; check=phase=='diagnostic';warm=phase in ('warm','dry');assert head in ('parent','lift','radial') and phase in ('dry','diagnostic','warm','score') and 160<=S<=416
    eta=LR*c['lr_factor'];assert c['lr_factor'] in (1,.5,.25,.125,.0625)
    if head not in MODELS:
        set_seed(73147);m=Net(head).cuda().to(memory_format=torch.channels_last);m.compile(mode='max-autotune')
        @torch.compile(mode='max-autotune',fullgraph=True)
        def forward_loss(x,y,whiten):
            z=m(x,whiten_bias_grad=whiten);return F.cross_entropy(z,y,label_smoothing=.2,reduction='sum')
        MODELS[head]=m,forward_loss
    m,forward_loss=MODELS[head];set_seed(domain_seed(seed,'initialization'))
    L=donor.CifarLoader(str(ROOT/'cifar10'),train=True,batch_size=BS,aug={'flip':True,'translate':2,'color_jitter':{'enabled':True,'brightness_range':.1399,'contrast_range':.1308}})
    E=None if check else w.BASE.CifarLoader(str(ROOT/'cifar10'),train=False,batch_size=2000)
    if warm:L.labels=torch.randint(10,L.labels.shape,device='cuda'); E.labels=torch.randint(10,E.labels.shape,device='cuda')
    assert len(L)==32 and len(L.images)==50000 and (check or len(E.labels)==10000)
    m.reset();m.zero_grad(set_to_none=True);wd=1.0418e-6*BS
    filt=[p for p in m.parameters() if p.ndim==4 and p.requires_grad];bn=[p for n,p in m.named_parameters() if 'norm' in n and p.requires_grad]
    groups=[dict(params=[m.whiten.bias],lr=.0573,weight_decay=wd/.0573),dict(params=bn,lr=.0573,weight_decay=wd/.0573),dict(params=[m.head.weight],lr=eta,weight_decay=0.,momentum=.85)]
    sg=torch.optim.SGD(groups,momentum=.825,nesterov=True,fused=True);mu=donor.Muon(filt,lr=.205,momentum=.655,nesterov=True,norm_freq=4,total_train_steps=S,weight_decay=wd);mu.param_groups[0]['momentum_buffer_dtype']=torch.half
    params=[p for p in m.parameters() if p.requires_grad]; plist=[p for opt in (mu,sg) for g in opt.param_groups for p in g['params']];assert len(params)==len(plist) and set(map(id,params))==set(map(id,plist))
    t0=time.monotonic();a=w.mark();m.init_whiten(L.normalize(L.images[:960]));b=w.mark();b.synchronize();white=a.elapsed_time(b)/1000;train_s=0.;step=0;epochs=[];amax=rmax=0.;buf=None
    for ep in range(math.ceil(S/len(L))):
        a=w.mark();set_seed(domain_seed(seed,f'loader_epoch:{ep}'));m.train()
        for x,y in L:
            if c.get('lowres',False) and step<2*S//5: x=F.interpolate(x,size=(24,24),mode='bilinear',align_corners=False)
            loss=forward_loss(x,y,step<WL);loss.backward();k=1-step/S
            sg.param_groups[0]['lr']=.0573*(1-step/WL);sg.param_groups[1]['lr']=.0573*k;sg.param_groups[2]['lr']=eta*k;mu.param_groups[0]['lr']=.205*k
            if check:
                prev=m.head.weight.detach().clone();assert all(bool(p.grad.isfinite().all()) for p in params if p.grad is not None)
            sg.step();mu.step();m.zero_grad(set_to_none=True);step+=1
            if check:
                p=m.head.weight.detach();ang=float(F.cosine_similarity(prev,p,dim=1).clamp(-1,1).acos().max());rat=float(((prev-p).norm(dim=1)/prev.norm(dim=1)).max());amax=max(amax,ang);rmax=max(rmax,rat);mn=float(p.norm(dim=1).min());rr=dict(step=step,max_angle=ang,max_ratio=rat,min_norm=mn,loss=float(loss.detach())/BS)
                with (d/'updates.jsonl').open('a') as f: print(json.dumps(rr),file=f)
                if ang>=.35 or rat>=.75 or mn<=1e-8: w.evt('excluded',id=c['id'],**rr);raise RuntimeError('ANGULAR_GATE '+json.dumps(rr))
            if avg and step in (S-40,S-30,S-20,S-10,S):
                with torch.no_grad():
                    if buf is None:buf=[p.detach().float().clone() for p in params]
                    else:
                        for v,p in zip(buf,params):v.add_(p.detach())
                    if step==S:
                        for v,p in zip(buf,params):p.copy_(v/5)
            if step>=S:break
        b=w.mark();b.synchronize();sec=a.elapsed_time(b)/1000;train_s+=sec;v=float(loss.detach())/BS;assert math.isfinite(v)
        single=None if check else w.BASE.evaluate(m,E,tta_level=0);row=dict(epoch=ep+1,step=step,train_seconds=sec,train_loss_per_example=v,single_view=single);epochs.append(row);w.evt('epoch',id=c['id'],**row)
    if check: return dict(comparable=False,epoch_rows=epochs,diagnostic=dict(max_angle=amax,max_ratio=rmax))
    calib=0.
    if c.get('calibrate_bn',False):
        # All training-only post-training work, including normalization and two forwards, is timed.
        a=w.mark();m.train()
        with torch.no_grad():
            m(L.normalize(L.images[-3072:-1536]),whiten_bias_grad=False)
            m(L.normalize(L.images[-1536:]).flip(-1),whiten_bias_grad=False)
        b=w.mark();b.synchronize();calib=a.elapsed_time(b)/1000;train_s+=calib
    a=w.mark();z=w.BASE.infer(m,E,tta_level=2);acc=(z.argmax(1)==E.labels).float().mean().item();b=w.mark();b.synchronize();tta=a.elapsed_time(b)/1000;correct=round(acc*10000);assert torch.isfinite(z).all() and step==S and all(bool(p.isfinite().all()) for p in params)
    if phase=='score':
        (d/'predictions.u8').write_bytes(z.argmax(1).byte().cpu().numpy().tobytes()); (d/'labels.u8').write_bytes(E.labels.byte().cpu().numpy().tobytes())
        torch.save(dict(state={k:v.cpu() for k,v in m.state_dict().items()},cfg=c),d/'checkpoint.pt');torch.save(dict(scores=z.cpu(),labels=E.labels.cpu()),d/'test_scores.pt')
    return dict(correct=correct,n_test=10000,accuracy_pct=correct/100,epoch_rows=epochs,whiten_s=white,train_s=train_s,tta_s=tta,scored_seconds=white+train_s+tta,wall_s=time.monotonic()-t0,comparable=phase=='score',timed_bn_calibration_s=calib,diagnostic=dict(max_angle=amax,max_ratio=rmax) if check else None)

if __name__=='__main__':
    torch._dynamo.config.cache_size_limit=32
    w.trial=trial;w.main()
