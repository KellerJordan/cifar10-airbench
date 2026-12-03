"""Persistent remote GPU worker, one locally acknowledged job at a time. No SSH secrets."""
import contextlib, hashlib, json, math, os, sys, time, traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT)); os.chdir(ROOT)
import torch
import torch.nn.functional as F
import torchvision, triton
from wave2.runtime.model import build_model,load_baseline
from wave2.runtime.training import domain_seed,set_seed,build_optimizers,apply_schedule
from wave2.runtime.storage import atomic_json
from wave2.runtime.heads import PrototypeHead
from sprint.loader import loader_class
BASE=load_baseline(ROOT); Loader=loader_class(BASE); MODELS={}
ENV=dict(torch=torch.__version__,torchvision=torchvision.__version__,triton=triton.__version__,gpu=torch.cuda.get_device_name(),
         cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
         cudnn_tf32=torch.backends.cudnn.allow_tf32)
assert ENV['torch']=='2.4.1+cu124' and ENV['gpu']=='NVIDIA A100-SXM4-80GB'; assert (ROOT/'data.ok').is_file()

def evt(kind,**kw): print(json.dumps(dict(event=kind,**kw),allow_nan=False),flush=True)
def new_event(): return torch.cuda.Event(enable_timing=True)
def mark():
    e=new_event(); e.record(); return e

def micro(d):
    # Locks data RNG per epoch, compares the *actual* stock shuffled batches and labels.
    opts=dict(path=str(ROOT/'cifar10'),train=True,batch_size=2000,aug=dict(flip=True,translate=2))
    res={}
    for mode in ('compiled','triton','triton_cl','cuda','cuda_cl'):
        ref=Loader(**opts); cand=Loader(**opts); cand.method=mode
        checked=0
        for ep in range(2):
            # Both loaders make every RNG draw before their first yield. Snapshot epoch to compare.
            seed=domain_seed(66999,f'loader_epoch:{ep}')
            set_seed(seed); refs=list(iter(ref)); ref_rng=torch.cuda.get_rng_state(); set_seed(seed)
            for (x,y),(u,v) in zip(refs,iter(cand),strict=True):
                if not torch.equal(x,u) or not torch.equal(y,v): raise ValueError(f'input mismatch: {mode} epoch {ep}')
                checked+=len(y)
            assert torch.equal(ref_rng,torch.cuda.get_rng_state()); del refs
        res[mode]={'images_and_labels_equal':checked,'epochs':2,'rng_equal':True}; del ref,cand
        evt('parity',mode=mode,**res[mode])
    # Interleave steady-state full loader epochs, consume each output batch with a GPU reduction.
    # Distinct from actual end-to-end; intentionally does not include model training.
    ls={m:Loader(**opts) for m in ('stock','compiled','triton','triton_cl','cuda','cuda_cl')}; times={m:[] for m in ls}
    for m,l in ls.items(): l.method=m
    for ep in range(7):
        order=list(ls); order=order[ep%len(ls):]+order[:ep%len(ls)]
        for m in order:
            set_seed(domain_seed(66998,f'loader_epoch:{ep}')); a=mark()
            for x,y in ls[m]: z=x[:,0,0,0].sum()+y[0]
            b=mark(); b.synchronize(); times[m].append(a.elapsed_time(b))
    return dict(parity=res,epoch_ms_including_first=times)


class RadiusHead(PrototypeHead):
    def forward(self,h):
        h=h.float(); u=h*torch.rsqrt(h.square().sum(-1,keepdim=True)+576.0)
        v=F.normalize(self.weight,dim=-1,eps=1e-8)
        return -16*(1-F.linear(u,v)+1.e-4).log()


def net(cfg,head):
    if head not in MODELS:
        set_seed(73147); m=build_model(ROOT,cfg['head'])
        if head=='lift': m.head=RadiusHead(256,10,cfg['head'])
        else: assert head=='parent'
        m=m.cuda().to(memory_format=torch.channels_last); m.compile(mode='max-autotune'); MODELS[head]=m
    return MODELS[head]


def trial(c,d):
    seed=c['seed']; mode=c['loader']; S=c['updates']; phase=c['phase']; warm=phase in ('warm','dry'); prof=phase=='profile'; check=phase=='diagnostic'
    assert phase in ('warm','dry','profile','diagnostic','score') and 25<=S<=420
    cfg=json.loads((ROOT/'wave2/template.json').read_text()); cfg['head']['exponent']=16
    cfg['head_lr']=.0026171875; cfg['training']['head_decay']='zero'; m=net(cfg,c['head'])
    set_seed(domain_seed(seed,'initialization'))
    train=Loader(str(ROOT/'cifar10'),train=True,batch_size=2000,aug=dict(flip=True,translate=2)); train.method=mode
    test=BASE.CifarLoader(str(ROOT/'cifar10'),train=False,batch_size=2000)
    if warm:
        train.labels=torch.randint(0,10,(len(train.labels),),device='cuda'); test.labels=torch.randint(0,10,(len(test.labels),),device='cuda')
    sgd,mu=build_optimizers(m,cfg,BASE); m.zero_grad(set_to_none=True); m.reset()
    start=time.monotonic(); a=mark(); m.init_whiten(train.normalize(train.images[:5000])); b=mark(); b.synchronize(); white=a.elapsed_time(b)/1000
    train_s=0.; step=0; detail={k:[] for k in ('input','forward_loss','backward','optimizer')}; epoch_rows=[]
    max_angle=0.; max_ratio=0.; min_norm=float('inf'); all_finite=True
    # End-of-trajectory parameter averaging is opt-in. Every copy/add/restore is timed. BN uses final buffers.
    avg=None; avg_count=0; params=[p for p in m.parameters() if p.requires_grad]
    for ep in range(math.ceil(S/len(train))):
        set_seed(domain_seed(seed,f'loader_epoch:{ep}')); a=mark(); m.train(); it=iter(train)
        for j in range(min(len(train),S-step)):
            if prof: e0=mark()
            x,y=next(it)
            if prof: e1=mark()
            outputs=m(x,whiten_bias_grad=(step<75)); loss=F.cross_entropy(outputs,y,label_smoothing=.2,reduction='sum')
            if prof: e2=mark()
            loss.backward()
            if prof: e3=mark()
            apply_schedule(sgd,mu,step,S,75,0)
            if check:
                prev=m.head.weight.detach().clone(); all_finite &= all(bool(p.grad.isfinite().all()) for p in params if p.grad is not None)
            sgd.step(); mu.step(); m.zero_grad(set_to_none=True); step+=1
            if check:
                w=m.head.weight.detach(); cos=F.cosine_similarity(prev,w,dim=1).clamp(-1,1); max_angle=max(max_angle,float(cos.acos().max())); max_ratio=max(max_ratio,float(((prev-w).norm(dim=1)/prev.norm(dim=1)).max())); min_norm=min(min_norm,float(w.norm(dim=1).min())); assert all_finite and min_norm>1e-8 and max_angle<.35 and max_ratio<.75
            if c.get('avg',False) and step in (S-40,S-30,S-20,S-10,S):
                with torch.no_grad():
                    if avg is None: avg=[p.detach().float().clone() for p in params]
                    else:
                        for v,p in zip(avg,params): v.add_(p.detach())
                    avg_count+=1
                    if step==S:
                        for p,v in zip(params,avg): p.copy_(v/avg_count)
            if prof:
                e4=mark()
                for k,aa,bb in zip(detail,[e0,e1,e2,e3],[e1,e2,e3,e4]):detail[k].append((aa,bb))
        b=mark(); b.synchronize(); t=a.elapsed_time(b)/1000; train_s+=t
        lossval=float(loss.detach())/len(y); assert math.isfinite(lossval)
        # Mirrors the reference's untimed evaluation. No intermediate test accuracy used in selection.
        single=None if (check or prof) else BASE.evaluate(m,test,tta_level=0)
        row=dict(epoch=ep+1,step=step,train_seconds=t,train_loss_per_example=lossval,single_view=single)
        epoch_rows.append(row); evt('epoch',id=c['id'],**row)
    a=mark(); logits=BASE.infer(m,test,tta_level=2); acc=(logits.argmax(1)==test.labels).float().mean().item(); b=mark(); b.synchronize(); tta=a.elapsed_time(b)/1000
    correct=round(acc*len(test.labels)); assert len(test.labels)==10000 and len(train.labels)==50000
    assert step==S and torch.isfinite(logits).all() and all(bool(p.isfinite().all()) for p in params)
    if prof: detail={k:sum(x.elapsed_time(y) for x,y in v)/1000 for k,v in detail.items()}
    if phase=='score':
        (d/'predictions.u8').write_bytes(logits.argmax(1).byte().cpu().numpy().tobytes()); (d/'labels.u8').write_bytes(test.labels.byte().cpu().numpy().tobytes())
        torch.save(dict(state={k:v.cpu() for k,v in m.state_dict().items()},cfg=c),d/'checkpoint.pt')
        torch.save(dict(scores=logits.cpu(),labels=test.labels.cpu()),d/'test_scores.pt')
    return dict(correct=correct,n_test=len(test.labels),accuracy_pct=correct/100,epoch_rows=epoch_rows,
        whiten_s=white,train_s=train_s,tta_s=tta,scored_seconds=white+train_s+tta,wall_s=time.monotonic()-start,
        comparable=phase=='score',profile_segments_s=detail if prof else None,diagnostic=dict(max_angle=max_angle,max_ratio=max_ratio,min_proto_norm=min_norm) if check else None)


def main():
    evt('ready',environment=ENV)
    for line in sys.stdin:
        c=json.loads(line)
        if c.get('action')=='quit':break
        assert time.time()<c['deadline'] and c['id'].replace('_','').isalnum()
        d=ROOT/'artifacts'/c['id']; d.mkdir(exist_ok=False); atomic_json(d/'job.json',c)
        try:
            r=micro(d) if c['phase']=='micro' else trial(c,d); status='ok'
        except Exception:
            r={'error':traceback.format_exc()}; status='failed'
        atomic_json(d/'result.json',dict(id=c['id'],status=status,env=ENV,**r)); atomic_json(d/'sha256.json',{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in d.iterdir() if f.is_file()}); evt('complete',id=c['id'],status=status)
        if sys.stdin.readline().strip()!=c['id']:break

if __name__=='__main__': main()
