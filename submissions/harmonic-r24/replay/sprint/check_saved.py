"""Untimed replay of saved fast-body weights on official six-view evaluator. Solely evidence."""
import argparse,sys,json,hashlib
from pathlib import Path

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('attempt',type=Path);a=ap.parse_args();d=a.attempt.resolve();root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root));c=json.loads((d/'job.json').read_bytes());assert c['phase']=='score' and c['loader'] in ('fast32','fast24to32','bn32')
    from sprint import fast_worker as fast
    from sprint import worker as w
    import torch
    net=fast.Net(c['head']).cuda().to(memory_format=torch.channels_last);state=torch.load(d/'checkpoint.pt',map_location='cpu',weights_only=True);assert state['cfg']==c;net.load_state_dict(state['state']);net.compile(mode='max-autotune');net.eval();E=w.BASE.CifarLoader(str(root/'cifar10'),train=False,batch_size=2000);scores=w.BASE.infer(net,E,tta_level=2);pred=scores.argmax(1).byte().cpu();actual=pred.numpy().tobytes();stored=(d/'predictions.u8').read_bytes();lab=E.labels.byte().cpu().numpy().tobytes();assert lab==(d/'labels.u8').read_bytes();ref=torch.load(d/'test_scores.pt',map_location='cpu',weights_only=True)['scores'];r=dict(attempt=d.name,n=len(lab),correct=sum(x==y for x,y in zip(actual,lab)),stored_correct=sum(x==y for x,y in zip(stored,lab)),prediction_mismatches=sum(x!=y for x,y in zip(actual,stored)),max_abs_score_delta=float((scores.cpu()-ref).abs().max()),checkpoint_sha256=hashlib.sha256((d/'checkpoint.pt').read_bytes()).hexdigest(),timed=False);print(json.dumps(r),flush=True)
if __name__=='__main__':main()
