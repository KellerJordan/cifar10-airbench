"""Standalone single-A100 reproduction from a saved fast-body JOB config, no SSH controller."""
import argparse,hashlib,json,statistics,sys
from pathlib import Path

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--job',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--seed',type=int);ap.add_argument('--n',type=int,default=1);ap.add_argument('--warmup-seed',type=int,default=71000);a=ap.parse_args();assert 1<=a.n<=200
    root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root));job=json.loads(a.job.read_bytes());assert job['phase']=='score' and job['loader'] in ('fast32','fast24to32','bn32');out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    from sprint import fast_worker as fast
    if job.get('calibrate_bn'):
        from sprint import bn_worker as fast
    if job.get('id','').startswith(('v200_','room1_')):
        if job['loader']=='bn32':from sprint import verify_bn_worker as fast
        else:from sprint import verify_fast_worker as fast
    from sprint import worker as w
    import torch
    torch._dynamo.config.cache_size_limit=32
    print('Stack:',w.ENV,flush=True); rows=[];first=job['seed'] if a.seed is None else a.seed
    for i in range(-1,a.n):
        c={**job,'id':'warm' if i<0 else f'seed{first+i}','seed':a.warmup_seed if i<0 else first+i,'phase':'warm' if i<0 else 'score'};c.pop('deadline',None)
        d=out/c['id'];d.mkdir();(d/'job.json').write_text(json.dumps(c,indent=2)+'\n');r=fast.trial(c,d);(d/'result.json').write_text(json.dumps(r,allow_nan=False,indent=2)+'\n');(d/'sha256.json').write_text(json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in d.iterdir()},indent=2)+'\n');
        if i>=0:rows.append(r);print(c['id'],r['correct'],'/10000',r['scored_seconds'],'s',flush=True)
    v={'n':len(rows),'mean_accuracy_pct':sum(r['correct'] for r in rows)/(100*len(rows)),'mean_scored_seconds':statistics.mean(r['scored_seconds'] for r in rows)};(out/'summary.json').write_text(json.dumps(v,indent=2)+'\n');print(v)
if __name__=='__main__':main()
