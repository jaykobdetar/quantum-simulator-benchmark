"""Run sequential exact circuits; main arms differ only in their first planner seed."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from random import Random
from resource import getrusage,RUSAGE_SELF
from statistics import median
from time import perf_counter_ns
import numpy as np
from circuit import read, ref, make_network
from planner import check_network, layout_key, leaf, greedy, salvage, cost, execute

MAX_INTERMEDIATE=1<<19 # 8 MiB complex128 in one output array
MAX_TOTAL=1<<26       # synthetic upper proxy; abort unfittable path before numeric execution
NANO=10**9

def good(s):
    f,w,m,p=s
    return m<=MAX_INTERMEDIATE and f<=MAX_TOTAL

def prefer(s):
    f,w,m,p=s
    return (not good(s), f+16*w, p, m, f)

def pick(d, prev, arm, budget, seed, edit_count=0):
    p0=perf_counter_ns()
    parts=[leaf(k,d) for k in d]
    reuse=0;groups=len(parts);pattern='cold'
    if arm=='gated' and prev is not None and edit_count>.15*len(parts):
        path=greedy(parts,0); pattern='fallback-edit-fraction'
    elif arm in ('warm','gated') and prev is not None:
        group, reuse, groups=salvage(prev,d)
        if reuse>=.15*len(parts) and groups<=.75*len(parts):
            path=greedy(group,0); pattern='warm'
        else:
            path=greedy(parts,0); pattern='fallback-low-reuse'
    else:path=greedy(parts,0)
    stats=cost(path,d); source=pattern
    if not good(stats) and pattern=='warm':
        path=greedy(parts,0); stats=cost(path,d);source='fallback-cost'
    # First trial search mode permits a literal 1 candidate compare. Time
    # mode uses exactly the same seed stream, objectives and wall deadline.
    rr=Random(seed);reps=1
    if budget>0:
        remaining=budget*NANO
        while reps<64 and perf_counter_ns()-p0<remaining:
            nxt=greedy(parts,rr.randrange(1,2**31),reps%3)
            c=cost(nxt,d); reps+=1
            if prefer(c)<prefer(stats):
                path,stats=nxt,c
                source=pattern+'+cold'
    return path,stats,source,reuse,groups,reps,(perf_counter_ns()-p0)/NANO

def reference(cases, fn):
    vals={}
    for r in cases:
        a,norm=ref(r)
        assert abs(norm-1)<1e-11
        vals[f"{r['seed']}.{r['name']}"]=[a.real,a.imag,float(norm)]
    Path(fn).write_text(json.dumps(vals,sort_keys=True,indent=2)+'\n')

def run(rows, vals, arms, budget, laps, experiment_seed):
    results=[]
    for lap in range(laps):
        for arm in arms[lap%len(arms):]+arms[:lap%len(arms)]:
            cache={}
            prev=None;prev_seed=None; latest=None
            for r in rows:
                rr=r['seed']; name=r['name']
                if rr!=prev_seed:cache={};prev=None;latest=None
                prev_seed=rr
                t0=perf_counter_ns()
                D=make_network(r);check_network(D)
                key=layout_key(D)
                if latest is not None:
                    x=dict(latest); z=dict(key)
                    edit_count=sum(x.get(k)!=z.get(k) for k in set(x)|set(z))
                else:edit_count=len(D)
                latest=key
                prep=(perf_counter_ns()-t0)/NANO
                if key in cache:
                    t=perf_counter_ns()
                    p,S=cache[key];T=cost(p,D);assert S==T
                    planner_cost=(perf_counter_ns()-t)/NANO
                    meth, reused, groups, reps='exact-cache', len(D),1,0
                else:
                    donor=prev if arm in ('warm','gated') else None
                    p,S,meth,reused,groups,reps,planner_cost=pick(D,donor,arm,budget,experiment_seed+rr,edit_count)
                    cache[key]=p,S
                if r['kind']=='cache':assert meth=='exact-cache'
                if r['kind'] in ('local','negative'):assert meth!='exact-cache' and edit_count>0
                runtime=0;ok=False;error=None
                if good(S):
                    t=perf_counter_ns();a=execute(p,D);runtime=(perf_counter_ns()-t)/NANO
                    want=complex(*vals[f'{rr}.{name}'][:2])
                    error=abs(a-want)
                    ok=bool(abs(a-want)<=2e-11+2e-10*abs(want))
                    if not ok:raise ValueError((arm,rr,name,a,want,error))
                f,w,m,M=S
                out=dict(lap=lap,arm=arm,budget=budget,family=r['family'],n=r['n'],depth=r['depth'],
                    seed=rr,split=r['split'],name=name,kind=r['kind'],edit_count=edit_count,
                    leaves=len(D),reused=reused,groups=groups,trials=reps,method=meth,
                    preps=prep,plans=planner_cost,execs=runtime,fulls=prep+planner_cost+runtime,
                    exact=int(ok),error=error,flops=f,writes=w,largest=m,live=M)
                results.append(out)
                if good(S):prev=p
    return results

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cases',default='cases.json')
    p.add_argument('--refs',default='references.json')
    p.add_argument('--init-ref',action='store_true')
    p.add_argument('--budget',type=float,default=.006)
    p.add_argument('--laps',type=int,default=3)
    p.add_argument('--arm',choices=['cold','warm','both','gated','all'],default='both')
    p.add_argument('--split',choices=['dev','holdout','extra','all'],default='all')
    p.add_argument('--output',default='timings.csv')
    a=p.parse_args()
    rows=read(a.cases)
    if a.init_ref:reference(rows,a.refs)
    vals=json.loads(Path(a.refs).read_text())
    if a.split!='all':rows=[r for r in rows if r['split']==a.split]
    arms=['cold','warm'] if a.arm=='both' else ['cold','warm','gated'] if a.arm=='all' else [a.arm]
    results=run(rows,vals,arms,a.budget,a.laps,731201)
    with open(a.output,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=results[0])
        w.writeheader();w.writerows(results)
    print(f"recorded {len(results)} runs; {sum(r['exact'] for r in results)} verified, "
         f"{sum(not r['exact'] for r in results)} predeclared-cap abstentions; "
         f"peak process RSS = {getrusage(RUSAGE_SELF).ru_maxrss} KiB; "
         f"max absolute amplitude error = {max((r['error'] or 0.) for r in results):.3g}")

if __name__=='__main__':main()
