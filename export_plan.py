"""Portable SSA path export. No packages beyond NumPy or tensor values in export."""
from argparse import ArgumentParser
from pathlib import Path
from string import ascii_letters
import json,numpy as np
from circuit import read,make_network,ref
from bench import pick,good
from planner import execute,check_network,cost

def export(d,p):
    ids=list(d)
    symbols={x:ascii_letters[i] if i<len(ascii_letters) else chr(0x400+i)
             for i,x in enumerate(sorted({v for a,_ in d.values() for v in a}))}
    a=[tuple(symbols[x] for x in d[k][0]) for k in ids]
    order=[]
    inv={k:i for i,k in enumerate(ids)}
    def go(v):
        if v.leaf is not None:return inv[v.leaf]
        l,r=map(go,v.children)
        order.append([l,r])
        return len(ids)+len(order)-1
    go(p)
    return dict(inputs=a,output=[],size_dict={s:2 for s in symbols.values()},
                ssa_path=order,ordered_leaf_ids=ids)

def apply_pairs(d,p):
    """Independent SSA evaluator (einsum in each pair, checks consumed IDs)."""
    remaining={i:(tuple(js),d[k][1]) for i,(js,k) in enumerate(zip(p['inputs'],p['ordered_leaf_ids']))}
    nn=len(remaining)
    for i,(a,b) in enumerate(p['ssa_path']):
        ls,x=remaining.pop(a);rs,y=remaining.pop(b)
        ij={x:j for j,x in enumerate(sorted(set(ls)|set(rs)))}
        out=tuple(sorted(set(ls)^set(rs)))
        arr=np.einsum(x,[ij[j] for j in ls],y,[ij[j] for j in rs],[ij[j] for j in out],optimize=False)
        remaining[nn+i]=(out,arr)
    if len(remaining)!=1:raise RuntimeError('incomplete SSA')
    ax,arr=next(iter(remaining.values()))
    if ax:raise RuntimeError('not a scalar')
    return arr.item()

def main():
    a=ArgumentParser()
    a.add_argument('--cases',default='cases.json')
    a.add_argument('--seed',type=int,default=57043)
    a.add_argument('--case',choices=['base','angle','delete','insert','rewire'],default='delete')
    a.add_argument('--output',default='sample-ssa.json')
    k=a.parse_args()
    rows=[x for x in read(k.cases) if x['seed']==k.seed]
    if not rows:a.error('unknown seed')
    v=None
    for r in rows:
        d=make_network(r);check_network(d)
        p,S,*_=pick(d,v,'warm',0,0)
        if not good(S):raise RuntimeError('plan outside cap')
        if r['name']!=k.case:
            v=p; continue
        exp=export(d,p)
        code=json.dumps(exp,indent=2,sort_keys=True)
        o=apply_pairs(d,json.loads(code))
        correct,_=ref(r)
        assert abs(o-correct)<=2e-11+2e-10*abs(correct)
        assert abs(o-execute(p,d))<=2e-11+2e-10*abs(o)
        Path(k.output).write_text(code+'\n')
        print(f"SSA plan exported with {len(exp['ssa_path'])} contractions; independent SSA/dense check passed.")
        return
    a.error('case not found')
if __name__=='__main__':main()
