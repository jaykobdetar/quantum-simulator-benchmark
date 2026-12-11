"""Reproducible generic unitary circuit families plus independent dense reference."""
from dataclasses import dataclass, asdict
from math import sin,cos
from cmath import exp
from random import Random
from itertools import product
from collections import OrderedDict
import json
import numpy as np

@dataclass(frozen=True)
class Gate:
    id:str
    qs:tuple
    kind:str
    a:float
    b:float=0.

def gate_matrix(g):
    if g.kind=='cx':return np.array(((1,0,0,0),(0,1,0,0),(0,0,0,1),(0,0,1,0)),dtype=np.complex128)
    if g.kind not in ('rx','rz','f'):raise ValueError(g.kind)
    c,s=cos(g.a),sin(g.a)
    return np.array(((c,-1j*s),(-1j*s,c)) if g.kind=='rx' else
        ((exp(-1j*g.a),0),(0,exp(1j*g.a))) if g.kind=='rz' else
        ((1,0,0,0),(0,c,-1j*s,0),(0,-1j*s,c,0),(0,0,0,exp(-1j*g.b))),
        dtype=np.complex128)

def pairs(family,n,layer,rng):
    if family=='line':
        return [(i,i+1) for i in range(layer%2,n-1,2)]
    if family=='ladder':
        # Physical snake reversed on the second rail.
        n2=n//2
        if layer%3==2:return [(i,n-1-i) for i in range(n2)]
        return [(i,i+1) for rail in (0,n2) for i in range(rail+layer%3,rail+n2-1,2)]
    if family=='grid':
        c=4;r=n//c
        if layer%4<2:return [(i*c+j,i*c+j+1) for i in range(r) for j in range(layer%2,c-1,2)]
        return [(i*c+j,(i+1)*c+j) for i in range(layer%2,r-1,2) for j in range(c)]
    if family=='moving':
        a=list(range(n))
        rng.shuffle(a)
        return [tuple(sorted((a[j],a[j+1]))) for j in range(0,n,4) if j+1<n]
    raise ValueError(family)

def draw(family,n,depth,seed):
    rng=Random(seed)
    out=[]
    for l in range(depth):
        for q in range(n):
            out.append(Gate(f'U{l:02d}.{q:02d}',(q,), 'rx' if (q+l)%2 else 'rz',
                rng.uniform(.09,1.11)))
        for j,qs in enumerate(pairs(family,n,l,rng)):
            out.append(Gate(f'E{l:02d}.{j:02d}',qs,'f',rng.uniform(.11,.88),rng.uniform(-.98,.98)))
    return out

def suite(extended=False):
    # Whole-family holdout: only 'line' and 'ladder' are development families.
    rows=[
        ('line',12,6,16017,'dev'),('ladder',12,6,27179,'dev'),
        ('line',16,8,27183,'dev'),('ladder',16,8,39017,'dev'),
        ('grid',12,7,46021,'holdout'),('grid',16,7,57043,'holdout'),
        ('moving',12,7,65003,'holdout'),('moving',16,7,76031,'holdout'),
    ]
    if extended:rows=[
        ('grid',16,9,88169,'extra'),('grid',20,7,88397,'extra'),
        ('moving',18,9,94049,'extra'),('moving',20,10,97651,'extra')]
    for fam,n,depth,seed,split in rows:
        init=draw(fam,n,depth,seed)
        rng=Random(seed+213)
        base=[g for g in init]
        anchor=next(g for g in init if g.id.startswith(f'E{depth//2:02d}'))
        cache=[Gate(g.id,g.qs,g.kind,g.a+.107,g.b-.061) if g.id==anchor.id else g for g in base]
        rm=[g for g in cache if g.id!=anchor.id]
        a,b=anchor.qs
        other=(b+3)%n
        if other==a:other=(other+1)%n
        add=Gate('X-new.local',(a,other),'f',.267,.113)
        loc=next(i for i,g in enumerate(cache) if g.id==anchor.id)
        repl=rm[:loc]+[add]+rm[loc:]
        # Negative: independently replace each layer's pair matching, not merely
        # relabel the whole graph. Stable gate IDs and coefficients remain.
        rewrite={}
        for l in range(depth):
            gs=[g for g in repl if g.id.startswith(f'E{l:02d}')]
            a=list(range(n));rng.shuffle(a)
            for j,g in enumerate(gs):rewrite[g.id]=tuple(a[2*j:2*j+2])
        neg=[Gate(g.id,rewrite.get(g.id,g.qs),g.kind,g.a,g.b) for g in repl]
        # Dense references include a nonsymmetric, fixed measurement to catch wire/axis mix-ups.
        bits=''.join(str(rng.randrange(2)) for _ in range(n))
        for name,gs,tag in (
            ('base',base,'initial'),('angle',cache,'cache'),('delete',rm,'local'),
            ('insert',repl,'local'),('rewire',neg,'negative')
         ):
            yield dict(family=fam,n=n,depth=depth,seed=seed,split=split,name=name,kind=tag,
                bits=bits,gates=[asdict(x) for x in gs])

def save(path,extended=False):
    text=json.dumps(list(suite(extended)),indent=None,separators=(',',':'))+'\n'
    with open(path,'w') as f:f.write(text)

def read(path):
    with open(path) as f:rows=json.load(f)
    for row in rows:
        row['gates']=[Gate(x['id'],tuple(x['qs']),x['kind'],x['a'],x['b']) for x in row['gates']]
    return rows

def ref(row,bits=None):
    """Independent bit-indexed full-state evolution (no TN axes or plan code)."""
    n=row['n']; psi=np.zeros(1<<n,dtype=np.complex128);psi[0]=1
    offsets=OrderedDict()
    max_cache=max(1,(64<<20)//((1<<n)*8))
    for g in row['gates']:
        k=g.qs
        if k not in offsets:
            masks=[1<<(n-1-q) for q in k]
            ix=np.arange(1<<n,dtype=np.int64)
            ix=ix[(ix & sum(masks))==0]
            offs=np.array([sum(x*m for x,m in zip(bb,masks)) for bb in product((0,1),repeat=len(k))])
            offsets[k]=offs[:,None]+ix[None,:]
            if len(offsets)>max_cache:offsets.popitem(last=False)
        offsets.move_to_end(k)
        ids=offsets[k]
        psi[ids]=gate_matrix(g) @ psi[ids]
    amp=psi[int(row['bits'] if bits is None else bits,2)]
    return amp, np.linalg.norm(psi)

def make_network(row,bits=None):
    n=row['n']; bits=row['bits'] if bits is None else bits
    if len(bits)!=n or set(bits)-{'0','1'}:raise ValueError('invalid bitstring')
    d={};g_index={}
    for j in range(n):
        k='q'+str(j)
        d['I'+str(j)]=((k,),np.array([1,0],dtype=np.complex128))
        g_index[j]=k
    for g in row['gates']:
        m=gate_matrix(g)
        keys=tuple(g.id+':'+str(j) for j in g.qs)
        ins=tuple(g_index[j] for j in g.qs)
        d[g.id]=(keys+ins,m.reshape((2,)*(2*len(g.qs))))
        for j,k in zip(g.qs,keys):g_index[j]=k
    for i,b in enumerate(bits):
        d['O'+str(i)]=((g_index[i],),np.array([b=='0',b=='1'],dtype=np.complex128))
    return d
