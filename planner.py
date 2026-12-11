"""Exact scalar tensor networks with every contracted index incident twice."""
from dataclasses import dataclass
from heapq import heappush,heappop
from random import Random
import numpy as np

@dataclass(frozen=True)
class Node:
    # Named immutable boundary. We never cache numeric arrays.
    boundary:frozenset
    leaf:object=None
    ordered:tuple=()
    children:tuple=()
    count:int=1
    def __post_init__(self):
        if bool(self.leaf is None)==bool(not self.children):
            raise ValueError('tree must be a leaf xor a branch')

def leaf(k,d):
    a,ar=d[k]
    if len(a)!=len(set(a)) or ar.shape!=(2,)*len(a):
        raise ValueError(f'unsupported axes/domain on {k}')
    return Node(frozenset(a),k,tuple(zip(a,ar.shape)))

def pair(a,b):
    return Node(a.boundary^b.boundary,None,(),(a,b),a.count+b.count)

def check_network(d):
    all_axes={}
    for k in d:
        v=leaf(k,d)
        for i,c in v.ordered:all_axes[i]=all_axes.get(i,0)+1
    if set(all_axes.values())!={2}:raise ValueError('scalar wire dimensions/incidence invalid')

def layout_key(d):
    return tuple(sorted((k,tuple(zip(a,ar.shape))) for k,(a,ar) in d.items()))

def salvage(old,d):
    """Maximal clades with same ordered wire incidence and boundary/domain."""
    used=set();saved=[]
    expected={k:tuple(zip(a,ar.shape)) for k,(a,ar) in d.items()}
    def visit(v):
        if v.leaf is not None:
            # Recompute boundary and validate exact ordered signatures.
            ok=expected.get(v.leaf)==v.ordered and frozenset(i for i,s in v.ordered)==v.boundary
            return (ok,(v,),{v.leaf} if ok else set())
        a,b=v.children
        va,front_a,sa=visit(a)
        vb,front_b,sb=visit(b)
        ok=va and vb and not (sa&sb) and a.boundary^b.boundary==v.boundary
        return ok, (v,) if ok else front_a+front_b, sa|sb
    _,unused,_=visit(old)
    for w in unused:
        if w.leaf is not None:continue
        saved.append(w)
        p=[w]
        while p:
            v=p.pop()
            if v.leaf:
                if v.leaf in used:raise ValueError('duplicate preserved leaf')
                used.add(v.leaf)
            else:p.extend(v.children)
    saved.extend(leaf(k,d) for k in d if k not in used)
    return saved,len(used),len(saved)

def greedy(parts,seed,mode=0):
    # After each reduction, live scalar-network wire incidence is at most two.
    rr=Random(seed)
    adj={};st={};active={};heap=[]
    combine=0
    for k,a in enumerate(parts):
        st[k]=sum(1<<adj.setdefault(i,len(adj)) for i in sorted(a.boundary))
        active[k]=a
    incidence={}
    for j,b in st.items():
        while b:
            i=b&-b;b-=i;incidence.setdefault(i,set()).add(j)
    def weight(a,b):
        g,h=st[a],st[b]
        fl=(g|h).bit_count(); out=(g^h).bit_count()
        # Distinct fixed selection policies; jitter counts only in randomized trials.
        sc=(out+.42*fl if mode%3==1 else fl+.16*out*max(mode%3,1))
        if seed or mode:sc+=rr.uniform(-.7,.7)
        heappush(heap,(sc,fl,out,min(a,b),max(a,b)))
    for q in incidence.values():
        if len(q)==2:
            a,b=sorted(q);weight(a,b)
        elif len(q)!=0:raise ValueError('invalid cluster incidence')
    p=len(parts)
    while len(active)>1:
        while heap:
            sc,f,u,a,b=heappop(heap)
            if a in active and b in active:break
        else:
            a,b=sorted(active,key=lambda j:(st[j].bit_count(),j))[:2]
        save=active.pop(a); keep=active.pop(b)
        w=pair(save,keep); active[p]=w
        x=st.pop(a);y=st.pop(b);z=x^y;st[p]=z
        v=x|y;neighbors=set()
        while v:
            i=v&-v;v-=i
            us=incidence[i]
            us.discard(a);us.discard(b)
            if z&i:
                neighbors|=us;us.add(p)
        for q in sorted(neighbors):weight(p,q)
        p+=1
    return next(iter(active.values()))

def cost(tree,d,deep=True):
    total=0;writes=0;largest=0;live=sum(a.size for _,a in d.values()); peak=live; touched=set()
    def fold(t):
        nonlocal total,writes,largest,live,peak
        if t.leaf is not None:
            if t.leaf not in d or t.leaf in touched:raise ValueError('missing or reused leaf')
            if deep:
                a,z=d[t.leaf]
                if tuple(zip(a,z.shape))!=t.ordered or frozenset(a)!=t.boundary:
                    raise ValueError('leaf signature mismatch')
            touched.add(t.leaf);return 1<<len(t.boundary)
        l,r=t.children
        x=fold(l); y=fold(r)
        if deep and l.boundary^r.boundary!=t.boundary:raise ValueError('incorrect tree boundary')
        z=1<<len(t.boundary)
        writes+=z; live+=z; peak=max(peak,live); largest=max(largest,z)
        total+=1<<len(l.boundary|r.boundary)
        live-=x+y
        return z
    fold(tree)
    if touched!=d.keys() or tree.boundary:raise ValueError('not a complete scalar network')
    return total,writes,largest,peak

def execute(tree,d):
    """No result cache; every invocation reconstructs all contractions."""
    def go(t):
        if t.leaf is not None:return d[t.leaf]
        l,r=t.children
        a,x=go(l);b,y=go(r)
        shared=sorted(set(a)&set(b))
        p=np.tensordot(x,y,axes=([a.index(i) for i in shared], [b.index(i) for i in shared]))
        o=tuple(i for i in a+b if i not in shared)
        if set(o)!=t.boundary:raise ValueError('executor boundary')
        return o,p
    a,z=go(tree)
    if a:raise ValueError('not a scalar')
    return complex(z.item())
