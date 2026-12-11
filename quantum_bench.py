"""Pinned CPU benchmark for stock Cotengra and a warm structural planner."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
from resource import getrusage, RUSAGE_SELF, setrlimit, RLIMIT_AS
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / ".deps"))
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

os.environ["PYTHONHASHSEED"] = "0"

ARMS = ("stock", "reuse", "numpy-stock", "numpy-reuse")
def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def freeze(p):
    import circuit
    from dataclasses import asdict
    cases = []
    def add(fam,n,d,s,panel):
        gates=circuit.draw(fam,n,d,s)
        cases.append(dict(id=f"{panel}.{fam}.{n}.{d}", group=f"{panel}.{fam}.{n}.{d}",
                          family=fam,split=p["families"][fam],panel=panel,n=n,depth=d,
                          kind="initial",bits=format(s % (1<<n),f"0{n}b"),gates=list(map(asdict,gates))))
    for j,fam in enumerate(p["families"]):
        for n in p["widths"]:
            add(fam,n,p["fixed_depth"],123101+311*j+n,"width")
        for d in p["depths"]:
            add(fam,p["fixed_width"],d,403501+831*j+d,"depth")
    for n in p["entanglement_widths"]:
        # Bell pairs across the middle cut; exactly n/2 bits of entropy.
        gates=[circuit.Gate(f"r{q}",(q,),"rx",math.pi/4) for q in range(n//2)]
        gates += [circuit.Gate(f"c{q}",(q,q+n//2),"cx",0.) for q in range(n//2)]
        bits="0110"*(n//4)
        pattern=(bits+"0"*n)[:n//2]
        cases.append(dict(id=f"entangled.bell.{n}",group=f"entangled.bell.{n}",panel="entangled",
                          family="distant-bell",split="holdout",n=n,depth=2,kind="initial",
                          bits=pattern*2,gates=list(map(asdict,gates)),analytic_entropy=n//2))
    for r in json.loads((HERE/"cases.json").read_text()):
        cases.append(dict(r, id=f"edit.{r['seed']}.{r['name']}",group=f"edit.{r['seed']}",panel="edit"))
    return cases

def worker(payload):
    import numpy as np
    import circuit, planner, bench, export_plan
    arm=payload.get("arm")
    if arm in ("stock","reuse") or payload["mode"]=="conversion":
        import quimb.tensor as qtn
        import cotengra as ctg
    p=payload["protocol"]
    limit=p["address_space_mib"]*1024*1024
    setrlimit(RLIMIT_AS,(limit,limit))
    mode=payload["mode"]
    if mode=="conversion":
        return conversion(payload["n"],payload["direction"],payload["state"])
    rows=payload["rows"]
    for r in rows:
        r["gates"]=[circuit.Gate(g["id"],tuple(g["qs"]),g["kind"],g["a"],g["b"]) for g in r["gates"]]
    if mode=="oracle":
        return [list(map(float,(v.real,v.imag,n))) for v,n in (circuit.ref(r) for r in rows)]
    prev=None; prior_key=None; cache={}; results=[]
    for row in rows:
        t0=time.perf_counter_ns()
        try:
            d=circuit.make_network(row); planner.check_network(d)
            key=planner.layout_key(d)
            t1=time.perf_counter_ns()
            if arm in ("stock","reuse"):
                # Keep the known stable tensor IDs and avoid geometry-changing simplification.
                tn=qtn.TensorNetwork([qtn.Tensor(a,inds=inds,tags={k}) for k,(inds,a) in d.items()])
                arrays=[t.data for t in tn.tensors]
                symbols={s:chr(0x400+i) for i,s in enumerate(sorted({k for t in tn.tensors for k in t.inds}))}
                inputs=["".join(symbols[i] for i in t.inds) for t in tn.tensors]
                sizes={i:2 for indices in inputs for i in indices}
                if key in cache:
                    tree,path,source=cache[key]; source="identical-layout-cache"
                else:
                    tree=None; path=None; source="fresh"
                    if arm=="reuse" and prev is not None:
                        old,new=dict(prior_key),dict(key)
                        edit=sum(old.get(k)!=new.get(k) for k in old.keys()|new.keys())
                        groups,kept,frontier=planner.salvage(prev,d) if edit<=.15*len(d) else (None,0,len(d))
                        seed=planner.greedy(groups,0) if kept>=.15*len(d) and frontier<=.75*len(d) else None
                        if seed is not None and bench.good(planner.cost(seed,d)):
                            tree=ctg.ContractionTree.from_path(inputs,"",sizes,ssa_path=export_plan.export(d,seed)["ssa_path"],check=True)
                            path=seed; source="repaired-tree"
                    if tree is None:
                        opt=ctg.HyperOptimizer(methods=["greedy"],max_repeats=p["planner_repeats"],
                                               max_time=None,parallel=False,progbar=False,on_trial_error="raise",
                                               optlib="random",optlib_opts={"seed":row.get("seed", 811+row["n"]*101+row["depth"])},
                                               simulated_annealing_opts=None,reconf_opts=None,
                                               slicing_opts=None,slicing_reconf_opts=None)
                        tree=opt.search(inputs,"",sizes)
                        # Convert stock SSA back to validated pilot tree for future edits.
                        live={i:planner.leaf(k,d) for i,k in enumerate(d)}
                        for i,(a,b) in enumerate(tree.get_ssa_path()):
                            live[len(d)+i]=planner.pair(live.pop(a),live.pop(b))
                        path=next(iter(live.values()))
                    stats=planner.cost(path,d); cache[key]=(tree,path,source)
                t2=time.perf_counter_ns()
                if not bench.good(stats):
                    last=peak()
                    results.append(dict(id=row["id"],status="complexity_cap",peak_mib=last));prev=None;prior_key=None;continue
                val=complex(tree.contract(arrays,backend="numpy"))
            else:
                if key in cache:
                    path,stats,source=cache[key];source="identical-layout-cache"
                else:
                    old,new=dict(prior_key or ()),dict(key)
                    edit=sum(old.get(k)!=new.get(k) for k in old.keys()|new.keys())
                    path,stats,source,*_=bench.pick(d,prev,"gated" if arm=="numpy-reuse" else "cold",
                                                   p["planner_goal_ms"]/1000,414+row["n"],edit)
                    cache[key]=path,stats,source
                t2=time.perf_counter_ns()
                if not bench.good(stats):
                    results.append(dict(id=row["id"],status="complexity_cap",peak_mib=peak()));prev=None;prior_key=None;continue
                val=planner.execute(path,d)
            total=(time.perf_counter_ns()-t0)/1e6
            if not (math.isfinite(val.real) and math.isfinite(val.imag)):
                raise ArithmeticError("non-finite amplitude")
            results.append(dict(id=row["id"],status="ok" if total<=p["per_query_ms"] and peak()<=p["memory_mib"] else "budget",
                amplitude=[val.real,val.imag],total_ms=total,plan_ms=(t2-t1)/1e6,
                peak_mib=peak(),source=source,largest_array_elements=stats[2]))
            prev=path if total<=p["per_query_ms"] else None
            prior_key=key if prev is not None else None
        except MemoryError:
            results.append(dict(id=row["id"],status="memory_limit",peak_mib=peak()))
            prev=None;prior_key=None;cache={}
    return results

def peak():
    return getrusage(RUSAGE_SELF).ru_maxrss/1024

def conversion(n,direction,state):
    import numpy as np
    if state=="product":
        v=np.array([1,0],dtype=np.complex128)
        for i in range(n-1):
            a=(i+1)/n
            v=np.kron(v,np.array([np.cos(a),1j*np.sin(a)]))
    else:
        v=np.zeros(1<<n,dtype=np.complex128)
        k=1<<(n//2)
        ii=np.arange(k)
        v[ii*(k+1)]=(-1j)**np.array([int(i).bit_count() for i in ii])/np.sqrt(k)
    import quimb.tensor as qtn
    def encode():
        return qtn.MatrixProductState.from_dense(v,dims=[2]*n,cutoff=1e-14)
    def decode(mps):
        return np.asarray(mps.to_dense()).reshape(-1)
    # Prime the same numeric backend in both direction arms before timing.
    tiny=qtn.MatrixProductState.from_dense(np.array([1,0,0,0],dtype=np.complex128),dims=[2,2],cutoff=1e-14)
    tiny.to_dense()
    # Isolate direction's timing. Whole-process RSS includes setup and verification.
    durations=[]; phase_rss=[]
    for _ in range(3):
        if direction=="decode":
            m=encode()
        start=time.perf_counter_ns()
        if direction=="encode":
            m=encode()
        else:
            w=decode(m)
        durations.append((time.perf_counter_ns()-start)/1e6)
        phase_rss.append(peak())
        if direction=="encode":
            w=decode(m)
    return dict(status="ok",total_ms=statistics.median(durations),peak_mib=max(phase_rss),
        samples=[dict(total_ms=t,peak_mib=m) for t,m in zip(durations,phase_rss,strict=True)],
        max_bond=m.max_bond(),l2_error=float(np.linalg.norm(w-v)),
        input_bytes=v.nbytes,mps_bytes=sum(t.data.nbytes for t in m.tensors))

def runproc(payload,p):
    try:
        q=subprocess.run([sys.executable,__file__,"worker"], input=json.dumps(payload),text=True,
                         capture_output=True,timeout=p["worker_seconds"])
    except subprocess.TimeoutExpired:
        return None,"worker_timeout"
    if q.returncode:
        if "MemoryError" in q.stderr:
            return None,"memory_limit"
        raise RuntimeError(q.stderr[-7000:] or f"worker exited {q.returncode}")
    return json.loads(q.stdout),None

def percentile(xs,q):
    return sorted(xs)[max(0,math.ceil(q*len(xs))-1)] if xs else None

def cpu(pick=None):
    if hasattr(os,"sched_getaffinity"):
        allowed=os.sched_getaffinity(0)
        pick=min(allowed) if pick is None else pick
        os.sched_setaffinity(0,{pick})
        return pick
    raise RuntimeError("Linux affinity is required for the pinned benchmark")

def collect(out,arms,core):
    p=json.loads((HERE/"protocol.json").read_text())
    cases=json.loads((HERE/"workloads.json").read_text())
    group={}
    for row in cases:
        group.setdefault(row["group"],[]).append(row)
    reference={}
    for rows in group.values():
        result, err=runproc(dict(mode="oracle",rows=rows,protocol=p),p)
        if err:
            raise RuntimeError(f"oracle failed: {rows[0]['id']} {err}")
        for row,(re,im,norm) in zip(rows,result,strict=True):
            if abs(norm-1)>1e-10:
                raise ValueError("reference norm failed")
            if "analytic_entropy" in row:
                k=row["analytic_entropy"]
                expected=(-1j)**row["bits"][:k].count("1")*2**(-k/2)
                if abs(complex(re,im)-expected)>1e-12: raise ValueError("Bell reference failed")
            reference[row["id"]]=complex(re,im)
    arm_runs={a:{} for a in arms}
    for lap in range(p["repeats"]):
        for group_id,rows in group.items():
            for arm in arms[lap%len(arms):]+arms[:lap%len(arms)]:
                result, err=runproc(dict(mode="simulate",arm=arm,rows=rows,protocol=p),p)
                result=result or [dict(id=r["id"],status=err) for r in rows]
                if [r["id"] for r in rows]!=[r["id"] for r in result]:
                    raise ValueError("incomplete measured cases")
                for res in result:
                    if "amplitude" in res:
                        want=reference[res["id"]]
                        error=abs(complex(*res["amplitude"])-want)
                        res["absolute_error"]=error
                        res["normalized_error"]=error/(p["amplitude_atol"]+p["amplitude_rtol"]*abs(want))
                        if res["normalized_error"]>1:
                            res["status"]="accuracy_failure"
                    arm_runs[arm].setdefault(res["id"],[]).append(res)
        print(f"Measured lap {lap+1}/{p['repeats']}", file=sys.stderr,flush=True)
    moves=[]
    for n in p["conversion_widths"]:
        for direction in ("encode","decode"):
            for state in ("product","bell"):
                v,err=runproc(dict(mode="conversion",n=n,direction=direction,state=state,protocol=p),p)
                v=v or dict(status=err)
                if v["status"]=="ok" and (v["l2_error"]>p["conversion_error_max"] or
                   v["total_ms"]>p["per_query_ms"] or v["peak_mib"]>p["memory_mib"]):
                    v["status"]="conversion_accuracy_or_time_failure"
                moves.append(dict(v,n=n,direction=direction,state=state))
    def versions():
        ds=list(importlib.metadata.distributions(path=[str(HERE/".deps")]))
        return dict(sorted((i.metadata["name"],i.version) for i in ds if i.metadata["name"]))
    meta=dict(cpu=next((s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines() if s.startswith("model name")),None),
              logical_core=core, python=sys.version.split()[0],executor_versions=versions(),
              protocol_sha256=digest(HERE/"protocol.json"),workload_sha256=digest(HERE/"workloads.json"),
              implementation_sha256={f:digest(HERE/f) for f in ("quantum_bench.py","circuit.py","planner.py","bench.py","export_plan.py")},
              threads=1,dtype="complex128",memory_limit_scope="per isolated worker address space",
              timing_scope="warm process, includes graph, plan, contraction; import time excluded")
    case_index=[{k:r[k] for k in ("id","group","family","panel","split","n","depth","kind")} for r in cases]
    dump(out,dict(meta=meta,cases=case_index,measurements=arm_runs,conversion=moves))

def med(rows,key):
    return statistics.median(x[key] for x in rows) if rows and all(key in x for x in rows) else None

def passed(rows):
    return bool(rows) and all(r["status"]=="ok" for r in rows)

def panel(run,arm):
    p=json.loads((HERE/"protocol.json").read_text())
    cases=run["cases"]; m=run["measurements"][arm]
    good=lambda r:passed(m[r["id"]])
    fams=list(p["families"])
    width={f:max((r["n"] for r in cases if r["family"]==f and r["panel"]=="width" and good(r)),default=0) for f in fams}
    depth={f:max((r["depth"] for r in cases if r["family"]==f and r["panel"]=="depth" and good(r)),default=0) for f in fams}
    holds=[r for r in cases if r["split"]=="holdout"]
    ent=[r for r in cases if r["panel"]=="entangled"]
    edit=[r for r in cases if r["panel"]=="edit" and r["split"]=="holdout"]
    groups=sorted({r["group"] for r in edit})
    sequences={}
    for g in groups:
        vals=[m[r["id"]] for r in edit if r["group"]==g]
        if all(passed(x) for x in vals):
            sequences[g]=statistics.median(sum(x[i]["total_ms"] for x in vals) for i in range(p["repeats"]))
        else:
            sequences[g]=None
    ok=[x for rows in m.values() for x in rows if x["status"]=="ok"]
    conv=run["conversion"]
    return dict(sampled_width_by_family=width,sampled_depth_by_family=depth,
        holdout_coverage=sum(good(r) for r in holds)/len(holds),
        entanglement_middle_cut_bits=max((r["n"]//2 for r in ent if good(r)),default=0),
        edit_sequence_median_ms=statistics.median(sequences.values()) if all(x is not None for x in sequences.values()) else None,
        heldout_sequences_ms=sequences,peak_process_mib=max((x["peak_mib"] for rows in m.values() for x in rows if "peak_mib" in x),default=None),
        absolute_error_max=max((x["absolute_error"] for x in ok),default=None),
        normalized_error_max=max((x["normalized_error"] for x in ok),default=None),
        successful_cases=sum(good(r) for r in cases),total_cases=len(cases),
        conversion=conv)

def adjudicate(run,base,cand):
    p=json.loads((HERE/"protocol.json").read_text())
    if run["meta"]["protocol_sha256"]!=digest(HERE/"protocol.json") or run["meta"]["workload_sha256"]!=digest(HERE/"workloads.json"):
        raise ValueError("scorecard bundles require the same frozen protocol and workloads")
    b,c=(panel(run,x) for x in (base,cand))
    a,z=(run["measurements"][x] for x in (base,cand))
    regress=[]; unresolved=[]; gains=[]
    def compare(label,old,new,floor,promotable=True):
        if old is None or new is None:
            return
        if new-old>max(floor,p["max_relative_regression"]*old):
            regress.append(label)
        if promotable and old-new>max(floor,p["min_relative_win"]*old):
            gains.append(label)
    for row in run["cases"]:
        k=row["id"]; xa,xb=a[k],z[k]
        if any(r["status"]=="accuracy_failure" for r in xb):
            regress.append(f"{k}: accuracy")
        if passed(xa) and not passed(xb):
            regress.append(f"{k}: lost coverage")
        if passed(xb) and not passed(xa):
            gains.append(f"{k}: gained coverage")
        if not(passed(xa) and passed(xb)):
            unresolved.append(k)
        if passed(xa) and passed(xb):
            # Small per-case times are noisy. Gains require an aggregate/sequence win.
            compare(f"{k}: time",med(xa,"total_ms"),med(xb,"total_ms"),p["material_timing_floor_ms"],False)
    compare("peak process RAM",b["peak_process_mib"],c["peak_process_mib"],p["material_memory_floor_mib"])
    for g,v in b["heldout_sequences_ms"].items():
        compare(f"{g}: full sequence",v,c["heldout_sequences_ms"][g],p["material_timing_floor_ms"],False)
    compare("held-out full sequence latency",b["edit_sequence_median_ms"],c["edit_sequence_median_ms"],p["material_timing_floor_ms"])
    if any(v["status"]!="ok" for v in run["conversion"]):
        unresolved.append("conversion cases")
    return dict(baseline=dict(arm=base,metrics=b),candidate=dict(arm=cand,metrics=c),
                measured_improvement_flags=gains,measured_regression_flags=regress,unresolved_cases=unresolved,
                conversion_note="Both planner arms use the same measured Quimb converter. No relative conversion claim.",
                judgment="manual: no composite score, no automated winner")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    sp=ap.add_subparsers(dest="cmd",required=True)
    sp.add_parser("freeze")
    p=sp.add_parser("run");p.add_argument("--output",default="measurements.json");p.add_argument("--cpu",type=int)
    p.add_argument("--arms",nargs=2,choices=ARMS,default=("stock","reuse"))
    p=sp.add_parser("compare");p.add_argument("input");p.add_argument("--output",default="scorecard.json")
    p.add_argument("--baseline",choices=ARMS,default="stock");p.add_argument("--candidate",choices=ARMS,default="reuse")
    sp.add_parser("worker")
    ns=ap.parse_args()
    if ns.cmd=="freeze":
        dump(HERE/"workloads.json",freeze(json.loads((HERE/"protocol.json").read_text())))
    elif ns.cmd=="worker":
        print(json.dumps(worker(json.load(sys.stdin)),allow_nan=False))
    elif ns.cmd=="run":
        if not ((ns.arms==("stock","reuse") or list(ns.arms)==["stock","reuse"]) or list(ns.arms)==["numpy-stock","numpy-reuse"]):
            ap.error("use stock/reuse or numpy-stock/numpy-reuse as a matched pair")
        collect(ns.output,list(ns.arms),cpu(ns.cpu))
    else:
        run=json.loads(Path(ns.input).read_text())
        result=adjudicate(run,ns.baseline,ns.candidate)
        dump(ns.output,result)
        print(json.dumps({k:result[k] for k in ("judgment","measured_improvement_flags",
                                        "measured_regression_flags","unresolved_cases")},indent=2))
if __name__=="__main__":
    main()
