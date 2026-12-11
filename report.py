"""Render the scorecard and inspect limits without collapsing metrics."""
import argparse,json,statistics as stats
from pathlib import Path

def pairs(raw, arms, ids):
    w=[]
    for k in ids:
        a,b=(raw["measurements"][x][k] for x in arms)
        for aa,bb in zip(a,b,strict=True):
            if aa["status"]==bb["status"]=="ok":
                w.append((aa["total_ms"],bb["total_ms"]))
    return w

def describe(sc,raw):
    b,c=sc["baseline"]["metrics"],sc["candidate"]["metrics"]
    arms=[sc[x]["arm"] for x in ("baseline","candidate")]
    print("# Exact simulator benchmark: per-metric review")
    print("\nCPU:",raw["meta"]["cpu"],"· pinned core",raw["meta"]["logical_core"])
    print("\nMetric | Stock | Reuse\n---|---:|---:")
    for label,k in [("Sampled widths by family","sampled_width_by_family"),("Sampled depths by family","sampled_depth_by_family"),
                    ("Held-out full sequence median, ms","edit_sequence_median_ms"),
                    ("Peak process RSS, MiB","peak_process_mib"),("Worst absolute amplitude error on passed replicates","absolute_error_max"),
                    ("Middle-cut entropy of largest passed Bell test, bits","entanglement_middle_cut_bits"),
                    ("Held-out case completion fraction","holdout_coverage"),("Passed cases","successful_cases")]:
        def fmt(x):
            if x is None:return "incomplete"
            if isinstance(x,dict):return ", ".join(f"{k} {v if v else 'none'}" for k,v in x.items())
            return f"{x:.5g}"
        print(f"{label} | {fmt(b[k])} | {fmt(c[k])}")
    print(f"Conversion | Shared Quimb measurements below | Same converter")
    print("\n## Latency and coverage on held-out families")
    for fam in sorted({r["family"] for r in raw["cases"] if r["split"]=="holdout"}):
        cases=[r for r in raw["cases"] if r["family"]==fam and r["split"]=="holdout"]
        cover=[sum(all(z["status"]=="ok" for z in raw["measurements"][x][r["id"]]) for r in cases) for x in arms]
        pp=pairs(raw,arms,[r["id"] for r in cases if r["kind"]=="local"])
        print(f"- {fam}: {cover[0]}/{len(cases)} vs {cover[1]}/{len(cases)} complete.",
              f"Median paired time ratio on {len(pp)} matched successful local-edit repeats: {stats.median(b/a for a,b in pp):.3f}." if pp else "")
    print("\n## Shared conversion results\n\nState | Qubits | Dense→MPS ms | MPS→dense ms | Peak RSS MiB | Bond | L2 error\n---|---:|---:|---:|---:|---:|---:")
    conv=raw["conversion"]
    for state,n in sorted({(x["state"],x["n"]) for x in conv}):
        e,d=(next(x for x in conv if x["state"]==state and x["n"]==n and x["direction"]==rd) for rd in ("encode","decode"))
        if all("total_ms" in x for x in (e,d)):
            print(f"{state} | {n} | {e['total_ms']:.4f} | {d['total_ms']:.4f} | {max(e['peak_mib'],d['peak_mib']):.2f} | {e['max_bond']} | {max(e['l2_error'],d['l2_error']):.3g}")
        else:
            print(f"{state} | {n} | {e['status']} | {d['status']} | – | – | –")
    print("\n## Review flags (not a decision)")
    for k in ("measured_improvement_flags","measured_regression_flags","unresolved_cases"):
        print(f"\n{k.replace('_',' ').capitalize()}:")
        for z in sc[k]: print("-",z)
        if not sc[k]: print("- None")
    print("\nNo composite score. See raw measurements for failed and passed repeats.")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("scorecard");p.add_argument("measurements")
    z=p.parse_args();describe(json.loads(Path(z.scorecard).read_text()),json.loads(Path(z.measurements).read_text()))
