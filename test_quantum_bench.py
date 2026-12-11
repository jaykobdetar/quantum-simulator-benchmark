import json
from pathlib import Path
import unittest
import quantum_bench as q

P = json.loads((q.HERE/"protocol.json").read_text())
CASES = json.loads((q.HERE/"workloads.json").read_text())

class TestContract(unittest.TestCase):
    def test_frozen_cases(self):
        self.assertEqual(json.loads(json.dumps(q.freeze(P))), CASES)
        self.assertEqual(len(CASES),len({x["id"] for x in CASES}))
        for row in CASES:
            self.assertEqual(len(row["bits"]),row["n"])
            self.assertEqual(len(row["gates"]),len({g["id"] for g in row["gates"]}))
        for panel in ("width","depth"):
            self.assertEqual({r["family"] for r in CASES if r["panel"]==panel},set(P["families"]))
    def test_stock_and_reuse_use_correct_amplitudes(self):
        rows=[r for r in CASES if r["panel"]=="edit" and r["family"]=="line" and r["n"]==12]
        self.assertEqual(len(rows),5)
        oracle,err=q.runproc(dict(mode="oracle",rows=rows,protocol=P),P)
        self.assertIsNone(err)
        saw_repair=False
        for arm in ("stock","reuse"):
            out,err=q.runproc(dict(mode="simulate",arm=arm,rows=rows,protocol=P),P)
            self.assertIsNone(err)
            self.assertEqual([r["id"] for r in rows],[r["id"] for r in out])
            self.assertEqual(out[1]["source"],"identical-layout-cache")
            for (re,im,_),v in zip(oracle,out,strict=True):
                self.assertEqual(v["status"],"ok")
                self.assertLess(abs(complex(re,im)-complex(*v["amplitude"])),1e-12)
            saw_repair |= any(v["source"]=="repaired-tree" for v in out)
        self.assertTrue(saw_repair)
    def test_actual_conversion(self):
        for state, expected in (("product",1),("bell",16)):
            for direction in ("encode","decode"):
                r,err=q.runproc(dict(mode="conversion",n=8,state=state,direction=direction,protocol=P),P)
                self.assertIsNone(err)
                self.assertEqual(r["max_bond"],expected)
                self.assertLess(r["l2_error"],1e-12)
                self.assertGreater(r["peak_mib"],0)
    def test_injected_regression_is_not_hidden_by_other_improvements(self):
        index=[{k:r[k] for k in ("id","group","family","panel","split","n","depth","kind")} for r in CASES]
        normal=dict(status="ok",total_ms=10,peak_mib=120,normalized_error=.01,absolute_error=1e-14)
        faster=dict(normal,total_ms=5)
        a={r["id"]:[dict(normal) for _ in range(P["repeats"])] for r in index}
        b={r["id"]:[dict(faster) for _ in range(P["repeats"])] for r in index}
        b["depth.grid.12.16"][0]["status"]="accuracy_failure"
        report=q.adjudicate(dict(meta=dict(protocol_sha256=q.digest(q.HERE/"protocol.json"),
            workload_sha256=q.digest(q.HERE/"workloads.json")),cases=index,
            measurements=dict(stock=a,reuse=b),conversion=[]),"stock","reuse")
        self.assertTrue(report["measured_improvement_flags"])
        self.assertIn("depth.grid.12.16: accuracy",report["measured_regression_flags"])
        self.assertIn("depth.grid.12.16: lost coverage",report["measured_regression_flags"])
        self.assertIn("depth.grid.12.16",report["unresolved_cases"])
        self.assertTrue(report["judgment"].startswith("manual"))

if __name__=="__main__":
    unittest.main()
