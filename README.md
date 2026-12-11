# Quantum simulator benchmark (CPU pilot v1)

An exact scalar-amplitude benchmark for **Quimb 1.16.0 + Cotengra 0.8.3**, and a structural contraction-tree reuse experiment. The runner builds tensors with stable labels from frozen circuits, wraps them as Quimb networks, and executes both planner arms with the same Cotengra/NumPy contraction backend. It does not replace either library, does not approximate amplitudes by truncation, and does not benchmark noise, sampling, full statevector output, GPUs, or large-scale algorithms.

**No composite score.** Read the scorecard across all eight dimensions. An improvement flag is a measurement flag, not an approval. Inspect mixed outcomes and repeat near-threshold timings before adopting a change. Initial suggested flag thresholds are in the protocol: 10% regression with a 0.15 ms floor for time and 2 MiB for peak RAM; a 15% improvement floor for the aggregate sequence. Accuracy failures and coverage losses are always listed. These are review thresholds, not statistical confidence guarantees.

## Reproduce

Linux on one CPU, Python 3.12. Use an isolated local dependency directory; do not install into system Python:

```sh
python3.12 -m pip install --target .deps -r requirements.lock
python3.12 -m unittest -v test_quantum_bench.py
python3.12 quantum_bench.py run --output measurements.json
python3.12 quantum_bench.py compare measurements.json --output scorecard.json
python3.12 report.py scorecard.json measurements.json
```

Defaults pin the lowest available logical CPU and one BLAS thread. Override `--cpu N` if keeping it the same across runs. A full run may take several minutes because scenarios are isolated in separate processes. The shipped workloads are frozen; `freeze` intentionally regenerates the fixture file and can be checked against its recorded digest. Raw data contain machine, package versions, code hashes, protocol hash and workload hash. The compare command requires the same frozen protocol and workloads. Compare within one interleaved run where possible; operating-system load and package upgrades can shift timing.

## What it measures

| Dimension | Operational definition |
|---|---|
| Width | Largest **sampled** successful qubit count per family at 6 scheduled circuit steps. All replicates must pass. An upper ladder endpoint is not an upper bound. |
| Depth | Largest **sampled** successful scheduled step count per family at 12 qubits. Steps are generator rounds (single-qubit layer followed by the family’s two-qubit layer), not hardware-transpiled depth. |
| Time | Graph construction, planning and contraction wall time, per request and full held-out edit sequence including initial plan and fallback. Imports and oracle time are excluded. Both arms use the same fixed seeded stock-search trial count on fresh/fallback cases; the per-query wall limit is assessed after each request. |
| Memory | Linux peak process RSS in isolated workers, in MiB; sequence-case readings are cumulative high-water marks for the worker. Includes dependencies, not the independent oracle. Workers have a separate address-space ceiling. |
| Accuracy | Complex128 amplitude error against independent dense propagation, with absolute-plus-relative tolerance. Includes an analytical product of Bell-pair amplitudes and norm checks. Both code paths share gate matrices, not the simulation algorithm. |
| High entanglement | Analytic distant Bell-pair circuits with up to 8 bits of middle-cut entropy, explicitly separated from general entangled circuits. This panel is **not** evidence of capacity for arbitrary highly entangled states. |
| Generalization | Entire grid and moving-nonlocal families are held out from pilot tuning; distant Bell is a separate analytic control. Coverage is reported per family, including failures. Future tuning on these fixtures requires new holdouts to make a fresh generalization claim. |
| Conversion | Quimb dense→MPS and MPS→dense on product and distant-Bell states. Measures both directions, working RSS, bond size, array bytes and reconstructed-vector L2 error. A fixed cutoff of 1e-14 may discard roundoff-size components. Both planner arms share this measured converter; changing planners doesn't establish a conversion improvement. |

The time/accuracy checks are per query. A result has to meet the frozen observed wall-time ceiling, actual peak RSS limit, working-address limit, and pre-execution complexity cap (8 MiB modeled single tensor and 2^26 modeled multiply-sum units). The latter protects the PC and may reject a workload that another method could handle. Failed cases are never erased or counted as completed. The scorecard does not substitute for real resource-limit testing.

## What differs between arms

Both arms use the same exact Cotengra executor, the same tensor arrays, and identical-layout plan caches. The stock arm is **configured stock Cotengra** (greedy HyperOptimizer, 12 fixed seeded trials, no annealing/slicing/reconfiguration in this profile), not a claim about the best available Cotengra preset. On actual local edits, the reuse arm validates signatures and preserves unchanged subtrees, then completes a tree and passes its checked SSA schedule to Cotengra. If the changed graph is too different or the repaired tree exceeds the preflight limit, it asks the same stock planner to build a fresh plan. No numeric intermediates are cached. The warm arm may return a worse tree earlier; raw plan size, runtime and correctness let us see that.

This is the first profile, not a definitive leaderboard. Use the raw per-case results and repeated measurements; a next profile can raise the width/depth ladders, add more held-out families, or compare stronger or memory-aware stock planners. Keep those profiles separate instead of silently changing the yardstick.

## Known reproducibility limit

The frozen pilot used a fixed number of HyperOptimizer trials and seeded its
parameter search. The upstream greedy trial's internal jitter may still vary
between processes in this version. Treat apparent wins on untouched circuits
and fallback-only cases as noise or path variation unless independently
replayed with deterministic planner randomness. Raw scores preserve that
variation. See [agent experiment rules](AGENT-EXPERIMENTS.md).
