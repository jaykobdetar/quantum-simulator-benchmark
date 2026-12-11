# Exact simulator benchmark: per-metric review

CPU: AMD Ryzen 7 5800X 8-Core Processor · pinned core 0

Metric | Stock | Reuse
---|---:|---:
Sampled widths by family | grid 16, ladder 16, line 16, moving 16 | grid 16, ladder 16, line 16, moving 16
Sampled depths by family | grid 16, ladder 16, line 16, moving 16 | grid 16, ladder 16, line 16, moving 16
Held-out full sequence median, ms | 268.68 | 164.2
Peak process RSS, MiB | 211.08 | 203.66
Worst absolute amplitude error on passed replicates | 5.0037e-17 | 5.6479e-17
Middle-cut entropy of largest passed Bell test, bits | 8 | 8
Held-out case completion fraction | 1 | 1
Passed cases | 71 | 71
Conversion | Shared Quimb measurements below | Same converter

## Latency and coverage on held-out families
- distant-bell: 3/3 vs 3/3 complete. 
- grid: 17/17 vs 17/17 complete. Median paired time ratio on 12 matched successful local-edit repeats: 0.104.
- moving: 17/17 vs 17/17 complete. Median paired time ratio on 12 matched successful local-edit repeats: 0.122.

## Shared conversion results

State | Qubits | Dense→MPS ms | MPS→dense ms | Peak RSS MiB | Bond | L2 error
---|---:|---:|---:|---:|---:|---:
bell | 8 | 0.4978 | 0.1834 | 196.82 | 16 | 1.9e-16
bell | 12 | 1.7515 | 0.4346 | 197.66 | 64 | 1.97e-16
bell | 16 | 67.0737 | 9.1173 | 210.41 | 256 | 2.69e-15
product | 8 | 0.4117 | 0.1855 | 196.27 | 1 | 2.56e-16
product | 12 | 0.7993 | 0.2651 | 196.43 | 1 | 1.03e-15
product | 16 | 4.8117 | 0.4925 | 201.62 | 1 | 2.28e-15

## Review flags (not a decision)

Measured improvement flags:
- held-out full sequence latency

Measured regression flags:
- depth.ladder.12.8: time
- edit.16017.rewire: time
- edit.27179.rewire: time
- edit.39017.base: time
- edit.39017.rewire: time
- edit.46021.rewire: time
- edit.76031.rewire: time

Unresolved cases:
- None

No composite score. See raw measurements for failed and passed repeats.

Interpretation: the retained-path arm is promising for local edits. This run
does not establish wins on untouched circuits. The configured stock planner's
fixed trial count and seeded parameter search do not guarantee seeded
internal jitter. Treat fallback-only time flags and small RSS differences as
unconfirmed until a deterministic or appropriately replicated comparison.
