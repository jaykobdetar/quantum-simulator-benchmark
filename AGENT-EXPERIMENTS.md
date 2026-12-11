# Run one code experiment

The benchmark does not search a design space. Agents propose software changes; reviewers use the evidence to decide what to keep.

1. Pick a single hypothesis. Name the code path, targeted workloads, predicted gain, and likely regressions. Examples: reuse after one edited gate, lower peak memory by selecting a smaller tree, or speed conversion without changing its numerical tolerance.
2. Keep the workload byte hashes, protocol, output contract, environment and reference checks fixed. Do not change tests or budgets alongside an implementation change. Make changes in a separate checkout or copy; the baseline evidence stays untouched.
3. Measure baseline and candidate under the same CPU and package settings. The runner's stock/reuse comparison is a template for same-run A/B tests: hook the new behavior into the candidate arm, leave the baseline arm and oracle alone. For a change that affects both arms (shared executor, converter, imports), measure old and new checkouts separately on the same pinned CPU, alternating run order. Do not reuse shared conversion measurements to evaluate a converter change.
4. Report the raw scorecard and matched-case results for all eight dimensions. Separate healthy matched runs from failures; show cap hits and coverage changes. Treat untargeted single-run variations as suspect, especially when code paths are identical. Rerun close timing results and avoid changing the benchmark mid-experiment.
5. Let a reviewer decide: keep, keep only as opt-in, keep as a tradeoff candidate, or reject. Do not switch or overwrite the baseline automatically. If someone tunes against a held-out family, it moves into development and a genuinely new family becomes holdout for subsequent generalization claims.
