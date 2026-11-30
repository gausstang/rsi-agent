## Addendum Registration (VIII): Post-unblinding exploratory analyses and a second positive-control calibration (2026-11-15)

**Status.** The primary family (Addendum VI) and the secondary family (Addendum VII) have both been run and unblinded. Everything registered here is **exploratory**:
- it enters no hypothesis-testing family;
- it changes no registered decision;
- it is reported with effect sizes and intervals only.

It is registered so that the code and the design are fixed before the new GPU evaluation runs, and so that the order of events is on record.

### 1. Exploratory readouts already run (no GPU)
- **`exploratory_readouts.py`** (SHA-256 `adbd5ca1bf8c5bf6f22abde4bfe89c34b74f6e98295c38fe16143878a758a581`), run 2026-11-15 on the existing final-test units. It reports:
  - T pass@1 per condition;
  - paired contrasts against M-E (executor SFT at block boundaries, no harness search);
  - cumulative learning cost per condition (`learn_cost_gpu_h` at block 4);
  - 32-sample voting on each run's final configuration.
- **Reported results:**
  - M − M-E = −0.30 pp [−3.18, +2.58] over 8 paired seeds;
  - M-E learning cost 1.18 GPU-h, against M's 3.20 GPU-h;
  - 32-sample voting adds +4.6 to +5.1 pp over greedy for M, M-noP and M-E, and +3.7 (M-tool0) to +6.5 pp (M-judge) across all conditions with executor training.
- **Interpretation limits:**
  - with 8 seeds, equivalence within ±1 pp is not shown;
  - the harness-loop vs. SFT-only comparison is exploratory, not confirmatory.
- **`vote_curve.py`** (SHA-256 `1efce75645826c9d1313f593430728553fab44315be100b7f3eb88f5430aa66b`). The first version (`a4600268…3200a8f`) was killed for lack of memory before writing any output; the replacement changes only how units are loaded (one at a time, without caching), and gives identical output on the simulation data. It computes voting accuracy and pass@k at k = 1, 2, 4, 8, 16, 32 from the existing samples, as well as:
  - k = 64 for S0, pooled with the independent retest;
  - k = 138, the equal-compute TTS unit.

  Implementation details:
  - each k uses 20 random subsets shared across questions;
  - the vote rule is identical to `secondary_analyze.vote_correct`, verified to agree exactly on full sets and on subsets.

### 2. Second positive-control calibration (GPU, not yet run)
- **Reason.** The registered control (`positive_control.py`, 2026-11-10) passed calibration for 0 of 2 weaken–restore pairs, both of which weakened S0. It therefore could not show that the gate detects a known improvement.
- **Code.** `pc2_build.py` (SHA-256 `3e55e921ad0de551143d2b5cee1319f8d77699c96bda89d843f0d143fd50d75e`) only builds a new pair set. Evaluation and analysis use the frozen `positive_control.py` (SHA-256 `475fb8e3…cafb913`) unchanged: `eval` and `analyze`, with the same calibration rule, truth set, detection draws, thresholds and seed.
- **Weakenings, fixed here before any evaluation.** Each restoration is the S0 configuration itself.
  1. `instr_min`: instructions replaced by "Write one SQLite query that answers the question."
  2. `no_selfcorr`: self-correction off.
  3. `no_workflow`: empty workflow.
  4. `instr_min+no_selfcorr`: weakenings 1 and 2 together.
- **Decision rule (frozen, unchanged).**
  - A pair is used only if its restore gain on D′ has a 95% lower bound > 0.
  - Used pairs report their effect on O and the gate's detection rate at m ∈ {50, 200, 800}, both unadjusted (p ≤ 0.10) and at the strictest BH threshold (p ≤ 0.10/8).
  - Unused pairs are reported.
- **Scope of the conclusion.** A used pair shows that the gate detects an improvement of that size. It says nothing about smaller, naturally generated improvements. The weakenings were chosen after the first control failed and after unblinding; this is disclosed.
- **Reuse.** S0's existing evaluation is copied from `runs/pc` (same configuration key, same base executor, same item sets). Only the four weakened configurations are evaluated, an estimated < 1 GPU-hour.
- **Simulation test.** On simulated evaluations, weakenings with a planted loss passed calibration, those without one did not, and detection rose with m.

### 3. Order of operations
1. Register this addendum.
2. Run `vote_curve.py` (no GPU).
3. Start the GPU instance and verify all hashes.
4. Run `pc2_build.py`, then `positive_control.py eval`, then `positive_control.py analyze`.
5. Archive the console outputs and JSON files, with their hashes.
6. Report all results, whichever pairs pass.
