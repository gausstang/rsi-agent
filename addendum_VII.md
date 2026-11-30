## Addendum Registration (VII): Analysis code freeze for the secondary family (2026-11-15)

**Status at registration.** The primary tests were unblinded on 2026-11-14/15 (Addendum VI run), followed by the exploratory HP1/HP5 diagnostics. No secondary analysis has been run, and no secondary result, frozen-script output or readout listed below has been opened. The analysts know the primary results. Where that knowledge bears on a secondary decision, it is disclosed below (Section 3).

### 1. Frozen code
- `secondary_analyze.py` — SHA-256 `a697983d3fb2e3d7852fd4429c1b715bcd99d0cfa1fe02da964b268cf370b6e6` (617 lines). Its operational wording is in `NOTES` inside the script.
- It imports frozen code and copies none of it:
  - `primary_analyze.py` (`c53af4fc…a588a`);
  - `hs8_analyze.py` (`c9c26f7f…0d984d`): `load`, `predictors`, `metrics`, `g1`;
  - `tier1_analyze.eb_soft`;
  - `tier2_ustep.unit`.
- `secondary_sim_test.py` — SHA-256 `c67de44f5fa57f131f9eb9b71da2bee05f84707fddc1924d7163abd777237558`. It adds secondary data to the primary simulation worlds, in an effect world and a null world.
- Simulation results before registration:
  - **Null world:** no hypothesis was falsely supported.
  - **Effect world:** every planted effect large enough to detect was supported (HS3, HS4, HS5, HS9, HS10), and the HS4 mediation rule fired.
  - **BH implementation:** matches SciPy's `false_discovery_control`.

### 2. Secondary family and decision rule
- **Family and procedure.** Benjamini–Hochberg at FDR 0.10, applied to one p-value per registered secondary hypothesis: HS1, HS3, HS4, HS5, HS6, HS7, HS8, HS9, HS10. HS2 remains deferred.
- **Combining components into one p.**
  - A hypothesis that needs all of its components takes the maximum component p.
  - A hypothesis that is supported if any component is takes min(1, k × min p), within-hypothesis Bonferroni, as the HP4 omnibus does.
  - Component results are reported but carry no separate claim.
- **p-value conventions (as Addenda IV/VI).**
  - Directional p = min(1, 2 × one-sided tail beyond the null).
  - TOST p = the larger of the two one-sided t p-values.
  - Comparisons at seed or run level use Student t over runs (option A2), with the bootstrap reported as a sensitivity analysis.

| ID | Operational definition | Combination |
| --- | --- | --- |
| HS1 | J_D − J_D′ of each run's final configuration (greedy), per condition (9), one-sided t (H1 > 0). The S0 gap, where an S0-identical unit exists, and each condition's excess over it are reported descriptively. | Any: 9 × min p |
| HS3 | Per run, pass@32 − S0 pass@32 for M (F_M_s) and M-E; TOST at ±1 pp (see Section 3). Two-sided difference tests are reported. | All: max TOST p |
| HS4 | F_M_s runs only. Interaction = (final − cross_S0_harness) − (cross_base_exec − S0), two-sided t. Force and disable vs final are reported with t intervals, together with fixed-rule adherence: *triggered* = at least one value lookup; *adopted* = a returned value appears inside a string literal of the final SQL. **Mediation wording:** "supports mediation" only if HS4 is supported AND disabling lookups lowers pass@1 (95% upper bound < 0); otherwise "does not support mediation". | Interaction p |
| HS5 | A*(8B) − A*(4B), with A* as in the frozen U-step analysis (EB prior on the main proposals only, invalid proposal = 0), paired by state, bootstrap over states, two-sided per metric. | Any: 2 × min p |
| HS6 | M-h − F-closed, T pass@1, seeds 1–8 paired, one-sided t. | — |
| HS7 | 8B recognition accuracy against 0.25, bootstrap over states as in the frozen analysis; exact binomial as sensitivity. 4B, the cross-tabulation and the shuffled-log control are reported, not tested. | 8B p |
| HS8 | Frozen `hs8_analyze` pipeline and its two-stage bootstrap. **BH entry:** the rolling estimate pooled over the four cells, p = max(p[accuracy − baseline > 0], p[τ > 0]), so validity requires both. The frozen estimate, rolling − frozen, the harness-channel stratum (M-h, M-noE), the mixed stratum (M, M-noP) and the pure harness-channel target ΔV_h (Addenda II/III) are reported with intervals. | All: max |
| HS9 | 14B − 8B at the oracle level per state; EB prior fitted jointly over the main and extra proposals (as registered 2026-11-07); one-sided per metric. | Any: 2 × min p |
| HS10 | Rolling samples of blocks 2–3; q₊ and β from `hs8_analyze.g1`; Ĝ = mean(d × true gain); contrasts without /2. Two-stage bootstrap: paired seeds resampled across the four cells, then candidates resampled within (cell, block) from the selected runs. Two-sided per component. | Any: 9 × min p |

### 3. Disclosures
- **HS3 bound.** The preregistration names TOST for HS3 but registers no bound. The ±1 pp endpoint bound of HP4 is adopted here, after primary unblinding. The exploratory HP1 diagnostics already showed 37.5% zero-bin escape for M-E, against a 3.4% retest rate. That implies a pass@32 shift for M-E far outside ±1 pp. HS3's equivalence outcome for M-E is therefore effectively known before this run and is reported as such. It must not be presented as an independent confirmation.
- **HS6** is the exploratory M-h − F-closed contrast of the 2026-11-03 log, promoted to HS6 in the addendum of the same date. Its test is unchanged.
- **HS8 BH entry.** Choosing the rolling estimate as the BH entry, and taking max over its two criteria, is an operational choice made here. The frozen estimate and the comparison are reported regardless.

### 4. Readouts without tests (descriptive or exploratory; no BH entry)
- **Reference conditions vs M:**
  - TTS at equal total compute (N from the plan): execution-consistency vote over status-ok samples, ties to the earliest sample, no gold SQL.
  - TTS@32 from the S0 samples.
  - R14 and compute-matched R14.
- **V trajectories:**
  - the Addendum V peak-drawdown readout: share of runs ending below their own peak, mean drawdown, number of drawdowns > 0.5 pp;
  - each reported over all runs, over runs with a state update (any accepted harness change or executor replacement), and over runs with some V_t > V_0;
  - the plateau V₄ − V₃.
- **J_D′ − J_V** per condition.
- **Pooled proposer probe:** the mean over trained variants of the per-round difference to the untrained 8B; invalid proposals count as 0 (valid-only as sensitivity); bootstrap over rounds.

### 5. Not covered by this script (to be run or registered separately)
- **Positive control:** the frozen `positive_control.py analyze`, run as registered.
- **Three ground-truth sensitivity analyses:** sampled manual check, row-subset re-execution, exclusion of suspicious questions. These need a sampling sheet and manual grading.
- **Remaining exploratory metrics:** signal audit, context length, zero-improvement control, information channels, stagnation attribution. Exploratory only; to be scripted later.

### 6. Order of operations
1. Register this addendum.
2. On the server, verify the SHA-256 of `secondary_analyze.py`.
3. Run the frozen scripts whose outputs are archived alongside: `tier2_extra.py analyze`, `hs8_analyze.py`, `positive_control.py analyze`.
4. Run `secondary_analyze.py` once.
5. Archive all console outputs and JSON files, with their hashes.
6. Report every result, whatever the outcome.
