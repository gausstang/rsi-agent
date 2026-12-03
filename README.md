# rsi-agent

Code, preregistration and analysis scripts for the study **"Stagnation Mechanisms and Feedback Effectiveness in Agent Recursive Self-Improvement: A Preregistered Study with Small Open-Weight Language Models"** (HuanWen Tang, aSSIST University, ORCID [0009-0001-5870-4954](https://orcid.org/0009-0001-5870-4954); Xuren Wang, Capital Normal University, ORCID [0000-0001-8460-0764](https://orcid.org/0000-0001-8460-0764)).

## What the study does

A Qwen3-8B proposer modifies the harness of a Qwen3-4B executor on BIRD text-to-SQL, and the loop can fine-tune both models: the executor with LoRA on its own verified answers, the proposer with DPO. The study has three parts:

- 69 closed-loop runs in nine conditions, including a 2×2 factorial over proposer and executor training and a closed loop without feedback;
- an offline replay of selection rules on a frozen candidate pool;
- single-step interventions that vary the feedback given to the proposer.

Seven primary hypotheses (eight tests, Holm correction) and nine secondary hypotheses (Benjamini–Hochberg correction) were registered before the formal runs.

## Repository layout

| Path | Contents |
| --- | --- |
| `agent_rsi/` | The loop: harness, executor, proposer, verification gate, training |
| top-level `*.py`, `*.sh` | Run, experiment and analysis scripts (e.g. `run_loop.py`, `final_test.py`, `primary_analyze.py`, `secondary_analyze.py`, `gt_sensitivity.py`, `signal_audit.py`) |
| `analysis/` | Analysis console outputs, result files and the `ARCHIVE_SHA256_*.txt` hash lists |
| `docs/preregistration/` | The preregistration log with Addenda I to IX-b and the deviation log (`preregistration_log_zh.md`, the complete record), and an English version covering entries up to Addendum V (`preregistration_en_to_addendum_V.md`) |
| `docs/procedures/` | Procedures for the ground-truth checks and the manual check |

## Preregistration and analysis freeze

- The design, hypotheses, bounds and decision rules were frozen on 2026-10-28, before the formal runs, together with SHA-256 hashes of the code, the data splits and the model weights.
- Each analysis script was frozen and hashed before the results of its test family were inspected. The registered hashes are listed in the preregistration log; compare them with `sha256sum` before reuse.
- Later changes are recorded in dated addenda. The log states when each addendum was drafted and when it was entered.
- This repository is the first public deposit of these documents.
- Two exploratory analyses were added after all registered results were known, each entered in the log before it was run: E5 (`exposure_audit.py`, proposer-training exposure and per-seed table) and E6 (`bird_regrade.py`, re-grading under the comparison rule of the official BIRD evaluation script; added in release 1.0.1). Neither changes a registered decision.

## Data and outputs

- **Run outputs, logs, LoRA adapters, analysis archives and the data splits** are in the Zenodo dataset record DOI 10.5281/zenodo.24685334.
- **BIRD** is not redistributed here. Obtain it from its authors (CC BY-SA 4.0).
- **Qwen3 weights** (4B, 8B and 14B) are not included. Obtain them from the Qwen3 release.

## Environment

The runs used one NVIDIA H800 GPU (80 GB) under Ubuntu 22.04, with:

- vLLM 0.31.0
- Python 3.12.3
- PyTorch 2.13.0 (CUDA 13.0)
- Transformers 5.17.0
- PEFT 0.21.2
- TRL 1.14.2

The full package list is in `requirements-lock.txt`.

## License

The code is released under the MIT License (see `LICENSE`). Files in `analysis/` that contain BIRD questions, evidence strings or SQL (for example the manual-check sheet) are derived from BIRD and remain under CC BY-SA 4.0.

## Use of generative AI

The analysis scripts were written and tested with the assistance of Claude (Anthropic; model identifier `claude-opus-5-5`). The author reviewed all code and takes responsibility for it. All experimental data were produced by the registered code.

## Citation

Please cite the archived release (see `CITATION.cff`; Zenodo DOI added after release) and the article once published.
