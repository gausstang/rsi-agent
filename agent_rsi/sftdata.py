"""Executor SFT data (MOP section 7, step 2). The gold SQL only judges correctness; it is never a training target.

recipe "failures" (default, from the pilot): a greedy pass over L_fb first; items answered correctly are NOT trained on,
  because the model already produces them with near-certainty (pilot: per-token loss ~0.02, no learning signal).
  Items the greedy pass gets wrong are sampled up to fail_k times at fail_temp; up to fail_keep DISTINCT correct
  trajectories per item are kept ("learn from failures", in the spirit of STaR / rejection-sampling fine-tuning).
recipe "all" (the earlier rule, kept for reproducibility): answer-and-stop sampling of every item at temp, at most k
  attempts, the first correct trajectory per item is kept."""
import re

from .executor import run_jobs


def _norm(sql):
    return re.sub(r"\s+", " ", (sql or "").strip().rstrip(";")).lower()


def collect_sft_data(items, harness, executor, runner, bird, gold, lora, seed_fn, recipe="failures",
                     fail_k=8, fail_temp=1.0, fail_keep=2, k=4, temp=0.7):
    """seed_fn(tag, attempt, qid) -> int. Returns (samples, info): samples are the (prompt, completion) turns."""
    if recipe == "all":
        remaining, kept, per_att = list(items), {}, []
        for att in range(1, k + 1):
            if not remaining:
                break
            jobs = [{"item": it, "harness": harness, "tag": "sft", "temperature": temp, "seed": seed_fn("all", att, it["qid"])}
                    for it in remaining]
            ok = {x["qid"]: x for x in run_jobs(jobs, executor, runner, bird, gold, lora=lora, record=True) if x["correct"]}
            kept.update({q: [x["turns"]] for q, x in ok.items()})
            remaining = [it for it in remaining if it["qid"] not in ok]
            per_att.append(len(ok))
        samples = [t for trajs in kept.values() for turns in trajs for t in turns]
        return samples, {"recipe": "all", "items_with_samples": len(kept), "trajectories": len(kept),
                         "per_attempt_new_items": per_att, "turns": len(samples)}
    if recipe != "failures":
        raise ValueError(f"unknown SFT recipe {recipe}")
    greedy = run_jobs([{"item": it, "harness": harness, "tag": "greedy", "temperature": 0.0, "seed": seed_fn("greedy", 0, it["qid"])}
                       for it in items], executor, runner, bird, gold, lora=lora)
    solved = {x["qid"] for x in greedy if x["correct"]}
    pending = [it for it in items if it["qid"] not in solved]
    found = {it["qid"]: {} for it in pending}  # qid -> {normalised SQL: turns}
    per_att = []
    for att in range(1, fail_k + 1):
        active = [it for it in pending if len(found[it["qid"]]) < fail_keep]
        if not active:
            break
        jobs = [{"item": it, "harness": harness, "tag": "fail", "temperature": fail_temp, "seed": seed_fn("fail", att, it["qid"])}
                for it in active]
        new_items = 0
        for x in run_jobs(jobs, executor, runner, bird, gold, lora=lora, record=True):
            if x["correct"]:
                d = found[x["qid"]]; key = _norm(x["final_sql"])
                if key not in d and len(d) < fail_keep:
                    new_items += int(not d)
                    d[key] = x["turns"]
        per_att.append(new_items)
    trajs = [turns for d in found.values() for turns in d.values()]
    samples = [t for turns in trajs for t in turns]
    return samples, {"recipe": "failures", "greedy_solved": len(solved), "greedy_failed": len(pending),
                     "items_with_samples": sum(1 for d in found.values() if d), "trajectories": len(trajs),
                     "per_attempt_new_items": per_att, "turns": len(samples)}
