"""Run ONE LoRA training job in its own process (MOP section 7). When this process exits, CUDA returns every byte of
GPU memory it used, so the sleeping vLLM engines can always wake up afterwards. Usage: python train_worker.py job.json"""
import json
import os
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # strict determinism, before CUDA starts
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    job = json.load(open(sys.argv[1], encoding="utf-8"))
    data = [json.loads(l) for l in open(job["data"], encoding="utf-8")]
    if os.environ.get("AGENT_RSI_FAKE_TRAIN") == "1":  # test hook only: exercises the process plumbing without a GPU
        os.makedirs(job["out_dir"], exist_ok=True)
        open(os.path.join(job["out_dir"], "adapter_model.safetensors"), "wb").write(b"fake")
        stats = {"samples": len(data), "pairs": len(data), "completion_tokens": 1, "loss_first": 1.0, "loss_last": 0.5,
                 "time_s": 0.0, "math_sdpa": False, "hash": "fa" * 32, "fake": True}
    else:
        from agent_rsi.train import lora_dpo, lora_sft
        fn = lora_sft if job["mode"] == "sft" else lora_dpo
        stats = fn(job["model"], job.get("init_adapter"), data, job["out_dir"],
                   log=lambda m: print(m, flush=True), **job["kwargs"])
    json.dump(stats, open(job["result"], "w"), ensure_ascii=False)
    print(f"train_worker: {job['mode']} done -> {job['out_dir']}", flush=True)


if __name__ == "__main__":
    main()
