"""Training in a subprocess, and waiting for GPU memory to be released before vLLM engines wake up."""
import json
import os
import subprocess
import sys
import time

WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_worker.py")


def gpu_used_gb():
    try:
        out = subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits", shell=True,
                             capture_output=True, text=True, timeout=20).stdout
        return int(out.splitlines()[0]) / 1024
    except Exception:
        return None


def wait_gpu_release(limit_gb, timeout=240, log=print):
    """Block until GPU memory in use is at most limit_gb (or the timeout passes). Returns the last reading."""
    t0 = time.time(); used = gpu_used_gb()
    while used is not None and used > limit_gb and time.time() - t0 < timeout:
        time.sleep(3); used = gpu_used_gb()
    if used is not None and used > limit_gb:
        log(f"WARNING: GPU still holds {used:.1f} GB after {timeout}s (limit {limit_gb:.1f} GB)")
    return used


def train_in_subprocess(mode, model, init_adapter, data, out_dir, log=print, **kwargs):
    job_dir = out_dir.rstrip("/") + "_job"
    os.makedirs(job_dir, exist_ok=True)
    data_path, job_path = os.path.join(job_dir, "data.jsonl"), os.path.join(job_dir, "job.json")
    result_path, log_path = os.path.join(job_dir, "result.json"), os.path.join(job_dir, "train.log")
    with open(data_path, "w", encoding="utf-8") as f:
        for d in data:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    json.dump({"mode": mode, "model": model, "init_adapter": init_adapter, "data": data_path, "out_dir": out_dir,
               "result": result_path, "kwargs": kwargs}, open(job_path, "w", encoding="utf-8"), ensure_ascii=False)
    if os.path.exists(result_path):
        os.remove(result_path)
    env = dict(os.environ); env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    log(f"{mode} training in a subprocess (log: {log_path})")
    with open(log_path, "w", encoding="utf-8") as f:
        rc = subprocess.run([sys.executable, WORKER, job_path], stdout=f, stderr=subprocess.STDOUT, env=env).returncode
    if rc != 0 or not os.path.exists(result_path):
        tail = open(log_path, encoding="utf-8", errors="replace").read()[-1500:]
        raise RuntimeError(f"{mode} training failed (exit {rc}); last lines of {log_path}:\n{tail}")
    return json.load(open(result_path, encoding="utf-8"))


def subprocess_trainers():
    """Drop-in replacements for train.lora_sft / train.lora_dpo with the same call signature."""
    def sft(model, init_adapter, samples, out_dir, log=print, **kw):
        return train_in_subprocess("sft", model, init_adapter, samples, out_dir, log=log, **kw)

    def dpo(model, init_adapter, pairs, out_dir, log=print, **kw):
        return train_in_subprocess("dpo", model, init_adapter, pairs, out_dir, log=log, **kw)
    return sft, dpo
