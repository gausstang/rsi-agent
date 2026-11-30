"""Generation backends. VLLMBackend sets batch invariance BEFORE importing vLLM (MOP section 3)."""
import json
import os


class VLLMBackend:
    """Executor engine. LoRA adapters are attached per request (no restart); sleep() frees GPU memory for training."""
    def __init__(self, model, util=0.85, max_model_len=16384, seed=0, batch_invariant=True, max_tokens=1024,
                 enable_lora=False, max_lora_rank=64):
        os.environ["VLLM_BATCH_INVARIANT"] = "1" if batch_invariant else "0"
        os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        self.SamplingParams = SamplingParams
        self.tok = AutoTokenizer.from_pretrained(model)
        kw = dict(model=model, dtype="bfloat16", gpu_memory_utilization=util, max_model_len=max_model_len, seed=seed,
                  enable_prefix_caching=True, enable_sleep_mode=True)
        if enable_lora:
            kw.update(enable_lora=True, max_lora_rank=max_lora_rank, max_loras=2)
        self.llm = LLM(**kw)
        self.max_tokens, self.seed = max_tokens, seed
        self.sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, seed=seed)
        self.limit = max_model_len - max_tokens
        self._lora_ids = {}

    def lora(self, path):
        """LoRARequest for an adapter directory (None = base model)."""
        if not path:
            return None
        from vllm.lora.request import LoRARequest
        if path not in self._lora_ids:
            self._lora_ids[path] = len(self._lora_ids) + 1
        return LoRARequest(f"a{self._lora_ids[path]}", self._lora_ids[path], path)

    def render(self, messages, tools):
        return self.tok.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)

    def generate(self, prompts, loras=None, temps=None, seeds=None):
        """Returns (text or None if the prompt is too long, prompt_tokens, generated_tokens) per prompt."""
        lens = [len(self.tok(p, add_special_tokens=False).input_ids) for p in prompts]
        ok = [i for i, n in enumerate(lens) if n <= self.limit]
        res = [(None, lens[i], 0) for i in range(len(prompts))]
        if ok:
            sps = [self.SamplingParams(temperature=(temps[i] if temps else 0.0), top_p=0.95 if (temps and temps[i]) else 1.0,
                                       max_tokens=self.max_tokens, seed=(seeds[i] if seeds else self.seed)) for i in ok]
            lr = [self.lora(loras[i]) if loras else None for i in ok]
            outs = self.llm.generate([prompts[i] for i in ok], sps, lora_request=lr if any(lr) else None, use_tqdm=False)
            for i, o in zip(ok, outs):
                res[i] = (o.outputs[0].text, len(o.prompt_token_ids), len(o.outputs[0].token_ids))
        return res

    def sleep(self):
        self.llm.sleep(level=1)

    def wake(self):
        self.llm.wake_up()


class ScriptedBackend:
    """Test backend: a function(messages) -> text stands in for the model."""
    def __init__(self, fn):
        self.fn = fn

    def render(self, messages, tools):
        return json.dumps({"messages": messages, "tools": bool(tools)})

    def generate(self, prompts, loras=None, temps=None, seeds=None):
        out = []
        for p in prompts:
            d = json.loads(p)
            t = self.fn(d["messages"], d["tools"])
            out.append((t, len(p) // 4, len(t) // 4))
        return out

    def lora(self, path):
        return path

    def sleep(self):
        pass

    def wake(self):
        pass
