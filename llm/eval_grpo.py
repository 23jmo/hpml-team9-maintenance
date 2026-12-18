"""Before/after evaluation of GRPO on held-out incidents.

Runs the same test incidents (one rollout each) with the warm-started model
alone and with the GRPO adapter on top, both served by vLLM, and reports the
share resolved and the mean score (environment return plus the human-time cost
of unresolved endings, as in training).

    python3 -m llm.eval_grpo --run runs/grpo-Qwen3-4B --incidents 64 --out runs/grpo-Qwen3-4B/eval.json

With `--server URL --models warm_start round1 round2`, the models are the ones a
running vLLM OpenAI-compatible server serves under those names (the base and
its LoRA modules), so no second engine is loaded next to it. Prompts are sent
as the same token ids training used (`/v1/completions`), with temperature, top_p
1 and no top_k, as in training's sampler. `--variation` picks the simulator
preset(s) for the incidents; every model sees the same incidents.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from . import protocol as P
from .grpo import GRPOConfig, HFTokenizer, VLLMGenerator, rollout


class ServerGenerator:
    """Completions from a model served over HTTP, many requests at once."""

    def __init__(self, url, model, cfg, tok, workers=8):
        self.url, self.model, self.cfg, self.tok, self.workers = url.rstrip("/"), model, cfg, tok, workers

    def _one(self, ids):
        import time
        import requests
        body = {"model": self.model, "prompt": ids, "max_tokens": self.cfg.max_new_tokens,
                "temperature": self.cfg.temperature, "top_p": 1.0, "top_k": -1}
        for attempt in range(5):
            try:
                r = requests.post(f"{self.url}/completions", json=body, timeout=300)
                r.raise_for_status()
                return self.tok.encode(r.json()["choices"][0]["text"]) + [self.tok.eos_token_id]
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(5 * (attempt + 1))

    def __call__(self, prompts):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(self._one, prompts))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--incidents", type=int, default=64)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--seed", type=int, default=4242)
    p.add_argument("--variation", default=None, help="simulator preset(s); default: the run's")
    p.add_argument("--server", default=None, help="OpenAI-compatible base URL, e.g. http://localhost:8000/v1")
    p.add_argument("--models", nargs="*", default=["warm_start", "round1"],
                   help="with --server: served model names to evaluate")
    p.add_argument("--merged", type=Path, default=None, help="tokenizer folder (default RUN/sft_merged)")
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    from transformers import AutoTokenizer
    from vllm.lora.request import LoRARequest
    saved = json.loads((a.run / "config.json").read_text())
    saved = {k: v for k, v in saved.items() if k in GRPOConfig.__dataclass_fields__}
    merged = a.merged or a.run / "sft_merged"
    cfg = GRPOConfig(**{**saved, "model": str(merged), "split": "test", "group": 1,
                        "incidents": a.incidents, "temperature": a.temperature,
                        "vllm_gpu_memory": 0.85,
                        **({"variation": a.variation} if a.variation else {})})
    tok = HFTokenizer(AutoTokenizer.from_pretrained(merged))
    seeds = [random.Random(a.seed).randrange(2**31) + k for k in range(a.incidents)]
    system = P.system_prompt()
    res, traj = {}, {}
    if a.server:
        runs = [(m, ServerGenerator(a.server, m, cfg, tok)) for m in a.models]
    else:
        gen = VLLMGenerator(cfg, tok)
        runs = [(name, lora) for name, lora in
                (("warm_start", None), ("grpo", LoRARequest("final", 1, str(a.run / "final"))))]
    for name, g in runs:
        if not a.server:
            gen.lora = g
            g = gen
        turns, score, owner, info = rollout(g, tok, cfg, seeds, system)
        calls = {}
        for t in turns:                       # the tool line of every reply, per episode
            text = tok.decode(t.completion)
            k = text.rfind("TOOL:")
            calls.setdefault(t.episode, []).append(text[k + 5:].strip()[:120] if k >= 0 else "(invalid)")
        traj[name] = [calls.get(e, []) for e in range(len(seeds))]
        res[name] = {k: info[k] for k in ("score", "resolved", "gave_up", "premature_close", "wrote", "wrote_faulty",
                                        "invalid_rate", "turns")}
        print(name, json.dumps(res[name]), flush=True)
    if a.out:
        a.out.write_text(json.dumps({"incidents": a.incidents, "temperature": a.temperature,
                                     "variation": cfg.variation, "seed": a.seed,
                                     "server": a.server, "results": res}, indent=2))
        a.out.with_suffix(".calls.json").write_text(json.dumps(traj, indent=1))


if __name__ == "__main__":
    main()
