#!/usr/bin/env python3
"""Full 26-layer End-to-End Drop-In MoE replacement benchmark on DeepSeek-V2-Lite
(or any HuggingFace MoE model via --model-path).

Measures all 4 backends (hf_loop, torch_grouped_mm, triton_fused, cuda_v3_fused)
in a SINGLE model load with in-place weight packing (zero VRAM duplication):
1. Greedy Decode (max_new_tokens=48) token-by-token exact match rate & step-0 logits diff.
2. End-to-end Prefill TTFT (L=512, 2048) and Decode TPOT (B=1, 8) across 5 rounds.
3. Amdahl's Law component breakdown (MLA Attention vs Shared Experts vs Routed MoE vs Other).
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import statistics
import sys
import types
from pathlib import Path
from typing import Dict, List, Tuple

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gemm" / "grouped"))
sys.path.insert(0, str(ROOT.parent / "triton-kernels" / "src"))

from grouped_gemm.fused_moe_layer import FusedMoEBlock
from trace_real_routing import PROMPTS, build_target_len_ids


def install_dropin_moe(model, backend: str, cuda_mod) -> List[Tuple[str, torch.nn.Module, FusedMoEBlock]]:
    """Replace all MoE layer experts in-place with FusedMoEBlock (zero VRAM duplication)."""
    replaced = []
    for name, mod in model.named_modules():
        if hasattr(mod, "gate") and hasattr(mod, "experts") and (
            hasattr(mod.experts, "gate_up_proj") or isinstance(mod.experts, torch.nn.ModuleList)
        ):
            if hasattr(mod.experts, "gate_up_proj"):
                wg_c, wu_c = mod.experts.gate_up_proj.data.chunk(2, dim=1)
                w_gate = wg_c.contiguous().clone()
                w_up = wu_c.contiguous().clone()
                w_down = mod.experts.down_proj.data.contiguous().clone()
                block = FusedMoEBlock(w_gate, w_up, w_down, backend=backend, cuda_mod=cuda_mod)
                # Native DeepseekV2Moe.forward calls self.experts(hidden_states, topk_indices, topk_weights)
                # directly! Drop-in replacing mod.experts preserves exact model control flow.
                mod.experts = block
                mod._fused_moe_block = block
                del wg_c, wu_c, w_gate, w_up, w_down
            else:
                w_gate = torch.stack([e.gate_proj.weight.data for e in mod.experts]).contiguous()
                w_up = torch.stack([e.up_proj.weight.data for e in mod.experts]).contiguous()
                w_down = torch.stack([e.down_proj.weight.data for e in mod.experts]).contiguous()
                block = FusedMoEBlock(w_gate, w_up, w_down, backend=backend, cuda_mod=cuda_mod)
                mod._fused_moe_block = block
                mod.experts = None
                del w_gate, w_up, w_down

                def _fused_forward(self, hidden_states):
                    identity = hidden_states
                    orig_shape = hidden_states.shape
                    gate_out = self.gate(hidden_states)
                    if isinstance(gate_out, tuple) and len(gate_out) == 3 and gate_out[2] is not None and gate_out[2].dtype in (torch.int32, torch.int64):
                        topk_weight, topk_idx = gate_out[1], gate_out[2]
                    elif isinstance(gate_out, tuple):
                        topk_idx, topk_weight = gate_out[0], gate_out[1]
                    else:
                        vals, topk_idx = gate_out.topk(6, dim=-1)
                        topk_weight = torch.softmax(vals, dim=-1)
                    y = self._fused_moe_block(hidden_states, topk_idx, topk_weight).view(orig_shape)
                    if getattr(self, "shared_experts", None) is not None:
                        y = y + self.shared_experts(identity)
                    return y

                mod.forward = types.MethodType(_fused_forward, mod)
            replaced.append((name, mod, block))
    gc.collect()
    torch.cuda.empty_cache()
    return replaced


def set_backend(replaced: List[Tuple[str, torch.nn.Module, FusedMoEBlock]], backend: str):
    for _, _, blk in replaced:
        blk.backend = backend


def run_greedy(model, input_ids: torch.Tensor, max_new_tokens: int = 48) -> Tuple[List[int], torch.Tensor]:
    """Self-contained greedy decode loop (immune to HF DynamicCache API version drift)."""
    cur = input_ids.clone()
    step0_logits = None
    gen_ids: List[int] = []
    with torch.no_grad():
        # First pass: try KV-cached incremental decode; fallback to full recompute if cache API differs
        try:
            out = model(input_ids=cur, use_cache=True)
            step0_logits = out.logits[:, -1, :].float().cpu()
            past = out.past_key_values
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            gen_ids.append(int(nxt.item()))
            for _ in range(max_new_tokens - 1):
                out = model(input_ids=nxt, past_key_values=past, use_cache=True)
                past = out.past_key_values
                nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                gen_ids.append(int(nxt.item()))
            return gen_ids, step0_logits
        except Exception:
            gen_ids.clear()
            for step in range(max_new_tokens):
                out = model(input_ids=cur, use_cache=False)
                if step == 0:
                    step0_logits = out.logits[:, -1, :].float().cpu()
                nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                gen_ids.append(int(nxt.item()))
                cur = torch.cat([cur, nxt], dim=1)
            return gen_ids, step0_logits


def bench_prefill_and_amdahl(model, input_ids: torch.Tensor, rounds: int = 5) -> Dict[str, float]:
    """Measure Prefill TTFT (ms) and CUDA-event component breakdown (MLA / Shared / Routed MoE)."""
    # First measure pure TTFT without hook overhead
    with torch.no_grad():
        for _ in range(3):
            model(input_ids=input_ids, use_cache=False)
        torch.cuda.synchronize()
        times = []
        for _ in range(rounds):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            model(input_ids=input_ids, use_cache=False)
            e.record()
            e.synchronize()
            times.append(s.elapsed_time(e))

    med_ms = statistics.median(times)
    cv_pct = 100.0 * statistics.stdev(times) / statistics.mean(times)

    # Second pass: component breakdown via CUDA Events
    comp_events: Dict[str, List[Tuple[torch.cuda.Event, torch.cuda.Event]]] = {
        "mla_attn": [], "routed_moe": [], "shared_experts": []
    }
    hooks = []
    pending = {}

    def _add_hooks(mod, bucket: str):
        def _pre(m, _inp):
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            pending[id(m)] = ev
        def _post(m, _inp, _out):
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            comp_events[bucket].append((pending.pop(id(m)), ev))
        hooks.append(mod.register_forward_pre_hook(_pre))
        hooks.append(mod.register_forward_hook(_post))

    seen_moe = set()
    for name, mod in model.named_modules():
        if name.endswith(".self_attn"):
            _add_hooks(mod, "mla_attn")
        elif isinstance(mod, FusedMoEBlock) and id(mod) not in seen_moe:
            seen_moe.add(id(mod))
            _add_hooks(mod, "routed_moe")
        elif name.endswith(".shared_experts"):
            _add_hooks(mod, "shared_experts")

    with torch.no_grad():
        tot_s = torch.cuda.Event(enable_timing=True)
        tot_e = torch.cuda.Event(enable_timing=True)
        tot_s.record()
        model(input_ids=input_ids, use_cache=False)
        tot_e.record()
        tot_e.synchronize()

    for h in hooks:
        h.remove()

    total_hooked = tot_s.elapsed_time(tot_e)
    sums = {k: sum(a.elapsed_time(b) for a, b in evs) for k, evs in comp_events.items()}
    other = max(0.0, total_hooked - sum(sums.values()))
    return {
        "ttft_ms": round(med_ms, 3),
        "cv_pct": round(cv_pct, 2),
        "mla_attn_ms": round(sums["mla_attn"], 3),
        "routed_moe_ms": round(sums["routed_moe"], 3),
        "shared_experts_ms": round(sums["shared_experts"], 3),
        "other_ms": round(other, 3),
        "routed_moe_pct": round(100.0 * sums["routed_moe"] / max(total_hooked, 1e-6), 2),
        "mla_attn_pct": round(100.0 * sums["mla_attn"] / max(total_hooked, 1e-6), 2),
        "shared_experts_pct": round(100.0 * sums["shared_experts"] / max(total_hooked, 1e-6), 2),
    }


def bench_decode_step(model, batch_size: int, context_len: int = 256, steps: int = 12, rounds: int = 5) -> Dict[str, float]:
    """Measure steady-state Decode TPOT (ms/step) at batch_size with KV cache (fallback to 1-token forward)."""
    vocab = model.config.vocab_size
    prompt = torch.randint(10, min(vocab, 10000), (batch_size, context_len), device="cuda:0")
    tok1 = torch.randint(10, min(vocab, 10000), (batch_size, 1), device="cuda:0")
    with torch.no_grad():
        use_kv = True
        try:
            out = model(input_ids=prompt, use_cache=True)
            past = out.past_key_values
            # Probe one decode step
            _ = model(input_ids=tok1, past_key_values=past, use_cache=True)
            torch.cuda.synchronize()
        except Exception:
            use_kv = False
            past = None

        times = []
        for _ in range(rounds):
            if use_kv:
                out = model(input_ids=prompt, use_cache=True)
                p = out.past_key_values
                torch.cuda.synchronize()
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                for _ in range(steps):
                    o = model(input_ids=tok1, past_key_values=p, use_cache=True)
                    p = o.past_key_values
                e.record()
                e.synchronize()
                times.append(s.elapsed_time(e) / steps)
                del p, out, o
            else:
                # Fallback: pure decode-shape (B, 1) forward pass (no KV cache)
                for _ in range(3):
                    model(input_ids=tok1, use_cache=False)
                torch.cuda.synchronize()
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                for _ in range(steps):
                    model(input_ids=tok1, use_cache=False)
                e.record()
                e.synchronize()
                times.append(s.elapsed_time(e) / steps)
        torch.cuda.empty_cache()

    med = statistics.median(times)
    cv = 100.0 * statistics.stdev(times) / statistics.mean(times)
    return {
        "batch_size": batch_size,
        "kv_cache_used": use_kv,
        "tpot_ms": round(med, 3),
        "cv_pct": round(cv, 2),
        "tok_per_s": round(1000.0 * batch_size / max(med, 1e-6), 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="deepseek-ai/DeepSeek-V2-Lite")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--prefill-lens", type=int, nargs="+", default=[512, 2048])
    parser.add_argument("--decode-batches", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--greedy-tokens", type=int, default=48)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cuda_mod = None
    try:
        import moe_grouped_cuda
        cuda_mod = moe_grouped_cuda
    except Exception as exc:
        print(f"[WARN] moe_grouped_cuda unavailable: {exc}", flush=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"[E2E] Loading {args.model_path} in bf16 on {torch.cuda.get_device_name(0)}...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        device_map="cuda:0",
    )
    model.eval()

    replaced = install_dropin_moe(model, backend="hf_loop", cuda_mod=cuda_mod)
    print(f"[E2E] Installed drop-in FusedMoEBlock across {len(replaced)} MoE layers. "
          f"VRAM allocated: {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    backends = ["hf_loop"]
    if hasattr(torch, "_grouped_mm"):
        backends.append("torch_grouped_mm")
    backends.append("triton_fused")
    if cuda_mod is not None:
        backends.append("cuda_v3_fused")

    # Prepare fixed inputs
    greedy_inputs = {
        dom: build_target_len_ids(tok, txt, 128, "cuda:0") for dom, txt in PROMPTS.items()
    }
    prefill_inputs = {
        L: build_target_len_ids(tok, PROMPTS["code"], L, "cuda:0") for L in args.prefill_lens
    }

    summary = {
        "model_path": args.model_path,
        "gpu_name": torch.cuda.get_device_name(0),
        "vram_gb_after_replace": round(torch.cuda.memory_allocated() / 1e9, 2),
        "num_moe_layers": len(replaced),
        "backends": {},
    }

    ref_greedy: Dict[str, Tuple[List[int], torch.Tensor]] = {}
    csv_rows = []

    for b in backends:
        print(f"\n=== [E2E BACKEND: {b}] ===", flush=True)
        set_backend(replaced, b)
        b_res = {"greedy": {}, "prefill": {}, "decode": {}}

        # 1. Greedy Decode equivalence & logits audit
        for dom, inp in greedy_inputs.items():
            ids_out, logits0 = run_greedy(model, inp, max_new_tokens=args.greedy_tokens)
            if b == "hf_loop":
                ref_greedy[dom] = (ids_out, logits0)
                match_cnt = len(ids_out)
                first_div = -1
                max_diff = 0.0
                rel_diff = 0.0
            else:
                r_ids, r_logits = ref_greedy[dom]
                match_cnt = sum(1 for x, y in zip(ids_out, r_ids) if x == y)
                first_div = next((i for i, (x, y) in enumerate(zip(ids_out, r_ids)) if x != y), -1)
                diff = (logits0 - r_logits).abs()
                max_diff = float(diff.max().item())
                rel_diff = float((diff.norm() / r_logits.norm().clamp_min(1e-12)).item())
            b_res["greedy"][dom] = {
                "total_tokens": len(ids_out),
                "exact_match_tokens": match_cnt,
                "exact_match_pct": round(100.0 * match_cnt / max(len(ids_out), 1), 2),
                "first_diverge_step": first_div,
                "step0_logits_max_abs_diff": round(max_diff, 5),
                "step0_logits_rel_l2": round(rel_diff, 6),
                "sample_text_preview": tok.decode(ids_out[:24], skip_special_tokens=True),
            }
            print(f"  [GREEDY {dom:8s}] match={match_cnt}/{len(ids_out)} (first_div={first_div}) "
                  f"logits_max={max_diff:.5f} rel_L2={rel_diff:.6f}", flush=True)

        # 2. Prefill TTFT + Amdahl breakdown
        for L, inp in prefill_inputs.items():
            pf = bench_prefill_and_amdahl(model, inp, rounds=5)
            b_res["prefill"][f"L{L}"] = pf
            csv_rows.append({"backend": b, "phase": f"prefill_L{L}", "latency_ms": pf["ttft_ms"], "cv_pct": pf["cv_pct"], "moe_pct": pf["routed_moe_pct"]})
            print(f"  [PREFILL L={L:4d}] TTFT={pf['ttft_ms']:7.2f} ms (CV={pf['cv_pct']:4.1f}%) | "
                  f"MoE={pf['routed_moe_pct']:4.1f}% MLA={pf['mla_attn_pct']:4.1f}% Shared={pf['shared_experts_pct']:4.1f}%", flush=True)

        # 3. Decode TPOT
        for bs in args.decode_batches:
            dc = bench_decode_step(model, batch_size=bs, context_len=256, steps=10, rounds=5)
            b_res["decode"][f"B{bs}"] = dc
            csv_rows.append({"backend": b, "phase": f"decode_B{bs}", "latency_ms": dc["tpot_ms"], "cv_pct": dc["cv_pct"], "moe_pct": ""})
            print(f"  [DECODE  B={bs:4d}] TPOT={dc['tpot_ms']:7.2f} ms/tok (CV={dc['cv_pct']:4.1f}%) "
                  f"({dc['tok_per_s']:6.1f} tok/s, kv={dc['kv_cache_used']})", flush=True)

        summary["backends"][b] = b_res

    (args.out_dir / "e2e_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (args.out_dir / "e2e_bench.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["backend", "phase", "latency_ms", "cv_pct", "moe_pct"])
        w.writeheader()
        w.writerows(csv_rows)
    print(f"\n[E2E] Complete! Results saved to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
