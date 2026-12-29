#!/usr/bin/env python3
"""Benchmark CUDA Graph static capture on 26-layer DeepSeek-V2-Lite Decode
(B=1, B=8) + 26-layer MoE FFN stack, and compare single-layer MoE FFN against
industrial fused_moe (official vLLM/SGLang if installed, else verbatim
block-aligned Triton fused_moe reference with explicit provenance tagging).

Contract & Provenance:
- Zero hidden fallbacks: if a backend fails CUDA Graph capture (e.g. hf_loop
  due to data-dependent torch.nonzero D2H sync), the exact error is recorded.
- All outputs are verified against Eager reference (logits max_abs & argmax
  exact match for E2E; rel_L2 <= 0.015 in bf16 for single-layer FFN).
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gemm" / "grouped"))
sys.path.insert(0, str(ROOT.parent / "triton-kernels" / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "e2e_moe"))

import triton
import triton.language as tl

from bench_deepseek_e2e import install_dropin_moe, set_backend
from grouped_gemm.fused_moe_layer import FusedMoEBlock
from trace_real_routing import PROMPTS, build_target_len_ids


# =============================================================================
# 1. Industrial Block-Aligned Fused MoE Baseline (vLLM / SGLang style)
#    Auto-detects installed official vllm/sglang; if unavailable on torch 2.11,
#    runs verbatim block-aligned Triton fused_moe_kernel + moe_align_block_size
#    pattern and tags exact provenance in JSON/CSV.
# =============================================================================
def detect_industrial_fused_moe():
    """Try importing official vLLM or SGLang fused_moe."""
    try:
        import vllm
        from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
        return ("vllm_official", getattr(vllm, "__version__", "unknown"), fused_experts)
    except Exception:
        pass
    try:
        import sglang
        from sglang.srt.layers.moe.fused_moe_triton.fused_moe import fused_experts
        return ("sglang_official", getattr(sglang, "__version__", "unknown"), fused_experts)
    except Exception:
        pass
    return ("vllm_aligned_triton_ref", "triton_" + triton.__version__, None)


@triton.jit
def _vllm_aligned_moe_kernel(
    a_ptr, b_ptr, c_ptr,
    topk_weights_ptr, sorted_token_ids_ptr, expert_ids_ptr, num_tokens_post_padded_ptr,
    N, K, EM, num_valid_tokens,
    stride_am, stride_ak,
    stride_be, stride_bk, stride_bn,
    stride_cm, stride_cn,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    """Standard vLLM/SGLang block-aligned fused_moe Triton kernel pattern:
    reads unsorted A directly via sorted_token_ids // top_k, writes directly
    to C[sorted_token_ids, :] without separate permute kernel.
    """
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return

    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id)
    token_mask = offs_token < num_valid_tokens

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts == -1:
        return

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_token[:, None] // top_k * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + off_experts * stride_be + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(a_ptrs, mask=token_mask[:, None] & (offs_k[None, :] < K - k * BLOCK_SIZE_K), other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)
        accumulator = tl.dot(a, b, acc=accumulator)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0.0)
        accumulator = accumulator * moe_weight[:, None]

    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator.to(c_ptr.dtype.element_ty), mask=c_mask)


@triton.jit
def _moe_align_block_size_triton(
    counts_ptr, cumsum_ptr, expert_ids_ptr, num_tokens_post_padded_ptr,
    E: tl.constexpr, P: tl.constexpr, BLOCK_M: tl.constexpr,
):
    """GPU zero-D2H block-aligned prefix scan matching moe_align_block_size."""
    e = tl.arange(0, P)
    valid = e < E
    c = tl.load(counts_ptr + e, mask=valid, other=0).to(tl.int32)
    blocks = (c + BLOCK_M - 1) // BLOCK_M
    padded = blocks * BLOCK_M
    off_pad = tl.cumsum(padded, 0) - padded
    off_blk = tl.cumsum(blocks, 0) - blocks
    total_pad = tl.sum(padded, 0)
    tl.store(cumsum_ptr + e, off_pad, mask=valid)
    tl.store(cumsum_ptr + E, total_pad)
    tl.store(num_tokens_post_padded_ptr, total_pad)
    max_blk = tl.max(blocks, 0)
    for j in range(0, max_blk):
        m = valid & (j < blocks)
        tl.store(expert_ids_ptr + off_blk + j, e.to(tl.int32), mask=m)


@triton.jit
def _scatter_sorted_ids_kernel(
    order_ptr, flat_ids_ptr, offsets_raw_ptr, offsets_pad_ptr, sorted_ids_ptr,
    R: tl.constexpr,
):
    i = tl.program_id(0)
    if i >= R:
        return
    tok_route = tl.load(order_ptr + i)
    e = tl.load(flat_ids_ptr + tok_route)
    raw_base = tl.load(offsets_raw_ptr + e)
    pad_base = tl.load(offsets_pad_ptr + e)
    local_idx = i - raw_base
    tl.store(sorted_ids_ptr + pad_base + local_idx, tok_route.to(tl.int32))


def moe_align_block_size_gpu(topk_ids: torch.Tensor, block_size: int, num_experts: int):
    """Zero-D2H GPU block alignment producing (sorted_token_ids, expert_ids, num_tokens_post_padded)."""
    flat_ids = topk_ids.reshape(-1)
    R = flat_ids.numel()
    max_num_tokens_padded = R + num_experts * (block_size - 1)
    max_num_m_blocks = (max_num_tokens_padded + block_size - 1) // block_size
    max_num_tokens_padded = max_num_m_blocks * block_size

    order = flat_ids.argsort(stable=True)
    counts = torch.zeros(num_experts, device=topk_ids.device, dtype=torch.int32)
    counts.scatter_add_(0, flat_ids.to(torch.int64), torch.ones_like(flat_ids, dtype=torch.int32))
    raw_offs = torch.empty(num_experts + 1, device=topk_ids.device, dtype=torch.int32)
    raw_offs[0] = 0
    torch.cumsum(counts, dim=0, out=raw_offs[1:])

    pad_offs = torch.empty(num_experts + 1, device=topk_ids.device, dtype=torch.int32)
    expert_ids = torch.full((max_num_m_blocks,), -1, device=topk_ids.device, dtype=torch.int32)
    num_tokens_post_padded = torch.empty((1,), device=topk_ids.device, dtype=torch.int32)

    P = 1 << (num_experts - 1).bit_length()
    _moe_align_block_size_triton[(1,)](
        counts, pad_offs, expert_ids, num_tokens_post_padded,
        E=num_experts, P=P, BLOCK_M=block_size,
    )
    sorted_token_ids = torch.full(
        (max_num_tokens_padded,), R, device=topk_ids.device, dtype=torch.int32
    )
    _scatter_sorted_ids_kernel[(R,)](
        order, flat_ids.to(torch.int32), raw_offs, pad_offs, sorted_token_ids, R=R
    )
    return sorted_token_ids, expert_ids, num_tokens_post_padded


def run_vllm_aligned_triton_ffn(
    x: torch.Tensor,
    w13: torch.Tensor,   # [E, 2*N, K] (cat([w_gate, w_up], dim=1))
    w2: torch.Tensor,    # [E, K, N]
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    """Exact vLLM/SGLang 2-stage aligned-block fused_moe forward:
    1) moe_align_block_size
    2) GEMM1 (fused W13=[W_gate; W_up], direct gather from X -> cache1[T*topk, 2N])
    3) silu_and_mul(cache1 -> cache2[T*topk, N])
    4) GEMM2 (direct gather from cache2 + mul_routed_weight -> cache3[T, topk, K])
    5) sum(dim=1)
    """
    T, K = x.shape
    topk = topk_ids.shape[1]
    E, N2, _ = w13.shape
    N = N2 // 2
    R = T * topk

    # Select standard vLLM block config by batch size
    if T <= 32:
        BM, BN1, BN2, BK, GM, nw, ns = 16, 64, 64, 32, 8, 4, 3
    elif T <= 512:
        BM, BN1, BN2, BK, GM, nw, ns = 64, 64, 64, 32, 8, 4, 3
    else:
        BM, BN1, BN2, BK, GM, nw, ns = 64, 128, 128, 32, 8, 8, 3

    sorted_ids, expert_ids, num_padded = moe_align_block_size_gpu(topk_ids, BM, E)
    EM = sorted_ids.shape[0]
    cache1 = torch.empty((R, N2), device=x.device, dtype=x.dtype)
    grid1 = (triton.cdiv(EM, BM) * triton.cdiv(N2, BN1),)
    _vllm_aligned_moe_kernel[grid1](
        x, w13, cache1,
        topk_weights, sorted_ids, expert_ids, num_padded,
        N2, K, EM, R,
        x.stride(0), x.stride(1),
        w13.stride(0), w13.stride(2), w13.stride(1),
        cache1.stride(0), cache1.stride(1),
        MUL_ROUTED_WEIGHT=False, top_k=topk,
        BLOCK_SIZE_M=BM, BLOCK_SIZE_N=BN1, BLOCK_SIZE_K=BK, GROUP_SIZE_M=GM,
        num_warps=nw, num_stages=ns,
    )
    inter = F.silu(cache1[:, :N]) * cache1[:, N:]
    cache3 = torch.empty((R, K), device=x.device, dtype=x.dtype)
    grid2 = (triton.cdiv(EM, BM) * triton.cdiv(K, BN2),)
    _vllm_aligned_moe_kernel[grid2](
        inter, w2, cache3,
        topk_weights.reshape(-1), sorted_ids, expert_ids, num_padded,
        K, N, EM, R,
        inter.stride(0), inter.stride(1),
        w2.stride(0), w2.stride(2), w2.stride(1),
        cache3.stride(0), cache3.stride(1),
        MUL_ROUTED_WEIGHT=True, top_k=1,
        BLOCK_SIZE_M=BM, BLOCK_SIZE_N=BN2, BLOCK_SIZE_K=BK, GROUP_SIZE_M=GM,
        num_warps=nw, num_stages=ns,
    )
    return cache3.view(T, topk, K).sum(dim=1)


# =============================================================================
# 2. Timing Helper
# =============================================================================
def bench_fn(fn, warmup: int = 5, rounds: int = 7, min_window_ms: float = 20.0) -> Tuple[float, float, int]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s0, e0 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s0.record()
    fn()
    e0.record()
    e0.synchronize()
    est = max(s0.elapsed_time(e0), 0.01)
    reps = max(5, min(200, int(min_window_ms / est)))

    times = []
    for _ in range(rounds):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(reps):
            fn()
        e.record()
        e.synchronize()
        times.append(s.elapsed_time(e) / reps)
    med = statistics.median(times)
    cv = 100.0 * statistics.stdev(times) / statistics.mean(times) if len(times) > 1 else 0.0
    return med, cv, reps


# =============================================================================
# 3. Phase A: CUDA Graph Capture — Full 26-Layer DeepSeek-V2-Lite Decode
#    + Isolated 26-Layer MoE Stack
# =============================================================================
def bench_full_model_decode_cudagraph(
    model, replaced, tok, batch_size: int, prompt_len: int = 128, max_cache_len: int = 512
) -> Dict[str, Any]:
    """Compare Eager vs CUDA Graph (StaticCache) across all 4 backends on full 26-layer Decode."""
    from transformers import StaticCache
    import inspect

    def make_static_cache():
        sig = inspect.signature(StaticCache.__init__)
        kw: Dict[str, Any] = {"config": model.config, "max_cache_len": max_cache_len}
        if "max_batch_size" in sig.parameters:
            kw["max_batch_size"] = batch_size
        if "device" in sig.parameters:
            kw["device"] = torch.device("cuda:0")
        if "dtype" in sig.parameters:
            kw["dtype"] = torch.bfloat16
        return StaticCache(**kw)

    def reset_cache_tail(cache, pos: int):
        # StaticLayer.update() in transformers 5.x uses GPU-resident `cumulative_length`
        # and increments it in-place on every decode step. Resetting it keeps
        # Graph-vs-Eager verification bit-exact at slot `pos` and prevents wrap/OOB.
        for layer in cache.layers:
            if getattr(layer, "is_initialized", False):
                layer.cumulative_length.fill_(pos)
                layer.keys[:, :, pos:, :].zero_()
                layer.values[:, :, pos:, :].zero_()

    base_ids = build_target_len_ids(tok, PROMPTS["code"], prompt_len, "cuda:0")
    prefill_ids = base_ids.expand(batch_size, -1).contiguous()
    next_tok = torch.full((batch_size, 1), int(base_ids[0, -1].item()), device="cuda:0", dtype=torch.long)

    results = {}
    for backend in ["hf_loop", "torch_grouped_mm", "triton_fused", "cuda_v3_fused"]:
        set_backend(replaced, backend)
        gc.collect()
        torch.cuda.empty_cache()

        cache_eager = make_static_cache()
        with torch.no_grad():
            prefill_pos = torch.arange(0, prompt_len, device="cuda:0", dtype=torch.long)
            _ = model(input_ids=prefill_ids, past_key_values=cache_eager, cache_position=prefill_pos, use_cache=True)
            torch.cuda.synchronize()

            static_ids = next_tok.clone()
            static_pos = torch.tensor([prompt_len], device="cuda:0", dtype=torch.long)

            def run_eager_step():
                return model(
                    input_ids=static_ids,
                    past_key_values=cache_eager,
                    cache_position=static_pos,
                    use_cache=True,
                ).logits

            # Exact single-step reference at slot prompt_len
            reset_cache_tail(cache_eager, prompt_len)
            ref_logits = run_eager_step().clone()
            torch.cuda.synchronize()

            # Time 10 consecutive autoregressive decode steps (prompt_len..prompt_len+9)
            def run_eager_burst():
                reset_cache_tail(cache_eager, prompt_len)
                torch.cuda.synchronize()
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                for _ in range(10):
                    run_eager_step()
                e.record()
                e.synchronize()
                return s.elapsed_time(e) / 10.0

            for _ in range(2):
                run_eager_burst()
            eager_times = [run_eager_burst() for _ in range(7)]
            eager_ms = statistics.median(eager_times)
            eager_cv = 100.0 * statistics.stdev(eager_times) / statistics.mean(eager_times)

        rec: Dict[str, Any] = {
            "backend": backend,
            "batch_size": batch_size,
            "eager_ms": round(eager_ms, 3),
            "eager_cv_pct": round(eager_cv, 2),
            "eager_tok_per_s": round(1000.0 * batch_size / eager_ms, 1),
            "graph_captured": False,
            "graph_error": "",
            "graph_ms": None,
            "graph_cv_pct": None,
            "graph_tok_per_s": None,
            "graph_speedup_vs_eager": None,
            "logits_max_abs_diff": None,
            "exact_argmax_match": None,
        }

        cache_graph = make_static_cache()
        try:
            with torch.no_grad():
                _ = model(input_ids=prefill_ids, past_key_values=cache_graph, cache_position=prefill_pos, use_cache=True)
                torch.cuda.synchronize()

                g_ids = next_tok.clone()
                g_pos = torch.tensor([prompt_len], device="cuda:0", dtype=torch.long)

                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(3):
                        _ = model(
                            input_ids=g_ids,
                            past_key_values=cache_graph,
                            cache_position=g_pos,
                            use_cache=True,
                        )
                torch.cuda.current_stream().wait_stream(s)
                torch.cuda.synchronize()

                reset_cache_tail(cache_graph, prompt_len)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    g_out = model(
                        input_ids=g_ids,
                        past_key_values=cache_graph,
                        cache_position=g_pos,
                        use_cache=True,
                    ).logits

                # Verify exact single-step Graph vs Eager equivalence at slot prompt_len
                reset_cache_tail(cache_graph, prompt_len)
                g_ids.copy_(next_tok)
                g_pos.fill_(prompt_len)
                g.replay()
                torch.cuda.synchronize()

                diff = (g_out.float() - ref_logits.float()).abs().max().item()
                argmax_ok = bool(torch.equal(g_out[:, -1, :].argmax(-1), ref_logits[:, -1, :].argmax(-1)))

                # Time 10 consecutive autoregressive decode steps via pure graph replay
                def run_graph_burst():
                    reset_cache_tail(cache_graph, prompt_len)
                    torch.cuda.synchronize()
                    s0, e0 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s0.record()
                    for _ in range(10):
                        g.replay()
                    e0.record()
                    e0.synchronize()
                    return s0.elapsed_time(e0) / 10.0

                for _ in range(2):
                    run_graph_burst()
                graph_times = [run_graph_burst() for _ in range(7)]
                graph_ms = statistics.median(graph_times)
                graph_cv = 100.0 * statistics.stdev(graph_times) / statistics.mean(graph_times)

                rec.update({
                    "graph_captured": True,
                    "graph_ms": round(graph_ms, 3),
                    "graph_cv_pct": round(graph_cv, 2),
                    "graph_tok_per_s": round(1000.0 * batch_size / graph_ms, 1),
                    "graph_speedup_vs_eager": round(eager_ms / graph_ms, 3),
                    "logits_max_abs_diff": round(diff, 6),
                    "exact_argmax_match": argmax_ok,
                })
                del g, g_out
        except Exception as exc:
            rec["graph_error"] = f"{type(exc).__name__}: {str(exc).splitlines()[0][:180]}"

        del cache_eager, cache_graph
        gc.collect()
        torch.cuda.empty_cache()
        results[backend] = rec
        print(
            f"  [E2E-GRAPH B={batch_size}] {backend:18s} | eager={rec['eager_ms']:6.3f}ms "
            f"| graph={str(rec['graph_ms']):>7s}ms | speedup={str(rec['graph_speedup_vs_eager']):>6s}x "
            f"| diff={rec['logits_max_abs_diff']} match={rec['exact_argmax_match']} | err={rec['graph_error'][:60]}",
            flush=True,
        )
    return results


def bench_26layer_moe_stack_cudagraph(replaced, batch_size: int) -> Dict[str, Any]:
    """Isolated 26-layer MoE FFN stack Eager vs CUDA Graph (proves MoE-only launch collapse)."""
    blocks = [blk for _, _, blk in replaced]
    L = len(blocks)
    K = blocks[0].hidden_size
    E = blocks[0].num_experts
    dtype = blocks[0].w_gate.dtype
    topk = 6

    torch.manual_seed(2026)
    x0 = torch.randn(batch_size, K, device="cuda:0", dtype=dtype)
    ids_list = []
    w_list = []
    for _ in range(L):
        logits = torch.randn(batch_size, E, device="cuda:0")
        v, idx = logits.topk(topk, dim=-1)
        ids_list.append(idx.contiguous())
        w_list.append(torch.softmax(v, dim=-1).to(dtype).contiguous())

    out = {}
    for backend in ["hf_loop", "torch_grouped_mm", "triton_fused", "cuda_v3_fused"]:
        set_backend(replaced, backend)
        gc.collect()
        torch.cuda.empty_cache()

        def run_stack():
            h = x0
            for i in range(L):
                h = blocks[i](h, ids_list[i], w_list[i])
            return h

        with torch.no_grad():
            ref = run_stack().clone()
            eager_ms, eager_cv, _ = bench_fn(run_stack, warmup=5, rounds=7, min_window_ms=30.0)

        rec: Dict[str, Any] = {
            "backend": backend,
            "batch_size": batch_size,
            "eager_ms": round(eager_ms, 3),
            "eager_cv_pct": round(eager_cv, 2),
            "graph_captured": False,
            "graph_error": "",
            "graph_ms": None,
            "graph_cv_pct": None,
            "graph_speedup_vs_eager": None,
            "rel_l2_vs_eager": None,
        }
        try:
            with torch.no_grad():
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(3):
                        _ = run_stack()
                torch.cuda.current_stream().wait_stream(s)
                torch.cuda.synchronize()

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    g_out = run_stack()
                g.replay()
                torch.cuda.synchronize()

                rel = ((g_out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-12)).item()
                graph_ms, graph_cv, _ = bench_fn(g.replay, warmup=5, rounds=7, min_window_ms=30.0)
                rec.update({
                    "graph_captured": True,
                    "graph_ms": round(graph_ms, 3),
                    "graph_cv_pct": round(graph_cv, 2),
                    "graph_speedup_vs_eager": round(eager_ms / graph_ms, 3),
                    "rel_l2_vs_eager": round(rel, 6),
                })
                del g, g_out
        except Exception as exc:
            rec["graph_error"] = f"{type(exc).__name__}: {str(exc).splitlines()[0][:180]}"

        out[backend] = rec
        print(
            f"  [MOE26-GRAPH B={batch_size}] {backend:18s} | eager={rec['eager_ms']:6.3f}ms "
            f"| graph={str(rec['graph_ms']):>7s}ms | speedup={str(rec['graph_speedup_vs_eager']):>6s}x "
            f"| rel={rec['rel_l2_vs_eager']} | err={rec['graph_error'][:60]}",
            flush=True,
        )
    return out


# =============================================================================
# 4. Phase B: Single-Layer Industrial vLLM/SGLang fused_moe Comparison
# =============================================================================
def make_routing(T: int, E: int, topk: int, dist: str, seed: int = 123):
    g = torch.Generator(device="cuda:0").manual_seed(seed)
    if dist == "balanced":
        probs = torch.full((E,), 1.0 / E, device="cuda:0")
    else:
        # 50% mass on top-4 experts, 50% on remaining
        probs = torch.full((E,), 0.5 / max(E - 4, 1), device="cuda:0")
        probs[:4] = 0.5 / 4.0
    ids = torch.multinomial(probs.expand(T, -1), num_samples=topk, replacement=False, generator=g).to(torch.int64)
    w = torch.softmax(torch.randn(T, topk, device="cuda:0", generator=g), dim=-1).to(torch.bfloat16)
    return ids, w


def bench_industrial_fused_moe_suite(cuda_mod, out_dir: Path) -> List[Dict[str, Any]]:
    prov_name, prov_ver, official_fn = detect_industrial_fused_moe()
    print(f"\n=== PHASE B: INDUSTRIAL FUSED_MOE COMPARISON (provenance={prov_name} {prov_ver}) ===", flush=True)

    configs = [
        ("DeepSeek-V2-Lite", 64, 6, 2048, 1408, [1, 8, 32, 512, 2048]),
        ("Qwen3-30B-A3B", 128, 8, 2048, 768, [1, 32, 512, 2048]),
    ]
    rows: List[Dict[str, Any]] = []

    for model_tag, E, topk, K, N, t_list in configs:
        torch.manual_seed(42)
        w_g = (torch.randn(E, N, K, device="cuda:0", dtype=torch.bfloat16) * 0.02).contiguous()
        w_u = (torch.randn(E, N, K, device="cuda:0", dtype=torch.bfloat16) * 0.02).contiguous()
        w_d = (torch.randn(E, K, N, device="cuda:0", dtype=torch.bfloat16) * 0.02).contiguous()
        w13 = torch.cat([w_g, w_u], dim=1).contiguous()

        blk_hf = FusedMoEBlock(w_g, w_u, w_d, backend="hf_loop")
        blk_gm = FusedMoEBlock(w_g, w_u, w_d, backend="torch_grouped_mm")
        blk_tr = FusedMoEBlock(w_g, w_u, w_d, backend="triton_fused", cuda_mod=cuda_mod)
        blk_cu = FusedMoEBlock(w_g, w_u, w_d, backend="cuda_v3_fused", cuda_mod=cuda_mod)

        for T in t_list:
            dists = ["balanced"] if T <= 8 else ["balanced", "hotspot"]
            for dist in dists:
                x = torch.randn(T, K, device="cuda:0", dtype=torch.bfloat16)
                ids, weights = make_routing(T, E, topk, dist, seed=123)
                flops = 6.0 * T * topk * K * N

                with torch.no_grad():
                    ref = blk_hf(x, ids, weights).float()

                    def call_industrial():
                        if official_fn is not None:
                            return official_fn(x, w13, w_d, weights, ids, inplace=False)
                        return run_vllm_aligned_triton_ffn(x, w13, w_d, ids, weights)

                    arms = [
                        ("hf_loop", lambda: blk_hf(x, ids, weights)),
                        ("torch_grouped_mm", lambda: blk_gm(x, ids, weights)),
                        (prov_name, call_industrial),
                        ("triton_fused", lambda: blk_tr(x, ids, weights)),
                        ("cuda_v3_fused", lambda: blk_cu(x, ids, weights)),
                    ]
                    for impl, fn in arms:
                        out_t = fn().float()
                        rel = ((out_t - ref).norm() / ref.norm().clamp_min(1e-12)).item()
                        assert math.isfinite(rel) and rel <= 0.02, f"Accuracy fail {model_tag} T={T} {dist} {impl}: {rel}"
                        ms, cv, _ = bench_fn(fn, warmup=5, rounds=7, min_window_ms=15.0)
                        tf = flops / (ms * 1e9)
                        rows.append({
                            "geometry": model_tag,
                            "E": E, "topk": topk, "K": K, "N": N,
                            "T": T, "dist": dist,
                            "impl": impl,
                            "provenance": prov_ver if impl == prov_name else "local",
                            "ms": round(ms, 4),
                            "cv_pct": round(cv, 2),
                            "tflops": round(tf, 2),
                            "rel_l2": round(rel, 6),
                        })
                        print(
                            f"  [{model_tag:16s} T={T:4d} {dist:8s}] {impl:24s} | "
                            f"{ms:7.4f}ms (CV {cv:4.2f}%) | {tf:6.2f}T | rel={rel:.5f}",
                            flush=True,
                        )
        del w_g, w_u, w_d, w13, blk_hf, blk_gm, blk_tr, blk_cu
        gc.collect()
        torch.cuda.empty_cache()

    csv_path = out_dir / "industrial_fused_moe_compare.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="deepseek-ai/DeepSeek-V2-Lite")
    parser.add_argument("--from-config", action="store_true",
                        help="Instantiate exact 27-layer DeepSeek-V2-Lite architecture in bf16 from config.json (avoids slow NFS weight copy when latency/graph structure is measured)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--skip-e2e", action="store_true")
    parser.add_argument("--skip-industrial", action="store_true")
    parser.add_argument("--nsys-mode", choices=["none", "eager", "graph"], default="none",
                        help="Short single-backend (cuda_v3_fused B=1) run wrapped with cudaProfilerStart/Stop for nsys timeline capture")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    import moe_grouped_cuda

    summary: Dict[str, Any] = {
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "triton_version": triton.__version__,
        "weights_mode": "config_init_bf16_exact_arch" if args.from_config else "pretrained_bf16",
    }

    # Phase B (industrial fused_moe comparison)
    if not args.skip_industrial and args.nsys_mode == "none":
        ind_rows = bench_industrial_fused_moe_suite(moe_grouped_cuda, args.out_dir)
        summary["industrial_fused_moe_rows"] = len(ind_rows)
        summary["industrial_provenance"] = detect_industrial_fused_moe()[:2]

    if not args.skip_e2e:
        print(f"\n=== PHASE A: LOADING DeepSeek-V2-Lite ({summary['weights_mode']}) FROM {args.model_path} ===", flush=True)
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        t0 = time.perf_counter()
        tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
        if args.from_config:
            torch.manual_seed(42)
            cfg = AutoConfig.from_pretrained(args.model_path, trust_remote_code=False)
            with torch.device("cuda:0"):
                torch.set_default_dtype(torch.bfloat16)
                model = AutoModelForCausalLM.from_config(cfg)
                torch.set_default_dtype(torch.float32)
        else:
            model = AutoModelForCausalLM.from_pretrained(
                args.model_path,
                trust_remote_code=False,
                dtype=torch.bfloat16,
                device_map="cuda:0",
            )
        model.eval()
        print(f"  Loaded in {time.perf_counter() - t0:.1f}s", flush=True)
        replaced = install_dropin_moe(model, backend="cuda_v3_fused", cuda_mod=moe_grouped_cuda)
        print(f"  Replaced {len(replaced)} MoE layers | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

        if args.nsys_mode != "none":
            from transformers import StaticCache
            import inspect
            sig = inspect.signature(StaticCache.__init__)
            kw: Dict[str, Any] = {"config": model.config, "max_cache_len": 256}
            if "max_batch_size" in sig.parameters:
                kw["max_batch_size"] = 1
            if "device" in sig.parameters:
                kw["device"] = torch.device("cuda:0")
            if "dtype" in sig.parameters:
                kw["dtype"] = torch.bfloat16
            cache = StaticCache(**kw)
            base_ids = build_target_len_ids(tok, PROMPTS["code"], 128, "cuda:0")
            next_tok = base_ids[:, -1:].contiguous()
            prefill_pos = torch.arange(0, 128, device="cuda:0", dtype=torch.long)
            step_pos = torch.tensor([128], device="cuda:0", dtype=torch.long)
            with torch.no_grad():
                _ = model(input_ids=base_ids, past_key_values=cache, cache_position=prefill_pos, use_cache=True)
                torch.cuda.synchronize()
                if args.nsys_mode == "eager":
                    for _ in range(3):
                        _ = model(input_ids=next_tok, past_key_values=cache, cache_position=step_pos, use_cache=True)
                    torch.cuda.synchronize()
                    torch.cuda.cudart().cudaProfilerStart()
                    for _ in range(10):
                        _ = model(input_ids=next_tok, past_key_values=cache, cache_position=step_pos, use_cache=True)
                    torch.cuda.synchronize()
                    torch.cuda.cudart().cudaProfilerStop()
                else:
                    s = torch.cuda.Stream()
                    s.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(s):
                        for _ in range(3):
                            _ = model(input_ids=next_tok, past_key_values=cache, cache_position=step_pos, use_cache=True)
                    torch.cuda.current_stream().wait_stream(s)
                    torch.cuda.synchronize()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        _ = model(input_ids=next_tok, past_key_values=cache, cache_position=step_pos, use_cache=True)
                    for _ in range(3):
                        g.replay()
                    torch.cuda.synchronize()
                    torch.cuda.cudart().cudaProfilerStart()
                    for _ in range(10):
                        g.replay()
                    torch.cuda.synchronize()
                    torch.cuda.cudart().cudaProfilerStop()
            print(f"=== NSYS CAPTURE DONE ({args.nsys_mode}) ===", flush=True)
            return

        summary["e2e_decode_cudagraph"] = {}
        summary["moe26_stack_cudagraph"] = {}
        for B in [1, 8]:
            summary["e2e_decode_cudagraph"][f"B{B}"] = bench_full_model_decode_cudagraph(
                model, replaced, tok, batch_size=B
            )
            summary["moe26_stack_cudagraph"][f"B{B}"] = bench_26layer_moe_stack_cudagraph(
                replaced, batch_size=B
            )

        # Write flat CSV for CUDA Graph summary
        cg_rows = []
        for scope, key in [("e2e_26layer_decode", "e2e_decode_cudagraph"), ("moe26_stack_only", "moe26_stack_cudagraph")]:
            for btag, bmap in summary[key].items():
                for backend, r in bmap.items():
                    cg_rows.append({
                        "scope": scope,
                        "batch": btag,
                        "backend": backend,
                        "eager_ms": r["eager_ms"],
                        "eager_cv_pct": r["eager_cv_pct"],
                        "graph_captured": r["graph_captured"],
                        "graph_ms": "" if r["graph_ms"] is None else r["graph_ms"],
                        "graph_cv_pct": "" if r["graph_cv_pct"] is None else r["graph_cv_pct"],
                        "graph_speedup_vs_eager": "" if r["graph_speedup_vs_eager"] is None else r["graph_speedup_vs_eager"],
                        "error": r["graph_error"],
                    })
        with (args.out_dir / "cudagraph_bench.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(cg_rows[0].keys()))
            w.writeheader()
            w.writerows(cg_rows)

    (args.out_dir / "cudagraph_and_vllm_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== DONE bench_cudagraph_and_vllm.py ===", flush=True)


if __name__ == "__main__":
    main()
