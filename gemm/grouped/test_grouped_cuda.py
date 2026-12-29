"""Full-element accuracy verifier & compute-sanitizer memcheck harness for MoE Grouped GEMM.

Tests all 6 CUDA v1/v2 schedulers sharing the GPU task table on edge cases plus
balanced/hotspot/concentrated routing (IEEE FP32 reference, TF32 disabled).

Usage:
  python3 test_grouped_cuda.py --mode full --seed 123
  compute-sanitizer --tool memcheck --error-exitcode 21 python3 test_grouped_cuda.py --mode memcheck
"""

import argparse
import importlib
import os
import sys

import torch


E, TOP_K, K, N = 60, 4, 2048, 1408
BM = 64
GUARD = 4096
L2_LIMIT, ROW_LIMIT = 0.002, 0.005
OK, INVALID, NUMERICAL, MEMORY = 0, 10, 20, 21
IMPLEMENTATIONS = ('static', 'tight', 'persistent', 'v2_static', 'v2_tight', 'v2_persistent')


class Parser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(INVALID, f'{self.prog}: {message}' + chr(10))


def cases(mode, seed):
    # Mix empty, boundary, and tail-row experts to catch cross-expert overwrites.
    yield 'tile_edges', [0, 1, BM - 1, BM, BM + 1] + [0] * (E - 5)
    yield 'single_last', [0] * (E - 1) + [2 * BM + 1]
    yield 'all_one', [1] * E
    if mode == 'smoke':
        return

    # Balanced round-robin, 20x hotspot on expert 0, and top-4 concentrated routing.
    for tokens in (32, 512, 4096):
        rows = tokens * TOP_K
        balanced = [rows // E + int(i < rows % E) for i in range(E)]
        yield f'T{tokens}_balanced', balanced
        generator = torch.Generator().manual_seed(seed + tokens)
        weights = torch.ones(tokens, E)
        weights[:, 0] = 20
        ids = torch.multinomial(weights, TOP_K, replacement=False, generator=generator)
        yield f'T{tokens}_hotspot', torch.bincount(ids.flatten(), minlength=E).tolist()
        yield f'T{tokens}_concentrated', [tokens] * TOP_K + [0] * (E - TOP_K)


def reference(x, w, counts):
    # Independent CPU prefix-sum reference (does not reuse the GPU task table under test).
    ref = torch.empty((len(x), N), device=x.device, dtype=torch.float32)
    start = 0
    for expert, count in enumerate(counts):
        if count:
            end = start + count
            torch.mm(x[start:end].float(), w[expert].float().t(), out=ref[start:end])
            start = end
    return ref


def relative_l2(error_sq, ref_sq):
    # Require exact zero error when reference norm is zero.
    if ref_sq == 0:
        return 0.0 if error_sq == 0 else float('inf')
    return (error_sq / ref_sq) ** 0.5


def verify(out, ref, counts, label):
    # Reduce all N columns per row in FP64; transfer only row sums and non-finite count.
    finite = torch.isfinite(out) & torch.isfinite(ref)
    bad = (~finite).sum().item()
    if bad:
        print(f'{label} nonfinite={bad}', file=sys.stderr)
        return NUMERICAL
    error_sq = (out.float() - ref).square().sum(dim=1, dtype=torch.float64).cpu()
    ref_sq = ref.square().sum(dim=1, dtype=torch.float64).cpu()
    batch = relative_l2(error_sq.sum().item(), ref_sq.sum().item())
    worst_row, row_id = max((relative_l2(a, b), i) for i, (a, b) in
                            enumerate(zip(error_sq.tolist(), ref_sq.tolist())))
    worst_expert, expert_id = 0.0, -1
    start = 0
    for expert, count in enumerate(counts):
        if count:
            end = start + count
            ratio = relative_l2(error_sq[start:end].sum().item(), ref_sq[start:end].sum().item())
            if ratio >= worst_expert:
                worst_expert, expert_id = ratio, expert
            start = end
    passed = batch <= L2_LIMIT and worst_expert <= L2_LIMIT and worst_row <= ROW_LIMIT
    print(f'{label} batch={batch:.7g} expert[{expert_id}]={worst_expert:.7g} '
          f'row[{row_id}]={worst_row:.7g} pass={passed}', flush=True)
    return OK if passed else NUMERICAL


def run_kernel(module, name, x, w, counts, tasks, num_tasks, ref, label):
    # 4096-half aligned NaN fill + sentinel guard bands catch missed writes and OOB stores.
    storage = x.new_full((ref.numel() + 2 * GUARD,), float('nan'))
    front, back = storage[:GUARD], storage[-GUARD:]
    front.fill_(12344)
    back.fill_(-23456)
    out = storage[GUARD:-GUARD].view_as(ref)
    kernel = getattr(module, f'grouped_gemm_{name}')
    if name.endswith('tight'):
        exact_q = sum((count + BM - 1) // BM for count in counts)
        kernel(x, w, tasks, num_tasks, exact_q, out)
    elif name.endswith('persistent'):
        kernel(x, w, tasks, num_tasks, out, 2)
    else:
        kernel(x, w, tasks, num_tasks, out)
    torch.cuda.synchronize(x.device)
    before = (front != 12344).sum().item()
    after = (back != -23456).sum().item()
    if before or after:
        print(f'{label} damaged_guard front={before} back={after}', file=sys.stderr)
        return MEMORY
    return verify(out, ref, counts, label)


@torch.inference_mode()
def main():
    parser = Parser(description=__doc__)
    parser.add_argument('--mode', choices=('full', 'memcheck', 'smoke'), default='full')
    parser.add_argument('--seed', type=int, default=123)
    args = parser.parse_args()
    if not 0 <= args.seed <= 2**64 - 1 - 4096:
        parser.error('seed outside supported range')
    if not torch.cuda.is_available():
        parser.error('CUDA unavailable')
    module_name = os.environ.get('GROUPED_GEMM_CUDA_MODULE', 'moe_grouped_cuda')
    try:
        module = importlib.import_module(module_name)
        getattr(module, 'build_task_table')
        for name in IMPLEMENTATIONS:
            getattr(module, f'grouped_gemm_{name}')
    except (ImportError, AttributeError, OSError, ValueError) as exc:
        parser.error(str(exc))
    torch.backends.cuda.matmul.allow_tf32 = False
    generator = torch.Generator(device='cuda').manual_seed(args.seed)
    options = dict(device='cuda', dtype=torch.float16, generator=generator)
    w = torch.randn(E, N, K, **options)
    status = OK
    for case, counts in cases(args.mode, args.seed):
        x = torch.randn(sum(counts), K, **options)
        ref = reference(x, w, counts)
        label = f'seed={args.seed} {case} build_task_table'
        try:
            device_counts = torch.tensor(counts, device=x.device, dtype=torch.int32)
            tasks, num_tasks, _ = module.build_task_table(device_counts, x.size(0))
            for name in IMPLEMENTATIONS:
                label = f'seed={args.seed} {case} {name}'
                result = run_kernel(module, name, x, w, counts, tasks, num_tasks, ref, label)
                # Continue checking remaining kernels so guard-band errors take priority.
                status = max(status, result)
        except RuntimeError as exc:
            print(f'{label} {exc}', file=sys.stderr)
            if any(msg in str(exc).lower() for msg in ('illegal memory access', 'misaligned address')):
                return MEMORY
            return INVALID
    return status


if __name__ == '__main__':
    sys.exit(main())
