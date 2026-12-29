#!/usr/bin/env python3
"""Audit MoE grouped GEMM CSVs and render summary_report.md and PNG figures.

Contract card: sm_89 RTX 4090 / sm_90 H100. Packed FP16 X[R,2048],
W[60,1408,2048] -> Y[R,1408], FP32 accumulation, 8-half alignment.
R=4*T. Diagnose idle CTAs, partial M tiles and scheduling overhead from
19-column measurements. No kernel execution or device synchronization here.
Usage: python3 parse_and_plot.py ada.csv hopper.csv --out-dir results
"""
import argparse
import csv
import math
import re
import statistics as stats
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

COLUMNS = ("run_id gpu_name sm_arch git_commit seed round tokens dist regime impl "
           "total_rows active_experts total_m_tiles_Q static_upper_U latency_ms "
           "tflops_effective rel_l2 max_row_l2 pass_gate").split()
TOKENS = (32, 512, 4096)
DISTS = ('balanced', 'hotspot', 'concentrated')
CELLS = [(t, d) for t in TOKENS for d in DISTS]
PRIMARY = [(512, 'hotspot'), (4096, 'hotspot')]
SEEDS = (123, 456, 789)
CUDA = ('Static', 'Tight', 'Persistent')
CUDA_V2 = tuple('cuda_v2_' + name.lower() for name in CUDA)
COMPARISON = (*[impl for pair in zip(CUDA, CUDA_V2) for impl in pair], 'torch_grouped_mm', 'triton_tuned')
NAMES = {'sm_89': 'RTX 4090', 'sm_90': 'H100'}
COLORS = ('#23658c', '#dc7730', '#15806c', '#895794', '#ac4051', '#637083',
          '#c29a22', '#5547a5', '#783911', '#408fa8', '#30343b')


def implementation(name):
    parts = re.findall('[a-z0-9]+', name.lower())
    if 'triton' not in parts:
        for label in CUDA:
            if parts in ([label.lower()], ['cuda', label.lower()], [label.lower(), 'cuda']):
                return label
    return name


def read_csv(paths):
    groups = defaultdict(dict)
    geometry = {}
    devices = {}
    failures = []
    for path in paths:
        with path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream, strict=True)
            if reader.fieldnames != COLUMNS:
                raise ValueError(f'{path}: expected frozen header {COLUMNS}')
            for raw in reader:
                where = f'{path.name}:{reader.line_num}'
                if None in raw or any(not (v or '').strip() for v in raw.values()):
                    raise ValueError(f'{where}: missing or extra field')
                row = {k: v.strip() for k, v in raw.items()}
                try:
                    seed, rnd, t, rows, active, q, u = (int(row[k]) for k in COLUMNS[4:7] + COLUMNS[10:14])
                    ms, rate, rel, worst = (float(row[k]) for k in COLUMNS[14:18])
                except ValueError as exc:
                    raise ValueError(f'{where}: {exc}') from exc
                arch = 'sm_' + row['sm_arch'].lower().removeprefix('sm').lstrip('_')
                meta = row['gpu_name'], row['git_commit']
                if arch not in NAMES or devices.setdefault(arch, meta) != meta:
                    raise ValueError(f'{where}: unsupported arch or mixed GPU/commit within {arch}')
                cell = t, row['dist']
                regime = row['regime']
                if cell not in CELLS or regime not in ('A', 'B', 'C') or seed not in (*SEEDS, 42):
                    raise ValueError(f'{where}: invalid cell, regime or seed')
                if not all(math.isfinite(x) and x >= 0 for x in (ms, rate, rel, worst)) or ms <= 0:
                    raise ValueError(f'{where}: invalid metrics')
                # vs v6: each pid_m indexes (expert_id, row_start, valid_rows).
                # pid_n spans 1408/64 columns. Static launches U*22 CTAs, Q*22 useful.
                # Q=sum ceil(M_e/64), so at least 64*(Q-active)+active rows exist.
                if (rows != 4*t or not 4 <= active <= 60 or u != (rows+63)//64+59
                        or not active <= q <= u or not 64*(q-active)+active <= rows <= 64*q):
                    raise ValueError(f'{where}: inconsistent routing geometry')
                route = arch, cell, seed
                if geometry.setdefault(route, (rows, active, q, u)) != (rows, active, q, u):
                    raise ValueError(f'{where}: routing differs across measurements')
                key = arch, cell, seed, regime, implementation(row['impl'])
                if rnd in groups[key]:
                    raise ValueError(f'{where}: duplicate round {rnd} for {key}')
                groups[key][rnd] = ms, rate
                if row['pass_gate'].lower() != 'true' or rel > .002 or worst > .005:
                    failures.append(f"{where} {key} round {rnd} pass_gate={row['pass_gate']} rel={rel} row={worst}")
            if reader.line_num <= 1:
                raise ValueError(f'{path}: empty CSV')
    return devices, geometry, groups, failures


def label(cell):
    return f'T{cell[0]}_{cell[1]}'


def fmt(value):
    return 'GAP' if value is None else f'{value:.4f}'


def ratio(a, b):
    return None if a is None or b is None else a / b


def complete_median(values):
    return None if None in values else stats.median(values)


def audit(paths, output, synthetic=False):
    devices, geometry, groups, failures = read_csv(paths)
    output.mkdir(parents=True, exist_ok=True)
    metrics = {}
    unstable = []
    gaps = []
    negative = False
    lines = ['# ' + ('SYNTHETIC TEST — ' if synthetic else '') + 'Grouped GEMM audit', '',
             'Latency CV uses sample SD / mean over five rounds. Speedup uses the ratio of median latencies. '
             'Each GPU must pass all six B comparisons at ≥ 1.10×. Seed 42 is audited and excluded from evaluation.', '',
             'A measures GEMM, B includes GPU task table construction or offset scan, C includes routing, pack and unpack. '
             'Plots show medians across three evaluation seeds. GAP indicates missing data.', '',
             'Idle CTA share = (U−Q)/U. Tail padding share = (64Q−R)/(64Q). '
             'Dense padded BMM waste requires per-expert counts unavailable in this CSV. '
             'Timing ratios isolate launch variants. Hardware causes require profiling.', '']
    details = ['## Round audit', '', '|GPU|Cell|Seed|Regime|Impl|Rounds|CV %|Median ms|Median TFLOPS|',
               '|---|---|---:|---|---|---:|---:|---:|---:|']
    for key, rounds in sorted(groups.items()):
        arch, cell, seed, regime, impl = key
        cv = ms = rate = None
        if sorted(rounds) not in (list(range(5)), list(range(1, 6))):
            gaps.append(f'{key} rounds {sorted(rounds)}')
        else:
            times, rates = zip(*rounds.values())
            cv = 100 * stats.stdev(times) / stats.mean(times)
            if cv > 5.0:
                unstable.append(f'{key} CV {cv:.9g}%')
            ms, rate = stats.median(times), stats.median(rates)
            metrics[key] = ms, rate
        details.append(f'|{arch}|{label(cell)}|{seed}|{regime}|{impl}|{len(rounds)}|{fmt(cv)}|{fmt(ms)}|{fmt(rate)}|')

    def get(arch, cell, seed, regime, impl, index=0):
        return metrics.get((arch, cell, seed, regime, impl), (None, None))[index]

    def aggregate(arch, cell, regime, impl, speed=False):
        values = []
        for seed in SEEDS:
            if speed:
                value = ratio(get(arch, cell, seed, regime, 'Static'), get(arch, cell, seed, regime, impl))
            else:
                value = get(arch, cell, seed, regime, impl, 1)
            values.append(value)
        return complete_median(values)

    def waste(arch, cell, seed):
        route = geometry.get((arch, cell, seed))
        if route is None:
            return None, None
        rows, _, q, u = route
        return 100*(u-q)/u, 100*(64*q-rows)/(64*q)

    for arch, (gpu, commit) in sorted(devices.items()):
        lines.extend([f'## {gpu} ({arch}) · {commit}', '', '### B primary gate', '',
                      '|Cell|Seed|Static ms|Persistent ms|Speedup ×|Result|', '|---|---:|---:|---:|---:|---|'])
        for cell in PRIMARY:
            for seed in SEEDS:
                static, persistent = [get(arch, cell, seed, 'B', i) for i in ('Static', 'Persistent')]
                speed = ratio(static, persistent)
                result = 'GAP' if speed is None else 'PASS' if speed >= 1.10 else 'NEGATIVE_RESULT'
                negative |= result == 'NEGATIVE_RESULT'
                lines.append(f'|{label(cell)}|{seed}|{fmt(static)}|{fmt(persistent)}|{fmt(speed)}|{result}|')
        lines.extend(['', '### B attribution', '',
                      '|Cell|Seed|Static/Tight ×|Tight/Persistent ×|Static/Persistent ×|Idle CTA %|Tail padding %|',
                      '|---|---:|---:|---:|---:|---:|---:|'])
        for cell in CELLS:
            for seed in SEEDS:
                s, t, p = [get(arch, cell, seed, 'B', i) for i in CUDA]
                values = (ratio(s, t), ratio(t, p), ratio(s, p), *waste(arch, cell, seed))
                lines.append(f'|{label(cell)}|{seed}|' + '|'.join(map(fmt, values)) + '|')
        lines.append('')
        available = {k[4] for k in groups if k[0] == arch and k[2] in SEEDS}
        if available.intersection((*CUDA_V2, 'torch_grouped_mm')):
            lines.extend(['### v1 -> v2 Evolution Ladder & `torch._grouped_mm` / `triton_tuned` Comparison', '',
                          'Values are latency (ms): median across 5 rounds per seed, then median across 3 evaluation seeds.', '',
                          '|Regime|Cell|' + '|'.join('v1 ' + i if i in CUDA else i for i in COMPARISON) + '|',
                          '|---|---|' + '---:|' * len(COMPARISON)])
            for regime in 'BC':
                for cell in CELLS:
                    times = [complete_median([get(arch, cell, seed, regime, impl) for seed in SEEDS])
                             for impl in COMPARISON]
                    lines.append(f'|{regime}|{label(cell)}|' + '|'.join(map(fmt, times)) + '|')
            lines.append('')
        for regime in 'ABC':
            impls = {k[4] for k in groups if k[0] == arch and k[3] == regime and k[2] in SEEDS}
            for impl in sorted(impls.union(CUDA)):
                for cell in CELLS:
                    missing = [seed for seed in SEEDS if (arch, cell, seed, regime, impl) not in groups]
                    if missing:
                        gaps.append(f'{arch} {regime} {impl} {label(cell)} missing seeds {missing}')
    status = []
    if negative:
        status.append('NEGATIVE_RESULT')
    for title, issues in [('GAP', gaps), ('GATE_FAIL', failures), ('CV_UNSTABLE', unstable)]:
        if issues:
            status.append(title)
            lines.extend([f'## {title}', '', *[f'- {issue}' for issue in issues], ''])
    lines.insert(2, '**' + (', '.join(status) or 'PASS') + '**\n')
    (output / 'summary_report.md').write_text('\n'.join(lines + details) + '\n', encoding='utf-8')
    plot(output, sorted(devices), groups, aggregate, waste, synthetic)
    print(output / 'summary_report.md', *status or ['PASS'])
    # The frozen exit-code enum has no speedup failure code. Report it as a result.
    if gaps:
        return 10
    if failures:
        return 20
    return 30 if unstable else 0


def plot(output, arches, groups, aggregate, waste, synthetic):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.titleweight': 'bold'})

    def save(fig, name, title):
        fig.suptitle(('SYNTHETIC TEST  |  ' if synthetic else '') + title, fontweight='bold', fontsize=14)
        fig.savefig(output / name, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close(fig)

    def bars(ax, cells, series, title, reference=None):
        x = np.arange(len(cells))
        width = .82 / len(series)
        for i, (name, values) in enumerate(series.items()):
            positions = x + width * (i - (len(series)-1)/2)
            ax.bar(positions, [np.nan if v is None else v for v in values], width,
                   color=COLORS[i % len(COLORS)], label=name,
                   hatch='//' if name in CUDA_V2 else None)
            for pos, value in zip(positions, values):
                if value is None:
                    ax.text(pos, 0, 'NA', rotation=90, ha='center', va='bottom', fontsize=6)
        if reference is not None:
            ax.axhline(reference, color='#364862', linestyle='--', linewidth=1)
        ax.set_xticks(x, [f'{t}\n{d[:4]}' for t, d in cells])
        ax.set_title(title, loc='left')
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.22)
        ax.set_ylim(bottom=0, top=max(1, ax.get_ylim()[1]) * (1.6 if len(series) > 6 else 1.25))
        ax.legend(frameon=False, ncol=3, fontsize=8, loc='upper left')

    fig, axes = plt.subplots(3*len(arches), 2, figsize=(17, 11*len(arches)), constrained_layout=True)
    for a, arch in enumerate(arches):
        for r, regime in enumerate('ABC'):
            names = {k[4] for k in groups if k[0] == arch and k[3] == regime and k[2] in SEEDS}
            ordered = [i for i in COMPARISON if i in CUDA or i in names]
            ordered.extend(sorted(names.difference(COMPARISON)))
            for speed, ax in enumerate(axes[3*a+r]):
                series = {i: [aggregate(arch, c, regime, i, speed) for c in CELLS] for i in ordered}
                unit = 'Speedup vs Static (x)' if speed else 'Effective TFLOPS'
                bars(ax, CELLS, series, f'{arch}  /  {regime}    {unit}', 1 if speed else None)
    save(fig, '01_matrix.png', 'Grouped GEMM   |   Median across evaluation seeds')

    cells = [c for c in CELLS if c[1] != 'balanced']
    fig, axes = plt.subplots(len(arches), 2, squeeze=False, figsize=(14, 4*len(arches)), constrained_layout=True)
    for arch, (left, right) in zip(arches, axes):
        stages = {}
        for base, target in [('Static', 'Tight'), ('Tight', 'Persistent'), ('Static', 'Persistent')]:
            stages[f'{base}/{target}'] = [complete_median([
                ratio_lookup(groups, arch, c, seed, base, target) for seed in SEEDS]) for c in cells]
        bars(left, cells, stages, f'{arch}   B latency ratios (x)', 1)
        shares = {name: [complete_median([waste(arch, c, s)[i] for s in SEEDS]) for c in cells]
                  for i, name in enumerate(['Idle CTAs', 'Tail padding'])}
        bars(right, cells, shares, f'{arch}   Wasted capacity (%)')
    save(fig, '02_attribution.png', 'Static to Tight to Persistent   |   Routing overhead')

    if len(arches) == 2:
        fig, axes = plt.subplots(3, 1, figsize=(11, 10), constrained_layout=True)
        for impl, ax in zip(CUDA, axes):
            series = {NAMES[a]: [aggregate(a, c, 'B', impl) for c in CELLS] for a in arches}
            bars(ax, CELLS, series, f'{impl}   /   Effective TFLOPS')
        save(fig, '03_cross_gen.png', 'RTX 4090 (sm_89) vs H100 (sm_90)   |   Regime B')


def ratio_lookup(groups, arch, cell, seed, base, target):
    times = []
    for impl in (base, target):
        rounds = groups.get((arch, cell, seed, 'B', impl), {})
        if sorted(rounds) not in (list(range(5)), list(range(1, 6))):
            return None
        times.append(stats.median(pair[0] for pair in rounds.values()))
    return ratio(*times)


def self_test():
    output = Path(tempfile.mkdtemp(prefix='grouped_plot_'))
    paths = []
    for arch, gpu in NAMES.items():
        path = output / f'{arch}.csv'
        paths.append(path)
        with path.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(COLUMNS)
            for t, dist in CELLS:
                rows = t*4
                active = dict(balanced=60, hotspot=16, concentrated=4)[dist]
                q = active*((rows//active+63)//64)
                for seed in SEEDS:
                    for regime in 'ABC':
                        factors = dict(zip(CUDA, (1., 1.06, 1.18)))
                        factors.update(zip(CUDA_V2, (1.1, 1.15, 1.25)))
                        factors['triton_tuned'] = 1.2
                        if regime != 'A':
                            factors['torch_grouped_mm'] = 1.12
                        for impl, factor in factors.items():
                            if impl == 'Persistent' and seed == 456 and t == 512 and dist == 'hotspot':
                                factor = 1.04
                            for rnd in range(5):
                                rate = (80 if arch == 'sm_89' else 160)*factor*(1+.002*(rnd-2))
                                ms = 2*rows*2048*1408/(rate*1e9)
                                writer.writerow(['mock', gpu, arch, 'mock', seed, rnd, t, dist, regime, impl,
                                                 rows, active, q, (rows+63)//64+59, ms, rate, .001, .002, True])
    code = audit(paths, output, synthetic=True)
    report = (output / 'summary_report.md').read_text(encoding='utf-8')
    assert code == 0 and report.count('|NEGATIVE_RESULT|') == 2 and report.count('|PASS|') == 10
    assert report.count('v1 → v2') == 2 and report.count('|torch_grouped_mm|triton_tuned|') == 2
    assert report.count('|B|T32_balanced|') == report.count('|C|T32_balanced|') == 2
    assert len([p for p in output.glob('*.png') if p.stat().st_size > 0]) == 3
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__, exit_on_error=False)
    parser.add_argument('csv', nargs='*', type=Path)
    parser.add_argument('--out-dir', type=Path, default=Path('.'))
    parser.add_argument('--self-test', action='store_true')
    try:
        args = parser.parse_args()
        if args.self_test:
            return self_test()
        if not args.csv:
            raise ValueError('provide CSV paths or --self-test')
        return audit(args.csv, args.out_dir)
    except (ValueError, OSError, csv.Error, argparse.ArgumentError, ImportError) as error:
        print(error, file=sys.stderr)
        return 10


if __name__ == '__main__':
    sys.exit(main())
