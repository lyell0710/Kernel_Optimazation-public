# cuda-reduce

我要解决的问题是：把 sum 归约从「一个线程扫全数组」逐级压到贴着硬件带宽跑，看每一级改动各自值多少。

我怎么证明：同一台机器、同一份输入的稳定 benchmark 加 correctness 对照；每个版本都与 CPU 结果对齐，性能取多次迭代均值，并给出相对 baseline 的倍数。

边界在哪：当前环境是 WSL2，`Nsight Compute` 在这上面做不了 kernel profiling，所以主证据只有 benchmark 与 correctness；occupancy / throughput / warp 这类指标要到原生 Linux 或 Windows 环境才能补齐。

> **口径说明（先读）**：本文下方的基准快照与「全梯最优是 v6」这个判定，都属于 **4070 Laptop / WSL2 时代**的记录，保留作史料。**对外引用一律以 4090 上的现行权威口径为准**（完整记录与原始数据不随本仓公开，编号见 `EXP-K04` §7.1）：
>
> - **HBM-bound 区间（1.07 GB）**：v7 达 HBM 理论峰值的 **94.5%**（953.1 GB/s），与官方 CUB 在测量分辨率内**贴平**（v7 反快 0.1%，与轮间 std 同量级）。
> - **L2 常驻区间（67 MB）**：反过来 CUB 快 **12.1%**（同协议 3 轮重测；早先发布的 33.3% 系 v7 侧计时含分配器开销、CUB 侧不含的口径不对称，已更正）。
> - **带宽百分比只在 HBM-bound 区间可报**，L2 常驻区间报带宽即错（等效带宽会超过理论峰值，说明数据根本没走显存）。
> - 还有一个容易搞混的点：**「自写最优」是随环境变的** —— 三个环境里分别是 v5（Laptop）/ v5（4090-CUDA12.8）/ v7（4090-CUDA13.2）。所以「最优版本是第几级」这句话必须带环境定语，不能脱开环境说。
>
> 另外，本文的 Laptop 代数据经复核发现**自相矛盾**（旧 results 与旧 stability 对 v7 给出相反结论），该叙事已撤回、不作主张，原文归档留痕。其中数字禁止对外引用，**唯一例外**是端到端口径「347.6 ms → 0.291 ms，约 1193x」（4070 Laptop），引用时必须带 Laptop 定语。

## 项目目标
- 从 `baseline` 逐级优化到 `v7`，一级只改一个点
- 每一级都把性能与正确性放在一起量
- 把原始数据落成 CSV、把对比落成 PNG，供文档溯源

## 当前实现版本
- `baseline`： 单线程 GPU 归约基线，作为倍数的分母
- `v0`： 把块内归约搬进 shared memory，用 tree reduction 做合并
- `v1` / `v2`： 继续调 block 内归约策略，逐级压低同步与访存开销
- `v3`： 每线程处理两个元素，减少访存轮次
- `v4`： warp 尾归约优化，减少尾部同步开销
- `v5`： 在 `v4` 基础上做 block 内循环展开
- `v6`： 在 `v5` 基础上改为 grid-stride + two-pass 归约，是前面几级的合并形态
- `v7`： 在 `v6` 基础上继续收敛，**在 4090 上是现行最优版本**（HBM 区间达峰值 94.5%、与 CUB 贴平）；注意它在 Laptop 上的排序与 4090 不同，见上方口径说明

## 最新基准快照（baseline ~ v6，4070 Laptop / WSL2 时代，保留作史料）
- 输入规模：`N = 1 << 24`
- baseline: `349.310730 ms`
- v0: `0.511450 ms` (`682.98x`)
- v1: `0.614215 ms` (`568.71x`)
- v2: `0.587037 ms` (`595.04x`)
- v3: `0.379432 ms` (`920.61x`)
- v4: `0.372975 ms` (`936.55x`)
- v5: `0.373608 ms` (`934.97x`)
- v6: `0.312438 ms` (`1118.02x`)
- 正确性：所有版本与 CPU 对齐（`Diff = 0`）

## 关键结论
- **在这张表测的那台机器上**，最优是 `v6`：比上一级 `v5` 再快约 `16.37%`，提速集中在「block 内展开 → grid-stride + two-pass」这一步。注意这只是该环境的结论——换到 4090 后最优版本变成 `v7`（见上方口径说明），所以这句不能脱开环境引用。
- 证据边界来自环境：WSL2 下 `Nsight Compute` 做不了 kernel profiling，所以我只把稳定 benchmark 加 correctness 当主证据，occupancy / throughput / warp 指标留到原生 Linux/Windows 再补。
- **对外要用的数字是 4090 上的两区间结论**（HBM 峰值 94.5% 与 CUB 贴平、L2 区间 CUB 快 12.1%），不是这张表里的倍数。表里的 `1118.02x` 之类是「相对 `<<<1,1>>>` 单线程 baseline」的比值，绝大部分来自硬件差距而非代码（分子是单线程），引用必须带环境定语。

> 说明：基准结果会随设备温度、功耗策略、后台负载出现小幅波动。

## 目录结构
- `src/`： 各版本 kernel 与 benchmark 入口
- `include/`： 公共声明
- `project-proof/data/`： 基准与环境 CSV
- `project-proof/scripts/`： 画图脚本
- `project-proof/docs/figures/`： 图表

## 构建与运行
```bash
cmake -S . -B build
cmake --build build -j
./build/reduce_bench
```

## Nsight Compute（全指标 + 分版本 `.ncu-rep`）
- 脚本：`project-proof/scripts/profile_ncu.sh`（Section：SpeedOfLight、LaunchStats、Occupancy、WarpStateStats、MemoryWorkloadAnalysis*、SchedulerStats）
- 对每个版本生成 `project-proof/profiling/ncu/reduce_<tag>_profile.ncu-rep`；模板 kernel（v4–v7）使用 `regex:` 匹配。
- 环境变量：`BENCH_ITERS`（默认 1）、`RUN_NCU_CSV=1` 导出 `reduce_ncu.csv`（与仓库根目录 `scripts/ncu_metrics.inc.sh` 中扩展 metrics 一致）、`REDUCE_PROFILE_ONLY` 由脚本自动设置（勿手改）。
- 汇总图：`RUN_NCU_CSV=1 bash project-proof/scripts/profile_ncu.sh` 后执行 `python project-proof/scripts/plot_ncu_summary.py`
- 全仓库一键（含本工程）：在 `Kernel_Optimazation` 根目录执行 `bash scripts/run_ncu_all.sh`（默认 `RUN_NCU_CSV=1`；仅要 `.ncu-rep` 时可 `RUN_NCU_CSV=0`）

## 基准流程说明
- `main.cu` 采用多次迭代计时取均值；默认 `100` 次。若设置环境变量 `BENCH_ITERS`（例如 NCU 采集时为 `1`），则以该值为准。
- 每次运行 `reduce_bench` 会自动覆盖刷新：`project-proof/data/benchmark_results.csv`

## 生成图表
```bash
python project-proof/scripts/plot_latency.py
python project-proof/scripts/plot_latency_log.py
python project-proof/scripts/plot_latency_line.py
python project-proof/scripts/plot_correctness.py
```

## 相关文档
- 基准数据：`project-proof/data/benchmark_results.csv`
