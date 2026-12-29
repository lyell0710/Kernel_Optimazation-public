# cuda-softmax

我要解决的问题是：softmax 每一行都要做 max 与 sum 两遍归约，行内并行度有限——把归约结构压紧、访存加宽，能比通用实现快多少。

我怎么证明：从 `baseline` 到 `v4` 每版只改一个核心点，在同一个测试矩阵上量时延，并与逐元素参考实现比对最大误差。

边界在哪：改的都是行内归约与访存的紧致度，不换算法；结论只对当前测试矩阵成立，换形状要重测。

## 目标
- 先立一个稳定可对照的 `baseline`
- 再按 `v0 -> v4` 小步迭代，一次只走一步
- 每版只改一个核心点，收益归因才落得下去

## 版本说明
- `v0`： 第一版并行化骨架，block 内做 max 与 sum 两遍归约
- `v1`： 低风险小改，修分支与地址计算
- `v2`： 规整 shared memory 归约的访问模式，降低冲突风险
- `v3`： 每线程多元素，加向量化 load/store
- `v4`： 归约尾部改成 warp 级，减少不必要的同步 → **最优版本**
- `cublas`（表中历史标签，实为自写参考）： 按 warp-level 原语写的对照实现，源码在 `src/softmax_cublas.cu`。**它不是 cuBLAS 调用**——cuBLAS 没有 softmax API；按 EXP-K04 §4.2 的处置，它现名 `handwritten_ref`

## 构建运行
```bash
cmake -S . -B build
cmake --build build -j
./build/softmax_bench
```

## Benchmark 输出
- 程序会自动输出每个版本的：
  - 正确性（PASS/FAIL）
  - 平均时延（默认 100 次迭代取均值）
  - 最大误差（对比 CPU softmax）
- 同时覆盖刷新 `project-proof/data/benchmark_results.csv`

### 性能对标
测试矩阵：1024×1024 float32

| 版本 | 时延（ms） | 相对 v0 | 说明 |
|------|----------|--------|------|
| v0 | 0.0527 | 1.00× | 基础并行版本 |
| v1 | 0.0526 | 1.00× | 小优化 |
| v2 | 0.0519 | 1.02× | shared-mem 规整 |
| v3 | 0.0463 | 1.14× | 向量化 + 多元素 |
| **v4** | **0.0322** | **1.64×** | **最快** |
| **cublas** | **0.0437** | **1.21×** | 自写 warp 原语参考（**非 cuBLAS 调用**） |

所有版本正确性通过：max_diff ≤ 6.98e-09（相对误差 < 1e-4）

**关于上面这张表**：`cublas` 一行的标签是历史遗留，它对应的是本仓自写的 warp 原语参考（`src/softmax_cublas.cu`），**不是 cuBLAS 调用**——cuBLAS 没有 softmax API。按 EXP-K04 §4.2 的处置，它现名 `handwritten_ref`，表内保留旧标签只为对照原始数据文件。

**关键成果（现行口径，EXP-K04 §4.2，3 轮 mean±std）**：v4 比 cuDNN 快 **6.7%**（对齐形状 1024×1024：0.007768±0.000103 vs 0.008291±0.000023 ms）；非对齐的 1024×1500 反而被 cuDNN 快 **9.9%**（0.009832±0.000045 vs 0.008947±0.000095 ms）——这是形状敏感性的代价。这两个数字都只在工作集常驻 L2 时成立（1024×1024 fp32 = 8.4 MB，远小于 4090 的 72 MB L2）；放大到 HBM-bound 规模（8192×4096，268 MB）后领先完全消失，两者持平。

**已作废**：「v4 比 cuBLAS 快 35%」不要再引用。对照物是自写 kernel 而非库调用，比较的前提不成立，整条撤销。与官方库的对比一律以 cuDNN 为准，且必须把非对齐慢 9.9% 一起报。

## 生成图表
```bash
python project-proof/scripts/plot_latency.py
python project-proof/scripts/plot_latency_log.py
python project-proof/scripts/plot_speedup.py
python project-proof/scripts/plot_correctness.py
```

生成文件位于 `project-proof/docs/figures/01-benchmark/`：
- `01-latency.png`— 绝对时延对比
- `02-latency-log.png`— 对数坐标下的延迟
- `03-speedup-vs-v0.png`— 相对 v0 的加速倍数
- `04-correctness.png`— 正确性验证表

## NCU（按版本生成 `.ncu-rep`）
```bash
bash project-proof/scripts/profile_ncu.sh
```

会在 `project-proof/profiling/ncu/` 下生成各版本独立报告：`softmax_<tag>_profile.ncu-rep`。模板 kernel（v0–v4）使用 `regex:` 匹配。采集时 **`SOFTMAX_PROFILE_ONLY`** 由 `profile_ncu.sh` 自动传入。

在 **Mac 终端**拉取到本机示例（先建好目录，并把占位符换成本机路径与主机）：

```bash
mkdir -p "$HOME/Desktop/CUDA/NCU-report/Softmax_NCU"
scp user@host:'~/path/to/Kernel_Optimazation/softmax/project-proof/profiling/ncu/softmax_*_profile.ncu-rep' \
  "$HOME/Desktop/CUDA/NCU-report/Softmax_NCU/"
```

- 默认 `BENCH_ITERS=1`（采集较快）；需要可调：`BENCH_ITERS=10 bash project-proof/scripts/profile_ncu.sh`
- **`plot_ncu_summary.py` 用的扩展 CSV**：`RUN_NCU_CSV=1 bash project-proof/scripts/profile_ncu.sh`，再执行 `python project-proof/scripts/plot_ncu_summary.py`；根目录 `bash scripts/run_ncu_all.sh` 默认会开启 `RUN_NCU_CSV=1`

图表目录：`project-proof/docs/figures/02-profiling/`

> 若提示 `ncu: command not found`，先安装 Nsight Compute（例如：`sudo apt install nsight-compute`）。

## 那个自写参考实现（旧标签 `cublas`）
这套对照走 **warp-level 原语**做行内约化，源码在 `src/softmax_cublas.cu`：
- **找行最大值**：每个 warp 内用 `__shfl_xor_sync` 做二叉归约
- **求和指数**：同样用 warp-level shuffle 做快速约化
- **256 线程/block**：用足现代 GPU 的 warp 级并行

它的定位要说清楚：这是一个**自写参照**，用来检验手写 kernel 在简单算子上还有多少空间。**它不能当作与 NVIDIA 官方库的对比**——那需要同算子的官方实现，softmax 这里是 cuDNN（见上方「关键成果」，完整口径见 EXP-K04 §4.2）。

