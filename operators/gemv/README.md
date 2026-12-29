# cuda-gemv

我要解决的问题是：GEMV 每个输出只做一次点积，却要把整块权重读一遍，是典型的访存瓶颈算子——手写能比通用库快多少，又是在哪个 cache 区间快的。

我怎么证明：五个版本逐级改并行粒度与访存结构，每一版都与 `cublasSgemv` 在同一份输入、同一段 CUDA-event 计时下对照，并给出相对 baseline 的倍数。

边界在哪：这些改动动的全是访存结构，收益和 cache 区间绑死；工作集一变，结论就要重测，任何加速比都要连着工作集一起读。

## 版本
- `baseline`： 单线程行内累加，作为倍数的分母
- `v0`： 把一行拆给一个 block，做块内并行归约
- `v1`： 每线程双元素展开，并加 `restrict` 帮编译器做别名分析
- `v2`： 访存换成 `float4` 宽事务
- `v3`： 一行交给一个 warp，用 shuffle 归约省掉 shared memory
- `v4`： 多行共享同一份 x-tile，降低重复读向量

## 构建运行
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/gemv_bench
```

## 生成图表
```bash
python project-proof/scripts/plot_latency.py
python project-proof/scripts/plot_latency_log.py
python project-proof/scripts/plot_speedup.py
python project-proof/scripts/plot_correctness.py
```

## NCU（完整 Section + 每版本独立 `.ncu-rep`）
```bash
bash project-proof/scripts/profile_ncu.sh
RUN_NCU_CSV=1 bash project-proof/scripts/profile_ncu.sh   # 需要 plot / 扩展 CSV 时
python project-proof/scripts/plot_ncu_summary.py
```

生成 `project-proof/profiling/ncu/gemv_<tag>_profile.ncu-rep`（baseline、v0–v4）。Section 列表见 `Kernel_Optimazation/scripts/ncu_metrics.inc.sh`。采集时通过环境变量 **`GEMV_PROFILE_ONLY`** 仅跑单版本（由脚本自动设置）。

打包拷到 Mac：在仓库根目录 `bash scripts/pack_ncu_reps_for_mac.sh`（目标路径由脚本参数给出）。

输出目录：`project-proof/profiling/ncu/` 图表目录：`project-proof/docs/figures/02-profiling/`

> 若提示 `ncu: command not found`，先安装 Nsight Compute（例如：`sudo apt install nsight-compute`）。
