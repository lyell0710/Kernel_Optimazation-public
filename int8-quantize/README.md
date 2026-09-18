# cuda-int8-quantize

我要解决的问题是：per-channel 对称量化里，每个通道只有一次 scale，计算量极低、访存占比极高——把这条访存路径压到最短能换来多少。

我怎么证明：五个版本逐级改并行粒度与读写宽度，每一版都对着同一个 baseline 量时延，并与逐元素参考实现比对正确性。

边界在哪：改的全是访存与并行结构，算的活没变；所以结论只说明这条访存路径还能压多少，不说明它在完整推理链路里的分量。

## 版本
- `baseline`： 单线程串行量化，作为倍数的分母
- `v0`： grid-stride，一线程一元素
- `v1`： 每线程 2 元素展开，并加 `restrict`
- `v2`： 每线程 4 元素展开
- `v3`： 一个 block 负责一个 channel，scale 常驻寄存器
- `v4`： `float4` 读加 `char4` 写，把读写都加宽

## 构建运行
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/int8_quantize_bench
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
RUN_NCU_CSV=1 bash project-proof/scripts/profile_ncu.sh
python project-proof/scripts/plot_ncu_summary.py
```

生成 `project-proof/profiling/ncu/int8_quantize_<tag>_profile.ncu-rep`（baseline、v0–v4）。**`QUANTIZE_PROFILE_ONLY`** 由脚本在采集时自动设置。

打包拷到 Mac：仓库根目录执行 `bash scripts/pack_ncu_reps_for_mac.sh`。

输出目录：`project-proof/profiling/ncu/` 图表目录：`project-proof/docs/figures/02-profiling/`

> 若提示 `ncu: command not found`，先安装 Nsight Compute（例如：`sudo apt install nsight-compute`）。
