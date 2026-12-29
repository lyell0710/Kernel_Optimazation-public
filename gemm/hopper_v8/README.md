# Hopper Native Heavy GEMM (`sm_90a` WGMMA + TMA 2D Load/Store + Warp Specialization)

本模块解决前序 `v6`（`mma.sync`，H100 仅 `35.9%–45.4%` cuBLAS）与 `v7`（窄指令 `m64n8k16`，仅 `8.7%` cuBLAS）在 Hopper 架构上的代际算力税，用纯 CUDA + 原生 `sm_90a` PTX 构建了 5 级单变量演进梯（`v8a → v8e`），在 **NVIDIA H100 NVL（94 GB, `sm_90a`, CUDA 13.2）** 上做到全元素零误差（`rel_L2 = 0.0`）、`0 bytes spill`，稳态全面追平同机 live `cuBLAS`（**`99.4% / 100.8% / 101.2%`**），满频 Boost 口径达 **`90.6%`（`486.5 TFLOPS`）**。

## 1. 单变量演进梯（同机 NVIDIA H100 NVL，FP16 输入 / FP32 累加）

| 版本 | 相对上一级的唯一变量改动 | `2048³` (vs cuBLAS) | `4096³` (vs cuBLAS) | `8192³` (vs cuBLAS) | SASS / 关键机制验证 |
|---|---|---:|---:|---:|---|
| 历史 `v6`（同卡） | `sm_90` `mma.sync` 128×128×32 | — | `221.7–225.5T` (`45.4%`) | — | `HMMA` 基准锚点 |
| **`v8a`** (`gemm_v8a_wgmma_largeN.cu`) | `sm_90a` 大 N `WGMMA` (`m64n128/256k16`) + 128B Swizzle + 3-stage `cp.async` | `261.2T` (`51.8%`) | `257.5T` (`51.7%`) | `243.5T` (`60.5%`) | 击穿 Gate-1 (`>35.9%`)；`HGMMA` + `LDGSTS`, `0 spill` |
| **`v8b`** (`gemm_v8b_tma_ws.cu`) | + 硬件 TMA 2D Load + `mbarrier` + 1P/2C Warp Specialization (`128×128×64`, 4-stage) | `390.7T` (`85.3%`) | `372.8T` (`95.4%`) | `279.8T` (`68.8%`) | `UTMALDG.2D`×2 + `ELECT`；暴露 `8192³` 线性排布 L2 抖动（`-25%`） |
| **`v8c`** (`gemm_v8c_swizzle.cu`) | + **2D L2 Tile Swizzle (`GROUP_M=8` 蛇形)** + `CU_TENSOR_MAP_L2_PROMOTION_L2_128B` | `386.4T` (`84.3%`) | `371.3T` (`94.4%`) | **`359.8T` (`90.0%`)** | `8192³` 单变量狂飙 **`+28.1%`**，消除 60 MB L2 抖动 |
| **`v8d`** (`gemm_v8d_128x256_4s.cu`) | + **宽瓦片 `128×256×64`**（`m64n256k16` × 2 Consumer WGs，4-stage 192 KB SMEM） | `386.3T` (`82.5%`) | `375.5T` (`93.5%`) | **`386.6T` (`96.3%`)** | 匹配 `cuBLAS` `128x256_64x4` 几何，`A` 搬运减半；`154 regs, 0 spill` |
| **`v8e`** (`gemm_v8e_tmastore.cu`) | + **TMA 2D Store Epilogue (`UTMASTG.2D`)** + 硬件 `scale_d=0` 零开销清零 | **`447.8T` (`99.4%`)** | **`393.3T` (`100.8%`)** | **`405.0T` (`101.2%`)** | **`UTMASTG.2D`×4 + `RZ,!UPT` + `0 spill` + 三尺寸 `CV≤3%` 全绿** |

## 2. 透明功耗墙与双口径归因（防误读）

- **400W 功耗墙实锤**：`results/h100_final/h100_boost_and_fp8/power_trace_v8d.csv` 以 250ms 采样记录持续满载时 GPU 功率触顶 `403.1W`（`sw_power_cap=Active`），SM 频率由 `1785 MHz` 压至 `855–945 MHz`；在此稳态下，`nsys` 6,140 轮实测 `v8e` 平均 `329.5 µs` 对 `cuBLAS`（`nvjet_sm90_hsh_128x256_64x4_2x1_v_bz_coopA_TNN`）平均 `328.0 µs`（**`99.5%` 稳态持平**）。
- **满频 Boost 口径**：`nsys` Min 口径下 `v8e` 达 **`486.5 TFLOPS`（`282.5 µs` vs `cuBLAS 255.9 µs / 537.0T` = `90.6%`）**；间隔冷却满频 Roofline 锚点实测 `8192³` 下 `FP16 480.3T` / `BF16 520.1T` / `FP8 e4m3 867.0T`（`1.81×`）。

## 3. 复现命令

```bash
# 离线主机边界与描述符编码单测（任意 CPU 机器）
c++ -std=c++17 -O2 gemm/hopper_v8/test_hopper_v8_host.cpp -o /tmp/test_v8 && /tmp/test_v8

# H100 (sm_90a) 一键全量编译 + 校验 + 2048/4096/8192 5轮测速 + SASS + nsys
cd gemm/hopper_v8 && bash run_hopper_v8.sh --mode full --max-hours 2
```
