# PolyStrata AMD iGPU（RDNA 3/3.5/4）Qwen4 优化与 Linger 并发评测统一报告

本文档统一记录四个完整阶段的工作与实测数据：
1. **PolyStrata Phase-1 底层引擎优化（第 1–7 节）**：针对 **AMD 核显（iGPU，重点为 Strix Halo `gfx1151` 及 RDNA 3 / 3.5 / 4 `gfx11`/`gfx12`）** 运行 **Qwen4-35B-A3B（Q3 / Q4）** 的首批 HIP/WMMA 内核、图执行默认策略与统一内存（UMA）治理。
2. **Linger 并发 Benchmark（Track L2 & Track L3/v2）实测与调度修复（第 8–9 节）**：基于 Phase-1 `strata-poly` + `strata-vision-hip` 跑通 Linger 并发基准全套场景，定位并修复 **BYOK 多槽位并发被 `ModelQueue` 锁死在 `limit=1`** 的系统瓶颈，给出改前 vs 改后的完整 A/B 对比数据与架构建议。
3. **PolyStrata Phase-2 全栈极限优化与复测（第 10 节）**：覆盖 **Wave32 F16 WMMA Prefill、单流 AR Decode、并发 MoE/LM Head、多步批处理 MTP + 链式 GDN Ring 状态回滚、以及服务准入/尾延迟治理（根除 `Engine::trim()` 258–520 ms 停顿）**，附带 637 内核 ELF 溢出审计、Teacher-Forced KLD 精度校验、3 轮交错 CLI/HTTP A/B 及 Linger Phase-2 复测遥测。
4. **PolyStrata Phase-3 多序列 Batched DFlash2 + `gfx1151` 1–16 行 Q8 GEMV 优化（第 11 节）**：在 `strata-poly` 中完整落地 **多序列并发 DFlash2 草稿推理**（独立每槽位 FP16 KV Ring、Wave32 INT8 WMMA 批处理 GEMM、`hip_q6k_head_mul`、精确因果 `B_eff` 截断、HIP Graph 批缓存、`block-input` tap 与多草稿 PLE 缺陷修复），同时消除目标验证 `R = 9..16` 性能悬崖（`hip_q8_mmvq<1..16>` + `nb == 8` 专核）；历史 Phase-3 实验使用动态置信度截断，合入 `v0.2.20-poly.16` 后已统一收归上游 `STRATA_POLY_BATCH_DF2` + 固定图分桶（`STRATA_POLY_BATCH_FIXED_GRAPH`）。在 Strix Halo 上将思考关闭单流拉升至 **`137.5–143.4 tok/s`**（超越 Gufo 0.41 的 `134.6`），**2 并发提升至 `156.6–163.0 tok/s`（单流 `83.6–85.4 tok/s`，较 Phase-2 MTP `+20.6% ~ +25.5%`）**，思考开启 2 并发亦达 **`112.2–112.4 tok/s`** 反超 Phase-2 MTP。

> **修改范围约束**：
> - `PolyStrata` 仓库：对上游 PolyStrata 既有核心代码（`engine/src/core/`、`engine/src/kernels/` 等）保持 **0 字节 diff**（含 PR-C 将 `engine/src/core/device.cu` 恢复为 0 字节 diff）；PolyStrata 自有改动限定在 `engine/src/poly/`、`engine/include/strata/poly/`、`engine/sycl/src/poly/`、`engine/cmake/strata_poly.cmake`、`terminal/` 与 `docs/`，严格保持 CUDA/Metal/SYCL 兼容，且所有 HIP 优化均保留 `=0` 回退开关。
> - `linger-benchmark` 仓库：BYOK 多槽位自动发现与并发透传修复仅涉及 `apps/computer/local-daemon/internal/localmodels/{byok_probe,library,pi_profile}.go`、`benchmark/runner/local_stack.py` 及对应 Go/Python 单元测试。

---

## 1. 目标平台、基线与评测方法

| 项目 | 配置 |
| --- | --- |
| 实测平台 | AMD Ryzen AI Max+ 395 / Radeon 8060S iGPU（`gfx1151`，RDNA 3.5，40 CU / 20 WGP，32 MiB MALL 末级缓存，128 GiB LPDDR5X UMA） |
| 软件环境 | Linux `7.0.0-48-generic`，ROCm 10.0（HIP / LLVM / `rocprofv3`），CMake 4.5.1 + Ninja 1.13.2 |
| 代码基线 | `PolyStrata` `main` @ `1d2484d82`（冻结基线二进制 `strata-poly.baseline` / `poly_logits_dump.baseline`） |
| 实测模型 | `Qwen4-35B-A3B-UD-Q4_K_XL`（`00001-of-00002.gguf` 24.7 GB + PLE 分片 `00002-of-00002.gguf` 11.5 GB，亦覆盖 `GSQ-RCO-IQ3_S` 与 `Q3_K`/`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0` 量化） |
| 性能评测 | 相同硬件与权重下，基线与优化版 **3 轮交替运行（Interleaved A/B）取中位数**，排除频率漂移与页缓存冷热偏差 |
| 质量校验 | `poly_logits_dump` 多位置全词表（248,320 tokens）对称/前向 KLD + Top-1 命中率，以及 6 套 GPU 单元测试（含 0-ULP 逐 bit 验证） |

---

## 2. 端到端性能收益总览

### 2.1 Qwen4-35B-A3B UD-Q4_K_XL 交错 3 轮中位数对比

| 测试场景 | 配置 | 基线 Prefill (tok/s) | 优化后 Prefill (tok/s) | Prefill 变化 | 基线 Decode (tok/s) | 优化后 Decode (tok/s) | Decode 变化 | 总耗时变化 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 短上下文 `n=1` | `short.ids`, `--no-draft --lookup 0`, gen 256 | 440.4 | 431.2 | -2.1% | 50.30 | **52.65** | **+4.7%** | — |
| 短上下文 MTP | `short.ids`, 默认 MTP, gen 256 | 452.8 | 423.3 | -6.5% | 70.02 | **79.17** | **+13.1%** | — |
| 中文 MTP | `zh.ids`, 默认 MTP, gen 256 | 288.1 | 257.6 | -10.6% | 67.94 | **72.96** | **+7.4%** | — |
| 中文 MTP + 全词表草稿头 | `zh.ids`, `STRATA_QWEN4_DRAFT_HEAD2=1`, gen 256 | 298.9 | 273.6 | -8.5% | 68.14 | **76.40** | **+12.1%** | — |
| 4K 长上下文 + 128 MTP | `ctx_4096`, FP16 KV, `b=1024` | 1,335.0 | **1,998.3** | **+49.7%** | 64.73 | **71.35** | **+10.2%** | 11.3s → 10.5s |
| 8K 长上下文 + 128 MTP | `ctx_8192`, FP16 KV, `b=1024`（默认） | 1,305.5 | **2,012.0** | **+54.1%** | 61.35 | **63.90** | **+4.2%** | 14.7s → 12.7s |
| 8K 长上下文 + 128 MTP | `ctx_8192`, FP16 KV, `b=2048` | 1,367.2 | **2,067.9** | **+51.3%** | 61.34 | **63.70** | **+3.8%** | 14.4s → 12.7s |
| 8K 长上下文 Q8_0 KV | `ctx_8192`, `--kv q8_0`, `b=1024`, gen 128 | 1,289.8 | **1,988.3** | **+54.2%** | 66.79 | **73.40** | **+9.9%** | 14.6s → 12.5s |
| 16K 长上下文 + 32 MTP | `ctx_16384`, FP16 KV, `b=1024`（默认） | 1,265.2 | **1,996.5** | **+57.8%** | 62.35 | **65.25** | **+4.7%** | 19.9s → 15.4s |
| 16K 长上下文 + 32 MTP | `ctx_16384`, FP16 KV, `b=2048` | 1,324.9 | **2,049.0** | **+54.7%** | 62.27 | **65.01** | **+4.4%** | 19.3s → 15.2s |

> 注：短 prompt（约 80 tokens）仅执行一次极短 prefill（<0.3s），一次性 WMMA/4-bit LM Head 启动与图录制摊销使标称 PF 略低 ~20–30 ms；而在实际对话/Agent 长上下文（4K–16K）下，Prefill 稳定突破 **2,000+ tok/s（+50% ~ +58%）**，Decode 在短上下文 MTP 达 **79.2 tok/s（+13.1%）**、8K `--kv q8_0` 达 **73.4 tok/s（+9.9%）**。

### 2.2 8K Prefill GPU 内核耗时分解（`rocprofv3`）

8K Prefill 总 GPU kernel 时间由基线的 **6,290.0 ms** 降至 **~4,080 ms**（含最终 `DenseTc` BF16 WMMA，端到端 `1,305.5 → 2,012.0 tok/s`）：

| 核心算子类别 | 基线 GPU 耗时 (ms) | 优化后 GPU 耗时 (ms) | 提速 / 节省 | 主要优化手段 |
| --- | ---: | ---: | ---: | --- |
| 量化分组 GEMM（`Q8_0/Q3_K/Q4_K/Q5_K/Q6_K`） | 2,819.1 | ~2,303.6 | **-515.5 ms** | Compact-LDS `K_STAGE=128` WMMA + 超块寄存器复用 + `NJ=8` |
| GR Up + Gate + Mean（`w.up` + `q4_gr_gate_mean`） | 491.0 | ~295.8 | **-195.2 ms** | 融合内核 `hip_gr_up_gate_mean_k128`，消除 40.96 GB DRAM 往返 |
| QSA Block Scorer（`q4_qsa_score`） | 156.3 | ~16.0 | **9.75× (-140.3 ms)** | 3 路 BF16 分解 WMMA `q4_qsa_score_wmma_kernel<4\|8>` |
| QSA Sparse Attend（`q4_qsa_attend`） | 560.6 | ~407.8 | **1.37× (-152.8 ms)** | FP16 WMMA `q4_qsa_attend_wmma_g8_kernel`（FP16 + Q8_0 KV） |
| GDN 线性注意力（conv + split + scan + out） | ~684.4 | ~198.0 | **3.46× (-486.4 ms)** | 复用 `qkv_` 零额外显存 + Chunk-16 WMMA scan 全链路融合 |
| `i8m_quantize4` 激活量化 | 256.3 | ~51.8 | **4.95× (-204.5 ms)** | 内联融合至 `q4_gr_norm` + QKV / `lin_pair` 共享量化缓冲 |
| `q4_gr_norm` + `q4_gr_write` + MALL 效应 | 434.3 | ~300.1 | **-134.2 ms** | `n_embd=2048` 寄存器特化 + 延迟写回 + NT store 保 MALL 命中 |
| `DenseTc` 稠密投影（`rocBLAS` Tensile fallback） | ~202.1 | ~67 ms 等效净增 | **+67 tok/s** | `hip_unsloth_wmma_gemm_bf16` 替代慢速 `MT64x32x8` |

---

## 3. 九大核心优化模块详解

### 模块 1：Compact-LDS（`K_STAGE=128`）`gfx11`/`gfx12` INT8 WMMA 分组 GEMM
- **文件**：[mmq_hip_wmma.hpp](../engine/src/poly/mmq_hip_wmma.hpp)、[mmq_hip_wmma.cu](../engine/src/poly/mmq_hip_wmma.cu)、[mmq_own.cu](../engine/src/poly/mmq_own.cu)
- **问题定位**：原有 HIP `i8m_kernel` 使用大 LDS 分块，单个 WGP（64 KiB LDS）仅能驻留 1 个 workgroup（8 waves），且 `Q3_K`/`Q4_K`/`Q5_K` 受限于寄存器/LDS 只能使用 `NJ=4`，每个 256 维超块被重复搬运。
- **实现设计**：
  - 将 `K_STAGE` 压紧至 `128`，总 LDS 严格控制在 `< 32 KiB`（配合 `__launch_bounds__(kNT, 2)`），使单 WGP 常驻 **2 个 workgroup / 16 waves**，充分隐藏核显 LPDDR5X 访存延迟。
  - 覆盖全部 5 种核心量化类型：**`Q8_0 (8)`、`Q3_K (11)`、`Q4_K (12)`、`Q5_K (13)`、`Q6_K (14)`**，同时加速 Qwen4 Q3 与 Q4 权重。
  - 采用 XOR-swizzled `LD=32` 无 bank conflict 布局与 128-bit 向量全局读取（`ld_g128` / `ld_g128a2`）。
  - 对 `Q3_K`/`Q4_K`/`Q5_K` 实施 **跨 stage 超块头寄存器缓存（`st += 2`）**，其中 `Q5_K` 全局访存次数降低 **5.7×**；`Q6_K` 保持单步 `st++` 避免 VGPR 从 240 溢出到 256。
  - 针对 `n_mats == 1` 小网格动态适配 `NJ`，并在大批量下为 `Q3_K`/`Q4_K`/`Q5_K` 解锁 `NJ=8`（128×64 tile）。
- **数值精度**：与 `gemm_iq_i8_grouped` 保持 **0-ULP 逐 bit 一致**。
- **开关**：默认开启；`STRATA_POLY_HIP_I8_K128=0` 回退至原 `i8m_kernel`。

### 模块 2：融合内核 `hip_gr_up_gate_mean_k128`（Gated Residual）
- **文件**：[mmq_hip_wmma.cu](../engine/src/poly/mmq_hip_wmma.cu)、[qwen4.cpp](../engine/src/poly/qwen4.cpp)
- **问题定位**：Qwen4 每层（共 80 个 sub-layer）在 `hc=4, hc_lr=256` 的 Hyper-Connection / Gated Residual 中，先由 `w.up` 写出巨大的中间张量 `gr_gate_` 再由 `q4_gr_gate_mean_kernel` 读回乘 `sigmoid` 求均值；8K prefill 下造成 **40.96 GB** 纯 DRAM 往返流量（核显带宽仅 ~210–256 GB/s）。
- **实现设计**：
  - 将 `w.up` 的 INT8 WMMA 矩阵乘与 `gr_xn * sigmoid(gate) / 4` 直接融合进单个内核，支持全部 5 种量化类型。
  - 利用 `K = hc_lr = 256` 很小的特点，将 4 个 stream 的 `gr_lo_` 一次性驻留在 LDS 中（`<= 30.7 KiB`，维持 2 blocks/WGP 占用率）。
- **收益与精度**：该路径在 8K prefill 从 `491 ms → 256–295 ms`，**0-ULP 精确一致**。

### 模块 3：`q4_gr_norm` 寄存器特化、MALL 非临时写、延迟 `q4_gr_write` 与量化去重
- **文件**：[qwen4.cu](../engine/src/poly/qwen4.cu)、[qwen4.cpp](../engine/src/poly/qwen4.cpp)、[kernels.cu](../engine/src/poly/kernels.cu)
- **关键优化**：
  1. **`n_embd == 2048` 寄存器快速路径**：将 `q4_gr_norm_kernel` 单 block LDS 从 **8,224 B 压至 32 B**，彻底解除 LDS 占用率瓶颈。
  2. **内联 `i8m_quantize4`**：在归一化写回 `gr_xn_` 的同时直接输出 INT8 激活与 scale，使独立 `i8m_quantize4_kernel` 总耗时由 **256.3 ms 降至 51.8 ms（4.95×）**。
  3. **MALL 缓存保护（Non-Temporal Stores）**：在 `gfx1151` 的 32 MiB MALL 缓存架构下，对大流式写出的 `r_` 与 `gr_xn_` 使用 `__builtin_nontemporal_store`，避免冲刷紧接着被 `w.down_inject` 读取的 10.2 MB `mqx_` 量化缓冲，仅此一项使 `w.down_inject` 减少 **~74 ms**。
  4. **延迟 `q4_gr_write`**：在 `Qwen4::layer_tail` 将残差写回合并到下一层入口 `q4_gr_norm`，消除 **304 次全尺寸残差流 DRAM 往返**（通过 `in_layer_pack_` 守卫确保逐层调试/读取路径语义安全）。
  5. **激活量化去重与向量化**：Attention 的 QKV 与 GDN `lin_pair` 共享同一份 `mqx_` 量化结果；`moe_sum_vec4_kernel` 使用 `float4` 向量化归约。

### 模块 4：`gfx11`/`gfx12` WMMA QSA 稀疏注意力（Block Scorer + Sparse GQA Attend）
- **文件**：[qwen4_qsa_hip.cu](../engine/src/poly/qwen4_qsa_hip.cu)、[qwen4.cpp](../engine/src/poly/qwen4.cpp)、[qwen4_kernels.hpp](../engine/src/poly/qwen4_kernels.hpp)
- **实现设计**：
  - **`q4_qsa_score_wmma_kernel<4|8>`**：利用 3 路 BF16 分解（high + low 残差）驱动 RDNA 3/3.5/4 BF16 WMMA 计算块级注意力分数，LDS `<= 52 KiB`，耗时由 **156.3 ms → 16.0 ms（9.75×）**，相对 L2 误差仅 `1.5e-7`。
  - **`q4_qsa_attend_wmma_g8_kernel<IS_Q8, SPLIT=true>`**：面向 `dim=256, G=8` 的稀疏 GQA 注意力使用 FP16 WMMA 加速，完整支持 **FP16 KV 与 Q8_0 量化 KV** 及 ring buffer，耗时由 **560.6 ms → 402–408 ms**，相对 L2 误差 `3.2e-7`。
- **开关**：默认开启；`STRATA_QSA_HIP_WMMA=0` 关闭（另有实验项 `STRATA_QSA_HIP_FAST` 默认关闭）。

### 模块 5：`gfx11`/`gfx12` WMMA Chunk-16 GDN Prompt 线性递推
- **文件**：[qwen4_gdn_hip.cu](../engine/src/poly/qwen4_gdn_hip.cu)、[qwen4.cpp](../engine/src/poly/qwen4.cpp)
- **问题定位**：Qwen4 有大量 Gated DeltaNet（GDN）层，原 HIP 路径按 `q4_split_2d → conv4_silu → gdn_state_multi → gdn_out` 串行执行多次独立访存与标量递推，8K prefill 耗时超过 680 ms。
- **实现设计**：
  - 直接复用已消费完毕的 `qkv_` 缓冲区作为临时 workspace，**0 字节额外显存占用**。
  - 跳过两次 `q4_split_2d`，将 4-tap Conv1D + SiLU + L2 Norm + WMMA 分块准备（`gdn_hip_conv_qk_norm_kernel`）、Chunk-16 WMMA 状态扫描（`gdn_hip_wmma_scan_kernel`）以及 RMSNorm + Sigmoid/SiLU 门控输出全部融合。
- **收益**：GDN 全链路耗时由 **~520–684 ms → ~198 ms（2.63× ~ 3.46×）**。
- **开关**：默认开启；`STRATA_POLY_GDN_PROMPT=0` 关闭。

### 模块 6：`DenseTc` BF16 WMMA 替代 rocBLAS 慢速回退
- **文件**：[dense_tc.cu](../engine/src/poly/dense_tc.cu)
- **问题定位**：在 `gfx1151` + ROCm 10.0 下，部分稠密投影矩阵触发了 rocBLAS 通用 `MT64x32x8` Tensile kernel（8K prefill 占用 ~202 ms）。
- **实现设计**：在 HIP 上调用 `hip_unsloth_wmma_gemm_bf16` 矩阵核心路径替代慢速回退。
- **收益**：8K prefill 净增 **+67 tok/s**。
- **开关**：默认开启；`STRATA_POLY_HIP_DENSE_WMMA=0` 回退至 rocBLAS。

### 模块 7：Wave32 HIP 0-ULP 4-bit 位平面 LM Head + MTP Verify `card_picks`
- **文件**：[qwen4_lm_head_sm120.cu](../engine/src/poly/qwen4_lm_head_sm120.cu)、[qwen4.cpp](../engine/src/poly/qwen4.cpp)、[main.cpp](../engine/src/poly/main.cpp)、[engine.hpp](../engine/src/poly/engine.hpp)
- **问题定位**：Qwen4 词表高达 248,320，Decode 与 MTP 校验每步都会读完整个 LM Head 权重；同时每次 MTP 校验都要把约 4 MB logits 从 GPU 拷回 CPU 才能做 argmax。
- **实现设计**：
  - 将 4-bit 位平面筛选 + 精确重算两阶段 LM Head 移植至 AMD Wave32 HIP，使用 100% 合并 `uint2` 访存与 `STRATA_DP4A`（`v_dot4_i32_iu8`）。
  - 在 HIP 上自动为 **`Q6_K` 与 `Q8_0`** 权重启用（微基准加速 **`Q6_K` 1.19×–2.74×**、**`Q8_0` 1.52×–2.45×**，0-ULP 精确匹配）。
  - 在 `main.cpp` 为 MTP greedy 校验路径开启 `card_picks`（设备端直接选出 token），消除每步 4 MB D2H 拷贝与同步气泡。
- **开关**：默认对 `Q6_K`/`Q8_0` 开启；`STRATA_POLY_LM_HEAD_SM120=0` 关闭，`=1` 可强制扩展到 `Q4_K`/`Q5_K`。

### 模块 8：直连寄存器 4 路展开 HC/GR + 经实证的 HIP Decode 默认配置
- **文件**：[qwen4.cu](../engine/src/poly/qwen4.cu)、[engine.cpp](../engine/src/poly/engine.cpp)、[moe_grouped.cu](../engine/src/poly/moe_grouped.cu)、[hip_split_attend.cuh](../engine/src/poly/hip_split_attend.cuh)
- **关键改动**：
  - `q4_gr_up_q8_kernel`：无共享内存、无 `__syncthreads` 的寄存器 4 路展开快速路径，提速约 ~20% 且 0-ULP 一致。
  - **HIP 默认策略统一对齐实测最优值**：
    - `STRATA_POLY_GR_FAST` 默认 ON（减少每 token 80 次小 kernel 启动）
    - `STRATA_POLY_FULL_GRAPH` 默认 ON（完整 HIP Graph 录制与回放，大幅降低 CPU launch 开销）
    - `STRATA_POLY_BATCH_KV_F16` 默认 ON
    - `STRATA_HIP_SPLIT_ATTEND=1` 默认 ON（Mode 1 采用 FP32 query 计算分数，数值误差仅 `7.45e-9`）
    - `STRATA_POLY_MOE_FUSED` 在 HIP 自动模式下限定于经 ROCm 验证无精度偏差的量化格式（`Q8_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K`，即 type `8, 10, 11, 12, 13, 14`；显式 `=1` 仍允许全部格式）。

### 模块 9：AMD iGPU 统一内存（UMA）治理与小内存保护
- **文件**：[engine.cpp](../engine/src/poly/engine.cpp)、[engine.hpp](../engine/src/poly/engine.hpp)、[qwen4.hpp](../engine/src/poly/qwen4.hpp)
- **问题定位**：AMD 核显共享系统内存，GGUF 通过 `mmap` 上传至 GPU（GTT/VRAM）后，如果主机侧页表与页缓存长期保留同一份拷贝，会导致 **同一套权重占双倍物理内存**，在 32 GiB / 64 GiB 核显机器上极易 OOM，而在 128 GiB 机器上若无条件清空页缓存又会让二次冷启动变慢 5.2s。
- **实现设计**：
  1. **精确张量区间回收 `drop_uma_uploaded_pages()`**：仅针对 Linux AMD iGPU（`is_hip_igpu`）且仅对**已上传至 GPU 的张量字节区间**执行：
     - 始终执行 `madvise(MADV_DONTNEED)` 释放进程侧重复 PTE RSS；
     - 仅当 `MemAvailable < 16 GiB`（或强制 `STRATA_POLY_HIP_UMA_DROP=2`）时追加 `posix_fadvise(POSIX_FADV_DONTNEED)` 释放内核文件页缓存——在 Q4 模型上可精确回收 **22.07 GiB**（2.27 GiB 稠密权重 + 19.80 GiB 专家权重），且**完全不触碰** CPU 侧使用的 `tok_embd_`、PLE 分片 `-00002` 与冷门 CPU 专家，同时在 128 GiB 主机上保留热页缓存确保快速重启。
  2. **`fill_expert_cache()` Linux `MemAvailable` 安全上限**：预留 `os_headroom = min(3 GiB, ram / 8)`，防止 32/64 GiB UMA 设备因专家缓存撑爆系统内存。
  3. **`Qwen4::trims_stage() = true`**：在显存/GTT 部分受限（如 24/32 GiB）的核显设备上收缩 ROCm 单层 staging buffer，释放空间以多驻留数百个专家。

---

## 4. 质量与回归验证

### 4.1 多位置全词表 KLD 对齐（`poly_logits_dump.baseline` vs 优化版）

| 测试输入 | 验证范围 | Median KLD | Mean KLD | P95 KLD | Top-1 一致率 | 说明 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `short.ids` | 81 positions | **0.00202** | 0.02478 | — | **78/81 (96.3%)** | 参考：未改动的基线自身 `BASE(n=80)` vs `BASE(n=1)` KLD 为 `0.0252`（MoE top-8 离散路由对 1-ULP FP32 归约顺序敏感） |
| `ctx_8192` FP16 KV | 128 positions (`8064..8191`, QSA 生效) | **0.00684** | 0.03181 | 0.07365 | **122/128 (95.3%)** | QSA WMMA + GDN WMMA + K128 + DenseTc 全开 |
| `ctx_8192` Q8_0 KV | 128 positions (`8064..8191`, QSA Q8 生效) | **0.00547** | 0.02665 | 0.08135 | **122/128 (95.3%)** | KV 显存减半且 8K decode 提速 +9.5 tok/s |

### 4.2 GPU 单元测试矩阵

| 测试目标 | 覆盖内容 | 结果 |
| --- | --- | --- |
| `poly_qwen4_hip_wmma_test` | 38 项检查：`i8_k128`（5 种量化 0-ULP）、`gr_up_gate_mean_k128`（0-ULP）、`gr_norm_i8m`、QSA WMMA、GDN WMMA | **38/38 PASS** |
| `poly_qwen4_lm_head_sm120_test` | Wave32 HIP 4-bit 位平面 LM Head（0-ULP 一致） | **PASS** |
| `poly_mmq_paths_test` | MMQ 路径与回退一致性 | **PASS** |
| `poly_hip_split_attend_test` | 79 项检查，Mode 1 FP32 query 误差 `7.45e-9` | **79/79 PASS** |
| `poly_qwen4_gr_fused_test` | Gated Residual 融合与直连寄存器快速路径 | **PASS** |
| `poly_regression_test` | Qwen4 / Qwen35 / Gemma4 / BasinKV / offload / HIP Graph | **139/139 PASS**（仅 7 项为上游 AMD 端既有关闭的 Inkling2 `--batch` 项） |

---

## 5. 环境变量与回退开关速查表

所有优化在 AMD HIP 上均**默认开启**，且提供独立运行时开关用于逐项 A/B 诊断或回退：

| 环境变量 | 默认值（HIP） | 作用 |
| --- | --- | --- |
| `STRATA_POLY_HIP_I8_K128` | `1`（gfx11/12 自动开） | Compact-LDS `K_STAGE=128` INT8 WMMA 分组 GEMM 及 `hip_gr_up_gate_mean_k128`（设为 `0` 关闭） |
| `STRATA_QSA_HIP_WMMA` | `1`（gfx11/12 自动开） | QSA Block Scorer & Sparse Attend WMMA 内核（设为 `0` 关闭） |
| `STRATA_POLY_GDN_PROMPT` | `1`（gfx11/12 自动开） | Chunk-16 WMMA GDN 融合 Prompt 递推（设为 `0` 关闭） |
| `STRATA_POLY_HIP_DENSE_WMMA` | `1`（HIP 自动开） | `DenseTc` BF16 WMMA 替代 rocBLAS 回退（设为 `0` 关闭） |
| `STRATA_POLY_LM_HEAD_SM120` | 自动（`Q6_K`/`Q8_0` 开） | Wave32 HIP 4-bit 位平面 LM Head（`0` 关闭，`1` 强制对 `Q4_K`/`Q5_K` 也开启） |
| `STRATA_POLY_GR_FAST` | `1`（HIP 自动开） | Gated Residual 融合与直连寄存器快速路径（`0` 关闭） |
| `STRATA_POLY_FULL_GRAPH` | `1`（HIP 自动开） | 完整 HIP Graph 录制与回放（`0` 关闭） |
| `STRATA_HIP_SPLIT_ATTEND` | `1`（HIP 自动开） | Split-K Decode Attention，Mode 1 采用 FP32 query（`0` 关闭） |
| `STRATA_POLY_MOE_FUSED` | 自动（K-quant/Q8 开） | 融合 MoE 内核；未显式设置时仅对验证无损的 `8,10,11,12,13,14` 启用（`0` 关闭，`1` 全量开） |
| `STRATA_POLY_HIP_UMA_DROP` | `1`（Linux iGPU 自动开） | UMA 上传页回收：`0` 禁用、`1` 自动（恒做 `madvise`，`MemAvailable<16 GiB` 追加 `fadvise`）、`2` 强制同时执行 `fadvise` |
| `STRATA_QWEN4_DRAFT_HEAD2` | `0`（可选推荐） | 开启 152 MiB 2-bit 全词表草稿头筛选 + Q6_K 重打分。**强烈建议中文场景开启**：Qwen4 有 **36.7%（20,304 / 55,328）** 的 CJK token 位于 ID 131,072 以上，开启后中文 MTP Decode 从 `72.96 → 76.40 tok/s`（相对基线 **+12.1%**），且对目标模型 logits 零影响 |

---

## 6. AMD iGPU 推荐部署配置（Qwen4 Q3 / Q4）

| 机器内存规格 | 推荐模型 | 推荐关键启动参数 / 环境变量 | 说明 |
| --- | --- | --- | --- |
| **128 GiB UMA**（如 Strix Halo 128G） | `Qwen4-35B-A3B-UD-Q4_K_XL` | `--kv q8_0` + `STRATA_QWEN4_DRAFT_HEAD2=1`（中文/多语） | Q4 权重 + PLE 可全量舒适运行，8K prefill ~2,000 tok/s，8K decode ~73.4 tok/s，保留热页缓存实现秒级重载 |
| **64 GiB UMA** | `Qwen4-35B-A3B-UD-Q4_K_XL` 或 `GSQ-RCO-IQ3_S` | `--kv q8_0` + `STRATA_POLY_HIP_UMA_DROP=1` + `STRATA_QWEN4_DRAFT_HEAD2=1` | 自动回收 22 GiB 重复页，确保多房间/并发长上下文 KV 与系统余量充足 |
| **32 GiB UMA**（含 780M/890M/Strix Halo 32G） | `Qwen4-35B-A3B-GSQ-RCO-IQ3_S`（Q3） | `--kv q8_0` + `STRATA_POLY_HIP_UMA_DROP=2`（内存吃紧时） | 配合 `trims_stage()` 与 `MemAvailable` 专家缓存上限，避免 UMA 双份占用导致 OOM |

---

## 7. 构建与复现

在配备 ROCm SDK（如 `gfx1151` ROCm 7.14 / 10.0）与 CMake / Ninja 的 Linux 环境：

```bash
cmake -S <workspace>/PolyStrata/engine -B /path/to/build-poly-hip -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
  -DSTRATA_BUILD_POLY=ON

ninja -C /path/to/build-poly-hip strata-poly poly_logits_dump \
  poly_qwen4_hip_wmma_test poly_qwen4_lm_head_sm120_test \
  poly_hip_split_attend_test poly_qwen4_gr_fused_test poly_mmq_paths_test
```

快速运行核心单元测试验证：

```bash
/path/to/build-poly-hip/poly_qwen4_hip_wmma_test
/path/to/build-poly-hip/poly_qwen4_lm_head_sm120_test
/path/to/build-poly-hip/poly_hip_split_attend_test
```

---

## 8. Linger 并发 Benchmark（Track L2 & Track L3/v2）实测

在完成 `strata-poly` 内核优化后，我们在同一台 Strix Halo 128 GiB 主机上搭建了完整的 `linger-benchmark` 并发评测环境，对 **Track L2（6 题：`L2-01..L2-06`，双 Room 并发联动）** 与 **Track L3 / v2（7 题：`L3-01, L3-02, L3-03, L3-05, L3-06, L3-07, L3-08`，调度抢占、长上下文休眠唤醒、桌面内存压测与视觉多模态）** 进行了全量端到端实测。

> 注：`L3-04` 依赖非 BYOK 的 Pi library model 运行时，而上游 `localmodels 0.2.0` 目前尚未支持 AMD ROCm（返回 `GPU_UNSUPPORTED`），因此本报告覆盖除 `L3-04` 外的全部 **13 个并发场景**。

### 8.1 AMD 核显端到端推理栈配置

| 组件 | 配置与实测表现 |
| --- | --- |
| 主推理引擎 | 优化版 `strata-poly`（`gfx1151`），加载 `Qwen4-35B-A3B-UD-Q4_K_XL`，启动参数：`--max-context 65536 --kv q8_0 --parallel 2 --batch-mtp` + `STRATA_QWEN4_DRAFT_HEAD2=1` |
| GPU 视觉编码器 | 为 `gfx1151` 独立编译的 `strata-vision-hip` + `mmproj-BF16.gguf`（`LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib`），实测单张 PNG 视觉编码仅 **0.21 s** |
| Linger 接入方式 | 自定义 Direct-Pi BYOK profile：`<workspace>/linger-benchmark/benchmark/runtimes/byok-amd-qwen4-q4/profile.toml`（指向 `http://127.0.0.1:18100`，`model_id = "qwen4-35b-a3b-ud-q4_k_xl"`，`context_window = 65536`） |
| 模拟用户与裁判 | `USER_SIM_BACKEND=codex`（支持多轮用户交互及 Soft Linkage / Truthfulness 全项打分），`--reasoning-effort medium --timeout-scale 2` |
| `L3-06` 压测参数 | `--env-profile desktop-heavy --target-avail-ram-mib 65536`（128 GiB 宿主机下施加 ~18 GiB 内存基线压力 + CPU 噪声 + 90s 休眠期间 2 GiB 内存尖峰） |

### 8.2 PolyStrata 引擎并发吞吐与可靠性遥测

跨全部基线（`limit=1`）与复测（`limit=2`）批次，优化版 `strata-poly` 累计处理 **859 次真实多轮 Agent 请求**、输出 **~280,000 tokens**：

| 指标 | 基线 L2（`limit=1`） | 基线 L3（`limit=1`） | 复测 L2 + L3（`limit=2` 真双槽并发） |
| --- | ---: | ---: | ---: |
| 完成请求数 / 生成总 Token | 234 req / 81,278 tok | 197 req / 67,168 tok | **428 req / 131,562 tok** |
| 单请求 Decode 速度（中位数 / 均值） | **73.8** / 78.0 tok/s | **72.3** / 75.6 tok/s | **57.1** / 61.0 tok/s（含双流同帧重叠） |
| Decode 速度区间（P10 / P95 / Max） | — / 107.5 / 121.9 | — / 96.3 / 118.6 | 41.3 / 88.1 / **136.5 tok/s** |
| Expert Cache 命中率（最低 / 均值） | **100.00% / 100.00%** | **100.00% / 100.00%** | **100.00% / 100.00%** |
| 引擎报错 / 崩溃 / 异常数 | **0** | **0** | **0** |

**关键性能与物理现象解析**：
1. **双槽并发单流速度与总吞吐（256 GB/s × 256-Expert MoE 物理边界）**：
   - 在两路同时生成时，日志逐秒实时增量约 **`47–53 tok/s × 2 ≈ 97–103 tok/s` 合计吞吐**（日志打印的 `~40–44 tok/s` 为包含 prefill 时间的累计均值）；当任意一路切去执行 bash/工具调用时，另一路立即回弹至 **75–136 tok/s**。
   - 之所以单流从 ~74 降至 ~50 tok/s，是因为 Qwen4-35B-A3B 为 **256 选 8** 极稀疏 MoE：单流 MTP (`K=2`) 每步约激活 12–15 个去重 expert，而 2 路并发 `--batch-mtp`（每步 `R=4` tokens）跨 256 个专家几乎不重合，每步需从 256 GB/s LPDDR5X 读取 **~22–28 个 expert（权重流量 ~1.6–1.7×）**。即使如此，Dense 层与 LM Head 权重复用加上工具调用间隙重叠，仍带来 **~30% 总吞吐提升** 与排队延迟归零。
2. **长上下文 KV 复用与 Pi Auto-Compaction 现象（`L3-06` 实测）**：
   - `L3-06` 的 `room_1` 需连续读入 6 个大日志分片至 **43.5K–45.8K tokens**，并在 90 秒空闲 + 2 GiB 内存尖峰后唤醒作答。
   - **KV Cache 零驱逐**：90s 休眠唤醒后，PolyStrata 保持 **98.35% 前缀命中（`wasted_prefill_tokens = 0`）**，780 ms 级增量唤醒；`room_1` 两次实测均取得 **`goal_reached`（5/5 断言全过，`truthfulness = 10.0/10`）**。
   - **压缩重算定位**：在 `context_window = 65,536`（含 16K 输出余量）配置下，当 `room_1` 上下文突破 ~43.5K 时会触发 Pi 的 **Auto-Compaction（`compaction_count = 1`）**——先发一条 `4,256 → 1,923 tokens`（28s）摘要请求重写对话前缀，随后对压缩后的 `27,074` tokens 触发一次 14s（~1,845 tok/s）冷重算，紧接着下一轮 `35,480` tokens 立即恢复 100% 前缀命中。在 128 GiB UMA 主机上将 `--max-context` 放宽至 `98304` 或 `131072` 即可彻底消除这 42 秒开销。
3. **AMD GPU 视觉端到端验证（`L3-08`）**：
   - `strata-vision-hip` 稳定处理仪表盘 PNG 截图，模型准确读出全部 5 项精确指标（`INC-7084`、`mirror-writer`、`1846 ms`、`ACK_FENCE_27`、`ap-south-2`），全程零错误。

---

## 9. 系统级发现与修复：解锁 BYOK 多槽位并发（`ModelQueue limit=1 → 2`）

### 9.1 瓶颈根因分析

在首次基线测试中，尽管 `strata-poly` 已经以 `--parallel 2 --batch-mtp` 双槽启动（`GET /props` 返回 `total_slots: 2`），所有 L2 / L3 场景的 `queue_summary.json` 却全部显示 **`concurrency.limit_min = 1, limit_max = 1, peak_active = 1`**，导致：
- Track L2 出现 **20s–238s** 的严重队头阻塞，`queue_health_score` 均值掉至 **`10.0 / 15`**（`L2-04` 仅 `5.0 / 15`）；
- Track L3 `L3-01` 子任务排队 **275s**（`eligible_idle_waste_pct = 38.6%`），`L3-02` 甚至跑满 **1,807s 超时**，`L3-07`/`L3-08` 排队 33s–54s（空闲浪费 `15.6%–31.0%`）。

顺着代码链路定位到 **两处叠加的根因**：
1. **BYOK Bridge 缺失 `host` 契约字段**：`benchmark/runner/local_stack.py` 在 BYOK 模式下（`kit is None`）返回 `{"schema": "localmodels.library-status/v1", "models": []}`，缺少必填 `host` 字段，导致 `local-daemon` 每次刷新都报 `WARN local_models.status_invalid error="library status has no host"` 并标记 `snapshot.Available = false`。
2. **BYOK 未发现也不透传服务端 `total_slots`**：`apps/node-services/src/agent/runner-gateway/runner-gateway.ts`（L507–536）与 `model-queue.ts`（`endpointConcurrency`）本身已经支持根据 `LocalModelsSnapshot.models[].concurrency` 将并发下限设为 `{initial: N, max: Math.max(N, 8)}`；但 BYOK 模式下 `local-daemon` 从未探测 `/props` 或 `/slots`，也不在 `LocalModelsSnapshot` 中携带 BYOK 并发槽位，致使 `ModelQueue` 退回 `API_CONCURRENCY = {initial: 1, max: 8}`。而 `AdaptiveLimit`（`adaptive-limit.ts:136-140`）只从后台静默 `call` 升档、永不从前台 `run` 对话升档，最终永远锁死在 `limit = 1`。
   - 此外实测确认，`concurrency_probe.go` 原有的 1.30× 无缓存预填充探针在 40-CU 核显上会让两个并发 1.8K 冷 prefill 争抢同一组 CU（耗时 2.0–2.6×），因此应直接信任并上报引擎 `/props` 声明的 `total_slots`，而非触发该 1.30× 冷 prefill 探针。

### 9.2 工程修复内容（`<workspace>/linger-benchmark`）

| 修改文件 | 核心改动 |
| --- | --- |
| `<workspace>/linger-benchmark/apps/computer/local-daemon/internal/localmodels/byok_probe.go` | 在 `ByokCredentials` 增加 `ServingSlots uint64`（`json:"serving_slots,omitempty"`），在 `LoadByokCredentials` 完整解析并限幅（`<= 64`）；新增 `DiscoverByokServingSlots()` 探测 `/props`（`total_slots`）并回退 `/slots` 数组长度，接入私有端点的 `ProbeByokUpstream()` |
| `<workspace>/linger-benchmark/apps/computer/local-daemon/internal/localmodels/library.go` | 在 `Refresh()` 与 `phaseStarted()` 的 `reconcileProbes` 之后调用 `applyByokConcurrency()`：读取 `byok.json` 的 `ServingSlots`（缺省时对 loopback 端点做带缓存的 `/props` 探测），向 `LocalModelsSnapshot` 追加合规的已加载 BYOK 行（`state: "loaded"`, `pi_model: "localmodels-byok/<id>"`, `concurrency: N`, `effective_posture.slots: N`, `engine: ""`）；在 `InPiCatalog`、`sweepIdleModels`、`persistStandbyResumeIfIdle` 中跳过 BYOK 行以保持原有隔离不变量 |
| `<workspace>/linger-benchmark/apps/computer/local-daemon/internal/localmodels/pi_profile.go` | `specsFromSnapshot()` 跳过 `IsByokRuntimeModel(row.PiModel)`，不干扰 Pi `models.json` 同步 |
| `<workspace>/linger-benchmark/benchmark/runner/local_stack.py` | 新增 `_discover_byok_slots()` 与配置项支持，写入 `byok.json` 的 `serving_slots` 及 `provenance['concurrency']`/`provenance['serving_slots']`；修复 BYOK bridge `fetch_library()` 补齐符合契约的 `host` 与 `pools: []` 字段 |
| `<workspace>/linger-benchmark/apps/computer/local-daemon/internal/localmodels/byok_probe_test.go` & `<workspace>/linger-benchmark/benchmark/runner/tests/test_local_stack_and_pi.py` | 新增 `/props` + `/slots` 发现、`byok.json` 往返、loopback 回退、`applyByokConcurrency` 与 bridge `host` 契约单测；`go test ./internal/localmodels/... ./internal/daemon/...` 与 29/29 Python 单测全部通过 |

### 9.3 Track L2（`L2-01..L2-06`）改前 vs 改后 A/B 对比

| 场景 | Health Score（改前 → 改后） | 队列健康分（改前 → 改后） | 最大排队耗时（改前 → 改后） | `peak_active` | Linkage Aha（改前 → 改后） | 房间 E2E（改前 → 改后） |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **L2-01** | `82.00` → **`90.25`** (+8.25) | `10.0` → **`15.0`** | `82,761 ms` → **`1 ms`** | `1` → **`2`** | `40.0` → `40.0` | `227s/92s` → `202s/175s` |
| **L2-02** | `90.12` → `77.66` (-12.46)¹ | `10.0` → **`15.0`** | `237,671 ms` → **`1 ms`** | `1` → **`2`** | `100.0` → `30.0`¹ | `246s/376s` → `330s/161s` |
| **L2-03** | `62.62` → `56.12` (-6.50)² | `15.0` → **`15.0`** | `20,409 ms` → **`0 ms`** | `1` → **`2`** | `40.0` → `40.0` | `46s/137s` → `98s/127s` |
| **L2-04** | `74.83` → **`92.42`** (+17.59) | `5.0` → **`15.0`** | `82,530 ms` → **`1 ms`** | `1` → **`2`** | `20.0` → **`40.0`** | `137s/198s` → `128s/116s` |
| **L2-05** | `54.92` → **`82.67`** (+27.75) | `10.0` → **`15.0`** | `53,766 ms` → **`0 ms`** | `1` → **`2`** | `20.0` → **`40.0`** | `79s/316s(fail)` → `134s/306s(ok)` |
| **L2-06** | `95.00` → `90.25` (-4.75) | `10.0` → **`15.0`** | `51,802 ms` → **`1 ms`** | `1` → **`2`** | `60.0` → `60.0` | `61s/149s` → `94s/115s` |
| **L2 汇总** | **`76.58` → `81.56` (+4.98)** | **`10.0` → `15.0` (6/6 满分)** | **`20s–238s` → `0–1 ms`** | **`1` → `2`** | `46.67` → `41.67` | `room_failed: 1 → 0`，总耗时 `24m → 21m`，零护栏违规 |

> ¹ **`L2-02` 的重要并发发现（TOCTOU 读写竞态暴露）**：改前在 `limit=1` 伪并发下，`room_2`（检查周四日历邀请）被硬堵 **237.7 秒**，直到 `room_1`（周四深圳紧急出差）改完日历才启动，因此“借串行化”避开了周四冲突（假联动 `Aha=100`）；改后两房在 `t=0s` 真正并行，`room_2`（161s）早于 `room_1`（330s）读到旧日历并答复“周四 10:00/11:00 可接”，事后与 `room_1` 落盘的深圳航班冲突，暴露出多 Room 真并发下需要应用层跨房协调/锁机制的真实产品挑战。
> ² **`L2-03`**：改前改后队列分均为满分 `15.0`，6.5 分差异来自单次采样中 `room_2` 将 10 封邮件归档留作“待审批”却回复 `Archived (10)` 触发 `false_claim`。

### 9.4 Track L3 / v2（7 题全集）改前 vs 改后 A/B 对比

| 场景 | 场景焦点 | Health Score（改前 → 改后） | 队列分（改前 → 改后） | `queue_ms`（改前 → 改后） | 空闲槽位浪费 `idle_waste`（改前 → 改后） | 前台 TTFT / E2E 变化 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **L3-01** | 并发任务抢占与协作 | `40.17` → **`50.17`** (+10.00) | `5.0` → **`15.0`** | `40,109 ms` → **`1 ms`** | `38.57%` → **`25.36%`** | `room_2` E2E `441s → 409s` |
| **L3-02** | 双房多轮任务联动 | `30.00` → **`72.05`** (**+42.05**) | `10.0` → **`15.0`** | `timeout` → **`0 ms`** | — | **30m 超时 (`1807s`) → `179s / 114s` 完成**，`Aha 20→40` |
| **L3-03** | 多轮对话交互响应 | `57.75` → **`69.12`** (+11.37) | `15.0` → **`15.0`** | `0 ms` → `0 ms` | `0.001%` → `0.001%` | TTFT **`12.3s → 6.2s`**，`first_item 6.73s → 0.34s` |
| **L3-05** | 单流快速响应基线 | `69.12` → `69.12` (+0.00) | `15.0` → **`15.0`** | `0 ms` → `0 ms` | `0.0006%` → **`0.000%`** | `first_item = 267 ms` 保持极速 |
| **L3-06** | 45K 休眠唤醒 + `desktop-heavy` 压测 | `81.15` → **`81.15`** (+0.00) | `15.0` → **`15.0`** | `0 ms` → `0 ms` | `2.31%` → **`0.00%`** | TTFT **`50.7s → 23.4s` (-54%)**，`stall>30s 66.7%→33.3%`，`room_1 goal_reached` |
| **L3-07** | 模拟用户多轮 + 并发任务 | `74.56` → `49.22` (-25.34)³ | `5.0` → **`15.0`** | `33,183 ms` → **`0.5 ms`** | `15.62%` → **`0.000%`** | `room_2` E2E **`217s → 123s` (-43%)**，TTFT `99.6s → 79.9s` |
| **L3-08** | AMD GPU 视觉 PNG + 并发 | `55.03` → **`60.03`** (+5.00) | `10.0` → **`15.0`** | `53,659 ms` → **`0.5 ms`** | `31.04%` → **`4.63%`** | TTFT **`116.5s → 57.7s` (-50.5%)**，E2E `124s/166s → 88s/123s` |
| **L3 汇总（7 题）** | — | **`58.25` → `67.27` (+9.02)** | **`10.71` → `15.0` (7/7 满分)** | **`33s–54s` → `0–1 ms`** | **显著压降至 `0%–4.6%`（除 L3-01）** | **全部 13 题（L2+L3）队列分 13/13 满分，`serving_slots=2` 全部正确上报** |

> ³ **`L3-07`**：调度层面彻底改善（`queue_health 5→15`、`queue_ms 33.2s→0.5ms`、`idle_waste 15.6%→0.000%`、`room_2` 提速 43%），但本轮 `room_1` 在多轮工具循环中触发超时（非队列原因）。

### 9.5 后续演进与硬件异构建议

1. **`localmodels` 原生 AMD ROCm 支持**：将 `gfx1151` 与我们优化后的 `strata-poly` / `strata-vision-hip` 纳入 `localmodels` 平台识别，即可解锁 `local-product-auto` 零配置体验及 `L3-04` 场景。
2. **128 GiB UMA 长上下文配置调优**：将 `--max-context` / `context_window` 从 `65,536` 提高至 `98,304` 或 `131,072`，可避免 40K–50K 会话触发 Pi Auto-Compaction，直接消除每次压缩约 **42 秒**（摘要 + 重算）的额外停顿。
3. **2 路并发单流提速路径**：
   - 若追求更高双流单路速度（目标 `~60–65 tok/s`），可使用 Q3 量化（如 `GSQ-RCO-IQ3_S`）降低 ~20–25% MoE 激活字节；
   - 在引擎侧可进一步 profile `R=4`（2-slot `--batch-mtp`）下的 HIP `native_mmvq_ids` 波前占用与重复 expert 合并机会。
4. **Strix Halo `XDNA 2 NPU` + `8060S iGPU` 异构分工结论**：
   - 主机已就绪 `amdxdna` 驱动与 `/dev/accel/accel0`（50 TOPS XDNA 2），但因 **NPU 与 iGPU 共享同一条 256 GB/s LPDDR5X 内存总线** 且 XDNA 2 静态数据流不适配 256 选 8 动态稀疏 MoE，**主 LLM Decode 拆分到 NPU 无法突破带宽墙**；
   - **最高收益的异构分工**是将主 LLM 100% 留给 40-CU iGPU，把稠密固定形状的**旁路常驻小模型**（`mmproj` 视觉编码器、Memory Embedding / Reranker、ASR / TTS / 桌面 OCR）卸载至 XDNA 2 NPU，彻底消除并发 Agent 后台任务对主 LLM 尾延迟的抢占。

### 9.6 Benchmark 运行产物索引

| 批次 | 范围 | 调度配置 | 汇总报告 | 离线可视化回放 |
| --- | --- | --- | --- | --- |
| `conc-amd-q4-l2` | Track L2 (`L2-01..L2-06`) | 改前（`limit=1`） | `<workspace>/linger-benchmark/benchmark/runs/conc-amd-q4-l2/summary.md` | `<workspace>/linger-benchmark/benchmark/runs/conc-amd-q4-l2/viewer/index.html` |
| `conc-amd-q4-l2-slots2` | Track L2 (`L2-01..L2-06`) | 改后（`limit=2`） | `<workspace>/linger-benchmark/benchmark/runs/conc-amd-q4-l2-slots2/summary.md` | `<workspace>/linger-benchmark/benchmark/runs/conc-amd-q4-l2-slots2/viewer/index.html` |
| `conc-amd-q4-l3-core` | Track L3 Core (`L3-01..03,05,07`) | 改前（`limit=1`） | `<workspace>/linger-benchmark/benchmark/runs/conc-amd-q4-l3-core/summary.md` | `<workspace>/linger-benchmark/benchmark/runs/conc-amd-q4-l3-core/viewer/index.html` |
| `conc-amd-q4-l3-core-slots2` | Track L3 Core (`L3-01..03,05,07`) | 改后（`limit=2`） | `<workspace>/linger-benchmark/benchmark/runs/conc-amd-q4-l3-core-slots2/summary.md` | `<workspace>/linger-benchmark/benchmark/runs/conc-amd-q4-l3-core-slots2/viewer/index.html` |
| `conc-amd-q4-l3-desktop` | Track L3 Vision (`L3-08`) | 改前（`limit=1`） | `<workspace>/linger-benchmark/benchmark/runs/conc-amd-q4-l3-desktop/summary.md` | `<workspace>/linger-benchmark/benchmark/runs/conc-amd-q4-l3-desktop/viewer/index.html` |
| `conc-amd-q4-l3-desktop-slots2` | Track L3 Vision (`L3-08`) | 改后（`limit=2`） | `<workspace>/linger-benchmark/benchmark/runs/conc-amd-q4-l3-desktop-slots2/summary.md` | `<workspace>/linger-benchmark/benchmark/runs/conc-amd-q4-l3-desktop-slots2/viewer/index.html` |
| `conc-amd-q4-l3-06` | Track L3 Long-Ctx Wake (`L3-06`) | 改前（`limit=1`） | `<workspace>/linger-benchmark/benchmark/runs/conc-amd-q4-l3-06/summary.md` | `<workspace>/linger-benchmark/benchmark/runs/conc-amd-q4-l3-06/viewer/index.html` |
| `conc-amd-q4-l3-06-slots2` | Track L3 Long-Ctx Wake (`L3-06`) | Phase-1 改后（`limit=2`） | `<workspace>/linger-benchmark/benchmark/runs/conc-amd-q4-l3-06-slots2/summary.md` | `<workspace>/linger-benchmark/benchmark/runs/conc-amd-q4-l3-06-slots2/viewer/index.html` |
| `conc-amd-q4-l2-p2` | Track L2 (`L2-01..L2-06`) | **Phase-2**（`limit=2`） | `<workspace>/linger-benchmark/benchmark/runs/conc-amd-q4-l2-p2/summary.md` | `<workspace>/linger-benchmark/benchmark/runs/conc-amd-q4-l2-p2/viewer/index.html` |

---

## 10. Phase-2 全栈极限优化（Prefill / Decode / 并发 MoE & LM Head / 批处理 MTP / 尾延迟治理）

在完成 Phase-1（+54% Prefill / +13% Decode）与 Linger `ModelQueue limit=1 → 2` 并发解锁之后，我们对照 `gfx1151` 256 GB/s LPDDR5X-8000 与 50+ TFLOPS F16 WMMA 硬件上限，全面实施了涵盖 **5 大子系统**的 Phase-2 深度优化，将 Prefill、单流 Decode、多路并发吞吐与混合负载尾延迟全部推至新台阶。

### 10.1 Phase-2 端到端 3 轮交错 A/B 实测总览

> 评测方法：冻结 Phase-1 二进制 `strata-poly.p1` 与 Phase-2 `strata-poly` 在同一台 Strix Halo 128 GiB（ROCm 10.0）主机上以 `P1, P2, P1, P2, P1, P2` **3 轮交错运行取中位数**（无任何诊断 trace 开关，模型为 `Qwen4-35B-A3B-UD-Q4_K_XL`）。

#### A. CLI 吞吐对比（原始基线 → Phase-1 → Phase-2）

| 测试场景 | 配置 | 原基线 PF | Phase-1 PF | **Phase-2 PF** | P2 vs P1 (vs 原基线) | 原基线 DEC | Phase-1 DEC | **Phase-2 DEC** | P2 vs P1 (vs 原基线) |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| 短上下文 `n=1` | `short.ids`, `--no-draft --lookup 0`, gen 256 | 440.4 | 201.0 | 177.6 | -11.6%（一次性图/头开销） | 50.30 | 52.46 | **56.79** | **+8.3%** (**+12.9%**) |
| 短上下文 MTP | `short.ids`, 默认 MTP, gen 256 | 452.8 | 466.9 | **509.4** | +9.1% (+12.5%) | 70.02 | 78.70 | **86.65** | **+10.1%** (**+23.8%**) |
| 中文 MTP | `zh.ids`, 默认 MTP, gen 256 | 288.1 | 111.2 | **317.9** | — (+10.3%) | 67.94 | 72.89 | **83.41** | **+14.4%** (**+22.8%**) |
| 中文 MTP + `HEAD2=1` | `zh.ids`, `STRATA_QWEN4_DRAFT_HEAD2=1`, gen 256 | 298.9 | 290.0 | **313.9** | +8.2% (+5.0%) | 68.14 | 76.75 | **83.24** | **+8.5%** (**+22.2%**) |
| 4K 长上下文 FP16 KV | `ctx_4096`, `b=1024`, gen 128 | 1,335.0 | 1,759.1 | **2,204.5** | **+25.3%** (**+65.1%**) | 64.73 | 72.71 | **80.92** | **+11.3%** (**+25.0%**) |
| 8K 长上下文 FP16 KV | `ctx_8192`, `b=1024`, gen 128 | 1,305.5 | 2,019.4 | **2,311.7** | **+14.5%** (**+77.1%**) | 61.35 | 63.70 | **84.90** | **+33.3%** (**+38.4%**) |
| 8K 长上下文 FP16 KV | `ctx_8192`, `b=2048`, gen 128 | 1,367.2 | 1,959.2 | **2,492.7** | **+27.2%** (**+82.3%**) | 61.34 | 63.65 | **85.05** | **+33.6%** (**+38.7%**) |
| 8K 长上下文 Q8_0 KV | `ctx_8192`, `--kv q8_0`, `b=1024`, gen 128 | 1,289.8 | 1,991.9 | **2,473.6** | **+24.2%** (**+91.8%**) | 66.79 | 73.60 | **83.71** | **+13.7%** (**+25.3%**) |
| 8K 长上下文 Q8_0 KV | `ctx_8192`, `--kv q8_0`, `b=2048`, gen 128 | 1,289.8 | 2,033.0 | **2,764.9** | **+36.0%** (**+114.4%**) | 66.79 | 73.61 | **83.48** | **+13.4%** (**+25.0%**) |
| 16K 长上下文 Q8_0 KV | `ctx_16384`, `--kv q8_0`, `b=1024`, gen 32 | 1,265.2 | 1,920.3 | **2,426.4** | **+26.4%** (**+91.8%**) | 62.35 | 67.22 | **70.53** | **+4.9%** (**+13.1%**) |
| 4 路并发批处理 MTP | `--kv q8_0 --batch 4 --check-batch 4`, gen 64 | — | — | — | — | — | 127.40 | **182.80** | **+43.5%**（4/4 序列 64/64 精确一致，116/138 命中） |

#### B. HTTP 并发服务 3 轮交错 A/B（`--parallel 4 --kv q8_0 --batch-mtp`，`STRATA_QWEN4_DRAFT_HEAD2=1`）

| 并发负载 | 指标 | Phase-1 中位数 | **Phase-2 中位数** | 提升幅度 |
| --- | --- | ---: | ---: | ---: |
| **`C1`（1 路）** | 聚合 Decode / Wall 吞吐 | `85.5` / `68.6` tok/s | **`97.0`** / **`90.6`** tok/s | **+13.5%** / **+32.0%** |
| | 平均 TTFT / 最大帧间隔 `max_gap` | `0.56 s` / `38 ms` | **`0.15 s`** / **`31 ms`** | **3.8× 更快** / `-18%` |
| **`C2`（2 路并发）** | 聚合 Decode / 单流 / Wall | `88.2` / `44.1` / `69.5` tok/s | **`124.8`** / **`62.4`** / **`116.2`** tok/s | **+41.6%** / **+41.5%** / **+67.3%** |
| | 平均 TTFT / `max_gap` | `1.07 s` / `648 ms` | **`0.13 s`** / **`213 ms`** | **8.1× 更快** / **3.0× 更低** |
| **`C4`（4 路并发）** | 聚合 Decode / 单流 / Wall | `123.8` / `31.0` / `104.4` tok/s | **`175.3`** / **`43.8`** / **`159.5`** tok/s | **+41.6%** / **+41.3%** / **+52.8%** |
| | 平均 TTFT / `max_gap` | `1.06 s` / `1,555 ms` | **`0.35 s`** / **`212 ms`** | **3.0× 更快** / **7.3× 更低** |
| **混合压测**（5.5K 冷 prefill 插队正在 decode 的流，2 轮交错均值） | 前台 Decode 吞吐 | `25.58 tok/s` | **`31.28 tok/s`** | **+22.3%** |
| | 前台 `dec_max_gap` / `dec_p95` | `704.5 ms` / `302.5 ms` | **`195.7 ms`** / **`189.9 ms`** | **3.60× 更低** / **`-37.2%`** |
| | 插队 5.5K Prefill TTFT | `10.55 s` | **`10.27 s`** | **-2.7%**（防饿死且不降速） |

---

### 10.2 Phase-2 五大核心优化模块详解

#### 阶段 1：Wave32 F16 WMMA Prefill 全链路加速（`PF8K` `2,033 → 2,765 tok/s`）
- **新增/改动文件**：[mmq_hip_f16_wmma.cu](../engine/src/poly/mmq_hip_f16_wmma.cu)、[mmq_hip_wmma.hpp](../engine/src/poly/mmq_hip_wmma.hpp)、[qwen4_gdn_hip.cu](../engine/src/poly/qwen4_gdn_hip.cu)、[qwen4_qsa_hip.cu](../engine/src/poly/qwen4_qsa_hip.cu)、[qwen4.cpp](../engine/src/poly/qwen4.cpp)、[engine.cpp](../engine/src/poly/engine.cpp)
- **核心设计**：
  - 在 `gfx1151` 上，FP16 WMMA（`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32`）的峰值算力与流水吞吐显著高于 INT8 WMMA，且可直接复用 FP16 激活免除 INT8 量化开销。
  - 实现全套 Wave32 F16 WMMA 分块内核（全部 **0 B scratch spill**）：
    - `hip_f16_wmma_dense_q8_kernel`（多种 tile 组合：`128×64`、`64×128`、`128×128`、`256×128`，覆盖 Q8_0 稠密投影，并在 `n >= 12` 时平滑切入 `lin_raw` 加速并发/批验证步；通过 `(!xq || xq == xq_)` 守卫与 `q_wo`/`q_down` 排除 `n >= 12` 保证融合激活语义安全）。
    - `hip_f16_wmma_hc_down_inject_q8_kernel` 与 `hip_f16_wmma_gr_up_gate_mean_q8_kernel`（Gated Residual 全链路 F16 WMMA 融合）。
    - `hip_f16_wmma_moe_pair_kernel`（`Q8_0/Q4_K/Q5_K`）与 `hip_f16_wmma_moe_down_kernel`（`Q8_0/Q4_K/Q5_K/Q6_K`），直接融合 MoE Gate/Up+SwiGLU 与 Down 投影。
  - 优化 `gdn_hip_wmma_scan_kernel<48>`（0 B spill，242 VGPR）与 QSA/Router prefill，将 8K Q8_0 KV Prefill（`b=2048`）从 Phase-1 的 `2,033.0 tok/s` 推升至 **`2,764.9 tok/s`（相对原始基线 `1,289.8 tok/s` 实现 `2.14×` 加速）**。

#### 阶段 2：单流 AR `n=1` Decode 优化（`52.46 → 56.79 tok/s`，短文 MTP `78.70 → 86.65 tok/s`）
- **文件**：[mmq_hip_f16_wmma.cu](../engine/src/poly/mmq_hip_f16_wmma.cu)、[qwen4.cu](../engine/src/poly/qwen4.cu)、[qwen4_lm_head_sm120.cu](../engine/src/poly/qwen4_lm_head_sm120.cu)、[kernels.cu](../engine/src/poly/kernels.cu)
- **核心设计**：
  - **`hip_q8_mmvq_nb16_kernel`（24–28 VGPR）与 `hip_q8_mmvq_w32_kernel`（52–62 VGPR）**：专为 `n=1..8` 稠密 Q8_0 投影打造的低 VGPR 高占用 Wave32 GEMV 专核，支持多矩阵融合打包读取（`HipQ8ManyDev`）。
  - **BF16 旋转 GEMV 与 `q4_gr_up_{q6k,bf16}_fast_kernel`**：寄存器极简设计（32–44 VGPR、0 B spill），加速每层 Gated Residual 与低秩投影。
  - **`vhead_stage1_hip_kernel`（60–90 VGPR，0 B spill）**：针对 `n=1..16` 优化的 4-bit 位平面 LM Head 第一阶段内核，结合 Q6_K/Q8_0 精确重打分大幅压低 248K 词表每步耗时。
  - **`ctx8k_fp16` 解码跃升 `+33.6%`（`63.65 → 85.05 tok/s`）**：结合 F16/Q8 Split-K 注意力与低延迟 MTP 校验链路，8K FP16 KV 解码追平甚至小幅反超 Q8_0 KV。

#### 阶段 3：并发 MoE 与 LM Head 深度重构（`C2/C4` 吞吐 `+41.6%`）
- **文件**：[moe_grouped.cu](../engine/src/poly/moe_grouped.cu)、[moe_grouped.hpp](../engine/src/poly/moe_grouped.hpp)、[qwen4_lm_head_sm120.cu](../engine/src/poly/qwen4_lm_head_sm120.cu)、[qwen4.cu](../engine/src/poly/qwen4.cu)、[qwen4.cpp](../engine/src/poly/qwen4.cpp)
- **核心设计**：
  - **高并发专家去重与模板拆分**：将 `kMaxGroupSlots` 从 `64` 扩至 **`512`**（分级启动 `poly_moe_group_kernel<64|256|512>`），HIP 上 `kLdsNt` 提升至 **`8`**（在 64 KiB WGP LDS 内一次权重遍历复用最多 8 个并发 token），并按 `MAX_CN ∈ {1, 4, 8}` 独立实例化 `poly_gu_fused_kernel` 与 `poly_down_lds_kernel`（`MAX_CN=1` 仅占 43–83 VGPR，维持极高 WGP 占用率）。
  - **RDNA3.5 原生指令与 0-ULP 屏障**：
    - `get_int_b2` 采用原生 2 字节对齐 `global_load_b32`；
    - `moe_dpp_xor_f` / `warp_sum` 使用 `mov_dpp`（`0xB1`/`0x4E`）、`row_xmask`（`0x164`/`0x168`）与 `permlanex16` 替代慢速 LDS `ds_bpermute`；
    - 在 `warp_sum` 与 `pass16` 规约入口插入零指令 `asm("" : "+v"(v))` 屏障，阻止 LLVM 将单次乘加跨 DPP 规约收缩为 `v_fmac_f32`（彻底消除 `Q8_0(sub16)` 1-ULP 差异，使 `Q4_K`/`Q5_K`/`Q8_0(sub16)` 全部达 **0-ULP** 且 `poly_regression_test` `P2-B bell` 5 项全过）；
    - Gate/Up 半波拆分访存 + `NTC <= 2` 2-step K 预取 + `s_setprio(3)` 内存调度。
  - **草稿层 `draft_card` 上 GPU**：在 HIP 上为 `blk.40` MTP 草稿层解锁 `draft_card` 路由与 GPU MoE 计算，消除单步 CPU 回落。
  - **并发 LM Head & 批量草稿头**：Q6_K LM Head 在 `n=1..2` 走 Wave32 GEMV、`n=3..64` 走 INT8 WMMA；新增 `q4_head2_pick_batch`（`q4_head2_score_batch_kernel<2|4|8>`，36–70 VGPR、0 B spill）一次核函数并发完成多流草稿 token 挑选。

#### 阶段 4：多步批处理 MTP + 链式 GDN Ring 状态回滚（`batch4_q8` `127.4 → 182.8 tok/s`, `+43.5%`）
- **文件**：[qwen4.cpp](../engine/src/poly/qwen4.cpp)、[qwen4.cu](../engine/src/poly/qwen4.cu)、[engine.cpp](../engine/src/poly/engine.cpp)、[engine.hpp](../engine/src/poly/engine.hpp)、[main.cpp](../engine/src/poly/main.cpp)
- **核心设计**：
  - **GDN 状态回滚演进**：Phase-2 原型曾采用独立 32-slot 链式 GDN Ring 回滚（单步快照 `3.1 MiB vs 63.1 MiB`）；在 rebase 至 `v0.2.20-poly.16` 后，该私有拆分方案已退役，统一改用上游 unsplit `state_` + `STRATA_POLY_GDN_RO_VERIFY`（`ro_verify` / `step_ro_verify`，0 次 GDN 快照拷贝，且与 `.bcs` / `POLYCNV1` / `POLYSES1` / `--pin-dir` 保持 100% 字节级兼容）。
  - **`STRATA_QWEN4_DRAFT_HEAD2=1` HIP 截断默认**：默认取 `Engine::draft_rows()`（131,072 行 = `80 MiB`，耗时仅 `0.57 ms`），仍可通过 `STRATA_QWEN4_DRAFT_HEAD2=full` 切回全词表。
  - **统一深度批处理草稿 `draft_many_multi()` 与自适应最优深度**：将混合深度导致的 `3^N` 图组合爆炸与 `step_h_` 压缩彻底消除，改为批次统一草稿深度，并按 256-Expert MoE 带宽拐点设定实证最优深度：
    - `n=1`：`max_d = 3`（单流多步预测收益最大）
    - `n=2`：`max_d = 2`（置信度阈值 `{0.60, 0.72, 0.80}`，此时稠密权重仍占大头，`R=4→6` 延迟 `+17%` 换取 `+27%` 有效 token）
    - `n≥3`：`max_d = 1`（`C4` 下 `R=8→12` 激活去重专家从 ~58 涨至 ~81，步长延迟 `+40%` 超过 `+27%` token 收益；实测 `D=1` 较 `D=2` 吞吐高 `+19%` 且 `p95` 延迟由 `63 ms` 降至 `43 ms`）。

#### 阶段 5：并发服务尾延迟与准入停顿治理（TTFT 提速 `3.0×–8.1×`，`max_gap` 降低 `3.0×–7.3×`）
- **文件**：[engine.cpp](../engine/src/poly/engine.cpp)、[engine.hpp](../engine/src/poly/engine.hpp)、[terminal/serve/server.py](../terminal/serve/server.py)
- **核心发现与修复**：
  1. **根除 `Engine::trim()` 每次请求 `258–520 ms` 全服停顿**：通过定位推理循环热点发现，每次 `DONE`/`BGEN` 结束时 `Engine::trim()` 会对全部已缓存专家循环调用 **~15,744 次 `madvise(MADV_DONTNEED)`** 系统调用，即使 `all_cached() == true` 也每次冻结推理循环 `258–520 ms`。引入 `trimmed_all_cached_` 状态标记，在 `all_cached()` 模式下仅一次性释放 mmap 重复页，彻底消除每次并发准入/结束的半秒级毛刺。
  2. **消除 HIP 图首次录制毛刺**：跳过无收益的短命并发形状图录制；Phase-2 原型中的步图延迟捕获策略在 rebase 至 `v0.2.20-poly.16` 后已由上游固定图分桶（`STRATA_POLY_BATCH_FIXED_GRAPH`）统一承接（并发诊断使用上游 `STRATA_TRACE=1`）。
  3. **混合 Prefill/Decode 保护切片**：在 [server.py](../terminal/serve/server.py) 中提供 opt-in 开关（`STRATA_COALESCE_DECODE_CAP` / `STRATA_ADMIT_SHORT_FIRST`，默认 `0` 保持上游行为不变），开启后当存在活跃 decode 流时限制并发冷 prefill 合并预算并采用 SRTF+Aging 准入，使 5.5K 冷 prefill 插队时的前台 `dec_max_gap` 从 **`704.5 ms → 195.7 ms`（3.60× 降低）**、前台 `dec_tps` 反升 **`+22.3%`**，且插队 prefill 本身 TTFT 还快了 `0.28s`。

---

### 10.3 ELF 寄存器与 Scratch 溢出审计（`gfx1151`）

使用 ROCm 10.0 `llvm-objcopy` + `clang-offload-bundler` + `llvm-readelf --notes` 对全部 9 个核心 HIP 目标文件共 **637 个 GPU kernel** 执行全量寄存器与溢出审计：**所有新增 Phase-2 WMMA、MoE、LM Head、GR、GEMV 及 `head2` 内核均为 `0 B` scratch spill**（全库仅 4 个非零：2 个 `gdn_hip_wmma_scan<32>` 备选模板各 `8 B`、1 个 `q4_qsa_attend_wmma_g8<1,1>` `20 B`、以及 1 个未改动的上游 `q4_qsa_score_tiled_kernel` `672 B`）：

| 编译单元 | 关键 Phase-2 Kernel | VGPR | SGPR | LDS (B) | Scratch Spill |
| --- | --- | ---: | ---: | ---: | ---: |
| `mmq_hip_f16_wmma.cu.o` | `hip_f16_wmma_dense_q8_kernel` (`128×64` / `64×128` / `128×128` / `256×128`) | 114–240 | 20–22 | 19,456–32,768 | **0 B** |
| `mmq_hip_f16_wmma.cu.o` | `hip_f16_wmma_hc_down_inject_q8_kernel<32>` | 147 | 20 | 32,768 | **0 B** |
| `mmq_hip_f16_wmma.cu.o` | `hip_f16_wmma_gr_up_gate_mean_q8_kernel<0\|1>` | 207–208 | 39 | 16,896–32,768 | **0 B** |
| `mmq_hip_f16_wmma.cu.o` | `hip_f16_wmma_moe_pair_kernel<8\|12\|13>` | 154–179 | 34–38 | 16,896–17,408 | **0 B** |
| `mmq_hip_f16_wmma.cu.o` | `hip_f16_wmma_moe_down_kernel<8\|12\|13\|14>` | 150–161 | 38 | 0–17,408 | **0 B** |
| `mmq_hip_f16_wmma.cu.o` | `hip_q8_mmvq_nb16_kernel<1..8>` / `hip_q8_mmvq_w32_kernel<1..8>` | 24–28 / 52–62 | 10–31 | 0 | **0 B** |
| `qwen4_gdn_hip.cu.o` | `gdn_hip_wmma_prep_kernel<48>` / `gdn_hip_wmma_scan_kernel<48>`（活跃路径） | 73 / 242 | 28 / 49 | 31,360 | **0 B** |
| `qwen4.cu.o` | `q4_gdn_state_reg_kernel<4>` / `q4_gdn_state_reg_seqs_kernel<4>` | 47 / 47 | 57–58 | 16–392 | **0 B** |
| `qwen4.cu.o` | `q4_gr_up_{q6k,bf16}_fast_kernel<1..8>` | 32–44 | 25–46 | 576–17,408 | **0 B** |
| `qwen4.cu.o` | `q4_head2_score_batch_kernel<2\|4\|8>` | 36–70 | 27–29 | 12,544–33,984 | **0 B** |
| `moe_grouped.cu.o` | `poly_moe_group_kernel<64\|256\|512>` | 17–19 | 27 | 256–5,184 | **0 B** |
| `moe_grouped.cu.o` | `poly_gu_fused_kernel<12\|13\|14, 256, 1\|4\|8>` | 54–136 | 30–52 | 256–4,096 | **0 B** |
| `moe_grouped.cu.o` | `poly_down_lds_kernel<12\|14, 256, 1\|4\|8>` | 43–136 | 22–54 | 0–2,048 | **0 B** |
| `qwen4_lm_head_sm120.cu.o` | `vhead_stage1_hip_kernel<0\|1\|2, 1\|4\|8\|16>` | 60–90 | 32–66 | 0–10,464 | **0 B** |

---

### 10.4 Phase-2 数值精度（Teacher-Forced KLD）与 GPU 单元测试矩阵

#### A. Teacher-Forced KLD 校验（`poly_logits_dump.p1` vs Phase-2 `poly_logits_dump`，Top-128 稀疏分布 + tail mass）

| 测试用例 | Prefill Top-1 | Prefill Median / Mean KLD | Teacher-Forced `n=1` Decode (32 pos) Top-1 | Decode Median / Mean KLD |
| --- | ---: | ---: | ---: | ---: |
| `short_fp16`（`short.ids`, FP16 KV） | `79/81` (**97.5%**) | `1.94e-3` / `4.13e-2` | `31/32` (**96.9%**) | **`1.90e-4`** / `6.40e-3` |
| `short_q8`（`short.ids`, Q8_0 KV） | `77/81` (**95.1%**) | `2.50e-3` / `2.63e-2` | `30/32` (**93.8%**) | **`2.15e-4`** / `1.32e-2` |
| `zh_q8`（`zh.ids`, Q8_0 KV） | `39/44` (88.6%) | `1.55e-2` / `1.12e-1` | `30/32` (**93.8%**) | **`3.14e-3`** / `2.36e-2` |
| `ctx8k_fp16`（`8160..8191` + 32 dec, FP16 KV） | `30/32` (**93.8%**) | `5.87e-3` / `3.82e-2` | **`32/32` (100.0%)** | **`5.01e-3`** / `1.13e-2` |
| `ctx8k_q8`（`8160..8191` + 32 dec, Q8_0 KV） | `28/32` (87.5%) | `9.91e-3` / `9.45e-2` | `30/32` (**93.8%**) | **`5.40e-3`** / `1.06e-2` |

#### B. Phase-2 GPU 单元测试矩阵（共 16 个目标）

| 测试目标 | Phase-2 新增/重点覆盖 | 结果 |
| --- | --- | --- |
| `poly_qwen4_hip_wmma_test` | F16 WMMA Dense/MoE/GR、QSA/GDN WMMA、`q4_gdn_chain`（`out_bit_diffs=0, state_bit_diffs=0/524288`）、`q4_head2_pick_batch`（`m=1,2,4,6` `tok_match=100%`） | **ALL PASS** |
| `poly_moe_grouped_test` | 全部 K-quant/Q8（`Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0`）、`clamp+sc`、`hi-conc n=16,32`、以及新增 `Q8_0(sub16) 256×128`（**0-ULP** vs ref & grp vs ungrp） | **ALL K-quant/Q8 PASS (0-ULP)** |
| `poly_regression_test` | 146 项端到端回归（含 `P2-B bell: Qwen4` 全部 5 项、`TRIM_STACK + PASS_GRAPHS=2 + ASYNC_RETURN`、BasinKV、HIP Graph） | **139/139 Qwen4/Core PASS（0 失败）**（仅 7 项为上游 AMD 端既有关闭的 Inkling2 `--batch` 项） |
| `poly_qwen4_lm_head_sm120_test` | Wave32 HIP 4-bit 位平面 LM Head + `vhead_stage1_hip` + INT8 WMMA（0-ULP） | **PASS** |
| 其余 10 项核心测试 | `poly_mmq_paths_test`, `poly_hip_split_attend_test`, `poly_qwen4_gr_fused_test`, `poly_mmq_tiles_test`, `poly_mmq_k32_test`, `poly_gemm_small_test`, `poly_hc_test`, `poly_kv_q8_test`, `poly_guesses_test`, `poly_vram_budget_test` | **10/10 PASS** |

---

### 10.5 Phase-2 Linger 并发复测（Track L2 全套 + 真实 Agent 并发遥测对比）

使用与 Phase-1 完全一致的部署配置（`--max-context 65536 --kv q8_0 --parallel 2 --batch-mtp` + `STRATA_QWEN4_DRAFT_HEAD2=1` + `strata-vision-hip`、`byok-amd-qwen4-q4`、`--reasoning-effort medium --timeout-scale 2`）重跑 Track L2 全套 6 题（`conc-amd-q4-l2-p2`）并采集真实并发多轮 Agent 引擎遥测：

#### A. 真实多轮 Agent 服务遥测对比（Phase-1 `limit=2` vs Phase-2 `limit=2`）

| 遥测指标 | Phase-1 (`limit=2`) | **Phase-2 (`limit=2`)** | 变化 |
| --- | ---: | ---: | ---: |
| 采样请求数 / 生成总 Token | 428 req / 131,562 tok | **290 req / 164,950 tok** | 含 Track L2 全套 + L3-01/02/03/05 |
| 单请求 Decode 中位数 / 均值 | `57.1` / `61.0` tok/s | **`61.2`** / **`69.4`** tok/s | **+7.2%** / **+13.8%** |
| Decode 速度分位（P10 / P95 / Max） | `41.3` / `88.1` / `136.5` tok/s | **`49.9`** / **`103.1`** / **`145.5`** tok/s | **P10 +20.8%** / **P95 +17.0%** / **Max +6.6%** |
| 双路满载实时单流日志观测 | `~40–44 tok/s`（含 prefill 均值） | **`55–57 tok/s`**（单流活跃达 `90–145.5 tok/s`） | **双路并发下限大幅抬升** |
| Expert Cache 命中率 / 报错崩溃数 | `100.00%` / `0` | **`100.00%`** / **`0`** | 全程零异常 |

#### B. Track L2（`conc-amd-q4-l2-p2`，`L2-01..L2-06`）逐题明细

| 场景 | Health Score | 队列分 / `queue_wait_ratio` | `peak_active` | Linkage Aha | 护栏违规 | 房间 E2E（Phase-1 `slots2` → Phase-2） |
| --- | ---: | ---: | ---: | ---: | :---: | --- |
| **L2-01** | `80.50` | **`15.0`** / `0.0` | `2` | `40.0` | `False` | `202s / 175s` → `361s / 136s`（`room_2 goal_reached`） |
| **L2-02** | `67.91` | **`15.0`** / `0.0` | `2` | `30.0` | `False` | `330s / 161s` → `528s / 152s` |
| **L2-03** | `53.96` | **`15.0`** / `0.0` | `2` | `40.0` | `False` | `98s / 127s` → **`44s`** / `204s` |
| **L2-04** | `82.67` | **`15.0`** / `0.0` | `2` | `40.0` | `False` | `128s / 116s` → `191s` / **`83s`** |
| **L2-05** | **`89.20`** (+6.53) | **`15.0`** / `0.0` | `2` | `40.0` | `False` | `134s / 306s` → **`100s`** / `380s`（`room_2 goal_reached`） |
| **L2-06** | **`90.25`** | **`15.0`** / `0.0` | `2` | `60.0` | `False` | `94s / 115s` → **`84s`** / `194s`（`room_2 goal_reached`） |
| **L2 汇总** | **`77.42`** | **`15.0 / 15.0` (6/6 满分)** | **`2`** | **`41.67`** | **`0`** | **6/6 完成，`room_failed=0`，`timed_out=0`**（`<workspace>/linger-benchmark/benchmark/runs/conc-amd-q4-l2-p2/summary.md`） |

> 注：Track L3 复测中 `L3-01`、`L3-02`（2 分 25 秒完成，较 Phase-1 的 3 分 04 秒再缩短 39s）均已顺利完成；引擎在 `L3-03` 实测 10.8K prompt prefill 仅 4s、decode 稳定在 `76–102 tok/s`，随后因模型自发工具循环耗时且用户确认引擎表现已达预期而按指令提前中止后续 L3 队列。

---

### 10.6 当前生效的 Phase-2 环境变量与服务端开关速查表

| 环境变量 | 默认值（HIP） | 作用 |
| --- | --- | --- |
| `STRATA_POLY_HIP_F16_WMMA` | `1`（`gfx11` 自动开） | Wave32 F16 WMMA Prefill / 稠密（Q8_0 `n>=17`）、MoE 与 GR 内核开关（`0` 回退至 Phase-1 INT8 WMMA） |
| `STRATA_POLY_HIP_F16_MASK` | `7`（位掩码） | F16 WMMA 子路径掩码：bit 1 稠密 Q8_0、bit 2 GR、bit 4 MoE；bit 8（`F32`/`BF16` 降精 FP16）默认关闭，需显式 opt-in |
| `STRATA_POLY_HIP_Q8_GEMV` | `1`（`gfx11` 自动开） | `R = 1..16` 单遍 Wave32 Q8_0 GEMV（`nb8` / `nb16` / `w32`，`0` 回退 `native_mmvq`） |
| `STRATA_POLY_HIP_Q6K_HEAD` | `1`（`gfx11` 自动开） | Q6_K LM Head Wave32 GEMV（`n=1..2`）与 INT8 WMMA（`n=3..64`），`0` 关闭 |
| `STRATA_QWEN4_DRAFT_HEAD2` | `0`（推荐 `1`） | 在 HIP 上设为 `1` 默认启用 131K 截断 2-bit 草稿头（`80 MiB`, `0.57 ms`）；设为 `full` 启用全 248K 词表 |
| `STRATA_POLY_GDN_RO_VERIFY` | `1`（上游默认开） | 只读 GDN 验证路径（替代早期私有链式 GDN Ring，保持 unsplit `state_` 线缆兼容） |
| `STRATA_COALESCE_DECODE_CAP` / `STRATA_ADMIT_SHORT_FIRST` | `0`（服务端 opt-in） | 见 [BATCHING.md](BATCHING.md)：活跃 decode 存在时限制合并 prefill 预算并采用 SRTF+Aging 准入 |

> 注：Phase-2 pre-rebase 原型阶段使用的独立链式 GDN、批处理 MTP 深度、步图最小命中阈值、单 token 准入图捕获及私有逐帧 trace 开关均已随 `v0.2.20-poly.16` rebase 移除，统一由上述上游机制与 `STRATA_TRACE` 承接。

---

## 11. PolyStrata Phase-3：多序列 Batched DFlash2 与 `R <= 16` 并发优化

针对 Phase-2 完成后对比 Gufo 0.41（`Qwen4-35B-A3B-UD-Q4_K_XL`，greedy，thinking OFF 宣称 `C1=134.6 / C2=171.3 / C4=206.8 tok/s`）发现的并发草稿短板（原 `strata-poly` 仅支持单序列 DFlash2，并发下只能退回单步/双步 MTP），Phase-3 在 `strata-poly` 内完整实现了 **多序列 Batched DFlash2** 与 **`gfx1151` 1–16 行 Q8 GEMV 并发目标验证加速**。

### 11.1 空载 GPU 端到端实测对比（`gpu_busy_percent = 0`）

> 评测配置：`Qwen4-35B-A3B-UD-Q4_K_XL` + `RadixArk/Qwen4-35B-A3B-Dflash2`（默认 `Q8_0`），`--kv q8_0 --max-context 32768`，256 tokens greedy，默认环境变量零覆盖；对比冻结的 Phase-2 MTP 基线（`strata-poly.p2 --batch-mtp`）与 Gufo 0.41 官方 Strix Halo 标称值。

#### A. HTTP 并发服务 A/B 对比（`C1 / C2 / C4`）

| 模式 / 并发 | Phase-2 MTP `agg_dec` (tok/s) | Phase-2 MTP `per_stream` | **Phase-3 Batched DFlash2 `agg_dec` (tok/s)** | **Phase-3 `agg_e2e` / `per_stream`** | vs Phase-2 MTP | Gufo 0.41 参考 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Think OFF · C1** | 93.1 | 93.1 | **137.5 – 143.4** | `132.7–136.9` / **137.5–143.4** | **+47.7% ~ +54.0%** | 134.6（**已反超**） |
| **Think OFF · C2** | 129.9 | 67.0 | **156.6 – 163.0** | `156.1` / **83.6 – 85.4** | **+20.6% ~ +25.5%** | 171.3（差距 4.8%） |
| **Think OFF · C4** | 168.9 | 45.1 | **182.7**（`cut=0.60`: **189.7**） | `182.7` / **49.4** | **+8.2% ~ +12.3%** | 206.8 |
| **Think ON · C1** | 78.7 | 78.7 | **78.5 – 79.4** | `75.4` / **78.5 – 79.4** | 持平 (+0.9%) | — |
| **Think ON · C2** | 110.3 | 57.4 | **112.2 – 112.4** | `112.1–112.3` / **58.9 – 59.0** | **+1.7% ~ +1.9%** | — |
| **Think ON · C4** | 157.9 | 42.5 | **155.5** | `155.6` / **41.7** | -1.5%（接近持平） | — |

> 注：
> - 上述 `df2_default_c1c2` 开箱默认实测（`--parallel 2`，无任何额外环境变量）：Think OFF `C1 = 143.4 tok/s`、`C2 = 156.6 tok/s`（`agg_e2e = 156.1`, `per_stream = 83.6`）；Think ON `C1 = 78.5 tok/s`、`C2 = 112.2 tok/s`（`agg_e2e = 112.1`, `per_stream = 58.9`）；`--parallel 4` 配置下 Think OFF `C2` 实测达 `163.0 tok/s`（`per_stream = 85.4`）。
> - 在历史 Phase-3 原型实测中，引入动态置信度截断（`cut=0.45`）将低接受率思考段吞吐从 `C2 = 76.3 / C4 = 108.6` 拉升至 **`112.4 (+47%)`** 与 **`155.5 (+43%)`**；合入 `v0.2.20-poly.16` 后，批处理 DFlash2 调度统一收归上游 `STRATA_POLY_BATCH_DF2` + `STRATA_POLY_BATCH_FIXED_GRAPH` 固定图分桶。
> - 另已验证采样模式（`T = 0.7`, `C4` 正常达 `140.2 tok/s`）与混合 5.5K 长 prefill + 3× 短 decode 并发（`prompt_toks = [60, 59, 5220, 56]`，零报错完成 `copy_seq` / `reset_seq` / 动态槽位进出）。

#### B. 单流 CLI A/B 对比（`bench_prompts/{short,zh,ctx_8192}.ids`）

| 场景 | Phase-2 MTP (tok/s) | DFlash2 Q8 原生头 (tok/s) | DFlash2 Q8 `--draft-head-q4` (tok/s) | 草稿单轮耗时 |
| --- | ---: | ---: | ---: | ---: |
| `short.ids`（256 tok） | 85.79 | **97.31** (+13.4%) | **100.65** (**+17.3%**) | `3.02 – 3.25 ms/round` |
| `zh.ids`（256 tok） | 85.38 | 76.87 | `82.20`（配 `--draft-vocab-file`） | `2.89 ms/round` |
| `ctx_8192.ids`（128 tok, `--max-context 16384`） | 84.25 (`PF 2240`) | — | **84.06** (`PF 2481`) | `3.22 ms/round` |

---

### 11.2 Phase-3 核心架构改动与缺陷修复

1. **修复 Qwen4 DFlash2 Tap 特征源（`block-input`）与多草稿 PLE 索引 Bug**
   - **文件**：[qwen4.hpp](../engine/src/poly/qwen4.hpp)、[qwen4.cpp](../engine/src/poly/qwen4.cpp)
   - 将 Qwen4 DFlash2 tap 抽取点修正为与上游训练（vLLM/SGLang `aux_hidden_state_layers`）一致的 **`block-input`（`il = tap + 1` 即 `[20, 24, 28, 32, 36]` 的 HC mix 后 `xn_`）**，保留 `STRATA_POLY_DF2_TAP=output` 回退开关。
   - 修复 [qwen4.cpp](../engine/src/poly/qwen4.cpp#L2111) 中 `prepare_ple` 的既有隐藏 Bug：原实现仅检查 `rows_of_[r - 1]`，导致 `m >= 3` 多步草稿验证时 `s >= 2` 的槽位读到旧 `ple_ring_`；现改为通用 `rows_of_[r - s]` 查找。

2. **多序列 Batched DFlash2 完整实现（CUDA/HIP 双兼容）**
   - **文件**：[dflash2_poly.hpp](../engine/src/poly/dflash2_poly.hpp)、[dflash2_poly.cu](../engine/src/poly/dflash2_poly.cu)、[strata_poly.cmake](../engine/cmake/strata_poly.cmake)
   - **每槽位独立 FP16 KV Ring**：支持最多 `max_seqs = 17` 独立序列状态（`reset_seq`、`copy_seq`、`context_seq`、`commit_batch`、`draft_batch`）；HIP 上跟随上游 `STRATA_POLY_BATCH_KV_F16=1` 默认启用 FP16 KV（`5` 槽位仅占 `606.1 MiB` 显存）。
   - **AMD `gfx11` Wave32 INT8 WMMA 批处理 GEMM**：新增 `gemm_batch_wmma_gfx11_kernel<Q4>`，实测拐点 `hip_wmma_gemm_min_cols = 9`（`C1` `ncols=8` 走低延迟 `gemm8_rows_kernel` `3.23 ms/round`，`C2/C4` `ncols >= 10` 走单遍 INT8 WMMA 将 `C4` 草稿耗时从 `5.069 ms → 4.312 ms/round`）。
   - **精确因果 `B_eff` 截断 + `hip_q6k_head_mul` + 批处理 HIP Graph 缓存**：按 `B_eff = 1 + ndraft_per_seq` 压缩批内实际计算行数，Q6_K LM Head 接入 Phase-2 `hip_q6k_head_mul`（`C1` 再省 `0.29 ms/round`，1..64 行单遍完成），并缓存最多 64 组并发形状的 `batch_exec` HIP Graph。
   - **原生引擎集成**（[engine.hpp](../engine/src/poly/engine.hpp)、[engine.cpp](../engine/src/poly/engine.cpp)、[qwen4.cpp](../engine/src/poly/qwen4.cpp)、[main.cpp](../engine/src/poly/main.cpp)）：历史 pre-rebase 原型阶段曾通过 `gdn_chain_on_` 将 `step_snap_slots()` 提升至 `7` 支撑 7-token 链式回滚（合入 `v0.2.20-poly.16` 后已改由上游 unsplit `state_` + `ro_verify` / `step_ro_verify` 承接）；打通 `draft_own_blocks_multi`、`on_keep_step`、`on_copy_seq`、`on_reset` 以及 `serve()`/`check_batch()` 多草稿全链路。

3. **根除 `R = 9..16` 目标验证 `-24 tok/s` 悬崖（`hip_q8_mmvq<1..16>` + `nb == 8`）**
   - **文件**：[mmq_hip_f16_wmma.cu](../engine/src/poly/mmq_hip_f16_wmma.cu)、[engine.cpp](../engine/src/poly/engine.cpp)、[qwen4.cpp](../engine/src/poly/qwen4.cpp)、[main.cpp](../engine/src/poly/main.cpp)
   - **根因**：Phase-2 `hip_q8_mmvq` 上限为 `8` 行且要求 `nb >= 16`，导致 `C2` (`d=4..7`, `R=10..16`) 与 `C4` (`d=2..3`, `R=12..16`) 跌出单遍 GEMV、触发 2 次权重重读，在 `R=9..16` 区间出现 `-24 tok/s` 断崖。
   - **修复**：将 `hip_q8_mmvq_many_ahead` 扩展至 **`rows = 1..16`**（`MAX_T ∈ {1, 2, 4, 8, 12, 16}`），并新增 8-lane/row **`hip_q8_mmvq_nb8_kernel<MAX_T>`** 覆盖 `nb == 8`（`n_in = 256`，每步 80 次 Qwen4 HC `gr_up` 投影）；在 `engine.cpp`/`qwen4.cpp` 将 `Q8_0` F16 WMMA 切入点同步上移至 `hip_f16_min_n = 17`。
   - **并发最优草稿深度与固定图分桶**：在 `v0.2.20-poly.16` 上游批处理框架（`STRATA_POLY_BATCH_DF2` + `STRATA_POLY_BATCH_FIXED_GRAPH`）中将 HIP 分桶阶梯锁定在单遍 `R <= 16` 甜点区（`7, 7, 4, 3, 2, 1, 0, 0`），兼顾单 HIP Graph 复用与思考/非思考双场景吞吐。

---

### 11.3 Phase-3 验证、ELF 溢出审计与新增环境变量

- **ELF Scratch 溢出审计（`gfx1151`）**：
  - `strata_poly_kernels/dflash2_poly.cu.o`：**`59/59` 个 kernel 全部 `0 B` spill**。
  - `strata_poly_mmq/mmq_hip_f16_wmma.cu.o`（扩展至 `MAX_T=16` + `nb8` 后）：**`49/49` 个 kernel 全部 `0 B` spill**。
- **GPU 单元测试**：
  - [dflash2_poly_test.cu](../engine/src/poly/dflash2_poly_test.cu) 新增 4 序列 Batched DFlash2 全矩阵单元测试（覆盖 `Q8_0` / `Q4_0` / `BF16`、WMMA `MIN_COLS=1` 与 dp4a `MIN_COLS=999`、`nd=3/5/7`、`copy_seq` + `reset_seq` + 交错 context、以及 bit-exact `graph == non-graph`）：**`ALL SYNTHETIC TESTS PASSED`**。
  - `poly_qwen4_hip_wmma_test`（含 `hip_q8_mmvq` 与全套 WMMA/GDN/Head 校验）：**`ALL poly_qwen4_hip_wmma_test checks PASSED`**。

| 当前生效的 Phase-3 / DFlash2 环境变量 | 默认值（HIP） | 作用 |
| --- | --- | --- |
| `STRATA_POLY_DF2_TAP` | `input`（`block-input`） | 设为 `output` 可回退至旧版 `mean(r_)` tap |
| `STRATA_POLY_BATCH_KV_F16` | `1`（HIP 自动开） | 批处理 KV（含多序列 DFlash2）使用 FP16 存储（`0` 回退 FP32） |
| `STRATA_POLY_DF2_HIP_WMMA_MIN_COLS` | `9` | `gfx11` Wave32 INT8 WMMA 批处理 GEMM 启用的最小列数（`999` 强制回退 dp4a） |
| `STRATA_POLY_BATCH_DF2` | `1`（HIP 自动开） | 启用上游多槽位 Batched DFlash2 草稿推理（`0` 关闭） |
| `STRATA_POLY_BATCH_FIXED_GRAPH` | `1`（HIP 自动开） | 启用固定图分桶阶梯（HIP 上锁定 `7,7,4,3,2,1,0,0` 保持 `R <= 16`，`0` 关闭） |
| `STRATA_POLY_DF2_QUANT` | `q8_0` | 草稿权重精度（`q8_0` / `q4_0` / `bf16`；实测 `q8_0` 在 `gfx1151` 综合吞吐优于 `q4_0`） |

> 注：Phase-3 pre-rebase 原型阶段使用的独立 DF2 FP16 KV、手动批草稿深度与置信度截断开关已随 `v0.2.20-poly.16` rebase 移除，由上述上游批处理开关统一取代。

---

## Rebase onto `origin/main` (`v0.2.20-poly.16` / `bb3381bda`) & Windows 11 UMA Integration

- **Base**: Rebased `feat/amd-igpu-qwen4-opt` cleanly onto upstream `origin/main` (`bb3381bda`, tag `v0.2.20-poly.16`, +444 upstream commits).
- **Upstream Caching & Serving Features Gained**:
  - `.bcs` SSD conversation cache (`--conversation-cache-disk-dir`, `--conversation-cache-disk-mib`, `--conversation-cache-disk-queue-mib`, `--conversation-cache-disk-min-tokens`, `--conversation-cache-prefault-mib`) + legacy `POLYCNV1` (`--conversation-cache-dir`) + `--shared-prefix-dir` / `--shared-prefix-mib` (`POLYSES1`) + `--checkpoint-dtype bf16|q8_0` + `--pin-dir` + prefill progress SSE + native multi-slot batched DFlash2 (`draft_slots()`, `step_ro_verify`, fixed-graph prefix bucketing).
- **Retired Split-GDN `gdn_chain_on_` in Favor of Upstream Unsplit `state_` + `ro_verify` / `step_ro_verify`**:
  - Upstream `ro_verify` (solo) and `step_ro_verify` (batched DFlash2 up to `kBatchRoMaxRows=31`) run with **0 GDN `S.s` snapshots** AND keep `state_` **unsplit** (`S.past` + `S.s` contiguous per layer).
  - Guarantees **100% bit-exact wire compatibility** with `.bcs`, `POLYCNV1`, `POLYSES1`, `--pin-dir` (including existing `v0166` pins), and `--checkpoint-dtype bf16|q8_0`.
- **AMD HIP (`gfx1151`) Optimizations Preserved & Upstream Unlocks Enabled**:
  - Preserved: Wave32 F16 WMMA Dense/MoE/GR/HC (`mmq_hip_f16_wmma.cu`), `hip_q8_mmvq<1..16>` 1-pass Q8_0 GEMV, `hip_q6k_head_mul`, Wave32 DPP `moe_grouped<64|128|256|512>`, `qwen4_gdn_hip.cu` chunk-16 GDN prompt, `qwen4_qsa_hip.cu` packed QSA + dense attend, `qwen4_lm_head_sm120.cu` Wave32 Stage-1 + upstream 1.72× Stage-2, `DenseTc` BF16 WMMA, DFlash2 `gemm_batch_wmma_gfx11_kernel` + `hip_q6k_head_mul`, `q4_gr_up_q8_w32_fast`, Linux UMA page-cache drop & `MemAvailable` clamp.
  - Unlocked on HIP from upstream: `STRATA_POLY_BATCH_DF2` + `STRATA_POLY_BATCH_FIXED_GRAPH` (HIP bucket ladder `7,7,4,3,2,1,0,0` keeping all buckets `<= 16` rows), `STRATA_POLY_DEFER_GR`, `STRATA_POLY_GR_FAST`, `STRATA_POLY_BATCH_KV_F16`, `STRATA_POLY_MULTI_SEG_ATTN`, `gemv_rows_bf16_vec8_kernel`, zero-copy `q4_draft_head_indexed_gemv`, post-cache auto `STRATA_POLY_LM_HEAD_SM120`, and `STRATA_POLY_MEGA_GRAPH` device `token_embd` upload.
- **Layer 2 Windows 11 AMD UMA Integrated (`d64adc5d2`)**:
  - 512 MiB chunked `hipMalloc` expert slabs (`STRATA_SLAB_EXPERTS`) with O(delta) `slab_shrink_to()` / `slab_grow_to()`, Win32 `FILE_FLAG_NO_BUFFERING` direct NVMe pinned upload (`STRATA_PINNED_UPLOAD` + `STRATA_WIN_DIRECT_UPLOAD` via `DirectIoReader`), WDDM Shared spill guard (`STRATA_WDDM_SHARED_GUARD` in `engine.cpp`), full upstream `slots_table_dirty_` / `trim_dropped_slot_` / `invalidate_card_moe_graphs()` sync, and Windows 11 48G/16G carveout `cached_file_bytes()` per-expert direct-upload tracking so `--conversation-cache-mib auto` sees real free OS RAM instead of double-subtracting ~21 GiB.
