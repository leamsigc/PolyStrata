---
name: polystrata-pr-qa
description: PolyStrata PR development, code review, and 4-layer QA testing workflow. Use before opening, reviewing, or merging any PolyStrata engine/server/packaging PR to enforce the 0-byte upstream Strata core boundary, incremental cross-backend verification, fresh-user E2E smoke, per-token & same-quantization A/B checks, and multi-concurrency stress testing.
---

# PolyStrata PR 规范与四层验收标准（Skill）

本规范面向所有 PolyStrata 开发者与 AI Coding Agent，用于统一 PR 边界约束、Review 检查项与发版前四层验收流程，确保每次提交**低冲突同步上游、零精度回退、可快速合入发版**。

---

## 铁律 0：尽量保持 0 字节不改动原生 Strata 引擎

**最高架构红线：所有 PolyStrata 新特性、优化与修复，应全部收敛在 PolyStrata 独立层内，尽量做到对原生上游 Strata 引擎核心代码 0 字节修改。**

### 为什么必须守住这条线
- PolyStrata 持续跟进上游 `Niko1221/Strata` 演进；任何直接侵入上游核心引擎文件的改动，都会在下次同步上游时引发大面积冲突与隐蔽回归。
- 清晰隔离后，维护者只需几分钟即可审清 PR 影响面，加速合入与发版。

### 目录边界
- **允许直接开发/修改（PolyStrata 专属区）**：
  - `engine/src/poly/**`（PolyStrata 独立引擎、CUDA/HIP/Metal kernel、调度与单测）
  - `engine/cmake/strata_poly.cmake`（目标注册与构建选项）
  - `terminal/data/profiles/**`、PolyStrata 专属文档与打包/测试脚本
- **最好不要修改（原生 Strata 核心区）**：
  - `engine/src/` 下除 `poly/` 外的全部文件（如 `qwen4*`, `kernels*`, `main.cpp`, `fattn*`, `dense_tc*`, `sampler*` 等）
  - `engine/include/**`
  - `engine/metal/src/**`、`engine/metal/include/**`（Apple Silicon Metal 扩展也应放到 `engine/src/poly/` 独立编译单元或独立 `.metal` shader）
  - `engine/sycl/**`
- **唯一例外流程**：若某个能力在物理上确实无法通过 `engine/src/poly/` 独立旁路实现，**必须先在 Issue / PR 说明原因并获得维护者明确确认**，且修改必须最小化、通过独立开关/钩子封装，禁止顺手重构原生代码。

### 一键自检命令（提交 PR 前必跑）
```bash
# 对齐当前上游基准提交（将 <base-ref> 替换为 origin/main 或对应上游基准）
git diff --stat <base-ref>..HEAD -- \
  engine/src/ engine/include/ engine/metal/ engine/sycl/ \
  ':!engine/src/poly/' ':!engine/cmake/strata_poly.cmake'
```
- **通过标准**：命令输出为空（**0 files changed, 0 bytes diff**）。若非空，PR 描述中必须逐文件说明不可避免的技术理由。

---

## 四层测试验收标准（4-Layer QA Gate）

提交 PR 或合入发版前，按改动影响面逐层完成验收。**禁止拿不同量化硬比，禁止编造未实测的数据或日志。**

### 第 1 层：引擎单测与跨后端增量编译（Unit Tests & Cross-Backend Build）
1. **增量编译原则**：复用已有构建目录，仅编译改动涉及的目标（如 `strata-poly` 及对应单测目标），不要无故从零全量重编无关旧引擎目标。
2. **跨后端编译门禁**：凡触及公共头文件、调度逻辑或跨平台代码，必须验证其触达的所有后端可正常编译（Linux CUDA / Windows CUDA `sm_120` / Linux AMD HIP / macOS Apple Silicon Metal）。
   - **Blackwell (`sm_120`) 特别注意**：任何动态共享内存 `> 32 KiB` 的 CUDA kernel，必须在 CUDA Graph 捕获前显式调用 `cudaFuncSetAttribute`。
3. **必跑单测与静态检查**：
   - 改动对应的 `engine/src/poly/*_test*` C++/GPU 单测全部 PASS。
   - 触及服务端/安装器/工具链时运行：
     ```bash
     python -m pytest terminal/tests/terminal
     python tools/check --only py-tools
     python terminal/tools/test_setup_<scope>.py
     ```
   - 触及打包/依赖时检查：无硬编码构建机路径（干净 `RUNPATH`）、运行时动态库与 shader 完整（`binary_deps.py` / `ldd` 检查通过）。

### 第 2 层：按改动范围匹配的新用户实装冒烟（Fresh-User Per-Platform E2E Smoke）
仅跑离线 CLI benchmark 不够，**必须模拟真实新用户的完整调用链路**：
1. 在**干净隔离目录**解压最终可执行文件/压缩包（不依赖构建目录环境变量）。
2. 启动真实服务端（`terminal/serve/server.py` 挂载新引擎），走标准 OpenAI / Anthropic HTTP 接口：
   - `GET /v1/models` 返回正确模型；
   - 连续发送 **2 轮以上流式 `POST /v1/chat/completions`**（覆盖本次 PR 涉及的核心开关，如 `--dmtp`、`--dflash2`、`--kv nvfp4`、`--vram-pool`、`--cold-q2-lut`、`--loopcd-hidden` 等）。
3. **验收项**：
   - Turn 1 & Turn 2 输出语意正常、无截断/乱码/卡死；
   - Turn 2 命中前缀 KV 缓存（cached tokens > 0，TTFT 明显低于 Turn 1）；
   - 服务关闭后进程完全退出，无僵尸子进程或残留锁文件；
   - **小显存平台门禁（8 GB Windows WDDM 卡）**：峰值显存受控在安全水位内，不触发静默共享内存溢出掉速或 OOM。

### 第 3 层：Per-Token 正确性与同口径速度 A/B（vs 上一正式版 / 基线）
1. **严格同口径对比**：同一台机器、同一个 GGUF 模型文件、**完全相同的量化档位**（严禁跨量化对比）、相同上下文长度与相同 prompt 集。
2. **Per-Token 精度与等价性验证**：
   - 贪婪解码（`temperature=0`）对比「优化前 / 上一正式版」与「当前 PR」逐 token 输出；
   - 无损优化（如 DFlash2/DMTP 投机解码、算子融合、调度优化、KV 布局）应满足 **token 序列完全一致**；
   - 若涉及浮点归约顺序改变或有损压缩（如低比特 KV / LUT / 对比解码），必须明确标注，给出同口径 top-1/top-3 概率差或确定性评测题得分变化，**绝不用牺牲质量换跑分**。
3. **定点速度 A/B**：
   - 改哪里测哪里（短对话 decode、长提示 prefill + decode、新开关开/关 A/B），记录真实 TTFT、prefill tok/s、decode tok/s 与峰值显存；
   - 无需跑几十轮冗长重复测试，聚焦核心场景、确保结论可复现即可。

### 第 4 层：多并发与长上下文吞吐压测（Multi-Concurrency `--batch` / `--batch-mtp`）
凡涉及调度器、KV Cache、显存池、批处理或服务端的改动，参考真实多 Agent 并发负载（如 `linger bench` 形态）加测并发场景：
1. **并发阶梯验证**：测试单路 vs 多路并发（如 `--batch 4` / `8` / `16`，以及开启 `--batch-mtp` / `--dmtp`、`--kv nvfp4` / BasinKV）。
2. **吞吐与隔离门禁**：
   - 总吞吐随并发度符合预期扩展，无严重锁竞争或回退为串行；
   - 并发请求间 slot / KV 严格隔离，输出不串台、无 NaN / 无崩溃；
   - 并发高峰及长上下文下，弹性显存池 / KV 回收生效，不 OOM，请求结束后显存正常释放。

---

## PR 提交流程与 Code Review 检查清单

### 开发与提交规范
- **PR 标题必须带区域前缀**：`[Engine]`、`[GUI]`、`[TUI]`、`[Benchmark]`、`[Docs]` 或 `[Other]`（GitHub CI 会校验）。
- **一 PR 一件事**：聚焦单一问题或特性，避免动辄数千行混合大包；大型改动或修改默认值前先开 Issue 对齐范围。
- **新功能默认 opt-in**：默认路径应与上一正式版保持等价；只有同口径实测确认提速且无副作用时，才讨论切换默认并保留显式关闭开关（如 `=0`）。
- **先 Review / Red Team 再打包**：凡涉及发版或复杂引擎改动，先过独立代码审查（检查边界条件、死代码、跨平台宏遗漏、显存水位、资源释放、升级目录覆盖权限），确认无 BLOCKER / MAJOR 后再统一出包。
- **公开卫生红线**：严禁将内部主机名、局域网 IP、同事姓名、内部群聊记录或未脱敏凭证带入代码、注释、Commit、PR 或文档。

### PR 描述交付模板（复制填写）
```markdown
## Summary
- Problem & goal:
- Approach (1–3 bullets):
- Opt-in flag / default behavior:

## Upstream Strata Core Check (0-byte target)
- Upstream core diff: `0 files changed` (or list unavoidable files + justification)

## 4-Layer Validation
### L1. Unit Tests & Cross-Backend Build
- Built backends: [ ] Linux CUDA  [ ] Windows CUDA (sm_120)  [ ] Linux HIP  [ ] macOS Metal
- Tests passed:
- Not run (reason):

### L2. Fresh-User E2E Smoke (`server.py` + `/v1/chat/completions`)
- Platform / GPU / Model / Quant:
- Multi-turn streaming & prefix cache hit:
- Peak VRAM / clean shutdown:

### L3. Per-Token Equivalence & Same-Quant A/B (vs previous release / baseline)
- Hardware / Model / Exact Quant / Flags:
- Per-token equivalence check (`temp=0`):
- Speed A/B table (TTFT / Prefill / Decode):

### L4. Multi-Concurrency (`--batch` / `--batch-mtp`) — if applicable
- Concurrency levels (`B=1 / 4 / 8 / 16`):
- Aggregate tok/s & peak VRAM:
- Slot isolation / output sanity:

## Risks & Rollback
- Known limits:
- Rollback switch:
```
