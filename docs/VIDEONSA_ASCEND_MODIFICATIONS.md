# VideoNSA Ascend 适配修改说明（vllm-ascend）

- 分支：`cici/videonsa-ascend`
- 基线：`releases/v0.30.0`（`c85f2c0`）
- 作者：`cici <2408761464@qq.com>`
- 日期：2026-12-16

## 1. VideoNSA 接入

- 新增 `vllm_ascend/models/videonsa/`：模型、权重加载、multimodal RoPE、attention 适配。
- 新增 `vllm_ascend/ops/nsa/`：NSA 实现。
- 新增 `vllm_ascend/videonsa_env.py`，并在 worker/model runner 中接入。
- 本提交同时保留现有 Mamba/VideoNSA patch 文件。

## 2. 真 NSA 修复

- 修复 `models/videonsa/attention.py` 中 `g_proj_1/g_proj_2` 返回 `(output, bias)` tuple 导致 `F.gelu` 抛异常、被外层 catch 后静默回退 dense 的问题。
- 修复后单请求真实 NSA 可以执行；随后把原来逐 token Python reference 替换为：
  - selection：`torch.ops.npu.npu_nsa_select_attention`（官方 `NsaSelectedAttention`，CANN fused selection）；
  - window：向量化分块实现；
  - 默认 `VLLM_ASCEND_VIDEONSA_NSA_IMPL=fused`，`naive` 可做对照。
- 保留 `--enforce-eager` 服务配置；当前正式结果全部在 eager 条件下取得，并由一次性日志证明走真 NSA。

## 3. 本轮针对 case3 的性能优化

- 复用了 vLLM 已经算好的 dense 输出：文本 query 的 dense 项直接使用现有输出，vision query 的 `text_only_q=0` dense 项用 V 的前缀均值（uniform causal mean）解析计算，避免再跑一遍 dense prefill。
- 短序列 all-selected 分支：
  - 压缩分支识别“全部 block 被选中”，跳过无意义的 top-k scores/argsort；
  - 使用 GQA 分组 einsum，避免把 K/V 复制到全部 query head；
  - 选择分支的 all-selected 路径使用 batched SDPA（`enable_gqa=True`）；
  - 窗口分支对窗口内的 query 复用 selection attention 输出，只对窗口外尾部做 band-mask SDPA。
- 多请求 prefill 批处理：
  - 对同一 layer 中长度相同、完整、含视觉且混合的 prefill 段合并成 B>1 的 NSA 调用（当前阈值 `T<=512`）；
  - 包含 decode row 的混合 batch 中，仅对符合条件的 prefill 段做批处理，其余保留原路径；
  - 连续段直接使用 tensor view，避免 stack 拷贝。
- 日志与调试：
  - 删除每 forward/每 layer 的验证日志和 `stats` 计数，仅在首次真实 NSA 时打印一次：
    `[VNSA] nsa_check executed=1 model=videonsa`
  - `VLLM_ASCEND_VIDEONSA_PRINT` 等详细探针不再参与默认推理路径。
  - vision history 不再每层做 D2H 拷贝，仅在 layer 0 记录。
- decode 保持 dense；本优化没有改变 decode 的数学路径。

## 4. 已知限制

- case3 当前单轮 E2E 为约 **6.96 s**（<7 s，但未达到 6.5 s）。
- vLLM 的 `random-mm` 图像预处理产生的 prompt token 数与 InfiniLM 不同（例如 `rgba.png`：vLLM 638、InfiniLM 263；`vllm_helm_arch.png`：vLLM 5423、InfiniLM 263）。本提交没有修改图像预处理；这会影响图像描述的细粒度一致性。
- 必须保持 `--enforce-eager` 才能稳定得到真 NSA 路径和一次性证明日志；禁用 eager 的图编译路径在本轮没有作为正式真 NSA 结果使用。
