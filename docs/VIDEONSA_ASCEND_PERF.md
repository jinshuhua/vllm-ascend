# VideoNSA Ascend 性能与精度测试（vllm-ascend）

- 分支：`cici/videonsa-ascend`
- 测试日期：2026-12-16
- 环境：240 宿主机，容器 `infinilmrc1`，模型 `/home/source/VideoNSA`
- vLLM 服务：卡9/端口19850，`--enforce-eager`，真 NSA
- InfiniLM 服务：卡14/端口19860
- 方式：无 profiler、单轮；结果目录 `/home/source/profiling_1216/perf_baseline/`

## 1. 真 NSA 证明

vLLM server.log 中的一次性日志：

```text
[VNSA] nsa_check executed=1 model=videonsa
```

- case3 当前服务仅打印一次（同一 EngineCore 进程）。
- dummy/无视觉 forward 不打印该 successful marker。
- 当前正式结果全部在真 NSA 下取得；未使用 `VLLM_ASCEND_VIDEONSA=dense` 的 dense 数据。

## 2. 前四个 case 单轮 E2E 对比

| case | 并发 | 输入/输出 | prompts | vLLM E2E (ms) | InfiniLM E2E (ms) | InfiniLM/vLLM | 结果 |
|---|---:|---|---:|---:|---:|---:|---|
| case1 | 4 | 1280/1280 | 16 | 40,762.40 | 23,847.89 | 0.5850 | ≤0.8 |
| case2 | 4 | 4608/4608 | 16 | 151,439.62 | 99,701.32 | 0.6584 | ≤0.8 |
| case3 | 16 | 192/192 | 64 | 6,961.12 | 5,297.99 | 0.7611 | ≤0.8 |
| case4 | 16 | 1280/1280 | 16 | 51,723.29 | 37,135.37 | 0.7180 | ≤0.8 |

- 所有 case `completed` 正确（case1/2/4 为 16，case3 为 64）。
- vLLM case3 单轮 6,961.12 ms，**低于 7 s**；距离 6.5 s 目标仍有约 0.46 s。
- 其他 case 的 vLLM 仍走逐段 NSA prefill（T>512，未使用本轮预填充批处理快路径），因此 E2E 较长；InfiniLM/vLLM 比例仍满足 ≤0.8。

## 3. case3 明细

| 指标 | vLLM true NSA |
|---|---:|
| E2E mean | 6,961.12 ms |
| TTFT mean | 964.53 ms |
| TPOT mean | 31.396 ms |

结果目录：`perf_baseline/case3_vllm_20261216_145258/`

## 4. 精度验证

标准精度脚本：`/home/source/jsh/jiuge-model/small-model/test_artifacts_1214/videonsa_vllm/precision.sh`
（5 条文本 + 5 张真实图，temperature=0，max_tokens=250），并额外运行 dense 基线做对照。

### 4.1 文本

- 文本 5/5 正确：`中国的首都是北京。`、`1+1等于2。`、机器学习定义、`The capital of France is Paris.`、`3+3=6.`。
- 真 NSA 输出目录：`precision_vllm_20261216_225800/`
- dense 对照目录：`precision_vllm_dense_20261216_225949/`

### 4.2 图像

- `image.png`：夕阳海面，正确（真 NSA 与 dense 均正确）。
- `image1.png`：OCR “Hello, AI world!”，正确。
- `image2.png`：真 NSA 输出“但是，安全是最重要的！”，dense 输出“但，安全很重要！”；原图文字为 “But, Safe is important!”，两者语义可接受。
- `rgba.png`：原图为 **4 颗不同颜色的骰子、白色背景**。
  - vLLM dense：4 颗骰子，正确；
  - vLLM 真 NSA：3 颗骰子、白色背景，计数错误；
  - InfiniLM：5 颗骰子、彩色条带，细节也错误。
- `vllm_helm_arch.png`：原图为 S3→持久卷、init container 等待、deployment container。
  - vLLM dense：S3 下载模型到持久卷、初始化容器等待，基本正确；
  - vLLM 真 NSA：“从持久卷下载模型并传递给部署容器”，方向/细节不完整；
  - InfiniLM 提到“阿里云容器服务、生产容器”，含图中没有的内容。

### 4.3 精度结论

- 文本精度正常，真 NSA 与 dense 一致。
- 图像主题描述均合理，但细粒度计数/文字描述在 true NSA、dense、InfiniLM 之间存在差异；**不能声称图像逐细节完全正确**。
- 这些差异不是本轮 NSA 代码改动才出现的文本级回归；vLLM dense 与 InfiniLM 两套基线在多模态预处理（prompt token 数）上也不同。建议后续单独排查 vLLM 图像预处理和官方参考之间的差异。
- 当前 vLLM prompt token 数示例：`rgba.png` 638（InfiniLM 263）、`vllm_helm_arch.png` 5423（InfiniLM 263）。

## 5. 未完成项

- 最终 5 case × 3 轮中位数尚未执行；本文件均为单轮结果。
- Mamba 性能本轮不优化。
