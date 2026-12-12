# Qwen3.5-MoE 训练指南（HyperParallel）

Qwen3.5-MoE 是文本 MoE 模型。本目录是它在 HyperParallel 下的原生实现，
支持用 HF 配置与 checkpoint 参数名直接加载，并用模型族拼装解码器。
推荐起点是 [`recipe/qwen3_5_moe.yaml`](recipe/qwen3_5_moe.yaml)。

> **Recipe 范围**：完整模型（未裁剪）；支持预训练权重加载，但本文已验证的是随机初始化；
> 支持真实语料，但本文已验证的是合成数据；常规训练，不含 benchmark-only 设置。
> `--model.force_hf=true` 可切回原生 Transformers 实现做对照。

## 1. 支持范围与已验证 recipe

| Recipe | 用途 | 硬件与规模 | 并行配置 | 验证状态 |
| --- | --- | --- | --- | --- |
| [`qwen3_5_moe.yaml`](recipe/qwen3_5_moe.yaml)（启动脚本 [`run.sh`](recipe/run.sh)） | 文本预训练 / 微调 | 910B3，每卡 64GB HBM；单机 1 卡或 8 卡 | 单卡 `tp=1 cp=1 fsdp=1`；8 卡 `tp=2 cp=1 fsdp=4` | 短跑启动 + 数值等价性；官方权重、收敛、性能未验证 |

验证状态只表示已有的证据等级：启动检查、短跑正确性、吞吐测量、收敛评估。
配置未经验证时会明确标注；仅实现了模型并不等于该 recipe 或并行组合已被支持。

| 能力 | 状态与已验证范围 |
| --- | --- |
| FSDP / HSDP | FSDP 已验证（8 卡，`dp_shard_size=4`）；HSDP 未验证 |
| TP / CP / EP / PP | TP=2 已验证（8 卡）；CP=2 当前不支持（见 §6）；EP、PP 未验证 |
| 混合精度 | 参数 bf16、归约 fp32（recipe 值），已验证 |
| MoE 路由辅助损失 / padding | `attention_mask` 与 `token_valid_mask` 均已验证可排除 padding（§5.3） |
| 激活重算 / offload | recipe 为 `activation_checkpoint.mode: off`；其它模式未验证 |
| 权重保存 / 续训 / 导出 | 未验证；recipe 默认 `checkpoint.save_ckpt: false` |

## 2. 环境与资产准备

### 环境

按 [安装指南](../../../docs/installation.md) 准备基础环境，再对齐下表。表中是实际跑通验证的组合，
不是完整的支持版本范围。

| 组件 | 已验证版本或要求 |
| --- | --- |
| HyperParallel | 提交 `b8c2318d` 加本目录改造 |
| 设备与显存 | Ascend 910B3；每逻辑设备 64GB HBM；单机 8 卡 |
| Python | 3.10.12 |
| PyTorch / torch_npu | 2.13.0+cpu / 2.13.0 |
| CANN | 9.2.1（`ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.2.1`） |
| Transformers | 5.19.0 |
| 额外编译依赖 | `pybind11>=2.12.0`、Python 开发头文件（如 `python3.10-dev`）、C++ 工具链 |
| 额外算子 | `triton-ascend 3.2.0`（已安装，但未能解锁 CP，见 §6） |

训练启动有一个硬前置：Trainer 第一次 import 数据集模块时会**就地编译** Indexed Dataset 的
C++ helper（`hyper_parallel/data/offline/csrc`）。缺 `pybind11` 报 `pybind11/numpy.h: No such file`，
缺头文件报 `Python.h: No such file`，两者最终都表现为
`ModuleNotFoundError: hyper_parallel.data.offline._indexed_helpers_cpp`。编译产物 `*.so` 已被 `.gitignore` 覆盖。

`transformers` 的 `causal_conv1d` 与 `flash-linear-attention` 缺失时会回退到参考实现，
结果正确但更慢。

### 模型权重与 tokenizer

- 模型来源与版本：由 `model.pretrained_model_name_or_path` 指定；recipe 里是占位路径
  `/path/to/qwen3_5_moe_checkpoint`，使用前必须替换为本地目录或仓库 id。
- 必需文件：`config.json`、权重分片、tokenizer 文件（`tokenizer.json` 或 `vocab`/`merges`）。
- 权重格式：safetensors，`model.torch_dtype: bfloat16`；加载时 `model_init_dtype: float32`。
- 加载行为：支持完全离线的本地目录。本机的 `huggingface.co` 直连不可达，
  离线运行前必须把全部资产落地，否则会在加载权重或数据集时失败。
- tokenizer：本 recipe 没有为 tokenizer 单独指定路径，实际与模型路径一致。
  若 tokenizer 与模型目录不同，需要显式覆盖 `dataset.model_assets.tokenizer` 的
  `from_pretrained` 参数（实现见 `hyper_parallel/data/text/build_tokenizer.py`）。

### 训练数据

- 数据集：`Salesforce/wikitext`，`config_name: wikitext-103-raw-v1`。
- 格式与字段：在线 mapping 数据集，`data_transform.data_type: plaintext`，文本字段为 `text`。
- 预处理：按 `data_config.max_seq_len: 2048` 切窗，`labels_are_shifted: true`，
  attention mask 在 dataloader 内生成；`dataloader.min_buffered_samples: 32`。
- 示例数据：`dataset.data_path` 也可以指向本地 jsonl（每行 `{"text": "..."}`）。
  本文验证用的是合成 jsonl，只用于验证链路能跑通，不代表真实语料上的训练效果。

短跑时需要满足两个约束：样本长度要能凑出完整 batch（太短会出现“无 batch”报错）；
`training.global_batch_size` 必须能被 `micro_batch_size × dp_world_size` 整除。

## 3. 快速开始

在仓库根目录执行，并先准备好环境与资产。

### 单机 recipe

单卡：

```bash
export HP_MODEL_DIR="/absolute/path/to/qwen3_5_moe_checkpoint"
export HP_DATA_PATH="/absolute/path/to/train.jsonl"   # 也可省略，改用 recipe 的 Salesforce/wikitext
torchrun --standalone --nproc_per_node=1 \
  examples/training_demo/train_text.py \
  hyper_parallel/models/qwen3_5_moe/recipe/qwen3_5_moe.yaml \
  --model.pretrained_model_name_or_path="${HP_MODEL_DIR}" \
  --dataset.data_path="${HP_DATA_PATH}" \
  --training.max_steps=50
```

本文 §5 的 50 步观测结果，就是用「本地 tiny checkpoint + 本地合成 jsonl + 上面的命令」得到的。

也可以直接用启动脚本，它等价于上面的单卡调用：

```bash
bash hyper_parallel/models/qwen3_5_moe/recipe/run.sh --single
```

单机 8 卡（脚本默认 `tp=1 cp=1 ep=2 fsdp=4`）：

```bash
bash hyper_parallel/models/qwen3_5_moe/recipe/run.sh --distributed
```

已验证的 8 卡 TP 组合需要显式改并行度：

```bash
torchrun --standalone --nproc_per_node=8 \
  examples/training_demo/train_text.py \
  hyper_parallel/models/qwen3_5_moe/recipe/qwen3_5_moe.yaml \
  --model.pretrained_model_name_or_path="${HP_MODEL_DIR}" \
  --dataset.data_path="${HP_DATA_PATH}" \
  --training.max_steps=50 --training.global_batch_size=4 \
  --accelerator.tp_size=2 --accelerator.cp_size=1 --accelerator.ep_size=1 \
  --fsdp_config.dp_shard_size=4
```

切回原生 Transformers 实现做对照，只加一个开关：

```bash
torchrun --standalone --nproc_per_node=1 \
  examples/training_demo/train_text.py \
  hyper_parallel/models/qwen3_5_moe/recipe/qwen3_5_moe.yaml \
  --model.pretrained_model_name_or_path="${HP_MODEL_DIR}" \
  --dataset.data_path="${HP_DATA_PATH}" \
  --model.force_hf=true --training.max_steps=50
```

### 多机 recipe

本目录的 `run.sh` 只封装了 `--standalone` 单机启动，**不提供多机入口**。
多机需要自行用 `torchrun --nnodes --node_rank --master_addr --master_port` 调用
`examples/training_demo/train_text.py`，并保证每个节点上的资产与配置一致。
world size 必须满足 `world = dp × cp × tp × pp`，FSDP 的 `dp_shard_size` 摊在 `dp × cp` 上
（规则见 `hyper_parallel/distributed/mesh.py`）。多机路径本文未验证。

### 一次成功运行的样子

- 完成：跑到设定步数（上例 50 步）并以 0 退出。
- 训练信号：`training/foundation_loss` 与 `training/grad_norm` 为有限值；
  4 层 tiny 配置下 loss 约 4.75，随步数缓慢下降。
- 日志：训练进度行在 stdout，字段包括 `step`、`training/foundation_loss`、
  `training/grad_norm`、`performance/step_time`。
- checkpoint：recipe 默认 `checkpoint.save_ckpt: false`，本次短跑不落盘。

短跑只说明上述链路可用；数值正确性、收敛与吞吐需要单独评估（见 §5）。

## 4. 完整训练与常见配置修改

完整训练只需把步数换成真实预算，并使用真实语料与目标初始化方式：

```bash
torchrun --standalone --nproc_per_node=8 \
  examples/training_demo/train_text.py \
  hyper_parallel/models/qwen3_5_moe/recipe/qwen3_5_moe.yaml \
  --model.pretrained_model_name_or_path="${HP_MODEL_DIR}" \
  --dataset.data_path=/absolute/path/to/train.jsonl \
  --training.epochs=1
```

| 设置 | recipe 当前值 | 修改方式 | 约束 |
| --- | --- | --- | --- |
| 模型与 tokenizer 路径 | 占位路径 | `--model.pretrained_model_name_or_path` | tokenizer 默认跟随模型路径 |
| 数据集与预处理 | `Salesforce/wikitext`，`wikitext-103-raw-v1` | `--dataset.data_path`、`--dataset.data_config.*` | 本地 jsonl 需含 `text` 字段 |
| 序列长度 | `max_seq_len: 2048` | `--dataset.data_config.max_seq_len` | CP>1 时需能被 `cp × 2` 整除 |
| 全局 / 微批大小 | `global_batch_size: 1`、`micro_batch_size: 1` | `--training.global_batch_size`、`--training.micro_batch_size` | 需能被 `mbs × dp` 整除 |
| 并行配置 | `tp=1 cp=1 ep=1 pp=1`；`dp_shard_size: 1` | `--accelerator.*`、`--fsdp_config.dp_shard_size` | 满足 `world = dp × cp × tp × pp` |
| 精度 / 重算 / offload | 参数 bf16、归约 fp32；`activation_checkpoint: off` | `--fsdp_config.mix_precision.*`、`--activation_checkpoint.mode` | 组合未验证的部分见 §6 |
| 权重保存 / 续训 | `save_ckpt: false`，目录 `./outputs/qwen3_5_moe/checkpoints` | `--checkpoint.save_ckpt`、`--checkpoint.checkpoint_dir` | 续训未验证 |

通用字段定义见 [Trainer YAML 配置说明](../../../docs/guide/trainer/yaml_config.md)。
把 recipe 迁移到其它规模时，只调整到已验证或明确支持的组合，不要默认“能启动就等于支持”。

## 5. 验证结果

| 验证 | 配置与方法 | 结果 | 证据 |
| --- | --- | --- | --- |
| 短跑启动（单卡） | 4 层 tiny、随机初始化、合成数据，910B3 × 1，50 步 | 完成，loss 4.8579 → 4.7459 | §5.1 |
| 短跑启动（8 卡） | 同上，`tp=2 cp=1 fsdp=4`，910B3 × 8，50 步 | 完成，loss 4.8600 → 4.7464 | §5.1 |
| 数值正确性 | HF vs HP，2 层 tiny，fp32 与 bf16，100 步 | 通过（MAE/MRE 见表） | §5.2 |
| 同拓扑单卡对照 | HF vs HP，4 层 tiny，bf16，50 步 | loss MAE 3.03e-03 / MRE 0.063% | §5.2 |
| 路由辅助损失与 padding | tiny，`output_router_logits=True`，尾部 4 个 padding token | 掩码后 aux loss 与无 padding 完全一致，梯度全有限 | §5.3 |
| 收敛 | — | 未评估 | — |
| 权重续训 | — | 未运行 | — |

### 5.1 多卡并行启动

4 层 tiny 配置（`linear_attention` / `full_attention` 各两层），50 步，单机 8 × 910B3：

| 场景 | 并行度 | 结果 |
| --- | --- | --- |
| HF 单卡 | `tp=1 cp=1 dp=1` | 通过，loss 4.8579 → 4.7476 |
| HP 单卡 | `tp=1 cp=1 dp=1` | 通过，loss 4.8579 → 4.7459 |
| HP 8 卡 | `tp=2 cp=1 fsdp=4` | 通过，loss 4.8600 → 4.7464 |
| HF 8 卡 | `tp=1 fsdp=8` | 通过，loss 4.8593 → 4.7490 |
| HF 8 卡 + TP=2 | `tp=2 cp=1 fsdp=4` | 不支持：融合专家权重 + TP 触发守卫 |
| HP 8 卡 + CP=2 | `tp=2 cp=2 fsdp=4` | 不支持：GDN 默认 eager backend |

`tp=2 / cp=2 / fsdp=4` 在 8 卡上**度数是合法的**：`world = dp × cp × tp`，
8 卡时 `dp=2`，FSDP shard 摊在 `dp × cp = 4` 上，正好等于 4。
但 `cp=2` 当前跑不了，原因见 §6。HF 实现只在 FSDP 下支持多卡，TP>1 会被拒绝。

### 5.2 数值正确性

口径与上游模型族一致：同一份初始权重、同一份数据、同一优化器，逐步记录 **loss** 与
**裁剪前全局梯度 L2 范数**，按 `MAE ≤ 0.01` 或 `MRE ≤ 1%` 验收。

- 配置：`vocab_size=128`，`hidden_size=64`，`intermediate_size=128`，`moe_intermediate_size=32`，
  2 层（`linear_attention` + `full_attention`），4 专家 top-2，`batch=2`，`seq=24`，dropout 全 0。
- 精度：`float32`（严格等价性）与 `bfloat16`（与 recipe 的 `torch_dtype` 一致）。
- 优化器：AdamW，`lr=1e-3`，`betas=(0.9, 0.999)`，`eps=1e-8`；步数 100，`seed=1234`。
- 对齐方式：HF 用 `seed=1234` 构造并 `save_pretrained`，按发布布局取回权重，再经
  `_weight_conversions` 写入 HP 模型（转换参考
  `tests/ut/models/qwen3_5_moe/test_modeling_qwen3_5_moe.py::_converted_state`）。
- 指标定义：`MAE = mean(|hp - hf|)`，`MRE = mean(|hp - hf| / |hf|)`。

| 精度 | 指标 | MAE | MRE | 最大绝对差 | 第 1 步 | 第 100 步 |
| --- | --- | --- | --- | --- | --- | --- |
| float32 | Loss | 7.82e-07 | 1.61e-05% | 3.34e-06 | 4.86811638 | 4.89527512 |
| float32 | 裁剪前梯度范数 | 2.08e-06 | 1.19e-04% | 2.91e-05 | 1.90337086 | 1.72966111 |
| bfloat16 | Loss | 1.17e-03 | 2.39e-02% | 4.04e-03 | 4.86768055 | 4.89341497 |
| bfloat16 | 裁剪前梯度范数 | 2.17e-03 | 1.24e-01% | 1.21e-02 | 1.90448153 | 1.74231112 |

四行都远低于验收线；bf16 的偏差比 fp32 大两个量级，符合低精度舍入的预期，100 步内没有累积漂移。
两边参数切分本身不同（HF 保留 `q/k/v_proj`，HP 融合为 `linear_qkv`），
梯度范数对切分方式不敏感，所以可以直接比对。

同拓扑单卡对照（同权重、同数据、同 seed、bf16、50 步）：loss `MAE 3.03e-03` / `MRE 0.063%`，
裁剪前梯度范数 `MAE 1.05e-02` / `MRE 0.29%`。梯度范数的 MAE 略高于 0.01，但 MRE 远低于 1%，
按「MAE ≤ 0.01 或 MRE ≤ 1%」通过；偏差来自 bf16 下的算子顺序差异，50 步内没有发散。

**证据边界**：以上是随机初始化 + 随机/合成数据下的数值等价性与链路验证，
不等同于官方 checkpoint 在真实语料上的训练精度验收。

### 5.3 MoE 路由辅助损失与 padding

`output_router_logits=True` 时，总损失为 `CE + router_aux_loss_coef × aux_loss`。
辅助损失只应统计有效 token，否则 padding 会污染专家负载均衡目标，并可能经零激活归一化产生异常梯度。

tiny 配置（2 层、4 专家 top-2），同一批 16 个 token，在尾部补 4 个 padding token：

| 输入 | aux loss |
| --- | --- |
| 无 padding | 2.02417183 |
| padding + `attention_mask` | 2.02417183 |
| padding + `token_valid_mask` | 2.02417183 |
| padding + 两个掩码 | 2.02417183 |
| padding + 无掩码 | 2.01526809 |

结论：

- `attention_mask` 已能正确排除 padding。
- `token_valid_mask` 现在会被 `forward` 接收，并与 `attention_mask` 相乘后传给辅助损失；
  之前它被 `**kwargs` 静默吞掉，padding 会进入路由目标（见上表最后一行）。
- 带 padding 且带掩码时反向传播，34 个张量的梯度全部有限，没有 `rms_norm_eps=1e-6` 下的溢出。
- 单测覆盖见 `tests/ut/models/qwen3_5_moe/test_router_aux_and_padding.py`。

当前在线文本 collate 不产出 `token_valid_mask`；这条修复针对会提供该字段的预填充数据集。

### 5.4 性能

未测量。本文的运行日志里能看到 `performance/step_time` 与 `performance/tokens_per_second`，
但那是 4 层 tiny 配置的数字，不能代表模型级别的吞吐或显存表现，因此不作为性能结论。

## 6. 限制与故障排查

| 症状 | 原因 / 检查 | 处理 |
| --- | --- | --- |
| `ModuleNotFoundError: hyper_parallel.data.offline._indexed_helpers_cpp` | 缺 `pybind11` 或 Python 开发头文件 | 安装 `pybind11>=2.12.0` 与 `python3.10-dev` 后重跑 |
| `Online repeat=true source produced no batches on this rank` | 样本太短凑不出序列，或 tokenizer 编码为空 | 加长样本；确认 tokenizer 的 `encode` 返回非空 |
| `global_batch_size ... must be divisible by micro_batch_size * dp_world_size` | 全局批大小与数据并行度不匹配 | 按 `dp` 调整 `global_batch_size` |
| `NotImplementedError: GDN state CP requires Triton or Ascend C` | 原生模型构造线性注意力层时用默认 `eager` backend | 当前不支持 CP>1；需给原生模型补 `backend` 与 `plan_overrides` |
| `ValueError: GQA CP factors must multiply to accelerator.cp_size` | 全注意力层的 CP 子因子未配置 | 需在 recipe 里补 CP wrapper 的 `plan_overrides` |
| `Detected ... fused MoE expert weight(s) ... declared with TP sharding` | HF 实现 + TP>1 | TP 场景改用 HP 原生实现；HF 只用 FSDP |
| CPU 前向报 `npu::npu_moe_token_permute` 不在 CPU 后端 | MoE 前向依赖 `torch_npu` 算子 | 在 Ascend 设备上运行 |
| 预填充数据集上 router 辅助损失偏高 | 只提供 `token_valid_mask`、没有 `attention_mask` | 模型已接收 `token_valid_mask` 并与 `attention_mask` 相乘；确认 batch 里字段名正确 |

其它限制：

- 官方权重与官方语料的对齐未验证；本文所有数值来自 tiny 配置。
- `recipe/` 用单数，与仓库内其它家族的 `recipes/` 不同；这是与上游模型族模板
  （`models/qwen3/recipe/`）保持一致的有意选择，其它家族是否迁移另行安排。
- 当前只有中文版。按 #1518 的要求应提供英文默认版与同步的 `README.zh.md`，英文版待补。

## 进一步阅读

- [主 recipe](recipe/qwen3_5_moe.yaml) 与 [启动脚本](recipe/run.sh)
- [安装指南](../../../docs/installation.md)
- [Trainer YAML 配置说明](../../../docs/guide/trainer/yaml_config.md)
- [常见问题](../../../docs/faq.md)
- 实现入口（开发者参考）：`modeling_qwen3_5_moe.py`、`qwen3_5_moe_spec.py`；
  回归测试在 `tests/ut/models/qwen3_5_moe/`。
