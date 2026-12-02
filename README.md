# Qwen2.5-1.5B × BELLE：SFT 动手实践

一个面向学习者的监督微调（Supervised Fine-Tuning，SFT）实践项目。使用 **Qwen2.5-1.5B 基础模型**、**BELLE 中文指令数据集**和 **QLoRA**，在消费级 NVIDIA 显卡上完成数据准备、微调、评估、适配器保存与终端推理。

项目采用独立 Python 模块和原生 PyTorch 训练循环，便于查看每一步如何工作。仓库仅包含 Python 版实现及文档，不包含 Notebook、原始数据、基座权重或训练后的适配器。

## 目录

- [项目流程](#项目流程)
- [项目结构](#项目结构)
- [环境准备与 requirements](#环境准备与-requirements)
- [工作目录与路径约定](#工作目录与路径约定)
- [下载数据和基座模型](#下载数据和基座模型)
- [数据准备](#数据准备)
- [模型如何加载](#模型如何加载)
- [模型训练](#模型训练)
- [评估与重载验证](#评估与重载验证)
- [终端问答](#终端问答)
- [历史实验结果](#历史实验结果)
- [常见问题](#常见问题)
- [GitHub 提交与参考资料](#github-提交与参考资料)

## 项目流程

```text
下载原始 JSONL 和基座权重
    → 清洗、按问题去重、随机抽样
    → 划分训练集和验证集
    → 构造统一模板、分词、屏蔽指令标签
    → 加载 NF4 4-bit 基座并添加 LoRA
    → 记录训练前回答和验证损失
    → 梯度累积训练、保存适配器
    → 比较训练后回答、验证适配器重载
    → 终端问答
```

训练时，指令是模型的上下文；只有回答和结束符参与损失计算。基座参数被冻结，优化器更新 LoRA 参数。

## 项目结构

本目录的内容即为 GitHub 仓库根目录：

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── run.py                  # 统一命令行入口和流程编排
├── config.py               # 路径、数据规模、训练超参数
├── environment.py          # Python、依赖、CUDA 检查
├── prompts.py              # 训练、去重、推理共用的输入模板
├── data_loading.py         # JSONL 读取、动态填充、DataLoader
├── data_processing.py      # 清洗、去重、抽样、划分、分词和标签构造
├── model_loading.py        # 本地分词器、NF4 基座和 LoRA 加载
├── training.py             # 优化器、梯度累积、调度、验证、保存
├── evaluation.py           # 验证损失、生成对比、重载结果检查
├── inference.py            # 单次问答和终端交互
├── data/                   # 下载后生成，不提交
├── hf_cache/               # 下载后生成，不提交
└── outputs/                # 运行后生成，不提交
```

各 `.py` 文件开头有功能说明，关键代码有注释。导入模块不会自动加载模型或启动训练。运行时使用标准库逐行读取 JSONL，不依赖 `datasets`。

## 环境准备与 requirements

### 已验证的环境

| 项目 | 配置 |
|---|---|
| 操作系统 | Windows，x86_64 |
| Python | 3.11；实验中为 3.11.15 |
| 显卡 | NVIDIA GeForce RTX 3060 Laptop GPU，6 GB 显存 |
| 内存 | 16 GB |
| PyTorch | 2.6.0+cu124 |
| NVIDIA 驱动 | 实验中为 592.00，支持 CUDA 12.4 运行时 |

建议预留至少 10 GB 磁盘空间，用于基座、数据、缓存和实验输出。以下安装方案针对 NVIDIA CUDA 环境；CPU、macOS/MPS 不是当前脚本已验证的运行方式。训练前关闭其他占用显存的程序。

### 创建环境并安装依赖

克隆仓库并进入仓库根目录：

```shell
git clone https://github.com/mashmello93/qwen-belle-sft.git
cd qwen-belle-sft
conda create -n qwen-belle-sft python=3.11 -y
conda activate qwen-belle-sft
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

上述 `conda` 命令可在 Anaconda Prompt 执行；已配置 Conda 的 PowerShell 也可以使用。已有验证通过的 `dl_gpu` 环境时，可以直接激活该环境，跳过重新安装。

`requirements.txt` 锁定本项目已验证的核心包版本，并包含 PyTorch CUDA 12.4 官方额外索引。它会安装 `torch==2.6.0+cu124`，而非 CPU 版本。依赖用途如下：

| 包 | 版本 | 用途 |
|---|---|---|
| torch | 2.6.0+cu124 | 张量计算、CUDA、优化器、DataLoader |
| transformers | 5.8.0 | Qwen 模型、tokenizer、生成和学习率调度 |
| peft | 0.19.1 | LoRA 创建、保存和重载 |
| accelerate | 1.13.0 | 模型加载和设备分配所需支持 |
| bitsandbytes | 0.49.2 | NF4 4-bit 量化 |
| tqdm | 4.67.3 | 训练和验证进度条 |
| numpy | 2.4.3 | 核心库的数值依赖 |
| huggingface-hub | 1.31.0 | 下载和管理模型、数据文件 |
| tokenizers | 0.22.2 | 分词后端 |
| safetensors | 0.7.0 | 权重文件读写 |

其余间接依赖由 pip 自动解析；这不是整个 Conda 环境的完整锁文件。运行 Python 脚本不需要额外安装 `datasets`、`trl`、Jupyter 或 `torchvision`。

### 验证 CUDA

```shell
nvidia-smi
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```

预期显示 `2.6.0+cu124`、`12.4`、`True`。PyTorch wheel 自带所需 CUDA 运行时；使用预编译包时通常无需单独安装 CUDA Toolkit。仍需安装兼容的 NVIDIA 驱动。`nvidia-smi` 的 CUDA Version 是驱动支持的最高 CUDA 版本，不要求与 `torch.version.cuda` 完全相同。

## 工作目录与路径约定

下文命令均在仓库根目录执行，并显式传入 **`--project-dir .`**。这样，数据、模型缓存和输出位于当前仓库内，无需原作者的绝对路径。

代码的历史默认值是脚本目录的上一级，用于兼容最初的本机目录结构。因此，请保留下文的 `--project-dir .`；只复制命令中的子命令而省略此参数，可能会访问上一级目录。

如果你仍使用最初的 `SFT动手实践/python` 结构，且 `data`、`hf_cache`、`outputs` 在其上一级，可改为 `--project-dir ..`，直接复用已有文件。

## 下载数据和基座模型

项目的训练和推理均采用本地加载。第一次运行前，需要联网完成以下下载；公开仓库通常可匿名访问，身份验证令牌是提高请求限额的可选配置。

### 1. 下载 BELLE

数据来源：[BelleGroup/train_0.5M_CN](https://huggingface.co/datasets/BelleGroup/train_0.5M_CN)。

```shell
hf download BelleGroup/train_0.5M_CN Belle_open_source_0.5M.json --repo-type dataset --revision 29c35e9b56c7fc91f04a613ed33896f7a19bad54 --local-dir ./data
```

下载后应得到 `data/Belle_open_source_0.5M.json`，约 286 MB、519,255 条记录。文件扩展名为 `.json`，内容实际是每行一条记录的 JSONL。上面的 revision 固定为本次实验使用的数据版本。

格式示意（不是数据集原文）：

```json
{"instruction": "把下面的话改写得更礼貌。", "input": "把文件发给我。", "output": "麻烦您将文件发给我，谢谢。"}
```

`instruction` 是任务要求，`input` 是可选补充内容，可以为空；`output` 是训练示范答案。

### 2. 下载 Qwen2.5-1.5B 基础版

模型来源：[Qwen/Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B)，不是 Instruct 版本。

```shell
hf download Qwen/Qwen2.5-1.5B --cache-dir ./hf_cache
```

基座权重约 3 GB。下载命令使用 Hugging Face 缓存布局，生成 `hf_cache/models--Qwen--Qwen2.5-1.5B/...`，与脚本的 `cache_dir` 保持一致。

### 3. 检查完整环境

完成数据和模型下载后运行：

```shell
python run.py check-env --project-dir .
```

该命令检查依赖版本、CUDA、显存和数据路径。模型缓存是否完整，会在后续加载 tokenizer 和权重时进一步验证。

## 数据准备

```shell
python run.py inspect-data --project-dir .
python run.py prepare-data --project-dir .
```

第一个命令统计记录并展示前三条；第二个命令执行：

1. 检查字段类型，去除空指令、空回答。
2. 按总字符数筛选短样本，相同问题保留首次出现的回答。
3. 蓄水池随机抽样，避免将全部文字载入内存。
4. 划分训练集与验证集，确保完全相同的问题不跨集合。
5. 构造模板并使用 Qwen tokenizer 重新分词。
6. 超过 token 上限的样本直接过滤，不截断答案；仅保留回答和 EOS 的标签。

默认抽取 2,000 条，划分为 1,800 条训练、200 条验证；字符限制 800，token 限制 512。处理结果保存在 `outputs/qwen2.5-1.5b-belle-python/prepared_data.json`。

训练和推理共用以下模板：

```text
### 指令：
{instruction}

{input，如非空}

### 回答：
```

准确的换行规则见 `prompts.py`。训练时在模板后拼接标准答案和 EOS；指令位置的 `labels` 为 `-100`，不参与损失计算。动态填充时也将填充标签设为 `-100`，而不会误屏蔽真正的 EOS。

结构清洗无法保证答案正确，去重也只识别相同输入。正式实验应继续抽查答案质量与近似重复样本。

## 模型如何加载

`model_loading.py` 负责以下两种加载流程：

- **训练：** 从 `hf_cache` 加载基础模型，采用 NF4 4-bit 量化、双重量化，以及支持时的 BF16 计算；冻结基座，启用梯度检查点，再创建 LoRA。
- **推理：** 加载同一基座，再读取 `adapter/` 中保存的 LoRA；适配器以 `is_trainable=False` 加载，只用于生成回答。

LoRA 作用于注意力层的 `q_proj`、`k_proj`、`v_proj`、`o_proj`，配置为 `r=8`、`lora_alpha=16`、`lora_dropout=0.05`。词嵌入不参与训练。

脚本设置离线模式并使用 `local_files_only=True`。**下载命令必须先执行**，训练与问答不会自动联网补齐文件。`adapter/` 只包含增量参数，不能脱离基座独立运行。

## 模型训练

### 先做小规模试跑

```shell
python run.py train --project-dir . --samples 32 --val-size 8 --grad-accum 4 --comparison-tokens 32 --output-dir ./outputs/smoke-run
```

试跑也会完整执行训练前生成、验证、参数更新、适配器保存和训练后比较。较短的生成上限仅用于验证流程，不适合评判完整回答质量。

### 使用默认配置训练

```shell
python run.py train --project-dir .
```

若已有配置匹配的 `prepared_data.json`，命令会复用它；否则先生成数据。默认训练参数如下：

| 参数 | 默认值 | 含义 |
|---|---:|---|
| `--samples` | 2000 | 抽样总数，包含验证集 |
| `--val-size` | 200 | 分词过滤前的验证样本数 |
| `--max-chars` | 800 | 指令、输入、回答总字符上限 |
| `--max-length` | 512 | 含回答和 EOS 的 token 上限 |
| `--seed` | 42 | 抽样、划分与参数初始化种子 |
| `--epochs` | 1 | 完整学习训练集的轮数 |
| `--batch-size` | 1 | 每个小批次样本数 |
| `--grad-accum` | 8 | 累积多少批次后更新参数 |
| `--lr` | 0.0001 | 峰值学习率 |
| `--comparison-tokens` | 96 | 训练前后对比的生成长度上限 |

默认无长度过滤损失时，共 1,800 个训练小批次、225 次参数更新。训练采用 AdamW、梯度裁剪和学习率预热后线性衰减；BF16 环境关闭梯度缩放，FP16 环境启用梯度缩放。梯度累积沿用小批次平均方式，报告的损失按回答 token 数加权。

改变数据相关参数后，要用相同参数重新运行 `prepare-data`，或指定新的输出目录，避免复用不匹配的已处理数据。完整参数说明：

```shell
python run.py train --help
```

### 输出产物

```text
outputs/qwen2.5-1.5b-belle-python/
├── prepared_data.json
├── run_config.json
├── baseline_before_sft.json
├── training_metrics.json
├── comparison_after_sft.json
└── adapter/
    ├── adapter_config.json
    ├── adapter_model.safetensors
    └── ...分词器文件
```

`adapter/` 是 LoRA 权重和分词器，不包含完整基座，也不包含优化器或学习率调度器状态。当前脚本不会自动恢复断点训练。若输出目录已有适配器，选择其他 `--output-dir` 开始新实验。

## 评估与重载验证

训练命令会自动记录训练前后验证损失，并对同样的三条验证问题生成回答。验证损失下降表示对示范答案的预测改善，不等同于所有任务的实际质量提升；生成结果应结合正确性、指令遵循、冗余和停止行为检查。

单独重新生成默认实验的比较结果：

```shell
python run.py compare --project-dir . --adapter ./outputs/qwen2.5-1.5b-belle-python/adapter --source ./outputs/qwen2.5-1.5b-belle-python/baseline_before_sft.json
```

在新进程中加载适配器，检查能否复现训练后保存的三条回答：

```shell
python run.py verify-reload --project-dir . --adapter ./outputs/qwen2.5-1.5b-belle-python/adapter --source ./outputs/qwen2.5-1.5b-belle-python/comparison_after_sft.json
```

同一环境中预期是 `3/3` 一致。其他 GPU 或软件版本可能导致数值差异，因此逐字复现只是保存与加载检查，不是全面能力评估。

## 终端问答

GitHub 仓库不附带训练好的适配器，需先执行训练。默认实验完成后，单次提问：

```shell
python run.py chat --project-dir . --adapter ./outputs/qwen2.5-1.5b-belle-python/adapter --question "用简单的话解释什么是监督微调。" --max-new-tokens 256
```

交互式问答：

```shell
python run.py chat --project-dir . --adapter ./outputs/qwen2.5-1.5b-belle-python/adapter
```

输入 `exit` 或 `quit` 退出。每次为单轮问答，不自动保存对话历史。可通过 `--input-text` 提供补充内容；`--max-new-tokens` 控制回答 token 上限。为适配首次在 6 GB 显卡上实践，输入最多允许 2,048 token。

`chat`、`compare`、`verify-reload` 的历史默认适配器路径指向旧实验 `outputs/qwen2.5-1.5b-belle/adapter`，因此本文对独立仓库的命令**始终显式传入 `--adapter`，比较和验证时同时传入 `--source`**。

仍在原始本机目录结构中、希望调用已经训练好的旧适配器时，可在 `python` 目录执行：

```shell
python run.py chat --project-dir .. --adapter ../outputs/qwen2.5-1.5b-belle/adapter
```

## 历史实验结果

以下为项目最初在 Windows、RTX 3060 Laptop 6 GB、Qwen2.5-1.5B 和 BELLE 子集上的一轮教学实验记录，作为流程参考；本仓库不附带该实验权重，重新训练的结果可能有差异。

| 项目 | 结果 |
|---|---:|
| 原始数据量 | 519,255 |
| 训练 / 验证样本 | 1,800 / 200 |
| LoRA 可训练参数 | 2,179,072，占 0.1410% |
| epoch / 参数更新次数 | 1 / 225 |
| 训练前验证 loss | 1.5638 |
| 训练后验证 loss | 1.5089 |
| 峰值 PyTorch 已分配显存 | 约 2.85 GiB |
| 三条问题重载复现 | 3/3 一致 |

部分回答减少了额外解析，风格更简洁；长回答仍可能被生成上限截断。这些结果不代表通用能力已全面提升。

模块化版本另完成过 12 条训练、4 条验证、3 次更新的小规模流程测试，验证了训练、保存、生成比较和新进程重载。默认数据处理的数量及首条训练样本也与原实验一致。

## 常见问题

### CUDA 不可用或显存不足

确认已激活正确环境，并运行上面的 CUDA 检查。当前加载器要求至少约 2.5 GiB 空闲显存，但这只是加载前的门槛，不是完整训练的显存保证。关闭占用 GPU 的 Notebook 内核或其他模型进程；必要时保持批量为 1，并降低 `--max-length` 后重新准备数据。

### 找不到本地模型或 tokenizer

确认在相同目录执行了模型下载命令，并传入 `--project-dir .`。模型缓存应位于 `hf_cache`；不能只下载适配器来代替基座。如果 `hf` 命令不可用，确认 Conda 环境已激活，并用 `python -m pip show huggingface-hub` 检查安装。

### 环境检查找不到数据文件

`check-env` 同时检查数据路径，所以应在下载 BELLE 后执行。在原本机结构中，数据位于 Python 文件夹外时，使用 `--project-dir ..`。

### 数据读取导致进程崩溃

原环境曾复现 `torch` 之后导入 `datasets` 时的 SSL 原生访问冲突。本项目采用标准库读取 JSONL，训练使用 PyTorch DataLoader；无需在模块中补回 `datasets` 或切换为 Trainer。

### Hugging Face 匿名访问或 symlink 提示

公开文件允许匿名访问，但请求限额较低；必要时可通过 `hf auth login` 登录。Windows 不支持 symlink 的提示通常只影响缓存空间效率，不表示模型加载或训练失败。

### 回答没有结束或效果不明显

达到 `--max-new-tokens` 上限会截断回答。先适当增加上限，再评估停止行为。1,800 条样本的一轮训练主要用于验证流程；进一步改善应优先检查示范答案的质量与任务一致性，再调整数据量和超参数。

### 提示已有适配器或数据配置不匹配

选择新的 `--output-dir`，或用与训练一致的数据参数重新执行 `prepare-data`。比较新实验时，也要相应更新 `--adapter` 和 `--source`。

## GitHub 提交与参考资料

将本目录内容作为仓库根目录提交即可，`.gitignore` 已排除数据、模型缓存、实验输出、Python 缓存和 Notebook。依赖和下载步骤在本文说明；读者无需获取原作者的本机路径或 Notebook。

第三方模型与数据的许可、用途限制和引用要求请分别查看其官方说明：

- [Qwen2.5-1.5B 模型卡](https://huggingface.co/Qwen/Qwen2.5-1.5B)
- [BELLE 数据集](https://huggingface.co/datasets/BelleGroup/train_0.5M_CN)
- [BELLE 项目与使用说明](https://github.com/LianjiaTech/BELLE)
- [PEFT](https://github.com/huggingface/peft)
- [Transformers](https://github.com/huggingface/transformers)
- [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes)

本项目中的实验记录和环境依赖声明不替代上述第三方许可。
