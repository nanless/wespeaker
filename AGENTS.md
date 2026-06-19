# AGENTS.md — WeSpeaker 开发指南

## 项目概述

WeSpeaker 是一个**说话人嵌入（Speaker Embedding）学习**的研究与生产工具包，主要用于**说话人验证（Speaker Verification）**和**说话人日志（Speaker Diarization）**。由 WeNet 团队维护（GitHub: wenet-e2e/wespeaker），Apache 2.0 协议。

- **语言要求**: Python 3.8+
- **核心依赖**: PyTorch >= 1.12.0, torchaudio >= 0.12.0（在 `setup.py` 里，**不在** `requirements.txt` 里）
- **关键版本锁定**: `hdbscan==0.8.37`, `umap-learn==0.5.6`（不可随意升级，聚类行为会变）
- **Python 格式化**: **yapf v0.32.0**（不是 black/ruff），CI 强制
- **Python lint**: **flake8 3.8.2**，行宽上限 **80**
- **C++ 格式化**: **clang-format**（Google 风格，缩进=2，行宽=80）
- **C++ lint**: **cpplint 1.6.1**，`CPPLINT.cfg`（仓库根目录）指定 root 为 `runtime/core`

---

## 安装（开发模式）— 两步必须按顺序执行

```bash
# 步骤 1：先安装 PyTorch（torch/torchaudio 不在 requirements.txt 里）
conda install pytorch=1.12.1 torchaudio=0.12.1 cudatoolkit=11.3 -c pytorch -c conda-forge

# 步骤 2：再安装其余依赖
pip install -r requirements.txt
pre-commit install   # 开发前必须执行一次
```

**注意**：直接 `pip install -r requirements.txt` **不会安装 PyTorch**，需先通过 conda/pip 单独安装。开发时应激活 conda 环境 `wespeaker`（或 `3dspeaker`，视本地配置而定）。

---

## 目录结构

```
wespeaker/               # 核心 Python 包
  cli/                   # CLI 入口 + Speaker 类 + Hub 模型下载
    speaker.py           # Speaker 类（extract_embedding, compute_similarity, diarize, register, recognize）
    hub.py               # 预训练模型下载（6 个模型：chinese, english, campplus, eres2net, vblinkp, vblinkf）
    utils.py             # 命令行参数解析
  models/                # 12 种模型架构路由（CAMPPlus, ERes2Net, ResNet, ECAPA_TDNN, etc）
    speaker_model.py     # 模型工厂路由器（根据 config.yaml 中 model 名字按前缀路由到具体类）
  bin/                   # 训练/推理/导出脚本（train.py, extract.py, export_onnx.py, etc）
  dataset/               # 数据加载器
  diar/                  # 说话人日志（UMAP/HDBSCAN/AHC 聚类器）
  utils/                 # checkpoint 加载、PLDA、评分工具
  ssl/                   # 自监督预训练（DINO, MoCo, SimCLR）
  frontend/              # 前端特征提取（s3prl, whisper）
runtime/                 # C++ 推理引擎（onnxruntime / MNN / Triton Server）
examples/                # 各数据集的复现配方（voxceleb, cnceleb, sre, voxconverse, diarization）
tools/                   # shell/python 数据处理辅助脚本
```

---

## 核心 API 使用方式

### CLI 入口

`setup.py` 中 `entry_points` 定义指向 `wespeaker.cli.speaker:main`：

```bash
wespeaker --task embedding --audio_file audio.wav
wespeaker --task similarity --audio_file a.wav --audio_file2 b.wav
wespeaker --task diarization --audio_file meeting.wav
```

### Python API

```python
from wespeaker import load_model, load_model_local

model = load_model('chinese')    # 自动下载到 ~/.wespeaker/
model = load_model_local('/path/to/model_dir')  # 需要 config.yaml + avg_model.pt
model.set_device('cuda:0')
embedding = model.extract_embedding('audio.wav')   # torch.Tensor
score = model.compute_similarity('a.wav', 'b.wav') # float, 范围 [0, 1]
diar_result = model.diarize('meeting.wav')
```

---

## 关键注意事项

### 1. 相似度归一化的不一致性

- `Speaker.cosine_similarity()`（`wespeaker/cli/speaker.py:194-197`）返回 `(cos+1)/2`，值域 `[0, 1]`
- Pipeline 脚本中直接使用 `sklearn.metrics.pairwise.cosine_similarity`，不归一化，值域 `[-1, 1]`
- `extract_embedding` 返回的是**未归一化的原始向量**
- **这三种值不能直接比较**

### 2. checkpoint 加载使用 strict=False

`load_checkpoint`（`wespeaker/utils/checkpoint.py:23`）使用 `strict=False`，允许部分 key 缺失或不匹配。修改模型结构后不会报错，但可能无声地失败。missing/unexpected keys 只在 logging.warning 中输出。

### 3. 模型加载约定

`load_model_local(model_dir)` 要求目录下必须有两个文件：

| 文件 | 内容 |
|------|------|
| `config.yaml` | 模型配置（含 `model` 名字和 `model_args` 参数） |
| `avg_model.pt` | PyTorch checkpoint |

`config.yaml` 中的 `model` 字段决定使用哪个模型类（`wespeaker/models/speaker_model.py:30-57`，按前缀路由到 12 个模块）。

### 4. 不要升级 hdbscan 和 umap-learn

`setup.py` 和 `requirements.txt` 均锁定 `hdbscan==0.8.37` 和 `umap-learn==0.5.6`。升级可能导致聚类行为改变。

### 5. Pre-commit 格式化/Lint

```bash
pre-commit install          # 开发前必须执行
pre-commit run --all-files  # 手动运行所有 hooks
yapf --recursive -i wespeaker/  # 单独格式化 Python
flake8 wespeaker/                # 单独 lint Python
```

配置在 `.pre-commit-config.yaml`, `.flake8`, `.clang-format`, `CPPLINT.cfg`（均在仓库根目录）。

### 6. 无测试框架

此项目**没有** pytest / tox / unittest 测试框架配置。不存在 `pytest.ini`、`tox.ini`、`conftest.py`。如要写测试需自行引入。

### 7. Audid 格式

- 支持 `.wav`, `.flac`, `.mp3`
- 内部统一 16kHz 单声道
- VAD 依赖 `silero_vad`

### 8. C++ 运行时构建

```bash
cd runtime/onnxruntime && mkdir build && cd build && cmake .. && make
cd runtime/mnn && mkdir build && cd build && cmake .. && make  # 需先下载 MNN
```

C++ 代码与 Python 包完全独立，Python 代码变更不需要关注 C++ lint。

---

## 开发命令

### 代码格式化/Lint

```bash
yapf --recursive -i wespeaker/   # Python 格式化（yapf v0.32.0）
flake8 wespeaker/                 # Python lint（flake8 3.8.2，行宽 80）
pre-commit run --all-files       # 运行全部 hooks
```

### 构建 C++ 运行时

```bash
cd runtime/onnxruntime && mkdir build && cd build && cmake .. && make
cd runtime/mnn && mkdir build && cd build && cmake .. && make
```

### 文档

```bash
cd docs && pip install -r requirements.txt && make html
```

---

## 环境变量与路径约定

### Shell 脚本的 `path.sh`

```bash
source path.sh
export PYTHONIOENCODING=UTF-8
export PYTHONPATH=../../../:$PYTHONPATH   # 将项目根目录加入 Python 路径
```

### Kaldi 风格参数解析

`tools/parse_options.sh` 提供 bash 命名参数解析：

```bash
. tools/parse_options.sh || exit 1
stage=1
stop_stage=1
# 支持 --stage 2 --stop_stage 5 等参数
```

---

## CI 工作流

### `.github/workflows/lint.yml`

三个 job：
1. **quick-checks**: 无 tab 字符、无行尾空白
2. **flake8-py3**: flake8 3.8.2 + bugbear/comprehensions/executable/pyi 插件
3. **cpplint**: cpplint 1.6.1 递归检查整个仓库

### `.github/workflows/doc.yml`

推送 main 分支时自动构建 Sphinx 文档并部署到 gh-pages。

### `.github/workflows/runtime.yml`

PR 变更 `runtime/**` 时，macOS + Ubuntu 上构建 C++ 运行时。

---

## 预训练模型下载

`Hub.get_model(lang)`（`wespeaker/cli/hub.py`）从 ModelScope 下载：

```
https://modelscope.cn/api/v1/datasets/wenet/wespeaker_pretrained_models/oss/tree
```

下载到 `~/.wespeaker/<lang>/`，解压后需包含 `avg_model.pt` 和 `config.yaml`。在中国大陆可能需要良好网络。

---

## Embedding 数据的存储格式

### 核心格式：Pickle (.pkl)

WeSpeaker 生态中所有 embedding 以 **Python pickle** 文件存储：

```python
# 单条 utterance embedding:
{
    'embedding': np.ndarray,    # 1D flattened float32 array (通常 256/512 维)
    'dataset': str,             # 数据集名称
    'speaker_id': str,          # 说话人 ID
    'utterance_id': str,        # 音频文件名（不含扩展名）
    'original_path': str,       # 原始音频路径
}

# 说话人级 embedding (平均后):
{
    'embedding': np.ndarray,    # 平均 embedding
    'dataset': str,
    'speaker_id': str,
    'num_utterances': int,
    'utterance_list': [str],    # 被平均的所有 utterance ID 列表
    'embedding_dim': int,
    'embedding_stats': {        # 统计信息
        'mean': float, 'std': float, 'min': float, 'max': float
    }
}
```

---

## examples/extract_and_conclude_similarities/v2_organized — 完整 Pipeline

### 概述

完整的说话人嵌入提取和相似度分析 pipeline，输出三个层次：
1. **说话人-说话人**相似度（哪些说话人声纹接近）
2. **utterance-utterance**相似度（同一说话人内部各录音的一致性）

### 步骤串行依赖

```
step0 (音频重采样到16kHz)
  → step1 (8卡GPU提取utterance级embedding)
    → step2 (CPU多进程计算说话人平均embedding)
      → step3 (CPU多进程计算说话人-说话人相似度)
        → step4 (CPU多进程计算每个说话人内部utterance相似度)
          → step5 (清理JSON文件减少体积)
```

**每步必须按顺序执行**，后续步骤依赖前序输出。

### 关键共享配置

- **multiprocessing 启动方式**: 所有 Pipeline 脚本必须使用 `mp.set_start_method('spawn', force=True)`（`fork` 模式会导致 CUDA 上下文继承引发死锁/OOM）
- **PYTHONPATH**: `export PYTHONPATH=../../../:$PYTHONPATH`
- **环境变量**: `PYTHONIOENCODING=UTF-8`（避免 LC_ALL=C 时 UnicodeDecodeError）
- **skip_existing**: Step 0/1/2/4 支持，扫描输出目录构建跳过集合（Set），**不做内容校验**，仅检查文件是否存在

### Step 0 — 音频重采样

- 脚本: `local/resample_audio_to_16k.py`
- 依赖: `librosa`（不在 requirements.txt 中，需单独安装）
- 关键参数: `--num_workers=16`, `--skip_existing=true`, `--backup=false`, `--res_type="fft"`

### Step 1 — 多 GPU 提取 Embedding

- 脚本: `local/extract_wespeaker_embeddings_optimized.py`
- 并行架构: `torch.multiprocessing.spawn` + `torch.distributed`(NCCL)，Rank 0 扫描文件通过 `/tmp/audio_files_list.pkl` 分发给各 GPU
- 关键参数: `--gpus="0,1,2,3,4,5,6,7"`, `--batch_size=24`, `--num_workers=6`, `--skip_existing=true`, `--random_shuffle=true`, `--random_seed=42`
- 内存优化: `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512`, `OMP_NUM_THREADS=2`

### Step 2 — 说话人平均 Embedding

- 脚本: `local/compute_speaker_embeddings_multiprocess.py`
- 关键参数: `--num_processes=$(nproc)`, `--min_utterances=1`, `--exclude_filename_prefix=voiceprint`

### Step 3 — 说话人-说话人相似度

- 脚本: `local/compute_speaker_similarities_fast.py`
- 关键参数: `--num_workers=32`, `--batch_size=100`, `--top_k=100`, `--resume=false`
- 使用 `sklearn.metrics.pairwise.cosine_similarity`（不归一化，值域 `[-1, 1]`）
- 输出包含 `similarity_matrix.npy`, `speaker_similarities.json`, `extreme_similarity_pairs.json` 等

### Step 4 — Utterance-Utterance 相似度

- 脚本: `local/compute_utterance_similarities_per_speaker.py`
- 双层并行: 外层 `ProcessPoolExecutor(num_workers=1)`（串行避免 OOM），内层 `ProcessPoolExecutor(num_workers_internal=64)`（对 >100 utterance 的说话人）
- 容错: 每个说话人最多重试 3 次（MemoryError 时自动降级），单说话人超时 4 小时，原子写入 `.tmp` + `replace`
- 关键参数: `--similarity_threshold=0.7`, `--max_utterances_limit=5000`, `--min_utterances=2`
- 输出格式: 使用 `path_to_id` 映射 + 数字 ID 引用减少 JSON 体积

### Step 5 — 清理 JSON

- 脚本: `local/remove_utterance_paths_from_json.py`
- 移除 `utterance_paths` 字段减小体积

### 重要提醒

- `examples/extract_and_conclude_similarities/v2_organized/wespeaker/` 是 `wespeaker` 包的完整副本，通过 `PYTHONPATH` 找到。修改 pipeline 时注意区分副本和主包。
- Pipeline 额外依赖 `librosa`（音频重采样）。`soundfile` 和 `scikit-learn` 已在 `requirements.txt` 中。
- 不同模型 embedding 维度不同（ResNet34=256, ResNet221=512, ERes2Net=256），存储和比较时需确保使用同一模型。
