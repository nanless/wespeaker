# AGENTS.md — WeSpeaker 开发指南

> 本文件是 **fork 专有**（上游 `wenet-e2e/wespeaker` 没有此文件）。
> 最近一次上游同步：2026-10-21，把 `1d4164b..9fecd6c`（23 个上游提交）合入，
> 同时保留本 fork 的 15 个本地提交。详见 `.ai/sync-report.md`（不纳入版本库）。
> 
> **专属 conda 环境 `wespeaker` 已建好**（Python 3.9 + torch 2.7.1+cu126，2×A800 可用）。
> 所有命令请在**该环境里**执行，不要用 base / `3dspeaker` / 系统 python3。见「专属 Conda 环境」一节。

## 项目概述

WeSpeaker 是一个**说话人嵌入（Speaker Embedding）学习**的研究与生产工具包，主要用于**说话人验证（Speaker Verification）**和**说话人日志（Speaker Diarization）**。由 WeNet 团队维护（GitHub: wenet-e2e/wespeaker），Apache 2.0 协议。

- **语言要求**: Python 3.8+（本仓库的**专属 conda 环境**用 Python 3.9，见下节）
- **核心依赖**: PyTorch >= 2.0.0, torchaudio >= 2.0.0（在 `setup.py` 里，**不在** `requirements.txt` 里）
- **上游推荐版本**: torch 2.7.1 + torchaudio 2.7.1（见 README「Install for development」）
- **聚类依赖**: `hdbscan>=0.8.40`、`umap-learn==0.5.6`（上游已把 hdbscan 从 `==0.8.37` 放宽到 `>=0.8.40`；
  若要复现 2025 年前的 diarization 聚类结果，请在环境里手动锁 `hdbscan==0.8.37`）
- **Python 格式化**: **yapf v0.32.0**（不是 black/ruff），pre-commit 强制
- **Python lint**: **flake8 3.8.2**，`.flake8` 中 `max-line-length=80` 但 **`E501` 被忽略**，
  真正生效的是 bugbear 的 **`B950`（> 88 列才报错）**
- **C++ 格式化**: **clang-format**（Google 风格，缩进=2，行宽=80）
- **C++ lint**: **cpplint 1.6.1**，`CPPLINT.cfg`（仓库根目录）指定 root 为 `runtime/core`

---

## 专属 Conda 环境（唯一）— 所有操作都在这里跑 ★

本仓库有**专属 conda 环境 `wespeaker`**。**所有开发 / 训练 / 推理 / pipeline 命令都必须在这个
环境里执行**；不要用 `base`，不要用 `3dspeaker`（那是 3D-Speaker 项目的环境），也不要用系统
`python3`（系统 python 是 3.8.10，**没有 torch**）。

| 项 | 值 |
|---|---|
| conda 安装 | `/root/miniforge3`（miniforge，conda 25.5.1） |
| 环境名 | `wespeaker` |
| 环境路径 | `/root/miniforge3/envs/wespeaker` |
| Python | 3.9.25 |
| torch / torchaudio | **2.7.1+cu126**（与上游 README 推荐版本一致） |
| GPU | 2 × NVIDIA A800-SXM4-80GB，`torch.cuda.is_available() == True`（已验证） |
| 安装形态 | `pip install -r requirements.txt` + 3 类 fork 额外依赖 + **editable 安装本仓库** |

### 激活（交互式 shell）

```bash
source /root/miniforge3/etc/profile.d/conda.sh   # 非交互 shell 里必须先 source 这一句
conda activate wespeaker
python -V        # 期望 Python 3.9.25
```

> `conda` 默认不在 PATH 上，所以必须显式 `source .../conda.sh`。

### 非交互式调用（脚本 / CI / agent 里最稳，不依赖 activate）

```bash
/root/miniforge3/envs/wespeaker/bin/python  ...
/root/miniforge3/envs/wespeaker/bin/pip     ...
/root/miniforge3/envs/wespeaker/bin/wespeaker --task embedding --audio_file a.wav
/root/miniforge3/envs/wespeaker/bin/pytest  ...   # 若以后引入测试
```

### 环境自检（3 秒）

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
python -c "import wespeaker; print(wespeaker.__file__); print(wespeaker.load_model_local)"
wespeaker --help | head -3          # CLI 入口（editable 安装，改代码立即生效）
```

### 规则（重要）

1. **装包一律用 `pip`，不要用 `conda install`** —— 否则可能把 pip 装的 torch 换成 conda 版本，
   整个环境会坏。确需 conda 包时先 `conda list` 看清影响。
2. 本项目 `requirements.txt` 钉死了 `numpy==1.22.4` / `scipy==1.10.0` / `matplotlib==3.5.1`。
   装新包时如果 pip 要升级 numpy/scipy，请加约束（否则 `librosa`/`pandas` 会把 numpy 抬到 2.x）：
   ```bash
   pip install "numpy==1.22.4" "scipy==1.10.0" <你要装的包>
   ```
   例如装 `librosa/seaborn` 时用：`pip install "numpy==1.22.4" "scipy==1.10.0" "pandas==2.1.4" librosa seaborn`
3. 环境里的 `wespeaker` 是 **editable 安装**（`pip install -e . --no-deps`），
   `import wespeaker` 直接指向本仓库源码，**改完代码不用重装**。
4. `s3prl` 导入较慢（约 5–15 s）且会打印 `ESPnet is not installed ...`、`set_audio_backend is
   deprecated` 之类告警，属正常现象；因为 `frontend` 包会被所有入口间接导入（见 `P2`），
   所以 `wespeaker --help` 也会有几秒延迟。
5. 没有 GPU 时在 CLI 上加 `--device cpu`；pipeline 脚本用 `--gpus 0` 之类的参数。

### 从零重建（换机器 / 环境被删时）

```bash
source /root/miniforge3/etc/profile.d/conda.sh
conda create -n wespeaker python=3.9 -y
conda activate wespeaker

# ① 先装 torch（torch/torchaudio 不在 requirements.txt 里）
pip install torch==2.7.1 torchaudio==2.7.1          # 会带 CUDA 12.6 运行时库

# ② 项目依赖（严格按 pin）
pip install -r requirements.txt
pip install --no-build-isolation torchnet==0.0.4    # 上游把 torchnet 移出了 requirements

# ③ fork pipeline 额外的依赖（不在 requirements.txt 里，注意带上 numpy/scipy/pandas 约束）
pip install "numpy==1.22.4" "scipy==1.10.0" "pandas==2.1.4" \
    librosa fastcluster seaborn ten-vad

# ④ editable 安装本仓库（--no-deps：依赖已在 ①②③ 装好）
pip install --no-deps -e .

# ⑤ 开发钩子
pre-commit install
```

> 完整版本快照（`pip freeze`）见 `.ai/env.md`。当前环境已验证：
> `import wespeaker` 通过、`wespeaker --task embedding` 端到端出 256 维 embedding、
> 与同步前代码的 embedding **逐位相同**（见 `.ai/sync-report.md` §6）。

---

## 安装（开发模式）

> **专属环境 `wespeaker` 已经建好，日常不需要重装**；只有换机器/环境损坏时才执行下面的
> 「从零重建」（已移到上一节）。日常只需：
>
> ```bash
> source /root/miniforge3/etc/profile.d/conda.sh && conda activate wespeaker
> ```

如需在**别的机器**上复刻，等价于：

```bash
# 步骤 1：先安装 PyTorch（torch/torchaudio 不在 requirements.txt 里）
pip install torch==2.7.1 torchaudio==2.7.1
conda install -c conda-forge sox                          # speed perturb 需要

# 步骤 2：再安装其余依赖
pip install -r requirements.txt
# README 提示：torchnet 的 setup 需要 pkg_resources，需绕过 pip build isolation
pip install --no-build-isolation torchnet==0.0.4
pre-commit install   # 开发前必须执行一次
```

**注意**：
1. 直接 `pip install -r requirements.txt` **不会安装 PyTorch**，需先单独安装。
2. `requirements.txt` 在同步上游后**新增**了 `setuptools<=81`、`importlib-metadata`、
   `openai-whisper`、`peft`、`accelerate`，并**移除了** `torchnet`（`pip install .` 不再自动装它，
   但 `wespeaker/utils/executor.py` / `wespeaker/bin/train.py` 训练路径仍会 `import torchnet`，
   所以训练环境必须按上面的方式手动补装）。
3. `w2vbert` 前端需要 `transformers` + `peft`（peft 会带进来 transformers）；只跑 fbank 路径
   （本 fork 的相似度 pipeline）时**不需要**它们 —— 见「fork 与上游的差异 P2」。

---

## 目录结构

```
wespeaker/               # 核心 Python 包
  cli/                   # CLI 入口 + Speaker 类 + Hub 模型下载
    speaker.py           # Speaker 类（extract_embedding, compute_similarity, diarize, register, recognize）
    hub.py               # 预训练模型下载（7 个模型：chinese, english, campplus, eres2net,
                         #   vblinkp, vblinkf, w2vbert2_mfa）
    utils.py             # 命令行参数解析（含 --w2vbert2_mfa；window_type 只有 Python API）
  models/                # 15 个模型家族的路由（见 speaker_model.py:32-63）
    speaker_model.py     # 模型工厂路由器（根据 config.yaml 中 model 名字按前缀路由）
  bin/                   # 训练/推理/导出脚本（train.py, extract.py, export_onnx.py, ...）
  dataset/               # 数据加载器（支持 fbank / tfmel 参数体系）
  diar/                  # 说话人日志（UMAP/HDBSCAN/AHC 聚类器）
  utils/                 # checkpoint 加载、PLDA、评分工具、scheduler
  ssl/                   # 自监督预训练（DINO, MoCo, SimCLR）
  frontend/              # 前端特征提取（s3prl, whisper_encoder, tfmel, [w2vbert 可选]）
runtime/
  core/                  # ★真正的 C++ 实现（30 个文件：speaker/ frontend/ utils/ cmake/）
  onnxruntime/           # 只是构建壳：CMakeLists.txt + README + 指向 core 的符号链接
  mnn/                   # 同上（符号链接到 core）
  server/                # Triton Server / gRPC 服务（20 个文件）
examples/                # 各数据集的复现配方（voxceleb, cnceleb, sre, voxconverse, diarization）
tools/                   # shell/python 数据处理辅助脚本（含 merge_lora.py）
```

> 注意：`runtime/onnxruntime/{bin,cmake,frontend,speaker,utils}` 都是**指向 `runtime/core/` 的符号链接**，
> 改 C++ 请改 `runtime/core/`。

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
from wespeaker import load_model, load_model_pt, load_model_local

model = load_model('chinese')                  # hub 名 → 自动下载到 ~/.wespeaker/
model = load_model('/path/to/model_dir')       # 本地目录也行（上游统一了 API）
model = load_model_local('/path/to/model_dir') # 兼容别名，等价于上一行（fork 保留）
model = load_model_pt('/path/to/model_dir')    # 只返回 nn.Module，可当第三方模型用

model.set_device('cuda:0')
model.set_window_type('hamming')               # 新增，仅 Python API：'hamming' | 'povey' 等
                                               # （campplus/eres2net 在 CLI 里被上游改成 'povey'）
embedding = model.extract_embedding('audio.wav')   # torch.Tensor，未归一化
score = model.compute_similarity('a.wav', 'b.wav') # float，范围 [0, 1]
diar_result = model.diarize('meeting.wav')
```

> **API 重命名（同步上游后）**：
> `Speaker.compute_fbank` → **`Speaker.compute_features`**，
> `Speaker.extract_embedding_feats` → **`Speaker.extract_embedding_from_feats`**。
> 这两个旧名上游**没有**保留别名；本 fork 的脚本没有直接调用它们，所以不受影响。
> `load_model_local` 上游已删除，本 fork 用一行别名保留（见下文 P1b）。

---

## 关键注意事项

### 1. 相似度归一化的不一致性

- `Speaker.cosine_similarity()`（`wespeaker/cli/speaker.py:193-196`）返回 `(cos+1)/2`，值域 `[0, 1]`
- Pipeline 脚本中直接使用 `sklearn.metrics.pairwise.cosine_similarity`，不归一化，值域 `[-1, 1]`
- `extract_embedding` 返回的是**未归一化的原始向量**
- **这三种值不能直接比较**

### 2. torchaudio 波形尺度与 fork 的 `* (1 << 15)` 补丁 ★

这是本 fork 最容易踩的坑，务必理解（结论经过上游同步时的逐版本核对）：

- `kaldi.fbank()` **期望输入是 int16 幅度**（约 `[-32768, 32767]`）；它内部**没有**乘 `1 << 15`
  （torchaudio 各版本 `compliance/kaldi.py` 均如此）。C++ runtime 同样是 int16 尺度
  （`runtime/core/frontend/feature_pipeline.cc:52` 只做 `static_cast<float>`，不除 32768），
  所以 Python 与 C++ 的约定一致。
- `torchaudio.load(..., normalize=False)` 的语义**随版本变化**，这是坑的根源：
  | torchaudio 版本 | 行为 |
  |---|---|
  | <= 2.8（含 README 推荐的 2.7.1） | `normalize=False` **生效**：整数 WAV 返回 **int16 dtype** 张量（int16 幅度）；**但 FLAC/MP3/float-WAV 始终解码成 `[-1, 1]`** |
  | >= 2.9（TorchCodec 后端） | `normalize` 被**忽略并告警**，永远返回 `[-1, 1]` |
- 因此本 fork 在 `compute_features()` 的 **fbank 分支**里加了
  `wavform = wavform * (1 << 15)`（`wespeaker/cli/speaker.py:89-98`，标注 `fork-patch`）。
  它的实际作用是**混合格式尺度归一器**：对 flac/mp3/float-WAV 把 `[-1,1]` 抬到 int16 尺度；
  对 int16-WAV（在 old torchaudio 下）则是"多乘一次"，但见下条。
- **只加在 fbank 分支**：`w2vbert` / `tfmel` 等神经网络前端要的是 `[-1, 1]` 原始波形。
- 为什么多乘一次通常无害：fbank 是"线性滤波 + 取 log"，波形乘常数 g 会让每个 mel bin
  的 log 值整体平移 `2·ln g`（`2·ln 32768 ≈ 20.79`），而 CMN（`cmn=True` 减去时间均值）
  会精确抵消这个常数。所以 `extract_embedding` 路径数值上等价。
  **唯一不等价的地方**：`kaldi.fbank` 对能量做 `max(x, 1.19e-7)` 下限截断（数字静音帧），
  以及 `--diar_subseg_cmn False` 这类关闭 CMN 的路径。
- **结论：不要删这一行**。它同时做到"保持 fork 历史计算"与"兼容 torchaudio>=2.9"。

### 3. checkpoint 加载使用 strict=False

`load_checkpoint`（`wespeaker/utils/checkpoint.py:20`）使用 `strict=False`，允许部分 key 缺失或不匹配。
修改模型结构后不会报错，但可能无声地失败。missing/unexpected keys 只在 `logging.warning` 中输出。

上游同步后新增了两个行为，注意：
- 支持 `{"state_dict": ...}` 包装的 checkpoint（会先解包）；
- **`projection.weight/bias` 形状不一致时会自动裁剪**（例如 speed-perturb 训练的 `num_class*3`
  投影层加载到 LMFT 的 `num_class` 模型时，只取前 N 行），并且**不再对该 key 报警告**。
  换模型/改类别数时请留意日志，避免"加载了但只加载了一半"。

### 4. 模型加载约定

`load_model(dir)` / `load_model_pt(dir)` 要求目录下必须有两个文件：

| 文件 | 内容 |
|------|------|
| `config.yaml` | 模型配置（含 `model` 名字和 `model_args` 参数） |
| `avg_model.pt` | PyTorch checkpoint |

`config.yaml` 中的 `model` 字段决定使用哪个模型类（`wespeaker/models/speaker_model.py:32-63`，
按前缀路由到 15 个模块）。`config.yaml` 里的 `dataset_args.frontend` 决定前端类型
（缺省 `fbank`），非 fbank 前端会在模型上 `add_module("frontend", ...)`。

### 5. hdbscan 版本

上游已把 `hdbscan` 从 `==0.8.37` 放宽为 `>=0.8.40`（`requirements.txt` + `setup.py`），
`umap-learn` 仍是 `==0.5.6`。**聚类行为可能因此变化**：如需复现历史 diarization / 相似度聚类结果，
请在环境里显式 `pip install hdbscan==0.8.37`。

### 6. Pre-commit 格式化/Lint

```bash
pre-commit install          # 开发前必须执行
pre-commit run --all-files  # 手动运行所有 hooks
yapf --recursive -i wespeaker/  # 单独格式化 Python
flake8 wespeaker/                # 单独 lint Python（E501 被忽略，B950 限制 88 列）
```

配置在 `.pre-commit-config.yaml`, `.flake8`, `.clang-format`, `CPPLINT.cfg`（均在仓库根目录）。

> **已知现状**：本 fork 新增的文件（`examples/split_sequential_speakers_3/**`、
> `examples/extract_and_conclude_similarities/**`、`wespeaker/bin/infer_diarization.py` 等）
> 有约 3900 行**行尾空白**，会让 CI 的 `quick-checks` job 变红。这是同步前就存在的历史问题，
> 不是上游同步引入的。若要恢复 CI 全绿，需要单独做一次 whitespace 清理提交。

### 7. 无测试框架

此项目**没有** pytest / tox / unittest 测试框架配置。不存在 `pytest.ini`、`tox.ini`、`conftest.py`。
CI 里也没有测试 job。如要写测试需自行引入。

### 8. 音频格式

- 支持 `.wav`, `.flac`, `.mp3`
- 内部统一 16kHz 单声道
- VAD 依赖 `silero_vad`

### 9. C++ 运行时构建

```bash
# real code in runtime/core; onnxruntime / mnn 只是构建壳
cd runtime/onnxruntime && mkdir build && cd build && cmake .. && make
cd runtime/mnn && mkdir build && cd build && cmake .. && make  # 需先下载 MNN
```

C++ 代码与 Python 包完全独立，Python 代码变更不需要关注 C++ lint。

---

## 上游同步带来的新能力（2026-10 同步）

| 类别 | 新增内容 | 入口 |
|------|---------|------|
| 模型 | **ReDimNet2**（B0–B6） | `models/redimnet2.py`，前缀 `ReDimNet2` |
| 模型 | **U³-xi**（不确定性感知 xi-vector） | `models/u_cube_xi.py`，前缀 `U_CUBE_XI` |
| 模型 | **W2V-BERT2 LoRA-adapter-MFA** | `models/w2vbert_adapter_mfa.py`，前缀 `W2VBert_Adapter_MFA` |
| 前端 | **TFMel**（ReDimNet2 配套） | `frontend/tfmel.py`，`dataset_args.frontend: tfmel` |
| 前端 | **W2V-BERT2**（可选重依赖） | `frontend/w2vbert.py`，`dataset_args.frontend: w2vbert` |
| 损失 | **HAM-Softmax**（双曲空间） | `projection_type: ham_margin`，`models/projections.py` |
| 损失 | **ArcMargin + 不确定性** | `projection_type: arc_margin_uncertainty` |
| 调度器 | `WarmupLR_withStepDecay`（含 bug 修复） | `utils/schedulers.py` |
| 训练 | `speed_perturb_mode: expanded`（1.0/0.9/1.1 三份展开） | `dataset/dataset.py`、`dataset/processor.py` |
| 推理 | 不确定性提取/打分 | `wespeaker/bin/extract_uncertainty.py`、`score_uncertainty.py` |
| 工具 | LoRA 合并 | `tools/merge_lora.py` |
| CLI | `--w2vbert2_mfa`（注意：`window_type` 只有 Python API `Speaker.set_window_type()`，**没有** CLI 开关） | `wespeaker/cli/utils.py`、`wespeaker/cli/speaker.py` |
| 路径 | 预训练模型目录可覆盖：`WESPEAKER_HOME` | `wespeaker/cli/hub.py` |

VoxCeleb 复现配方在 `examples/voxceleb/v2/`：`run_u3xi.sh`、`run_w2v.sh`、
`conf/redimnet2*.yaml`、`conf/u_cube_xi_*.yaml`、`conf/w2vbert_s{1,2,3}_*.yaml`。

---

## fork 与上游的差异（`fork-patch` 清单）

所有 fork 专有改动都在代码里用 `fork-patch:` 注释标注。**未来再次同步上游时，
解决冲突后必须重新确认这 5 处仍在**：

| # | 文件 | 改动 | 原因 |
|---|------|------|------|
| P1a | `wespeaker/cli/speaker.py` `compute_features()` fbank 分支 | `wavform = wavform * (1 << 15)` | 保留 fork 合并前的计算；兼容 torchaudio>=2.9（忽略 `normalize`）与 FLAC/MP3/float-WAV（恒 `[-1,1]`）。见「注意事项 2」 |
| P1b | `wespeaker/cli/speaker.py` 末尾 | `load_model_local = load_model` | 上游删除了该函数，fork 有 7 个脚本依赖它 |
| P1c | `wespeaker/cli/speaker.py` `load_model_pt()` 内 | 把 `from wespeaker.frontend import frontend_class_dict` 改为**函数内惰性 import** | 上游把该 import 提到模块级；配合 P2 一起保证 fbank 路径不因可选前端缺失而失败 |
| P1d | `wespeaker/__init__.py` | 追加导出 `load_model_local` | 兼容旧文档/外部脚本 |
| P2 | `wespeaker/frontend/__init__.py` | `s3prl` / `whisper_encoder` / `w2vbert` 三个可选前端都用 `try/except ImportError` 守卫后再注册（`fbank`/`tfmel` 保持硬依赖） | 该模块会被 `speaker_model.py` → `redimnet2.py` → `wespeaker.frontend.tfmel` **间接导入**，也就是所有入口都会 import 它；上游无条件 import 三个重依赖前端（s3prl / openai-whisper / transformers+peft），会让纯 fbank 环境直接 `ModuleNotFoundError` |

其余 fork 专有内容（上游没有、也不会冲突）：
`examples/extract_and_conclude_similarities/**`、`examples/split_sequential_speakers_3/**`、
`examples/diarization/**`、`examples/voxceleb/v2/test_downloaded_model.sh`、
`wespeaker/bin/{infer_diarization.py,extract_embeddings_fromwavscp.py}`、
`wespeaker/diar/ahc_clusterer.py`、`wespeaker/models/samresnet.py` 的 `__main__` 修正、
`wespeaker/bin/compute_metrics.py`（加 matplotlib 画 EER 图）、本文件。

### 以后再同步上游

```bash
git fetch upstream master            # upstream 已配置为 wenet-e2e/wespeaker
git merge upstream/master            # 预计仍然只有 wespeaker/cli/speaker.py 会冲突
# 冲突处置：整文件取上游版本，然后重新打 P1a/P1b/P1c
git checkout --theirs -- wespeaker/cli/speaker.py
#   → 在 compute_features() 的 fbank 分支补回 wavform * (1 << 15)
#   → 在文件末尾补回 load_model_local = load_model
#   → 把模块级 from wespeaker.frontend import frontend_class_dict 移进 load_model_pt()
# 然后检查 P1d / P2 是否仍在（这两个文件上游一般不碰）
```

---

## 开发命令

### 代码格式化/Lint（在 `wespeaker` 环境里执行）

```bash
yapf --recursive -i wespeaker/   # Python 格式化（yapf v0.32.0）
flake8 wespeaker/                 # Python lint（flake8 3.8.2）
pre-commit run --all-files       # 运行全部 hooks
```

### 构建 C++ 运行时 / 文档

```bash
cd runtime/onnxruntime && mkdir build && cd build && cmake .. && make
cd runtime/mnn && mkdir build && cd build && cmake .. && make
cd docs && pip install -r requirements.txt && make html
```

### 冒烟自检（在 `wespeaker` 环境里执行）

```bash
python -m compileall -q wespeaker examples           # 语法
git grep -n "^<<<<<<<\|^=======$\|^>>>>>>>"           # 无冲突残留
python -c "import wespeaker; print(wespeaker.load_model_local)"
wespeaker --task embedding --pretrain /path/to/model_dir \
    --audio_file test.wav --output_file /tmp/emb.txt --device cuda:0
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

### 预训练模型目录

```bash
export WESPEAKER_HOME=/your/models   # 默认 $HOME/.wespeaker（上游同步后新增）
```

---

## CI 工作流

### `.github/workflows/lint.yml`

三个 job（Python 3.10）：
1. **quick-checks**: 无 tab 字符、无行尾空白（`git grep` 全仓库）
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

下载到 `${WESPEAKER_HOME:-$HOME/.wespeaker}/<lang>/`，解压后需包含 `avg_model.pt` 和 `config.yaml`。
在中国大陆可能需要良好网络。当前支持 7 个：`chinese`、`english`、`campplus`、`eres2net`、
`vblinkp`、`vblinkf`、`w2vbert2_mfa`。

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

- **multiprocessing 启动方式**: 所有 Pipeline 脚本必须使用 `mp.set_start_method('spawn', force=True)`
  （`fork` 模式会导致 CUDA 上下文继承引发死锁/OOM）
- **PYTHONPATH**: `export PYTHONPATH=../../../:$PYTHONPATH`
- **环境变量**: `PYTHONIOENCODING=UTF-8`（避免 LC_ALL=C 时 UnicodeDecodeError）
- **skip_existing**: Step 0/1/2/4 支持，扫描输出目录构建跳过集合（Set），**不做内容校验**，仅检查文件是否存在

### Step 0 — 音频重采样

- 脚本: `local/resample_audio_to_16k.py`
- 依赖: `librosa`（不在 requirements.txt 中，需单独安装）
- 关键参数: `--num_workers=16`, `--skip_existing=true`, `--backup=false`, `--res_type="fft"`

### Step 1 — 多 GPU 提取 Embedding

- 脚本: `local/extract_wespeaker_embeddings_optimized.py`
- 并行架构: `torch.multiprocessing.spawn` + `torch.distributed`(NCCL)，Rank 0 扫描文件通过
  `/tmp/audio_files_list.pkl` 分发给各 GPU
- 关键参数: `--gpus="0,1,2,3,4,5,6,7"`, `--batch_size=24`, `--num_workers=6`,
  `--skip_existing=true`, `--random_shuffle=true`, `--random_seed=42`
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
- 双层并行: 外层 `ProcessPoolExecutor(num_workers=1)`（串行避免 OOM），内层
  `ProcessPoolExecutor(num_workers_internal=64)`（对 >100 utterance 的说话人）
- 容错: 每个说话人最多重试 3 次（MemoryError 时自动降级），单说话人超时 4 小时，
  原子写入 `.tmp` + `replace`
- 关键参数: `--similarity_threshold=0.7`, `--max_utterances_limit=5000`, `--min_utterances=2`
- 输出格式: 使用 `path_to_id` 映射 + 数字 ID 引用减少 JSON 体积

### Step 5 — 清理 JSON

- 脚本: `local/remove_utterance_paths_from_json.py`
- 移除 `utterance_paths` 字段减小体积

### 重要提醒

- `examples/extract_and_conclude_similarities/v2_organized/wespeaker` 和 `.../tools`
  是**指向仓库根目录的相对符号链接**（`../../../wespeaker`、`../../../tools`），
  **不是副本**。也就是说：pipeline 用的就是主包代码，**上游同步会直接影响 pipeline**。
  修改 `wespeaker/` 后 pipeline 行为会立刻变化。
- Pipeline 额外依赖 `librosa`（音频重采样）。`soundfile` 和 `scikit-learn` 已在 `requirements.txt` 中。
- 不同模型 embedding 维度不同（ResNet34=256, ResNet221=512, ERes2Net=256），
  存储和比较时需确保使用同一模型。
- Pipeline 通过 `from wespeaker.cli.speaker import load_model_local` 加载模型；
  该名字是 fork 保留的兼容别名（见 P1b），**同步上游后不要删**。
