# Tree4 Rec81712 消融 · 热图和动作只保留峰值格

**第一次在这台机器上跑？** 先用自己的 Hugging Face 账号打开下表前三个数据页，逐个确认学术使用条款。然后按第 1 至 4 节依次执行。无需上次的港大目录、缓存或已训权重。只负责训练和选模的同学，完成第 4 节即可交回结果。

**已有上次全部数据和缓存？** 执行第 1 节后跳到[复用已有缓存](#reuse)，再从第 3 节继续。两条路径都在新建的 `peak-code` 中从 Qwen3.5-4B 第 0 步开始。本次请使用本页命令，HF 纠偏包里的 README 对应上次高斯实验。

| 需要什么 | Hugging Face 申请与下载入口 | 由哪一步获取 |
|---|---|---|
| 必需 · 训练原树和 RGB 历史 | [Tree4 r2 · 173.81 GB](https://huggingface.co/datasets/WaltzZ105/nav2-tree4-r2-simplevln-20261220) | 第 2 节 `download.sh` 自动下载、验包和解包 |
| 必需 · 81,712 条纠偏及接入脚本 | [Rec81712 · 5.05 GB](https://huggingface.co/datasets/WaltzZ105/nav2-tree4-r2-rec81712-simplevln-20261228) | 第 2 节 `hf download`，需要同时有原树 |
| 必需 · 训练期间选模 | [R2R 128 条验证指令和 4 个场景](https://huggingface.co/datasets/WaltzZ105/nav2-tree4-r2r-eval128-20261225) | 第 2 节 `panel_data.py` 自动下载并核验 |
| 可选 · 训练后全量评测 | [R2R 1,839 条验证指令和 11 个场景](https://huggingface.co/datasets/WaltzZ105/nav2-tree4-r2r-eval1839-20261229) | 第 5 节单独申请和下载 |
| 必需 · 初始模型 | [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | 第 2 节 `download.sh` 自动下载 |

每个数据集单独授权，仅限获授权的非商业学术研究使用。无需手动下载每个分片。请勿公开转存数据、场景或从增量包生成的私有训练目录。遇到 401 或 403 时，先用 `hf auth whoami` 核对账号和对应数据页的访问权限，确认令牌有读取已授权数据集的权限。不要把令牌发给其他人或写进日志。

## 1. 获取消融分支并设置目录

在 Linux 的同一个 Bash 会话里分段执行。把 `EXP` 改为容器外私有持久盘上的新绝对路径，工作盘应支持硬链接和原子重命名。下方示例把所有文件放在该目录下。原树解包后包含绝对路径，请在最终位置解包。

**新机器建议预留约 1.6 TB 或更多，并检查可用文件数。** 这是容量估算。原树下载与解包约 500 GB，原树特征约 804 GB，纠偏包、解包和增量特征合计预留约 35 GB，训练断点、选模和日志至少 150 GB，另需基座、环境、评测场景与临时空间。仅原树就有约 396 万张图。已有缓存时无需再次预留原树和特征空间。

```bash
set -euo pipefail
umask 077
export EXP=/absolute/path/to/new-private-experiment
mkdir -p "$EXP"
df -h "$EXP"
df -i "$EXP"
export RELEASE="$EXP/peak-release"
git clone --single-branch -b ablation/rec81712-peak-only https://github.com/WaltzZ105/nav2-simplevln-tree4-b128-cfg.git "$RELEASE"
cd "$RELEASE"
git rev-parse HEAD | tee "$EXP/release-commit.txt"
sha256sum -c --quiet RELEASE.sha256
(cd base && sha256sum -c --quiet SHA256SUMS)
unset NAV2_RUN NAV2_STOP_AT NAV2_TEST_MICRO NAV2_SMOKE_STEPS NAV2_SWITCH_FROM
unset NAV2_NPROC NAV2_RECOMPUTE_LAYERS NAV2_SAVE_STEPS NAV2_BEST_ARGS NAV2_BEST_STEP NAV2_TUNING
export NAV2_MICRO=4 NAV2_TAG=peak01 NAV2_SMOKE=0 NAV2_EVAL=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MAX_PIXELS=1003520 IMAGE_MIN_TOKEN_NUM=4 MIN_PIXELS=4096
```

## 2. 新机器从零准备

### 2.1 安装训练和仿真环境

需要 Python 3.12、兼容 CUDA 13 的驱动与工具链、`nvcc`、Git、Conda、`flock`、`zstd` 和 `libzstd.so.1`。训练与缓存沿用单机四张原生支持 BF16 的 GPU。训练环境安装 PyTorch 2.9.1+cu130、Megatron Core 0.18.0 和固定版本的 ms-swift、SimpleVLN。Habitat 0.2.4 使用独立的 Python 3.9 环境。只用 `source` 导入仿真器路径，保持训练环境激活。

```bash
cd "$RELEASE"
python3.12 -m venv "$EXP/robotwin"
source "$EXP/robotwin/bin/activate"
# 安装器末尾的单元测试自带固定样例，仅对该子进程清除训练变量
env -u NAV2_MICRO -u NAV2_TAG bash base/install.sh
bash base/install_sim.sh "$EXP/sim"
source "$EXP/sim/use-sim.sh"
export NAV2_PEER_ROOT="$RELEASE/base"
export NAV2_SNAPSHOT="$EXP/packets"
export NAV2_DATA="$EXP/tree4-data"
export NAV2_WORK="$EXP/work"
export NAV2_MODEL="$EXP/Qwen3.5-4B"
export NAV2_PANEL_DIR="$EXP/eval128"
export ADDON="$EXP/rec81712"
export SIMPLEVLN_ROOT="$NAV2_PEER_ROOT/third_party/SimpleVLN"
export PYTHONPATH="$NAV2_PEER_ROOT/third_party/ms-swift"
```

### 2.2 登录、下载和解包

下载阶段需要联网。用网页上已接受条款的同一账号交互登录。先下载选模面板、纠偏包并生成消融代码，最后下载大包。原树下载脚本会校验 1,263 个分片并生成 `RGB_VERIFIED.json`，然后下载 Qwen 基座。若下载中断，保持目录不变，重跑对应下载命令即可。`prepare_peak.py` 只对新目录运行一次。

```bash
cd "$RELEASE"
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
hf auth login
hf auth whoami
python -B base/panel_data.py "$NAV2_PANEL_DIR"
hf download WaltzZ105/nav2-tree4-r2-rec81712-simplevln-20261228 --repo-type dataset --revision f68f290cff76fc8b6a18dcfe1d64ca874dbdae78 --local-dir "$ADDON"
python -B prepare_peak.py --addon "$ADDON" --out "$EXP/peak-code"
bash base/download.sh
test -s "$NAV2_DATA/RGB_VERIFIED.json"
test -s "$NAV2_PANEL_DIR/val_unseen.json.gz"
```

### 2.3 建立原树索引和两份缓存

使用分配给本作业的四张卡。调度器已设置 `CUDA_VISIBLE_DEVICES` 时保留其值，否则先按实际分配导出四个用英文逗号分隔的设备 ID。先在 `base/` 建原树索引和原树缓存，再到 `peak-code/` 导入纠偏并补增量特征。下方先核对基座和索引指纹，避免为错误版本生成数百 GB 的特征。

```bash
cd "$RELEASE/base"
: "${CUDA_VISIBLE_DEVICES:?请先设置实际分配的四张卡}"
python -B - <<'PY'
import torch
from settings import model_id
from tuning import PEER
assert torch.cuda.device_count() == 4
assert model_id() == PEER["model"], "Qwen3.5-4B fingerprint mismatch"
PY
bash run.sh index
python -B - <<'PY'
from settings import INDEX
from training.tree4_labels import sha
from tuning import PEER
assert sha(INDEX / "ready.json") == PEER["index"], "Tree4 index mismatch"
PY
NAV2_NPROC=4 bash run.sh cache
cd "$EXP/peak-code"
export PYTHONPATH="$PWD:$NAV2_PEER_ROOT/third_party/ms-swift"
CUDA_VISIBLE_DEVICES="" python -B recovery.py "$ADDON"
python -m torch.distributed.run --standalone --nproc_per_node=4 cache_rec.py
CUDA_VISIBLE_DEVICES="" python -B cache_rec.py --verify
```

看到 `Verified 81,712 replacements` 和 `PASS recovery features` 后继续第 3 节。若增量缓存中断，已有 `full/rec81712-v1/prepared.json` 时跳过 `recovery.py`，重跑最后两条缓存命令。原树缓存中断可在 `base/` 重跑 `NAV2_NPROC=4 bash run.sh cache`。新开终端时请先恢复第 1 节的变量与第 2.1 节的环境和路径，跳过已完成的克隆、安装和代码生成。

<a id="reuse"></a>
<details>
<summary>复用已有缓存 · 仅供上次数据、基座、环境和两套缓存都齐全的机器替代第 2 节</summary>

激活原 Python 3.12 训练环境，完成第 1 节。用下列命令指定上次的路径。`NAV2_WORK` 指向含 `full/` 的工作根目录。使用上次由正式纠偏包生成的原始 `rec-code`，输出另存到新目录。

```bash
cd "$RELEASE"
export NAV2_PEER_ROOT=/absolute/path/to/previous-code-with-third_party
export NAV2_DATA=/absolute/path/to/unpacked-tree4-r2
export NAV2_WORK=/absolute/path/to/previous-work
export NAV2_MODEL=/absolute/path/to/Qwen3.5-4B
export NAV2_PANEL_DIR=/absolute/path/to/eval128
source /absolute/path/to/previous-sim/use-sim.sh
python -B prepare_peak.py --rec-code /absolute/path/to/rec-code --out "$EXP/peak-code"
```

如果没有 `rec-code`，把上面最后一行替换为以下命令。已有完整纠偏缓存时只需获取五个小文件。已有完整增量包时把 `ADDON` 指向该包，跳过下载。

```bash
export ADDON="$EXP/rec81712"
hf download WaltzZ105/nav2-tree4-r2-rec81712-simplevln-20261228 --repo-type dataset --revision f68f290cff76fc8b6a18dcfe1d64ca874dbdae78 --local-dir "$ADDON" --include README.md prepare.py recovery.py cache_rec.py delta.json
python -B prepare_peak.py --addon "$ADDON" --out "$EXP/peak-code"
```

</details>

## 3. 训练前自检

两种准备方式从这里汇合。先查四份数据与缓存记录，再做 CPU 标签抽查、配置和环境预检。审计从原树和纠偏各自的正常及空指令四组各抽 32 个位置。抽样格数仅代表这 128 个位置。

```bash
cd "$EXP/peak-code"
sha256sum -c --quiet SHA256SUMS
export PYTHONPATH="$PWD:$NAV2_PEER_ROOT/third_party/ms-swift"
export SIMPLEVLN_ROOT="$NAV2_PEER_ROOT/third_party/SimpleVLN"
for file in index/ready.json features/ready.json rec81712-v1/prepared.json rec81712-v1/features/ready.json
do
    test -s "$NAV2_WORK/full/$file" || { echo "Missing $NAV2_WORK/full/$file" >&2; exit 1; }
done
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests -p 'test_peak.py' -v
CUDA_VISIBLE_DEVICES="" python -B audit_peak.py | tee "$EXP/audit.json"
bash hku.sh plan | tee "$EXP/plan.json"
bash hku.sh check
```

## 4. 启动和交回结果

沿用调度器实际分配的四张卡，先核对可见设备。下面的检查限定在本次对照布局。每次独立实验使用新的 NAV2_TAG，续训保持原标签。

```bash
cd "$EXP/peak-code"
python -B - <<'PY'
import json, os, subprocess
s = json.loads(subprocess.check_output(['bash','hku.sh','plan']))
assert len(os.environ['CUDA_VISIBLE_DEVICES'].split(',')) == 4
assert (s['dp'],s['micro'],s['accumulation'],s['steps']) == (4,4,8,22597)
assert s['target_policy'] == 'tree4-r2-all-exact-peaks-heat-and-action-v1'
print(s['tuning']['name'])
PY
mkdir -p "$EXP/logs"
bash hku.sh start 2>&1 | tee "$EXP/logs/$NAV2_TAG-$(date -u +%Y%m%dT%H%M%SZ).log"
```

启动器在单独的 probe 目录先训两步再恢复到第三步，做四条闭环自检。随后正式训练从第 0 步开始。核对日志中 `real`、`action_peak_cells`、`cfg_null`、`verified_ids` 和 `global_batch`。前 3 步空指令数应为 12、15、12。正式训练中断用 `bash hku.sh resume`，已训完只补选模用 `bash hku.sh finish`。

沿用 [128 条选模规则](base/BEST.md)，从第 10,000 步起每 400 步及末步，共 33 个候选。请给出版本、硬件、命令、配置、逐步日志、重启记录、选模目录的 status.json、scores.csv、best 和 last 权重与 selection.json，并保留第 17,600 步用于同进度对照。完整复制权重实体文件。保留所有运行记录，避免在日志中写入凭据。

## 5. 1,839 条全量评测

选择性执行。128 条用于选模，完整成绩用 1,839 条独立计算。固定步与固定步、同规则选出的 best 与 best 分开比较。原 HF 评测入口会拒绝新签名。下列适配器把已校验的 HF 场景读取器、仿真与评分程序和本次训练目录的 ms-swift 推理程序装入新目录。它保留 CFG、400 步、距离连续不变计数大于 25 强停、STOP 且终距严格小于 3 米、每条一次。仅接受本次正式版导出。

```bash
export EVAL_DATA="$EXP/hf-eval1839"
# 已有该下载目录时跳过 hf download
hf download WaltzZ105/nav2-tree4-r2r-eval1839-20261229 --repo-type dataset --revision c33edbd4dcb59cc0b9fa66ecdca6e4236ae1a09a --local-dir "$EVAL_DATA"
cd "$RELEASE"
python -B prepare_eval.py --code "$EXP/peak-code" --bundle "$EVAL_DATA" --out "$EXP/peak-eval"
python -B check_eval.py "$EXP/peak-eval"
cd "$EXP/peak-eval"
export PYTHONPATH="$PWD:$NAV2_PEER_ROOT/third_party/ms-swift"
CK=/absolute/path/to/selected/checkpoint/nav2.pt
python -B run.py --mode check --checkpoint "$CK"
python -B run.py --mode smoke --checkpoint "$CK" --out "$EXP/validation"
python -B run.py --mode full --checkpoint "$CK" --out "$EXP/validation"
```

使用训练环境和同一份 use-sim.sh。若只保留了解包结果，每次 run.py 都加上 `--data /absolute/path/to/unpacked`。完整结果应有 1,839 个唯一 ID，保留 summary.json、episodes.csv、run.json、逐条轨迹和日志。部分结果不作为全量指标。

## 数据版本与对照

- [原树固定版本](https://huggingface.co/datasets/WaltzZ105/nav2-tree4-r2-simplevln-20261220/tree/4f505ea9dcaff6b22b6efb592eeaec257de04f00) 和 [选模面板固定版本](https://huggingface.co/datasets/WaltzZ105/nav2-tree4-r2r-eval128-20261225/tree/ad3297742ed7e2e2e0bc8fb0c35c01e0ae20c157) 分别由 [download.sh](base/download.sh) 和 [panel_data.py](base/panel_data.py) 指定。
- [已核对指纹的 Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) 与 [原实验记录](base/config/peer_dp4.json) 匹配。若自动下载的上游版本将来发生变化，使用新目录并执行 `export NAV2_MODEL="$EXP/Qwen3.5-4B-851bf6e"` 和 `hf download Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --local-dir "$NAV2_MODEL"`，再从第 2.3 节重新核验。
- [纠偏固定版本](https://huggingface.co/datasets/WaltzZ105/nav2-tree4-r2-rec81712-simplevln-20261228/tree/f68f290cff76fc8b6a18dcfe1d64ca874dbdae78) 和 [全量评测固定版本](https://huggingface.co/datasets/WaltzZ105/nav2-tree4-r2r-eval1839-20261229/tree/c33edbd4dcb59cc0b9fa66ecdca6e4236ae1a09a) 已写在下载命令里。
- 对照为 [B128 + CFG 代码 1300f44](https://github.com/WaltzZ105/nav2-simplevln-tree4-b128-cfg/tree/1300f44b76e6327dccfe166076fd4a9a53a881a0) 接入 Rec81712 后的高斯版。正式训练只在新生成的 `peak-code` 中启动，禁止从高斯权重或优化器续训。

## 改了什么

原树与纠偏的原始标签仍按原协议校验。训练读取器对两种来源都调用 [peak_targets.py](peak_targets.py)。空指令和正常指令使用同一规则。

| 项目 | 高斯版 | 本次 peak-only |
|---|---|---|
| 热图目标 | 多个单位峰高斯核逐格取最大值 H | H 严格等于 1 的格子取 1，其余取 0 |
| 动作监督 | H > 0.30 | H == 1 |
| 动作损失分母 | 一个全局 batch 的原有效格数 | 一个全局 batch 的有效峰值格数 |
| 热图损失 | 每行 512 格 BCE，正项权重 10，再按有效行平均 | 相同，非峰值格仍作为负例 |

保留每个样本的全部满分峰，包括并列峰。峰上仍使用原有的四步动作分布，重叠峰不重新选动作。非峰值格的动作损失及梯度为零，补位不贡献任何损失。该消融同时改变热图和动作的监督范围，正例变少，不能把结果单独归因于热图平滑。

数据、图像、缓存、模型、采样顺序、置空位置和训练预算沿用对照。每轮 2,810,600 个原树位置和 81,712 个纠偏位置，共 2,892,312 个有效位置。四卡时每卡 4 × 4 卡 × 梯度累积 8 = 128，22,597 次更新，末步 24 个有效位置。LoRA r32、alpha 64，LoRA 和投影/导航头峰值学习率分别为 1e-4、6e-5，预热 75 步。整轮置空 289,231 次，推理 CFG 1.5。无额外采集、图像重渲或权重重标定。

## 测试范围

Linux CPU，Python 3.12.16、PyTorch 2.9.1+cu130、Megatron Core 0.18.0，51 项测试通过。覆盖两种数据来源、峰值并列、邻近 1 的非峰、STOP、空指令、补位、动作梯度、优化器和断点隔离。128 个正式原树样本的动作监督格从 2,369 减到 144，含 16 个多峰样本。另对一条路线的 275 份原树构造标签与 7 份纠偏构造标签执行损失前向及反向。全量评测入口用模拟权重元数据检查通过。尚未执行消融版 GPU 训练、完整数据逐行转换或闭环评测，尚无消融指标。
