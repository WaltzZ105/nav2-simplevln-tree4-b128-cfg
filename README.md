# Tree4 消融实验 · 热图和动作只保留峰值格

给复现实验的同学。对照为 [B128 + CFG 代码 1300f44](https://github.com/WaltzZ105/nav2-simplevln-tree4-b128-cfg/tree/1300f44b76e6327dccfe166076fd4a9a53a881a0) 接入 [Rec81712](https://huggingface.co/datasets/WaltzZ105/nav2-tree4-r2-rec81712-simplevln-20261228/tree/f68f290cff76fc8b6a18dcfe1d64ca874dbdae78) 后的高斯版。**在新生成的 peak-code 中开训。base/ 只用于还原参考实现。** 从 Qwen3.5-4B 初始权重独立训练，旧实验的高斯权重与优化器不能用于续训。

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

## 1. 复用上次港大的机器

在 Linux 训练环境（Python 3.12，原 ms-swift 和 Megatron）中执行。下面使用 Bash。将绝对路径替换为本机路径。使用私有持久盘，输出需支持硬链接与原子重命名，训练、滚动断点和选模建议留出至少 150 GB。兼容已解包的原树、原树视觉缓存、Rec81712 数据与增量缓存。只需重新生成训练代码。没有缓存时先读第 4 节。

```bash
set -euo pipefail
umask 077
git clone --single-branch -b ablation/rec81712-peak-only https://github.com/WaltzZ105/nav2-simplevln-tree4-b128-cfg.git peak-release
cd peak-release
export RELEASE="$PWD"
git rev-parse HEAD
sha256sum -c --quiet RELEASE.sha256
export EXP=/absolute/path/to/new-private-experiment
mkdir -p "$EXP"
export ADDON=/absolute/path/to/rec81712-hf-download
python -B prepare_peak.py --addon "$ADDON" --out "$EXP/peak-code"
cd "$EXP/peak-code"
sha256sum -c --quiet SHA256SUMS
```

如果只有上次由正式增量包生成的原始 rec-code，可用 `python -B prepare_peak.py --rec-code /absolute/path/to/rec-code --out "$EXP/peak-code"` 代替上面的生成命令，二选一。程序核对源码清单和实际文件，拒绝覆盖已有目录。若原目录已修改，用正式 HF 增量包重新生成。已有完整缓存、但缺少增量脚本时，只需用第 4 节的下载命令加上 `--include README.md prepare.py recovery.py cache_rec.py delta.json` 获取五个小文件。

```bash
unset NAV2_RUN NAV2_STOP_AT NAV2_TEST_MICRO NAV2_SMOKE_STEPS NAV2_SWITCH_FROM
unset NAV2_NPROC NAV2_RECOMPUTE_LAYERS NAV2_SAVE_STEPS NAV2_BEST_ARGS NAV2_BEST_STEP NAV2_TUNING
export NAV2_PEER_ROOT=/absolute/path/to/previous-code-with-third_party
export NAV2_DATA=/absolute/path/to/unpacked-tree4-r2
export NAV2_WORK=/absolute/path/to/previous-work
export NAV2_MODEL=/absolute/path/to/Qwen3.5-4B
export NAV2_PANEL_DIR=/absolute/path/to/eval128
source /absolute/path/to/previous-sim/use-sim.sh
export NAV2_MICRO=4 NAV2_TAG=peak01 NAV2_SMOKE=0 NAV2_EVAL=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$NAV2_PEER_ROOT/third_party/ms-swift:${PYTHONPATH:-}"
export SIMPLEVLN_ROOT="$NAV2_PEER_ROOT/third_party/SimpleVLN"
export MAX_PIXELS=1003520 IMAGE_MIN_TOKEN_NUM=4 MIN_PIXELS=4096
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests -p 'test_peak.py' -v
CUDA_VISIBLE_DEVICES="" python -B audit_peak.py
bash hku.sh plan | tee "$EXP/plan.json"
bash hku.sh check
```

`NAV2_WORK` 指向含 `full/` 的工作根目录。检查 `full/index/ready.json`、`full/features/ready.json`、`full/rec81712-v1/prepared.json` 和 `full/rec81712-v1/features/ready.json`。审计程序只读原排表和真实标签，从原树和纠偏的有指令及空指令四组各抽 32 个位置。输出的格数只代表抽样。

## 2. 启动和交回结果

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

## 3. 1,839 条全量评测

选择性执行。128 条用于选模，完整成绩用 1,839 条独立计算。固定步与固定步、同规则选出的 best 与 best 分开比较。原 HF 评测入口会拒绝新签名。下列适配器把已校验的 HF 场景读取器、仿真与评分程序和本次训练目录的 ms-swift 推理程序装入新目录。它保留 CFG、400 步、距离连续不变计数大于 25 强停、STOP 且终距严格小于 3 米、每条一次。仅接受本次正式版导出。

```bash
export EVAL_DATA=/absolute/path/to/hf-eval1839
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

## 4. 数据和新机器准备

| 用途 | 固定版本 | 说明 |
|---|---|---|
| 原树 | [Tree4 r2](https://huggingface.co/datasets/WaltzZ105/nav2-tree4-r2-simplevln-20261220/tree/4f505ea9dcaff6b22b6efb592eeaec257de04f00) | 约 173.81 GB 压缩包 |
| 纠偏 | [Rec81712](https://huggingface.co/datasets/WaltzZ105/nav2-tree4-r2-rec81712-simplevln-20261228/tree/f68f290cff76fc8b6a18dcfe1d64ca874dbdae78) | 约 5.05 GB，含接入脚本 |
| 训练选模 | [R2R 128](https://huggingface.co/datasets/WaltzZ105/nav2-tree4-r2r-eval128-20261225/tree/ad3297742ed7e2e2e0bc8fb0c35c01e0ae20c157) | 128 条验证指令 |
| 独立评测 | [R2R 1839](https://huggingface.co/datasets/WaltzZ105/nav2-tree4-r2r-eval1839-20261229/tree/c33edbd4dcb59cc0b9fa66ecdca6e4236ae1a09a) | 11 个场景，613 条路径 |
| 基座 | [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | 预检核对基座指纹 |

请在所需 HF 数据页分别登录并确认学术使用条款。保留原始数据与授权，勿公开转存数据。新机器使用 Linux、Python 3.12、CUDA 和支持 BF16 的 GPU。已有环境跳过安装。新环境可在独立目录创建并激活 robotwin，运行 `bash base/install.sh`，另用 `bash base/install_sim.sh /absolute/new/sim` 建立 Habitat 0.2.4。此时 NAV2_PEER_ROOT 设为 `$RELEASE/base`。按第 1 节设置路径和环境变量。在生成 peak-code 前先下载纠偏包，在执行数据审计前完成以下缺失的部分。脚本路径以克隆目录为准。

```bash
# 登录并取得各数据集访问权限后，下载缺少的纠偏包。已有则跳过。
hf download WaltzZ105/nav2-tree4-r2-rec81712-simplevln-20261228 --repo-type dataset --revision f68f290cff76fc8b6a18dcfe1d64ca874dbdae78 --local-dir "$ADDON"
# 生成 peak-code 用第 1 节命令。以下原树操作只在原树、面板或缓存缺失时运行。
cd "$RELEASE/base"
export NAV2_SNAPSHOT=/absolute/path/to/packets
export PYTHONPATH="$PWD:$NAV2_PEER_ROOT/third_party/ms-swift"
bash download.sh
python -B panel_data.py "$NAV2_PANEL_DIR"
bash run.sh index
export NAV2_NPROC=4 NAV2_MICRO=4
bash run.sh cache
unset NAV2_NPROC
# 只在未准备纠偏数据时运行 recovery.py。未完成的增量缓存可重跑 cache_rec.py。
cd "$EXP/peak-code"
export PYTHONPATH="$PWD:$NAV2_PEER_ROOT/third_party/ms-swift"
CUDA_VISIBLE_DEVICES="" python -B recovery.py "$ADDON"
python -m torch.distributed.run --standalone --nproc_per_node=4 cache_rec.py
CUDA_VISIBLE_DEVICES="" python -B cache_rec.py --verify
```

原树索引和原树特征应由 base/ 构建，约 804 GB。原树下载脚本也获取基座，已有基座时请使用新的下载位置以免覆盖。纠偏增量特征约 17.5 GB。训练和缓存只用获分配的设备，示例按单机四卡。完成后回到第 1 节运行自检。

## 测试范围

Linux CPU，Python 3.12.16、PyTorch 2.9.1+cu130、Megatron Core 0.18.0，51 项测试通过。覆盖两种数据来源、峰值并列、邻近 1 的非峰、STOP、空指令、补位、动作梯度、优化器和断点隔离。128 个正式原树样本的动作监督格从 2,369 减到 144，含 16 个多峰样本。另对一条路线的 275 份原树构造标签与 7 份纠偏构造标签执行损失前向及反向。全量评测入口用模拟权重元数据检查通过。尚未执行消融版 GPU 训练、完整数据逐行转换或闭环评测，尚无消融指标。
