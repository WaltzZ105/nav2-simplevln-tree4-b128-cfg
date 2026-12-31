# Tree4 r2 · SimpleVLN 视觉历史 · B128 + 热图 CFG

给港大执行本次实验的同学和 AI。**沿用上次 B128 的环境、原树数据、抽样顺序、索引、视觉缓存、基座和 128 条验证集。新建一次独立训练，从 Qwen3.5-4B 第 0 步开始。** 只在训练时将指定样本的任务指令置空，并在推理时给热图加引导。无需下载旧实验权重，禁止从旧的 `best.pt`、`last.pt` 或 `resume.pt` 接着训练。

[上次实际训练源码](https://huggingface.co/AlienHu/nav2-simplevln-tree4-tune-b128-20261225-8a931cd/tree/85d7f172d2ce844a49e715b37b7db43afae95e38/source) · [上次的训练配置](config/b128_reference.json) · [上次选模记录](https://huggingface.co/AlienHu/nav2-simplevln-tree4-tune-b128-20261225-8a931cd/blob/85d7f172d2ce844a49e715b37b7db43afae95e38/scores.csv) · [本次验证范围](VALIDATION.md)

## 港大复跑

1. 激活上次的 Python 3.12 训练环境。在独立目录克隆，使用仓库内的 `hku.sh`。不要覆盖旧代码或用旧评测器，它只跑有指令分支。
2. 先找已有文件，替换下方绝对路径。数据、模型及缓存齐全时，跳过所有安装、下载、解包和缓存生成脚本。登录令牌无需交给本仓库。
3. 在容器外私有持久盘保留输出。原配置每 200 步保存一次，114 份推理导出就约 82 GB。另需两份滚动断点、选模副本及日志，建议预留 150 GB 以上。使用有可写权限且支持硬链接和原子重命名的工作盘。

```bash
git clone https://github.com/WaltzZ105/nav2-simplevln-tree4-b128-cfg.git
cd nav2-simplevln-tree4-b128-cfg
sha256sum -c --quiet SHA256SUMS
umask 077
unset NAV2_RUN NAV2_STOP_AT NAV2_TEST_MICRO NAV2_SMOKE NAV2_SMOKE_STEPS NAV2_SWITCH_FROM
unset NAV2_NPROC NAV2_RECOMPUTE_LAYERS NAV2_SAVE_STEPS NAV2_BEST_ARGS NAV2_BEST_STEP
export NAV2_PEER_ROOT=/absolute/path/to/previous-code
export NAV2_DATA=/absolute/path/to/original-tree4-data
export NAV2_WORK=/absolute/path/to/previous-work
export NAV2_MODEL=/absolute/path/to/Qwen3.5-4B
export NAV2_PANEL_DIR=/absolute/path/to/previous-eval128-panel
source /absolute/path/to/previous-sim/use-sim.sh
export NAV2_TAG=exp01
export NAV2_MICRO=4
export NAV2_EVAL=1
bash hku.sh plan
bash hku.sh check
```

| 变量 | 原有内容 |
|---|---|
| `NAV2_PEER_ROOT` | 旧代码的 `third_party/ms-swift` 与 `third_party/SimpleVLN`。如果两者单独放置，直接设置 `PYTHONPATH` 和 `SIMPLEVLN_ROOT`，并取消 `NAV2_PEER_ROOT` |
| `NAV2_DATA` | [2026-12-20 Tree4 r2 原树](https://huggingface.co/datasets/WaltzZ105/nav2-tree4-r2-simplevln-20261220/tree/4f505ea9dcaff6b22b6efb592eeaec257de04f00) 的解包根目录，含 `nav2-tree4-20261220-r2/`、`nav2-simplevln-tree4-prep-1220/` 和 `nav2-tree4-q512-b320-1220/` |
| `NAV2_WORK` | 应有 `full/index/ready.json` 和 `full/features/ready.json`，路径末尾不要再加 `full`。复用约 804 GB 的分片缓存 |
| `NAV2_MODEL` | 原 Qwen3.5-4B 基座目录，含模型、配置及 tokenizer |
| `NAV2_PANEL_DIR` | 原 [128 条面板](https://huggingface.co/datasets/WaltzZ105/nav2-tree4-r2r-eval128-20261225)，含 `val_unseen.json.gz` 和 `mp3d/`。只供验证 |
| 模拟器 | 旧 `use-sim.sh` 设置 `NAV2_SIM_PYTHON`，必要时也设置 `NAV2_SIM_PYTHONPATH`、`NAV2_SIM_LD_LIBRARY_PATH`。没有该脚本时可手工导出原变量，参见 [评测说明](BEST.md) |

`check` 不启动 GPU 训练。它核对软件、模型指纹、训练数据协议、全量排表、缓存记录、样例、128 条面板及 Habitat 0.2.4。失败时按报错修正路径，保留原始文件和指纹。训练环境使用原版 ms-swift 提交 `5ef0daa3d34d2c6a3f2ac705f0a58a67e0f13da2` 和 SimpleVLN 提交 `0216a1aa2d78e5f093595265d28bd90b29e0c87e`。如果已有训练及评测环境，以下步骤都可离线完成。

### 开始一次独立训练

在分配给本作业的单机卡上运行。下面沿用上次四张 RTX 5880 的布局。已有调度器设置可见卡时保留调度器的设置。每次启动保留独立日志，不要将整份环境变量写入日志。

```bash
# 示例仅适用于分配到 0、1、2、3 四张卡的情况
export CUDA_VISIBLE_DEVICES=0,1,2,3
bash hku.sh plan
set -o pipefail
mkdir -p "$NAV2_WORK/full/cfg-logs"
bash hku.sh start 2>&1 | tee "$NAV2_WORK/full/cfg-logs/$NAV2_TAG-$(date -u +%Y%m%dT%H%M%SZ).log"
```

`start` 会重做检查，在独立的 `-probe` 目录训练两步，读取包含优化器的断点并继续到第三步，检查参数更新、实际样本、两个学习率、置空位置和 LoRA 导出。再用第 3 步导出做 4 条真实闭环预检。通过后正式模型从第 0 步重新训练，最后核对 33 个候选，补齐缺测并选出 best。预检不计入正式结果。用新 `NAV2_TAG` 区分独立试验。重试同一正式训练请保留原标签、布局及路径，运行 `bash hku.sh resume`。训练已完成只需补测时运行 `bash hku.sh finish`。

- 上次布局为每卡 4 × 4 卡 × 累积 8，固定有效 batch 128。若分配不同，设置实际可见卡和 `NAV2_MICRO`，脚本计算累积次数，乘积不能整除 128 会退出。单机 2 卡 × 4 × 16 或 8 卡 × 4 × 4 均为 128。脚本不会自动换卡或降 batch。不要复用其他布局的输出目录。
- 前三步日志应显示 `cfg_null` 依次为 12、15、12，`verified_cfg` 和 `verified_ids` 均为 true。最后一批只有 24 个有效样本，另 104 个补位不计损失。
- 默认开启同卡阶段评测。如显存不足以容纳暂停训练中的模型和评测器，启动前设置 `NAV2_EVAL=0`，保留同一候选列表，训练退出后由交接脚本自动完成 33 次评测。在线评测失败时保留进度、日志和断点，末尾会再尝试补齐。不要同时另开一套评测。

## 实验变量

| 设置 | 港大上次 B128 | 本次 B128 + CFG |
|---|---|---|
| 训练数据 | 12 月 20 日原树，R2R + RxR | 相同，未加入纠偏、额外通行性标签或其他数据 |
| 训练预算 | 2,892,312 次有效抽取，22,597 步 | 相同 |
| 观测 | 640×480，90°，当前帧 300 tokens，最多 8 张历史图，近期 4 张各 48、较早 4 张各 12 | 相同，无历史动作输入 |
| 输出与监督 | 512 个极坐标查询，热图 BCE，动作头每格 4 × 4，121 个合法动作串 | 相同，保留多峰热图与动作监督 |
| LoRA | rank 32，alpha 64，24 个 GDN QKV 和 8 层 Q、V，共 40 处 | 相同，MLP 不挂 LoRA |
| 优化器 | AdamW，LoRA 峰值 1e-4，输入投影和导航头 6e-5，预热 75 步后余弦衰减，梯度裁剪 1 | 相同，BF16、重计算 12 层 |
| 训练指令 | 全部保留 | 长安固定置空 289,231 次，约 10% |
| 推理 | 有指令单分支 | 相同视觉特征下两次语言前向，热图引导系数 1.5，动作只用有指令分支 |

### 与长安对齐的方法

训练中只清空任务指令文本，保留 system、提示模板、当前图与历史图。空指令样本使用同一个原热图和动作标签，损失权重、归一化分母不变。每个训练样本只前向一次。没有第二套网络或额外采集。

在 [training/cfg.py](training/cfg.py) 中按长安的原逻辑步号 `s`（从 0 起）和种子 `20261225 + s` 在 320 个抽样位置中固定选 32 个，最后 152 个有效位置选 15 个。先复现完整 0/1 名单，再按相同顺序划为 128 个位置一批。重复抽到同一行时以它在排表中的位置为准。该规则让两次实验置空的具体样本逐个一致，每个 B128 批次置空数可以变化。训练时收集各卡的槽位、样本 ID 和置空标志，在更新前核对。保留上次 `batches_source8.npy`，不要因为文件路径含 b320 就替换它。

推理计算有指令热图 logits `hc`、空指令热图 logits `hu` 和有指令动作输出 `ac`。同一决策复用一次视觉编码结果，以下计算发生在 sigmoid 之前。

```python
heat = hc.float() + 0.5 * (hc.float() - hu.float())
query = heat.argmax()
# 在选中格上用 ac 的四个动作位对合法动作串打分，遇 STOP 立即结束
```

使用仓库内的 [eval_server.py](eval_server.py)。旧推理器不包含这一步。配置、存档、恢复和评测都核对实验签名，模型加载会拒绝上次的非 CFG 权重。

## 交付和复核

入口打印本次 `Training` 和 `Selection` 路径。使用示例参数时，训练目录是 `$NAV2_WORK/full/tree4-b128-cfg15-r32-a64-lr100-head60-v1-dp4-m4-exp01`，选模目录在其路径后追加 `-selection`。

- 训练目录保留 `config.json`、`training-events.jsonl`、`checkpoint-*/nav2.pt`、`resume.pt`、`resume.previous.pt` 和 `COMPLETE.json`。前一份断点从第二次保存起可用。依托持久盘上的项目、数据和日志目录备份，保留每次启动的命令、提交号、硬件、日志、重启原因及面板结果。
- 将选模目录的 `status.json`、`scores.csv`、`best/nav2.pt`、`last/nav2.pt` 和相应 `selection.json` 交给负责人，标明步数、成功数、SR、SPL 和权重 SHA-256。详细要求见 [BEST.md](BEST.md)。
- 128 条仅用于选模。对比时还要在两版相同的全量协议下独立运行 best，不能拿这个面板的最高值代替全量结果。新实验尚无 SR。

本仓库仅发布代码、固定 ID、配置与验证说明。场景、数据、模型及凭据沿用已有的授权和存放位置。
