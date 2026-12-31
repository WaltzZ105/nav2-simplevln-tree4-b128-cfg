# 闭环评测与选模

## 默认流程

使用 [README](README.md) 的 `bash hku.sh start`。跑满后执行 `finish`，检查 33 个候选是否都已评完。若同卡并行加载两个模型有显存压力，设置 `NAV2_EVAL=0` 后再启动，脚本会在训练进程退出后依次评完。两种方式使用相同的评测规则和权重。

港大上次的评测功能从第 9,800 步以后开启。为了控制挑选次数，此处沿用实际窗口。第 10,000、10,400、…、22,400 步加末步 22,597，共 33 个候选。训练每 200 步保存一次，勿提前清理。每次用固定的 [128 条 R2R val_unseen](config/panel128.json) 做 Habitat 闭环。按成功条数、SPL 由高到低排序，仍相同则选更早的步数。预检的 4 条不参与。

- 每条上限 300 个原子动作，640×480 RGB，水平视角 90°，每次前进 0.25 米、转向 15°。执行 STOP 时距目标严格小于 3 米才计成功。无静止强制停车。
- 系统只接受完整 B128 CFG 训练导出参与选模。每条指令、决策、动作、终止状态与分母都要通过检查。指标缺失保留为缺测。
- 训练内评测复用同一组已分配卡，最多 4 张。评测时其他 rank 等待，完成后接着更新。若启动失败，记录 `Defer evaluation`，保留训练和候选，由 `finish` 读取之前结果并补齐。如果训练本身异常，请先检查训练进度。
- 上次未加 CFG 的权重在 128 条上最高为 68/128，来自第 17,200 步。这个数字仅作基线对照。完整 R2R 全量评测与该面板的上限及停车规则可能不同，请分开记录。

## 已经有面板和环境

先找上次补测使用的 `val_unseen.json.gz`、`mp3d/`、`use-sim.sh`。面板根目录传给 `NAV2_PANEL_DIR`。模拟器和训练环境使用不同 Python。保留原训练环境激活状态，执行 `source /absolute/path/to/sim/use-sim.sh`。也可以手动设置原有的 `NAV2_SIM_PYTHON`、`NAV2_SIM_PYTHONPATH` 和 `NAV2_SIM_LD_LIBRARY_PATH`，要求 Habitat-Lab 与 Habitat-Sim 均为 0.2.4。

若已有授权的完整 R2R val_unseen 和相关场景，但目录格式不同，可先从已有文件整理出固定面板，使用新的私有目录。

```bash
export NAV2_PANEL_DIR=/absolute/path/to/new-private-panel
python -B panel_data.py "$NAV2_PANEL_DIR" \
    --episodes /absolute/path/to/val_unseen.json.gz \
    --scenes /absolute/path/to/scenes-root
```

缺少场景时才需访问[验证集](https://huggingface.co/datasets/WaltzZ105/nav2-tree4-r2r-eval128-20261225)。用自己的账号确认授权、登录 HF，再执行 `python -B panel_data.py "$NAV2_PANEL_DIR"`。只有缺模拟器时才用 `bash install_sim.sh /absolute/path/to/new-sim` 创建独立环境并加载生成的 `use-sim.sh`。不要二次安装到原环境。

## 续测与交付

单个正式训练目录可沿用启动时的路径、`NAV2_TAG`、`NAV2_MICRO` 和卡数，直接执行 `bash hku.sh finish`。只有评测时卡数变化，或希望指定训练目录时，可改用以下离线命令。训练已结束再执行，选择 1 到 4 张已分配的卡。

```bash
RUN=/absolute/path/to/completed-cfg-run
OUT="$RUN-selection"
bash best.sh plan --after 9800 --run "$RUN" --out "$OUT"
bash best.sh finish --after 9800 --run "$RUN" --out "$OUT"
cat "$OUT/status.json"
sha256sum "$OUT/best/nav2.pt" "$OUT/last/nav2.pt"
```

只有 `complete=true`、`expected=evaluated=33`、`missing=[]` 同时成立时才将当前最佳记为最终最佳。若中途换了训练布局，保留各段的 `SWITCH.json` 和源断点，使用 `NAV2_EVAL=0`，按时间顺序重复 `--run "$RUN1" --run "$RUN2"`，用新的 `--out` 复核完整谱系。检查 `best` 和 `last` 指向的归档，跨机器传输要保留它们的目标文件，可用 `cp -L`。内部 `status.json` 和 `scores.csv` 可能带本机路径，公开分享时先脱敏。
