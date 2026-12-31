#!/usr/bin/env bash
# Partner handoff. Use the previous data + feature store; always start a new CFG lineage.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export NAV2_JOB_NAME=robotwin PYTHONDONTWRITEBYTECODE=1
[[ $# == 1 ]] || { echo 'Use bash hku.sh plan|check|start|resume|finish' >&2; exit 2; }
cmd="$1"
case "$cmd" in plan|check|start|resume|finish) ;; *) exit 2 ;; esac
export NAV2_MICRO="${NAV2_MICRO:-4}"
if [[ "$cmd" == plan ]]; then exec bash tune.sh plan; fi
for k in NAV2_WORK NAV2_DATA NAV2_MODEL NAV2_SIM_PYTHON NAV2_PANEL_DIR; do
    [[ "${!k:-}" == /* && -e "${!k}" ]] || { echo "Missing absolute path: $k" >&2; exit 2; }
done
if [[ "$cmd" == check ]]; then
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"
else
    : "${CUDA_VISIBLE_DEVICES:?Specify the allocated devices; the script never polls for GPUs}"
fi
for k in NAV2_BEST_ARGS NAV2_BEST_STEP NAV2_SWITCH_FROM NAV2_RUN NAV2_STOP_AT NAV2_SMOKE_STEPS NAV2_TEST_MICRO; do
    [[ -z "${!k:-}" ]] || { echo "Unset $k from previous runs" >&2; exit 2; }
done
if [[ -n "${NAV2_PEER_ROOT:-}" ]]; then
    export SIMPLEVLN_ROOT="${SIMPLEVLN_ROOT:-$NAV2_PEER_ROOT/third_party/SimpleVLN}"
    export PYTHONPATH="$NAV2_PEER_ROOT/third_party/ms-swift:${PYTHONPATH:-}"
fi
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export NAV2_EVAL_EPISODES="$NAV2_PANEL_DIR/val_unseen.json.gz" NAV2_EVAL_SCENES="$NAV2_PANEL_DIR"
export NAV2_EVAL="${NAV2_EVAL:-1}"
export MAX_PIXELS=1003520 IMAGE_MIN_TOKEN_NUM=4 MIN_PIXELS=4096 NVTE_TORCH_COMPILE=0
export NAV2_SMOKE=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1
layout="$(python3 -B batch_plan.py)"
read -r NAV2_NPROC NAV2_MICRO accum <<< "$layout"
export NAV2_NPROC NAV2_MICRO
name="$(python3 -B -c 'from tuning import run_name; print(run_name())')"
run="$NAV2_WORK/full/$name"
out="$run-selection"
echo "Training: $run"
echo "Selection: $out"
IFS=, read -ra ids <<< "$CUDA_VISIBLE_DEVICES"
eval_ids=""
if [[ -n "$CUDA_VISIBLE_DEVICES" ]]; then eval_ids=$(IFS=,;echo "${ids[*]:0:4}"); fi
if [[ "$cmd" == start || "$cmd" == check ]]; then
    bash tune.sh plan
    bash tune.sh test
    bash tune.sh check
    CUDA_VISIBLE_DEVICES="" bash run.sh check
    CUDA_VISIBLE_DEVICES="" python3 -B -c 'from best128 import preflight; preflight(require_gpus=False)'
    if [[ "$cmd" == check ]]; then exit 0; fi
    for d in "$run" "$out" "$run-probe"; do
        if [[ -e "$d" ]]; then echo "Existing $d. Use resume/finish or a fresh NAV2_TAG." >&2; exit 2; fi
    done
    bash tune.sh probe
    bash tune.sh probe-resume
    CUDA_VISIBLE_DEVICES="$eval_ids" bash tune.sh evaluate "$run-probe/checkpoint-3/nav2.pt" --limit 4
    bash tune.sh train
elif [[ "$cmd" == resume ]]; then
    bash tune.sh resume
fi
[[ -f "$run/COMPLETE.json" && ! -f "$run/SWITCH.json" ]] || {
    echo 'Expected one completed run. Use best.sh finish with all segments after a layout switch.' >&2; exit 2;
}
CUDA_VISIBLE_DEVICES="$eval_ids" exec bash best.sh finish --after 9800 --run "$run" --out "$out"
