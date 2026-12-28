"""Check the complete handoff orchestration with no GPU job and no simulator."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]


class Handoff(unittest.TestCase):
    def test_hku_stages_and_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            for script in ("hku.sh","batch_plan.py","tuning.py"):
                (d/script).write_bytes((ROOT/script).read_bytes())
            for name in ("training","config","model","work","data","panel"):
                (d/name).mkdir()
            for name in ("training/__init__.py","training/cfg.py","training/memory.py","config/peer_dp4.json"):
                (d/name).write_bytes((ROOT/name).read_bytes())
            for script in ("run.sh","best.sh","tune.sh"):
                (d/script).write_text("""set -eu
echo "$0 $*" >> "$LOG"
if [[ "$1" == train ]]; then
    mkdir -p "$RUN"
    touch "$RUN/COMPLETE.json"
fi
if [[ "$1" == evaluate && -n "${FAIL_PROBE:-}" ]]; then exit 9; fi
""")
            (d/"best128.py").write_text("def preflight(require_gpus=True): pass")
            log=d/"launches"
            run=d/"work/full/tree4-b128-cfg15-r32-a64-lr100-head60-v1-dp4-m4"
            env=dict(PATH=os.environ["PATH"], LOG=str(log), RUN=str(run), NAV2_SIM_PYTHON="/bin/sh",
                     NAV2_PANEL_DIR=str(d/"panel"), NAV2_WORK=str(d/"work"),
                     NAV2_DATA=str(d/"data"), NAV2_MODEL=str(d/"model"), CUDA_VISIBLE_DEVICES="4,5,6,7")
            def call(mode,**extra):
                return subprocess.run(["bash","hku.sh",mode],env={**env,**extra},cwd=d,
                                      text=True,capture_output=True)
            cfg=json.loads(subprocess.check_output(["bash","hku.sh","plan"],env=env,cwd=ROOT))
            self.assertEqual([cfg[k] for k in ("micro","dp","accumulation","guidance")],[4,4,8,1.5])
            self.assertNotEqual(call("start",NAV2_BEST_ARGS="old").returncode,0)
            self.assertNotEqual(call("start",CUDA_VISIBLE_DEVICES="").returncode,0)
            self.assertEqual(call("start",FAIL_PROBE="1").returncode,9)
            self.assertNotIn("tune.sh train",log.read_text())
            log.write_text("")
            r=call("start")
            self.assertEqual(r.returncode,0,r.stderr)
            out=log.read_text().splitlines()
            self.assertEqual(out,["tune.sh plan","tune.sh test","tune.sh check","run.sh check",
                                  "tune.sh probe","tune.sh probe-resume",
                                  f"tune.sh evaluate {run}-probe/checkpoint-3/nav2.pt --limit 4",
                                  "tune.sh train",
                                  f"best.sh finish --after 9800 --run {run} --out {run}-selection"])
            self.assertNotEqual(call("start").returncode,0)
            self.assertEqual(call("finish").returncode,0)
            self.assertEqual(log.read_text().count("tune.sh train"),1)

    def test_keep_previous(self):
        import torch
        from training.resume import atomic_save
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            for step in (1,2,3):
                atomic_save(d/"resume.pt",dict(step=step,signature={"cfg":True}))
            self.assertEqual(torch.load(d/"resume.pt",weights_only=True)["step"],3)
            self.assertEqual(torch.load(d/"resume.previous.pt",weights_only=True)["step"],2)
