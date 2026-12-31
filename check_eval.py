"""Exercise the generated full-eval gate on metadata fixtures. No real weights or CUDA."""
import sys
from pathlib import Path


def main():
    if len(sys.argv) != 2 or not __debug__:
        raise SystemExit("python -B check_eval.py /path/to/peak-eval")
    sys.path.insert(0, str(Path(sys.argv[1]).resolve(strict=True)))
    import numpy as np
    import tuning
    from data import panel
    from identity import identify
    from training.tree4_labels import CODES, POLICY, GRID_SHA
    from training.peak_targets import POLICY as TARGET
    from eval_server import guided_prediction
    sig = tuning.expected_signature('full')
    names = [f'layer{i}' for i in range(40)]
    ck = dict(signature=sig, update=17600, lora_rank=32, lora_alpha=64, history_actions=False,
              policy=POLICY, codes=CODES, mapping=GRID_SHA, max_history_images=8, action_head='4x4',
              targets=names, head={'fixture':1}, input_projection={'fixture':1}, adapter={})
    for name in names:
        ck['adapter'][name+'.lora_A'] = np.zeros((32, 1))
        ck['adapter'][name+'.lora_B'] = np.zeros((1, 32))
    assert len(panel(1839)) == 1839
    assert identify(ck)['target_policy'] == TARGET
    for wrong in ({k:v for k,v in sig.items() if k!='target_policy'},
                  dict(sig,target_policy='gaussian'),dict(sig,run_mode='probe'),dict(sig,guidance=1.0),
                  dict(sig,recovery_rows=0), dict(sig, schedule_i64le_sha256='invalid')):
        try:
            identify(dict(ck,signature=wrong))
        except ValueError:
            continue
        raise AssertionError("Wrong signature accepted")
    print("PASS: 1839 IDs, peak export fixture and six rejected signatures")


if __name__ == '__main__':
    main()
