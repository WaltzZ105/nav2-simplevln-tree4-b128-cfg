"""CPU tests for the two-head peak ablation. No private samples or GPU required."""
import io
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

import recovery
import tuning
from training.resume import compatible
from training.tree4_labels import LabelReader, IDS, CODES, ROWS, channel, decode_npz
from training.tree4_head import loss_sums
from training.tree4_batch import TargetCollator
from training.peak_targets import POLICY, peak_targets


def encoded():
    h = np.zeros(1147, 'f')
    h[IDS[:6]] = [1, .6, .4, 1, np.nextafter(np.float32(1), np.float32(0)), .25]
    a = np.zeros((1147, 121), 'f')
    a[IDS[:5], CODES.index('FFFF')] = 1
    a[IDS[3], CODES.index('FFFF')] = .25
    a[IDS[3], CODES.index('LSSS')] = .75
    b = io.BytesIO()
    np.savez_compressed(b, heatmap_target=h, action_loss_mask=h > .30, action_class_distribution=a)
    return b.getvalue()


class Peaks(unittest.TestCase):
    def test_two_peaks_and_no_rounding(self):
        y = dict(decode_npz(encoded()), real=np.array(True))
        new = peak_targets(y)
        self.assertEqual(np.flatnonzero(new["mask"]).tolist(), [0, 3])
        self.assertEqual(int(y["mask"].sum()), 5)
        self.assertEqual(new["heat"].dtype, np.float32)
        np.testing.assert_array_equal(new["heat"], new["mask"])
        np.testing.assert_array_equal(new["action"][3], y["action"][3])
        np.testing.assert_array_equal(new["action"][3, 0], [.25, .75, 0, 0])
        self.assertFalse(new["action"][~new["mask"]].any())
        self.assertGreater(float(y["heat"][1]), 0)
        self.assertRaises(ValueError, peak_targets, dict(y, heat=y["heat"] * .99))
        self.assertRaises(ValueError, peak_targets, dict(y, mask=~y["mask"]))

    def test_both_readers_padding_and_null(self):
        buf = encoded()
        ref = dict(offset=0, size=len(buf), member="g00001/n0002.npz")
        row = dict(labels_ref=ref, geometry_id=1, node_id=2, archive='fixture')
        reader = object.__new__(LabelReader)
        reader.root = Path('.')
        reader.row = lambda i: row
        reader.handle = lambda p: io.BytesIO(buf)
        def pack(rows):
            return dict(channel=[r["channel"] for r in rows], seq_lens=[1]*3,
                        input_ids=torch.ones(3, 1, dtype=torch.long))
        with patch.object(recovery, 'record', return_value=row) as rec, \
             patch('training.tree4_batch.LabelReader', return_value=reader):
            batch = TargetCollator(pack, reader.root)([
                dict(channel=channel(i), _cfg_null=j==1, _slot=j)
                for j, i in enumerate([0, ROWS, -1])])
            rec.assert_called_once_with(reader, ROWS)
        y = batch["nav2_targets"]
        self.assertEqual(y["real"].tolist(), [True, True, False])
        self.assertEqual(y["cfg_null"].tolist(), [False, True, False])
        self.assertEqual(y["mask"].sum(1).tolist(), [2, 2, 0])
        for k in ["heat", "mask", "action"]:
            self.assertTrue(torch.equal(y[k][0], y[k][1]))
            self.assertFalse(y[k][2].any())

    def test_loss_denominator_gradient_and_step(self):
        y = dict(decode_npz(encoded()), real=np.array(True))
        single = dict(y, heat=y["heat"].copy(), action=y["action"].copy())
        single["heat"][3] = .7
        single["action"][0] = np.eye(4, dtype='f')[[3]*4]
        padding = dict(y, real=np.array(False), mask=np.zeros(512, bool))
        samples = list(map(peak_targets, (y, single, padding)))
        target = {k:torch.tensor(np.stack([a[k] for a in samples])) for k in samples[0]}
        h = torch.nn.Parameter(torch.zeros(3, 512))
        a = torch.nn.Parameter(torch.zeros(3, 512, 4, 4))
        opt = torch.optim.SGD([h, a], lr=.1)
        den = torch.stack([target["real"].sum(), target["mask"].sum()])
        self.assertEqual(den.tolist(), [2, 3])
        self.assertTrue(torch.all(target["action"][1,0,:,3] == 1))
        def objective():
            return loss_sums((h,a),target) / den
        terms = objective()
        expected = F.binary_cross_entropy_with_logits(h[:2],target["heat"][:2],pos_weight=h.new_tensor(10.))
        torch.testing.assert_close(terms[0], expected)
        torch.testing.assert_close(terms[1], torch.tensor(4.).log())
        terms.sum().backward()
        self.assertTrue((h.grad[:2][target["mask"][:2]] < 0).all())
        self.assertTrue((h.grad[:2][~target["mask"][:2]] > 0).all())
        self.assertFalse(h.grad[2].any())
        self.assertFalse(a.grad[~target["mask"]].any())
        self.assertGreater(float(a.grad[target["mask"]].abs().sum()), 0)
        opt.step()
        self.assertTrue((objective() < terms).all())

    def test_signature(self):
        sig = tuning.expected_signature("full")
        self.assertEqual(sig["target_policy"], POLICY)
        self.assertIn("peakonly", tuning.run_name())
        self.assertEqual(sig['recovery_rows'], 81712)
        self.assertEqual(sig['steps'], 22597)
        tuning.require_cfg(sig)
        for s in [dict(sig, target_policy='gaussian'), dict(sig)]:
            if s['target_policy'] == POLICY:
                del s['target_policy']
            self.assertRaises(ValueError, tuning.require_cfg, s)
            self.assertRaises(ValueError, compatible, s, sig, True)
