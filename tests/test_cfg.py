"""End-to-end invariants for the B128 change, with no CUDA or external assets."""
import hashlib
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import torch
import best128
import tuning
from batch_plan import BATCH, N_STEPS, SAMPLES
from training.cfg import (check_batch, checked_mask, count_at, guided, is_null,
                          null_messages, MASK_SHA, CFG_SIGNATURE)
from training.memory import messages
from training.tree4_labels import channel, ROWS
from training.tree4_batch import Scheduled, TargetCollator
from training.resume import compatible
from eval_server import decode, guided_prediction


class CFG(unittest.TestCase):
    def test_habitat_source_install(self):
        from types import SimpleNamespace
        from check_habitat import PackageNotFoundError, validate
        current=SimpleNamespace(__version__="0.2.4")
        with patch("check_habitat.version",side_effect=PackageNotFoundError):
            validate("habitat-lab",current)
            self.assertRaises(RuntimeError,validate,"habitat-lab",SimpleNamespace())
            self.assertRaises(RuntimeError,validate,"habitat-lab",SimpleNamespace(__version__="0.3.0"))
        with patch("check_habitat.version",return_value="0.3.0"):
            self.assertRaises(RuntimeError,validate,"habitat-sim",current)

    def test_matches_uploaded_config(self):
        import json
        from batch_plan import execution
        base = json.loads((Path(__file__).resolve().parents[1]/"config/b128_reference.json").read_text())
        test = tuning.expected_signature("full")
        test.update(execution(4,4))
        for key in CFG_SIGNATURE:
            self.assertEqual(test.pop(key),CFG_SIGNATURE[key])
        self.assertNotEqual(test["tuning"]["name"],base["tuning"]["name"])
        test["tuning"] = dict(test["tuning"],name=base["tuning"]["name"])
        self.assertEqual(test,base)
        self.assertRaises(ValueError,tuning.require_cfg,base)

    def test_all_reference_positions(self):
        mask = checked_mask()
        self.assertEqual(mask.shape, (22597, 128))
        self.assertEqual(int(mask.sum()), 289231)
        self.assertEqual(hashlib.sha256(mask.tobytes()).hexdigest(),
                         'e310858d268ffa930e91d10503ca87b26d62e8aa50fc5cceb4c1900362273b7c')
        self.assertEqual(mask.sum(1)[:5].tolist(), [12,15,12,6,19])
        self.assertEqual(mask[:17200].sum(), 220160)
        self.assertEqual(count_at(22596), 2)
        self.assertFalse(mask.ravel()[SAMPLES:].any())
        self.assertTrue((mask.ravel()[:9038*320].reshape(-1,320).sum(1) == 32).all())
        self.assertEqual(mask.ravel()[9038*320:].sum(), 15)
        self.assertRaises(IndexError, is_null, -1)
        self.assertRaises(IndexError, is_null, BATCH*N_STEPS)

    def test_dp_order_and_corruption(self):
        rng = np.random.default_rng(8)
        for i in (0, 1, 2, 3, 199, 200, 17200, 22596):
            pos = np.arange(BATCH) + i * BATCH
            ids = np.where(pos < ROWS, pos % 1001, -1)
            record = np.stack([pos,ids,checked_mask()[i]])
            for cards in (1,2,4,8):
                order = np.arange(128).reshape(-1,cards).T.ravel()
                self.assertEqual(check_batch(record[:,order],ids,i),count_at(i))
            self.assertEqual(check_batch(record[:,rng.permutation(BATCH)],ids,i),count_at(i))
            for f in (0,1,2):
                invalid=record.copy()
                invalid[f,1] ^= 1
                self.assertRaises(ValueError,check_batch,invalid,ids,i)

    def test_only_instruction_changes(self):
        for n in (2,5,9):
            actual=messages("turn left here",n)
            actual[1]["content"]=actual[1]["content"].replace("turn left here","")
            self.assertEqual(actual,null_messages(n))
        self.assertRaises(ValueError,null_messages,3)

    def test_batch_same_labels_and_padding(self):
        class Dataset:
            def __len__(self):return ROWS
            def __getitem__(self,i):return self.encoded(i,False)
            def encoded(self,i,blank):return dict(channel=channel(i),blank=blank)
        seq=np.full(128,17)
        with patch('training.tree4_batch.order',return_value=seq):
            ds=Scheduled(Dataset(),None)
        ds.drop_instructions=True
        p,q=(int(np.flatnonzero(checked_mask()[0]==k)[0]) for k in [0,1])
        pair=[ds[p],ds[q]]
        self.assertEqual([r["blank"] for r in pair],[False,True])
        self.assertEqual(pair[0]["channel"],pair[1]["channel"])
        def pack(rs):
            self.assertTrue(all(set(r)=={"channel","blank"} for r in rs))
            return dict(channel=[r['channel'] for r in rs],seq_lens=[1,1],
                        input_ids=torch.tensor([int(r["blank"]) for r in rs]))
        def labels(i):
            return dict(real=np.array(True),heat=np.eye(2,dtype='f')[:,0],
                        mask=np.array([True,False]),action=np.full((2,4,4),.25,dtype='f'))
        with patch("training.tree4_batch.LabelReader",return_value=labels):
            out=TargetCollator(pack,None)(pair)
        for key in ["heat","action","mask","real"]:
            x=out["nav2_targets"][key]
            self.assertTrue(torch.equal(x[0],x[1]))
        self.assertEqual(out["audit"].tolist(),[[p,q],[17,17],[0,1]])
        self.assertTrue(torch.all(out["labels"]==-100))
        ds.indices=np.full(BATCH*N_STEPS,-1,dtype=np.int32)
        self.assertEqual(ds[-1]["channel"],channel(-1))
        self.assertFalse(ds[-1]["_cfg_null"])
        self.assertRaises(RuntimeError,ds.__getitem__,q)

    def test_genuine_second_forward_reuses_vision_and_conditional_actions(self):
        hc=torch.zeros(1,512)
        hc[0,:2]=torch.tensor([2.6,2.3])
        hu=torch.zeros_like(hc)
        hu[0,:2]=torch.tensor([3.,1.2])
        ac=torch.zeros(1,512,4,4)
        ac[0,0,:,0]=2.
        for j,k in enumerate([1,1,0,2]):ac[0,1,j,k]=4.
        self.assertEqual(decode(hc,ac)["chosen"],"FFFF")
        z=object()
        c=dict(messages=messages("turn left here",9),images=[object() for _ in range(9)])
        calls=[]
        def forward(e,v=None):
            calls.append(v)
            self.assertEqual(c["images"],e["images"])
            if v is None:
                self.assertIs(e,c)
                return hc,ac,z
            self.assertEqual(e["messages"],null_messages(9))
            return hu,torch.full_like(ac,float("nan")),z
        y=guided_prediction(c,forward)
        self.assertEqual(calls,[None,z])
        self.assertEqual((y["query"],y["chosen"]),(1,"LLFR"))
        torch.testing.assert_close(guided(hc,hu),hu+1.5*(hc-hu))
        self.assertEqual(guided(hc.bfloat16(),hu.bfloat16()).dtype,torch.float32)
        self.assertRaises(ValueError,guided,hc[:,:511],hu)

    def test_reject_mixed_runs_and_check_selection_window(self):
        s=tuning.expected_signature("full")
        self.assertEqual(s['cfg_mask_u8_sha256'],MASK_SHA)
        best128.signature(s)
        for k in CFG_SIGNATURE:
            bad=dict(s)
            bad.pop(k)
            self.assertRaises(ValueError,best128.signature,bad)
            self.assertRaises(ValueError,compatible,bad,s,True)
        self.assertRaises(ValueError,tuning.require_cfg,dict(s,guidance=2.0))
        plan=best128.candidates(22597,9800)
        self.assertEqual((len(plan),plan[0],plan[-1]),(33,10000,22597))
        self.assertIn(17200,plan)
