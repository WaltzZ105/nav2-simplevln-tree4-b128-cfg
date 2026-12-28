"""Optional Linux CPU check using the original order, real labels and four local Gloo ranks."""
import os
from pathlib import Path
from datetime import timedelta
import tempfile

from job import name_job


def worker(rank, rendezvous, indices):
    name_job()
    import torch
    import torch.distributed as dist
    import numpy as np
    from training.cfg import check_batch, count_at, is_null
    from training.tree4_labels import LabelReader
    from settings import TREE
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank,
                            world_size=4, timeout=timedelta(seconds=90))
    try:
        stream = np.arange(128).reshape(8, 4, 4)[:, rank, :].reshape(-1)
        labels = LabelReader(TREE)
        for update in (0, 1, 2, 199, 200, 9999, 17199, 22596):
            slots = stream + 128 * update
            flags = np.asarray([is_null(s) for s in slots])
            local = indices[update, stream]
            assert not (flags & (local < 0)).any()
            # Read a real target from an empty-instruction slot when available.
            if flags.any():
                y = labels(int(local[flags][0]))
                assert y["real"] and y["mask"].any() and y["heat"].max() == 1
            raw = torch.tensor(np.stack([slots,local,flags]),dtype=torch.int64)
            gathered = torch.empty((12, 32), dtype=torch.int64)
            dist.all_gather_into_tensor(gathered,raw.contiguous())
            rows = gathered.view(4,3,-1).permute(1,0,2).reshape(3,128).numpy()
            n = check_batch(rows,indices[update],update)
            totals = torch.tensor([len(local), int((local >= 0).sum()), int(flags.sum())])
            dist.all_reduce(totals)
            assert totals.tolist() == [128, 24 if update == 22596 else 128, n]
            assert n == count_at(update)
            if rank == 0:
                print("CPU DP=4 micro=4 accum=8",update+1,totals.tolist(),flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    name_job()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not __debug__:
        raise SystemExit("Run with CUDA_VISIBLE_DEVICES='' and assertions enabled")
    import torch.multiprocessing as mp
    from settings import ORDER
    from training.tree4_labels import order
    from training.cfg import checked_mask
    from batch_plan import verified_schedule
    rows=verified_schedule(order(ORDER)).reshape(-1,128)
    checked_mask()
    with tempfile.TemporaryDirectory() as d:
        url = (Path(d).resolve() / "rdzv").as_uri()
        mp.start_processes(worker,args=(url,rows),nprocs=4,join=True,start_method="fork")
