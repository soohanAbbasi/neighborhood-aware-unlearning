"""CPU part of the speed audit (SPEED_AUDIT.md), measurement only.

With the repo training config (experiment tiger_train_flat) on the Beauty training split:
1. dataloader time per micro-batch in the main process (num_workers 0), split into
   reading + preprocessing and the collate function (collate_with_sid_causal_duplicate);
2. windows per micro-batch, real vs padded tokens;
3. training FLOPs (forward + backward) per micro-batch with torch.utils.flop_counter.

    python scripts/speed_audit_cpu.py DATA_DIR SID_PATH OUT_JSON [N_BATCHES] [N_FLOP_BATCHES]
"""
import json
import os
import statistics as st
import sys
import time
from types import SimpleNamespace

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)

import torch  # noqa: E402

import src.utils  # noqa: E402,F401  (import order: avoids a circular import in the repo)
from src.utils.custom_hydra_resolvers import *  # noqa: E402,F401,F403  (config resolvers)
import hydra  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402
import src.data.loading.components.collate_functions as CF  # noqa: E402


def main(data_dir, sid_path, out_json, n_batches=200, n_flop=4):
    with initialize_config_dir(config_dir=os.path.join(REPO, "configs"), version_base="1.3"):
        cfg = compose(config_name="train", overrides=[
            "experiment=tiger_train_flat", f"data_dir={data_dir}", f"semantic_id_path='{sid_path}'",
            "num_hierarchies=4", "data_loading.train_dataloader_config.dataloader.num_workers=0",
            "data_loading.train_dataloader_config.dataloader.timeout=0"])
    collate_s = []
    orig = CF.collate_with_sid_causal_duplicate

    def timed(*a, **k):
        t = time.perf_counter()
        out = orig(*a, **k)
        collate_s.append(time.perf_counter() - t)
        return out
    CF.collate_with_sid_causal_duplicate = timed  # the partial is built after this

    torch.manual_seed(2)
    dm = hydra.utils.instantiate(cfg.data_loading.datamodule)
    dm.trainer = SimpleNamespace(world_size=1, global_rank=0)
    dm.setup("fit")
    loader = dm.train_dataloader()
    loader = loader[0] if isinstance(loader, tuple) else loader  # get_dataloader returns a 1-tuple
    it = iter(loader)
    total_s, rows, keep = [], [], []
    for i in range(n_batches):
        t = time.perf_counter()
        b = next(it)
        total_s.append(time.perf_counter() - t)
        x = b[0].transformed_sequences["sequence_data"]
        real = (x != -1).sum(1)
        rows.append({"windows": int(x.shape[0]), "padded_tokens": int(x.shape[1]),
                     "max_real_tokens": int(real.max()), "real_fraction": float(real.sum()) / x.numel()})
        if len(keep) < n_flop:
            keep.append(b)
    total, coll = sum(total_s[1:]), sum(collate_s[1:n_batches])
    w = sorted(r["windows"] for r in rows)
    res = {"cpu_count": os.cpu_count(), "n_batches_timed": n_batches - 1,
           "dataloader_s_per_batch": total / (n_batches - 1),
           "collate_s_per_batch": coll / (n_batches - 1),
           "read_preprocess_s_per_batch": (total - coll) / (n_batches - 1),
           "windows": {"mean": st.mean(w), "median": st.median(w), "p90": w[int(0.9 * len(w))],
                       "p99": w[int(0.99 * len(w))], "max": w[-1]},
           "padded_tokens_per_window": sorted({r["padded_tokens"] for r in rows}),
           "max_real_tokens_per_batch_mean": st.mean(r["max_real_tokens"] for r in rows),
           "real_token_fraction": st.mean(r["real_fraction"] for r in rows)}

    from torch.utils.flop_counter import FlopCounterMode
    model = hydra.utils.instantiate(cfg.model)
    model.train()
    flops = []
    for b in keep:
        with FlopCounterMode(display=False) as fc:
            _, loss = model.model_step(model_input=b[0], label_data=b[1])
            loss.backward()
        model.zero_grad()
        n = int(b[0].mask.shape[0])
        flops.append({"windows": n, "train_flops": fc.get_total_flops(),
                      "flops_per_window": fc.get_total_flops() / n})
    res.update({"n_params": sum(p.numel() for p in model.parameters()), "flops": flops,
                "train_flops_per_opt_step_at_mean_windows":
                    st.mean(f["flops_per_window"] for f in flops) * res["windows"]["mean"]
                    * cfg.trainer.accumulate_grad_batches})
    json.dump({"summary": res, "rows": rows}, open(out_json, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], *(int(x) for x in a[3:5]))
