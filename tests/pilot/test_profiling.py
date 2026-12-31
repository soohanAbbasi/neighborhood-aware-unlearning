"""Speed-audit tools (src/pilot/profiling.py): measurement only, on toy data."""

import json
import os
from dataclasses import dataclass, field
from typing import Dict

import lightning as L
import pytest
import torch

import src.utils  # noqa: F401  (import order: avoids a circular import in the repo)
from src.pilot import profiling as PR
from src.pilot import train_run as T

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DL = "data_loading.train_dataloader_config.dataloader"


def test_summarize():
    s = PR.summarize([3, 1, 2, 4])
    assert s["n"] == 4 and s["mean"] == 2.5 and s["median"] == 2.5 and s["max"] == 4
    assert s["total"] == 10 and s["p90"] == 4
    assert PR.summarize([]) == {"n": 0, "mean": None, "median": None, "p90": None,
                                "max": None, "total": 0.0}


def _toy_batch():
    from src.data.loading.components.interfaces import (SequentialModelInputData,
                                                        SequentialModuleLabelData)
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1], [1, 0, 0, 0]])
    seq = torch.arange(12).reshape(3, 4)
    labels = torch.tensor([10, 11, 20, 21, 30, 31])  # 2 labels per row
    loc = torch.tensor([[0, 2], [0, 3], [1, 4], [1, 5], [2, 1], [2, 2]])
    mi = SequentialModelInputData(user_id_list=None, transformed_sequences={"s": seq}, mask=mask)
    ld = SequentialModuleLabelData(labels={"s": labels}, label_location={"s": loc})
    return mi, ld


def test_tile_to_windows_orders_longest_first_and_keeps_labels_with_rows():
    mi, ld = _toy_batch()
    t_mi, t_ld = PR.tile_to_windows(mi, ld, 5)
    # lengths 2, 4, 1 -> order rows 1, 0, 2, then cycle
    assert t_mi.mask.sum(1).tolist() == [4, 2, 1, 4, 2]
    assert t_mi.transformed_sequences["s"][:, 0].tolist() == [4, 0, 8, 4, 0]
    assert t_ld.labels["s"].tolist() == [20, 21, 10, 11, 30, 31, 20, 21, 10, 11]
    loc = t_ld.label_location["s"].reshape(5, 2, 2)
    assert loc[:, :, 0].tolist() == [[i, i] for i in range(5)]  # rows renumbered
    assert loc[:, :, 1].tolist() == [[4, 5], [2, 3], [1, 2], [4, 5], [2, 3]]  # columns kept
    assert mi.mask.shape[0] == 3  # input untouched


def _rows(spec):
    """rows from (step_before, step_after, host, device)."""
    return [{"step_before": a, "step_after": b, "host_s": h, "device_s": d, "windows": 10,
             "real_tokens": 5, "peak_gpu_mem_allocated_gb": None} for a, b, h, d in spec]


def test_build_report_excludes_warmup_and_counts_steps():
    rows = _rows([(0, 0, 9, 9), (0, 1, 9, 9),          # warm-up step 0 -> 1 (excluded)
                  (1, 1, 1, 3), (1, 2, 1, 5),          # step 2: 10 s
                  (2, 2, 2, 2), (2, 3, 2, 4)])         # step 3: 10 s
    r = PR.build_report(rows, warmup_steps=1, worst_case=None, meta={"x": 1})
    assert r["x"] == 1 and r["micro_batches_measured"] == 4 and r["opt_steps_measured"] == 2
    assert r["s_per_opt_step"] == pytest.approx(10.0)
    assert r["host_share"] == pytest.approx(6 / 20)
    assert r["host_s_per_micro_batch"]["mean"] == pytest.approx(1.5)


def test_merge_overrides_replaces_keys():
    base = ["a=1", "trainer.devices=1", "trainer.strategy=auto", "+x.y=2"]
    out = PR.merge_overrides(base, ["trainer.devices=2", "++x.y=3", "trainer.strategy=ddp"])
    assert out == ["a=1", "trainer.devices=2", "++x.y=3", "trainer.strategy=ddp"]
    assert PR.merge_overrides(["a=1"], ["b=2", "+a=3", "b=4"]) == ["+a=3", "b=4"]


def test_conflicting_keys():
    assert PR.conflicting_keys(T.OOM_RULE_OVERRIDES, PR.DDP2) == [
        "trainer.accumulate_grad_batches", "trainer.val_check_interval"]
    assert PR.conflicting_keys([], PR.DDP2) == []


def test_profiler_overrides():
    f = PR.profiler_overrides("/l/p.json", warmup_steps=3, worst_case_windows=512)
    assert f == ["+callbacks.pilot_profiler._target_=src.pilot.profiling.StepProfiler",
                 "+callbacks.pilot_profiler.out_path='/l/p.json'",
                 "+callbacks.pilot_profiler.warmup_steps=3",
                 "+callbacks.pilot_profiler.worst_case_windows=512"]
    assert len(PR.profiler_overrides("/p", worst_case_windows=None)) == 3


def test_profile_variants_by_gpu_count():
    assert set(PR.profile_variants(1)) == {"fp32_workers1", "fp32_workers0", "fp32_workers2",
                                           "amp16_workers1"}
    assert {"ddp2_fp32_workers1", "ddp2_amp16_workers1"} <= set(PR.profile_variants(2))
    assert PR.profile_variants(1)["fp32_workers1"] == []


def _compose(cmd):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import OmegaConf

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=os.path.join(REPO, "configs"), version_base="1.3"):
        cfg = compose(config_name="train", overrides=[c for c in cmd[3:] if not c.startswith("hydra.")])
    c = OmegaConf.to_container(cfg, resolve=False)

    def flat(d, p=""):
        out = {}
        for k, v in d.items():
            out.update(flat(v, f"{p}{k}.") if isinstance(v, dict) else {f"{p}{k}": v})
        return out
    return flat(c)


@pytest.fixture(scope="module")
def composed():
    base = _compose(T.train_command("/d", "/s.pt", "/run", 2, max_steps=8))
    out = {}
    for name, flags in PR.profile_variants(2).items():
        cmd = PR.merge_overrides(T.train_command("/d", "/s.pt", "/run", 2, max_steps=8),
                                 PR.NO_VALIDATION + PR.profiler_overrides("/p.json") + flags)
        out[name] = _compose(cmd)
    return base, out


ALLOWED = {"trainer.precision", f"{DL}.num_workers", f"{DL}.timeout", "trainer.devices",
           "trainer.strategy", "trainer.accumulate_grad_batches", "trainer.val_check_interval",
           "trainer.limit_val_batches", "callbacks.model_checkpoint", "callbacks.early_stopping"}


def test_profile_variants_keep_the_training_math(composed):
    """Same model and windows; 512 users per optimizer step; validation (if it ran) every 100
    optimizer steps. Only the listed run settings differ from the repo config."""
    base, variants = composed
    for name, c in variants.items():
        changed = {k for k in set(base) | set(c)
                   if base.get(k) != c.get(k) and not k.startswith("callbacks.pilot_profiler")}
        # callbacks set to null drop their sub-keys
        changed = {k for k in changed if not any(k.startswith(a + ".") for a in
                                                 ("callbacks.model_checkpoint", "callbacks.early_stopping"))}
        assert changed <= ALLOWED, (name, changed - ALLOWED)
        devices = c["trainer.devices"]
        users = c[f"{DL}.batch_size_per_device"] * c["trainer.accumulate_grad_batches"] * devices
        assert users == 512, name
        assert c[f"{DL}.collate_fn.max_batch_size"] == 512
        assert c["trainer.val_check_interval"] // c["trainer.accumulate_grad_batches"] == 100, name
        assert c["model.mlp_layers"] == base["model.mlp_layers"]
    assert variants["ddp2_fp32_workers1"]["trainer.strategy"] == "ddp"
    assert variants["amp16_workers1"]["trainer.precision"] == "16-mixed"
    assert variants["fp32_workers1"]["trainer.precision"] == base["trainer.precision"] == "32-true"


def test_profile_summary_speedup_and_hours():
    reports = {"fp32_workers1": {"s_per_opt_step": 15.0, "host_share": 0.01},
               "amp16_workers1": {"s_per_opt_step": 6.0}, "broken": {"error": "OOM"}}
    s = PR.profile_summary(reports, val_s=164.0, horizons=(5000,))
    assert s["amp16_workers1"]["speedup_vs_baseline"] == pytest.approx(2.5)
    assert s["fp32_workers1"]["hours"][5000] == pytest.approx((5000 * 15 + 50 * 164) / 3600)
    assert s["broken"]["s_per_opt_step"] is None and s["broken"]["hours"] == {}


@dataclass
class _In:
    transformed_sequences: Dict[str, torch.Tensor]
    mask: torch.Tensor
    user_id_list: object = None


@dataclass
class _Lab:
    labels: Dict[str, torch.Tensor] = field(default_factory=dict)
    label_location: Dict[str, torch.Tensor] = field(default_factory=dict)


class _Tiny(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(4, 1)

    def model_step(self, model_input, label_data):
        x = model_input.transformed_sequences["s"].float()
        return None, ((self.lin(x).squeeze(-1) - label_data.labels["s"].float()) ** 2).mean()

    def training_step(self, batch, batch_idx):
        return self.model_step(*batch)[1]

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.01)


def _loader(n=24):
    data = [(_In({"s": torch.randn(3, 4)}, torch.ones(3, 4, dtype=torch.long)),
             _Lab({"s": torch.randn(3)})) for _ in range(n)]
    return torch.utils.data.DataLoader(data, batch_size=None, collate_fn=lambda b: b)


def test_step_profiler_in_a_tiny_fit(tmp_path):
    out = tmp_path / "prof.json"
    cb = PR.StepProfiler(str(out), warmup_steps=1, worst_case_windows=7)
    trainer = L.Trainer(accelerator="cpu", devices=1, max_steps=4, accumulate_grad_batches=2,
                        callbacks=[cb], logger=False, enable_checkpointing=False,
                        enable_progress_bar=False, enable_model_summary=False)
    model = _Tiny()
    trainer.fit(model, _loader())
    r = json.load(open(out))
    assert trainer.global_step == 4
    assert len(r["rows"]) == 8 and r["opt_steps_measured"] == 3 and r["micro_batches_measured"] == 6
    assert r["worst_case"]["ok"] is True and r["worst_case"]["windows"] == 7
    assert r["s_per_opt_step"] > 0 and 0 <= r["host_share"] <= 1
    assert r["accumulate_grad_batches"] == 2 and r["world_size"] == 1


def test_step_profiler_worst_case_does_not_change_training(tmp_path):
    """Same seed with and without the worst-case pass: identical weights after training."""
    def run(worst):
        L.seed_everything(0)
        model = _Tiny()
        cb = PR.StepProfiler(str(tmp_path / f"p{worst}.json"), worst_case_windows=worst)
        L.Trainer(accelerator="cpu", devices=1, max_steps=3, accumulate_grad_batches=2,
                  callbacks=[cb], logger=False, enable_checkpointing=False,
                  enable_progress_bar=False, enable_model_summary=False).fit(model, _loader())
        return [p.detach().clone() for p in model.parameters()]
    L.seed_everything(1)
    a = run(None)
    L.seed_everything(1)
    b = run(9)
    assert all(torch.equal(x, y) for x, y in zip(a, b))
