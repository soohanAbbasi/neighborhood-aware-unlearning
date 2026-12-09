import math

import numpy as np
import pytest
import torch

from src.pilot.scoring import (
    accumulate_per_user,
    finalize_means,
    model_per_level_logits,
    per_level_ce,
    score_windows,
)
from src.pilot.windows import build_prefix_windows, build_window_batch
from tests.pilot.conftest import repo_collate, tiny_tiger


def test_per_level_ce_matches_mean_reduced_loss():
    torch.manual_seed(0)
    logits = torch.randn(5, 4, 7)
    targets = torch.randint(0, 7, (5, 4))
    ce = per_level_ce(logits, targets)
    assert ce.shape == (5, 4)
    loss_fn = torch.nn.CrossEntropyLoss()
    total = 0.0
    for h in range(4):
        ref = loss_fn(logits[:, h], targets[:, h])
        assert torch.allclose(ce[:, h].mean(), ref, atol=1e-6)
        total = total + ref
    # the training loss is the sum over levels of the per-level batch means
    assert torch.allclose(ce.mean(0).sum(), total, atol=1e-6)


def test_per_level_ce_shape_errors():
    with pytest.raises(ValueError):
        per_level_ce(torch.randn(2, 4), torch.zeros(2, 4, dtype=torch.long))
    with pytest.raises(ValueError):
        per_level_ce(torch.randn(2, 3, 5), torch.zeros(2, 4, dtype=torch.long))


def test_accumulate_and_mean_per_user_vs_loop():
    torch.manual_seed(1)
    ce = torch.rand(9, 4)
    rows = torch.tensor([0, 0, 2, 2, 2, 2, 2, 2, 3])
    sums = torch.zeros(5, 4, dtype=torch.float64)
    counts = torch.zeros(5, dtype=torch.int64)
    # accumulate in two chunks: result must not depend on batching
    accumulate_per_user(ce[:4], rows[:4], sums, counts)
    accumulate_per_user(ce[4:], rows[4:], sums, counts)
    means = finalize_means(sums, counts)
    assert counts.tolist() == [2, 0, 6, 1, 0]
    for u in (0, 2, 3):
        assert torch.allclose(means[u].float(), ce[rows == u].mean(0), atol=1e-6)
    assert torch.isnan(means[1]).all() and torch.isnan(means[4]).all()


def test_model_logits_sum_equals_model_step_loss(sid_table, toy_histories):
    """Scorer logits reproduce the repo's training loss on the same batch (eval mode)."""
    codebooks = sid_table.t().contiguous()  # [H, N]
    model = tiny_tiger(codebooks).eval()
    user_ids, histories = toy_histories
    w = build_prefix_windows([h.size for h in histories])
    idx = np.arange(len(w))
    ids, mask, fut, uid = build_window_batch(histories, user_ids, w, idx, sid_table, 120)
    token_seqs = [
        sid_table[torch.as_tensor(histories[r][: e + 1])].reshape(-1)
        for r, e in zip(w.user_row, w.end)
    ]
    model_input, label_data = repo_collate(token_seqs, user_ids[w.user_row], 120, 4)
    with torch.no_grad():
        _, repo_loss = model.model_step(model_input=model_input, label_data=label_data)
        logits = model_per_level_logits(model, ids, mask, fut, uid)
        ours = per_level_ce(logits, fut)
    assert logits.shape == (len(w), 4, int(codebooks.max()) + 1)
    assert torch.allclose(ours.mean(0).sum(), repo_loss, atol=1e-5)


def test_score_windows_per_user_means_and_mode(sid_table, toy_histories):
    codebooks = sid_table.t().contiguous()
    model = tiny_tiger(codebooks)
    model.train()
    user_ids, histories = toy_histories
    w = build_prefix_windows([h.size for h in histories])
    means_a, counts = score_windows(
        model, histories, user_ids, w, sid_table, 120, batch_size=2, device=torch.device("cpu")
    )
    means_b, _ = score_windows(
        model, histories, user_ids, w, sid_table, 120, batch_size=100, device=torch.device("cpu")
    )
    assert model.training  # training mode restored
    assert means_a.shape == (4, 4) and counts.tolist() == [2, 0, 6, 1]
    assert torch.isnan(means_a[1]).all()
    # deterministic (eval, no dropout) and independent of batch size
    assert torch.allclose(means_a, means_b, equal_nan=True, atol=1e-6)
    # manual reference for user row 2
    model.eval()
    sel = np.flatnonzero(w.user_row == 2)
    ids, mask, fut, uid = build_window_batch(histories, user_ids, w, sel, sid_table, 120)
    with torch.no_grad():
        ref = per_level_ce(model_per_level_logits(model, ids, mask, fut, uid), fut).mean(0)
    assert torch.allclose(means_a[2], ref, atol=1e-5)
    assert all(math.isfinite(v) for v in means_a[0].tolist())
