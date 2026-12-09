"""Per-level cross-entropy of a TIGER snapshot on deterministic windows (no gradients).

The per-level logits are computed exactly as in
``SemanticIDEncoderDecoder.model_step`` (teacher-forced forward pass, drop the last decoder
position, one ``decoder_mlp[h]`` head per level), but with ``reduction='none'`` so that every
window keeps its own loss. Nothing in the model or the training loss is changed.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from src.pilot.windows import WindowIndex, build_window_batch


def per_level_ce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Cross-entropy per window and level.

    Args:
        logits: ``[B, H, V]``.
        targets: ``[B, H]`` integer codes.

    Returns:
        ``[B, H]`` float32. ``per_level_ce(...)[:, h].mean()`` equals
        ``torch.nn.CrossEntropyLoss()(logits[:, h], targets[:, h])``.
    """
    if logits.ndim != 3 or targets.ndim != 2 or logits.shape[:2] != targets.shape:
        raise ValueError(
            f"expected logits [B,H,V] and targets [B,H], got {tuple(logits.shape)} and "
            f"{tuple(targets.shape)}"
        )
    bsz, num_levels, vocab = logits.shape
    ce = F.cross_entropy(
        logits.reshape(bsz * num_levels, vocab).float(),
        targets.reshape(-1).long(),
        reduction="none",
    )
    return ce.view(bsz, num_levels)


def accumulate_per_user(
    ce: torch.Tensor,
    user_rows: torch.Tensor,
    sums: torch.Tensor,
    counts: torch.Tensor,
) -> None:
    """Add per-window losses ``ce [B, H]`` into per-user ``sums [U, H]`` and ``counts [U]``."""
    user_rows = user_rows.to(sums.device).long()
    sums.index_add_(0, user_rows, ce.to(sums.dtype))
    counts.index_add_(0, user_rows, torch.ones_like(user_rows, dtype=counts.dtype))


def finalize_means(sums: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """Per-user mean over windows; users without windows get NaN."""
    means = sums / counts.clamp(min=1).unsqueeze(1).to(sums.dtype)
    means[counts == 0] = float("nan")
    return means


def model_per_level_logits(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    future_ids: torch.Tensor,
    user_id: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Teacher-forced per-level logits ``[B, H, V]``, mirroring ``model_step``."""
    decoder_output = model.forward(
        attention_mask_encoder=attention_mask,
        input_ids=input_ids,
        user_id=user_id,
        future_ids=future_ids,
    )
    # model_step drops the last position (it pairs with the prepended BOS token).
    decoder_output = decoder_output[:, :-1]
    return torch.stack(
        [
            model.decoder.decoder_mlp[h](decoder_output[:, h])
            for h in range(model.num_hierarchies)
        ],
        dim=1,
    )


@torch.no_grad()
def score_windows(
    model: torch.nn.Module,
    histories: Sequence[np.ndarray],
    user_ids: np.ndarray,
    windows: WindowIndex,
    sid_table: torch.Tensor,
    sequence_length: int,
    batch_size: int,
    device: torch.device,
    padding_token: int = -1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Mean per-level CE per user over all windows.

    The model is put in eval mode (no dropout). Returns ``(means [U, H] float32 on CPU,
    counts [U] int64 on CPU)``.
    """
    was_training = model.training
    model.eval()
    if hasattr(model, "_make_deterministic"):
        # Same switch the repo applies before validation/test.
        model._make_deterministic(is_training=False)
    num_users = len(histories)
    num_levels = int(sid_table.shape[1])
    sums = torch.zeros((num_users, num_levels), dtype=torch.float64, device=device)
    counts = torch.zeros((num_users,), dtype=torch.int64, device=device)
    try:
        for start in range(0, len(windows), batch_size):
            idx = np.arange(start, min(start + batch_size, len(windows)))
            input_ids, mask, future_ids, uid = build_window_batch(
                histories, user_ids, windows, idx, sid_table, sequence_length, padding_token
            )
            logits = model_per_level_logits(
                model,
                input_ids.to(device),
                mask.to(device),
                future_ids.to(device),
                uid.to(device),
            )
            ce = per_level_ce(logits, future_ids.to(device))
            accumulate_per_user(
                ce, torch.as_tensor(windows.user_row[idx], device=device), sums, counts
            )
    finally:
        if was_training:
            model.train()
            if hasattr(model, "_make_deterministic"):
                model._make_deterministic(is_training=True)
    return finalize_means(sums, counts).float().cpu(), counts.cpu()
