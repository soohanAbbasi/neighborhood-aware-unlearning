"""Deterministic "full prefix -> next item" windows for offline snapshot scoring.

For a user with training history ``[i_0, ..., i_{n-1}]`` there are ``n - 1`` windows; window
``t`` (``t = 1 .. n-1``) has context ``[i_0, ..., i_{t-1}]`` and target ``i_t``.

Model inputs are built exactly like the training collate path does for one window
(``collate_fn_train`` + ``pad_or_trim_sequence`` + ``NextKTokenMasking``):

1. the window's items (context + target) are mapped to semantic-ID tokens and flattened;
2. if longer than ``sequence_length`` tokens, only the LAST ``sequence_length`` tokens are
   kept (left trim, ``src/data/loading/utils.py::pad_or_trim_sequence``);
3. the last ``num_hierarchies`` tokens become the labels and are replaced by padding in the
   input; the attention mask covers the remaining (context) tokens only;
4. ``user_id`` is a ``[B, sequence_length]`` tensor with the id in column 0 and padding
   elsewhere, as produced by the collate function for the ``user_id`` feature.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np
import torch


@dataclass
class WindowIndex:
    """Flat index of all windows.

    Attributes:
        user_row: ``[W]`` int64, row of the user in the (sorted) user list.
        end: ``[W]`` int64, position of the target item in that user's history; the
            context is ``history[:end]``.
    """

    user_row: np.ndarray
    end: np.ndarray

    def __len__(self) -> int:
        return int(self.user_row.shape[0])


def build_prefix_windows(history_lengths: Sequence[int]) -> WindowIndex:
    """Enumerate all ``n - 1`` full-prefix windows per user (users with ``n < 2`` get none).

    Windows are ordered by user row, then by target position.
    """
    lengths = np.asarray(history_lengths, dtype=np.int64)
    if lengths.ndim != 1:
        raise ValueError("history_lengths must be 1-D")
    if (lengths < 0).any():
        raise ValueError("history lengths must be non-negative")
    counts = np.clip(lengths - 1, 0, None)
    total = int(counts.sum())
    user_row = np.repeat(np.arange(lengths.shape[0], dtype=np.int64), counts)
    starts = np.cumsum(counts) - counts  # first flat index of each user's windows
    end = np.arange(total, dtype=np.int64) - np.repeat(starts, counts) + 1
    return WindowIndex(user_row=user_row, end=end)


def window_tokens(
    items: np.ndarray, sid_table: torch.Tensor, sequence_length: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Context tokens and target tokens for one window.

    Args:
        items: item ids of the window, context followed by the target (at least 2 items).
        sid_table: ``[num_items, num_hierarchies]`` semantic-ID table.
        sequence_length: token budget of the model input (``sequence_length`` in the config).

    Returns:
        ``(context_tokens [<= sequence_length - H], target_tokens [H])``.
    """
    num_hierarchies = int(sid_table.shape[1])
    if len(items) < 2:
        raise ValueError("a window needs at least one context item and one target")
    tokens = sid_table[torch.as_tensor(np.asarray(items), dtype=torch.long)].reshape(-1)
    if tokens.numel() > sequence_length:
        tokens = tokens[-sequence_length:]
    if tokens.numel() <= num_hierarchies:
        raise ValueError(
            "sequence_length leaves no context tokens; training would reject this window"
        )
    return tokens[:-num_hierarchies], tokens[-num_hierarchies:]


def build_window_batch(
    histories: Sequence[np.ndarray],
    user_ids: np.ndarray,
    windows: WindowIndex,
    batch_indices: np.ndarray,
    sid_table: torch.Tensor,
    sequence_length: int,
    padding_token: int = -1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build model inputs for a batch of windows.

    Returns:
        ``input_ids [B, L]``, ``attention_mask [B, L]``, ``future_ids [B, H]`` and
        ``user_id [B, L]`` (all long), with ``L = sequence_length``.
    """
    num_hierarchies = int(sid_table.shape[1])
    batch_indices = np.asarray(batch_indices, dtype=np.int64)
    bsz = int(batch_indices.shape[0])
    input_ids = torch.full((bsz, sequence_length), padding_token, dtype=torch.long)
    future_ids = torch.empty((bsz, num_hierarchies), dtype=torch.long)
    rows = windows.user_row[batch_indices]
    ends = windows.end[batch_indices]
    for b in range(bsz):
        items = histories[int(rows[b])][: int(ends[b]) + 1]
        context, target = window_tokens(items, sid_table, sequence_length)
        input_ids[b, : context.numel()] = context
        future_ids[b] = target
    attention_mask = (input_ids != padding_token).long()
    user_id = torch.full((bsz, sequence_length), padding_token, dtype=torch.long)
    user_id[:, 0] = torch.as_tensor(np.asarray(user_ids)[rows], dtype=torch.long)
    return input_ids, attention_mask, future_ids, user_id
