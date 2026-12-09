import numpy as np
import pytest
import torch

from src.pilot.windows import build_prefix_windows, build_window_batch, window_tokens
from tests.pilot.conftest import repo_collate


def test_prefix_windows_count_and_order():
    w = build_prefix_windows([3, 1, 7, 2, 0])
    # n-1 windows per user, none for n<2
    assert len(w) == 2 + 0 + 6 + 1 + 0
    assert w.user_row.tolist() == [0, 0, 2, 2, 2, 2, 2, 2, 3]
    assert w.end.tolist() == [1, 2, 1, 2, 3, 4, 5, 6, 1]


def test_prefix_windows_empty_and_invalid():
    assert len(build_prefix_windows([])) == 0
    assert len(build_prefix_windows([1, 1])) == 0
    with pytest.raises(ValueError):
        build_prefix_windows([-1])


def test_window_tokens_no_trim(sid_table):
    ctx, tgt = window_tokens(np.array([0, 1, 2]), sid_table, sequence_length=120)
    assert ctx.tolist() == sid_table[[0, 1]].reshape(-1).tolist()
    assert tgt.tolist() == sid_table[2].tolist()


def test_window_tokens_left_trim_keeps_last_tokens(sid_table):
    # sequence_length=12 tokens -> 3 items incl. target -> 2 context items kept
    items = np.array([0, 1, 2, 3, 4])
    ctx, tgt = window_tokens(items, sid_table, sequence_length=12)
    assert ctx.tolist() == sid_table[[2, 3]].reshape(-1).tolist()
    assert tgt.tolist() == sid_table[4].tolist()
    # with the repo's 120-token budget: at most 29 context items
    long_items = np.arange(40) % 12
    ctx, _ = window_tokens(long_items, sid_table, sequence_length=120)
    assert ctx.numel() == 29 * 4
    assert ctx.tolist() == sid_table[long_items[10:39]].reshape(-1).tolist()


def test_window_tokens_rejects_degenerate(sid_table):
    with pytest.raises(ValueError):
        window_tokens(np.array([1]), sid_table, 120)
    with pytest.raises(ValueError):
        window_tokens(np.array([1, 2]), sid_table, 4)  # no room for context


def test_build_window_batch_shapes_and_user_id(sid_table, toy_histories):
    user_ids, histories = toy_histories
    w = build_prefix_windows([h.size for h in histories])
    idx = np.arange(len(w))
    ids, mask, fut, uid = build_window_batch(histories, user_ids, w, idx, sid_table, 120)
    assert ids.shape == (len(w), 120) and mask.shape == (len(w), 120)
    assert fut.shape == (len(w), 4) and uid.shape == (len(w), 120)
    assert uid[:, 0].tolist() == user_ids[w.user_row].tolist()
    assert (uid[:, 1:] == -1).all()
    # context length = 4 * end tokens (no trim at 120)
    assert mask.sum(1).tolist() == (4 * w.end).tolist()
    # target of the first window of user row 2 is item 4 (history[1])
    first = int(np.flatnonzero(w.user_row == 2)[0])
    assert fut[first].tolist() == sid_table[histories[2][1]].tolist()


@pytest.mark.parametrize("sequence_length", [120, 12, 16])
def test_matches_repo_collate_exactly(sid_table, toy_histories, sequence_length):
    """Our inputs equal the repo's collate_fn_train + NextKTokenMasking output."""
    user_ids, histories = toy_histories
    histories = histories + [np.arange(40) % 12]  # a long history to trigger the trim
    user_ids = np.append(user_ids, 99)
    w = build_prefix_windows([h.size for h in histories])
    idx = np.arange(len(w))
    ids, mask, fut, uid = build_window_batch(
        histories, user_ids, w, idx, sid_table, sequence_length
    )
    token_seqs = [
        sid_table[torch.as_tensor(histories[r][: e + 1])].reshape(-1)
        for r, e in zip(w.user_row, w.end)
    ]
    model_input, label_data = repo_collate(
        token_seqs, user_ids[w.user_row], sequence_length, num_hierarchies=4
    )
    assert torch.equal(model_input.transformed_sequences["sequence_data"].long(), ids)
    assert torch.equal(model_input.mask.long(), mask)
    assert torch.equal(label_data.labels["sequence_data"].reshape(len(w), -1).long(), fut)
    assert torch.equal(model_input.transformed_sequences["user_id"].long(), uid)


def test_prefix_windows_are_a_subset_of_training_windows(sid_table):
    """collate_with_sid_causal_duplicate (no subsampling) produces every prefix window."""
    pytest.importorskip("tensorflow")
    from types import SimpleNamespace

    from src.data.loading.components.collate_functions import (
        collate_with_sid_causal_duplicate,
    )
    from src.data.loading.components.label_function import NextKTokenMasking

    history = np.array([3, 1, 4, 1, 5, 9])
    tokens = sid_table[torch.as_tensor(history)].reshape(-1)
    model_input, label_data = collate_with_sid_causal_duplicate(
        batch={"sequence_data": [tokens], "user_id": [torch.tensor([7])]},
        sequence_field_name="sequence_data",
        sid_hierarchy=4,
        labels={"sequence_data": SimpleNamespace(transform=NextKTokenMasking(next_k=4))},
        sequence_length=120,
        masking_token=-1,
        padding_token=-1,
        max_batch_size=10_000,
    )
    train_rows = {
        (tuple(r.tolist()), tuple(l.tolist()))
        for r, l in zip(
            model_input.transformed_sequences["sequence_data"],
            label_data.labels["sequence_data"].reshape(-1, 4),
        )
    }
    assert len(train_rows) == len(history) * (len(history) - 1) // 2
    w = build_prefix_windows([len(history)])
    ids, _, fut, _ = build_window_batch(
        [history], np.array([7]), w, np.arange(len(w)), sid_table, 120
    )
    ours = {(tuple(r.tolist()), tuple(l.tolist())) for r, l in zip(ids, fut)}
    assert len(ours) == len(history) - 1
    assert ours <= train_rows
