"""Constrained beam search (should_check_prefix=True) on a toy codebook: the first two steps
of SemanticIDEncoderDecoder._beam_search_one_step keep only valid prefixes."""

from types import SimpleNamespace

import torch

import src.utils  # noqa: F401  (import order: avoids a circular import in the repo)
from src.models.modules.semantic_id.tiger_generation_model import SemanticIDEncoderDecoder as M


def _stub(check_prefix=True, top_k=2):
    # Items (rows) with 2-level semantic IDs over 4 codes: valid first codes {0, 2}.
    stub = SimpleNamespace(codebooks=torch.tensor([[0, 1], [2, 0], [2, 3]]),
                           should_check_prefix=check_prefix, num_embeddings_per_hierarchy=4,
                           top_k_for_generation=top_k, num_hierarchies=2,
                           forbidden_sids=None, user_forbidden_sids=None)
    stub._check_valid_prefix = M._check_valid_prefix.__get__(stub)
    return stub


def test_first_step_keeps_valid_first_codes_for_any_batch_size():
    for batch in (1, 3, 5):  # batch != num_embeddings raised IndexError before the fix
        logits = torch.zeros(batch, 4)
        logits[:, 1] = 5.0   # the model prefers an invalid first code
        ids, proba, _ = M._beam_search_one_step(_stub(), logits, None, None, None, 0, batch)
        assert ids.shape == (batch, 2, 1)
        assert sorted(ids[0, :, 0].tolist()) == [0, 2]
        assert torch.allclose(proba.sum(-1), torch.ones(batch))  # invalid code got zero mass


def test_second_step_keeps_only_existing_items():
    batch, k = 2, 2
    first = torch.tensor([[[0], [2]], [[2], [0]]])             # [batch, beams, 1]
    marginal = torch.full((batch, k), 0.5)
    logits = torch.zeros(batch * k, 4)
    logits[:, 2] = 5.0                                         # prefers (0,2)/(2,2): invalid
    ids, _, _ = M._beam_search_one_step(_stub(), logits, first, marginal, None, 1, batch)
    valid = {(0, 1), (2, 0), (2, 3)}
    assert ids.shape == (batch, k, 2)
    assert all(tuple(b) in valid for b in ids.reshape(-1, 2).tolist())


def test_unconstrained_default_unchanged():
    logits = torch.zeros(3, 4)
    logits[:, 1] = 5.0
    ids, _, _ = M._beam_search_one_step(_stub(check_prefix=False), logits, None, None, None, 0, 3)
    assert ids[0, 0, 0].item() == 1  # no masking without should_check_prefix
