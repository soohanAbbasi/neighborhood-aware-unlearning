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


# ---------------------------------------------------------------------------
# Full toy beam search with the real model (repo config tiger_train_flat, tiny sizes)
# ---------------------------------------------------------------------------

import ast  # noqa: E402
import difflib  # noqa: E402
import os  # noqa: E402
import textwrap  # noqa: E402
import types  # noqa: E402

import pytest  # noqa: E402

import src.models.modules.semantic_id.tiger_generation_model as TGM  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIXTURE = os.path.join(REPO, "tests", "pilot", "data", "upstream_beam_search_one_step.py.txt")
# WIDTH must be >= the beam width (the first step expands each user into beam-many codes;
# the real table has 256 codes per level). 200 of 32**3 paths are items.
N_ITEMS, WIDTH, LEVELS = 200, 32, 4


def _toy_sid_table(seed=0):
    """[4, N] table like the real one: 3 random levels of WIDTH codes + a de-duplication
    digit, so all N semantic IDs are distinct; most of the WIDTH**3 paths are not items."""
    g = torch.Generator().manual_seed(seed)
    first = torch.randint(0, WIDTH, (3, N_ITEMS), generator=g)
    seen, dedup = {}, []
    for col in first.t().tolist():
        dedup.append(seen.get(tuple(col), 0))
        seen[tuple(col)] = dedup[-1] + 1
    return torch.cat([first, torch.tensor([dedup])], dim=0)


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    table = _toy_sid_table()
    path = str(tmp_path_factory.mktemp("sid") / "toy_sid.pt")
    torch.save(table, path)
    return table, path


def _model(sid_path, constrained, beam, seed=0):
    import hydra
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=os.path.join(REPO, "configs"), version_base="1.3"):
        cfg = compose(config_name="train", overrides=[
            "experiment=tiger_train_flat", "data_dir=/unused", f"semantic_id_path='{sid_path}'",
            "num_hierarchies=4", "model.huggingface_model.config.d_model=16",
            "model.huggingface_model.config.d_ff=32", "model.huggingface_model.config.num_layers=1",
            "model.huggingface_model.config.num_heads=2", "model.huggingface_model.config.d_kv=8",
            "model.decoder.config.num_layers=1",
            f"++model.should_check_prefix={str(constrained).lower()}",
            f"++model.top_k_for_generation={beam}"])
    torch.manual_seed(seed)
    model = hydra.utils.instantiate(cfg.model)
    model.eval()
    return model


def _inputs(table, batch, history=5, seed=1):
    g = torch.Generator().manual_seed(seed)
    items = torch.randint(0, N_ITEMS, (batch, history), generator=g)
    input_ids = table.t()[items].reshape(batch, -1)  # flattened SIDs, as in eval_step
    return {"attention_mask": torch.ones_like(input_ids, dtype=torch.bool),
            "input_ids": input_ids, "user_id": None}


def _generate(model, inputs):
    with torch.no_grad():
        return model.generate(**inputs)


def _n_invalid(generated, table):
    valid = {tuple(c) for c in table.t().tolist()}
    return sum(tuple(s) not in valid for s in generated.reshape(-1, LEVELS).tolist())


@pytest.mark.parametrize("batch", [1, 2, 3, 7, 8, 16])
@pytest.mark.parametrize("beam", [5, 20])
def test_full_beam_search_constrained_generates_only_valid_items(toy, batch, beam):
    """should_check_prefix=True: every generated 4-level SID is an item of the table."""
    table, path = toy
    model = _model(path, constrained=True, beam=beam)
    assert model.should_check_prefix and model.top_k_for_generation == beam
    assert model.num_embeddings_per_hierarchy == int(table.max()) + 1
    ids, proba = _generate(model, _inputs(table, batch))
    assert ids.shape == (batch, beam, LEVELS) and proba.shape == (batch, beam)
    assert _n_invalid(ids, table) == 0
    assert torch.isfinite(proba).all() and (proba > 0).all()
    # Beams of one user are distinct items.
    assert all(len({tuple(b) for b in row}) == beam for row in ids.tolist())


def test_full_beam_search_unconstrained_does_generate_invalid_ids(toy):
    """Control: without the constraint the same untrained model emits non-item SIDs, so the
    zero-invalid result above comes from the constraint."""
    table, path = toy
    ids, _ = _generate(_model(path, constrained=False, beam=20), _inputs(table, 16))
    assert _n_invalid(ids, table) > 0


def _upstream_step():
    """The pre-fix _beam_search_one_step (verbatim upstream fixture), defined in the
    model module's namespace so it resolves the same names."""
    ns = dict(vars(TGM))
    exec(compile(open(FIXTURE).read(), FIXTURE, "exec"), ns)
    return ns["_beam_search_one_step"]


def test_fix_differs_from_upstream_by_exactly_the_moved_line():
    """The only code change against upstream: the trailing mask line moves 4 spaces in."""
    current = ast.get_source_segment(open(TGM.__file__).read(), next(
        n for n in ast.walk(ast.parse(open(TGM.__file__).read()))
        if isinstance(n, ast.FunctionDef) and n.name == "_beam_search_one_step"))
    current = textwrap.dedent("    " + current)

    def code_lines(text):
        return [l for l in text.splitlines() if l.strip() and not l.strip().startswith("#")]

    diff = [l for l in difflib.unified_diff(code_lines(open(FIXTURE).read()), code_lines(current),
                                            lineterm="", n=0) if l[:1] in "+-" and l[:3] not in ("---", "+++")]
    line = 'candidate_logits[~valid_prefix_mask] = float("-inf")'
    assert diff == ["-" + " " * 8 + line, "+" + " " * 12 + line]


def test_upstream_constrained_path_crashed(toy):
    """Before the fix, constrained decoding raised for a batch size other than the width."""
    table, path = toy
    model = _model(path, constrained=True, beam=5)
    model._beam_search_one_step = types.MethodType(_upstream_step(), model)
    with pytest.raises(IndexError, match="mask"):
        _generate(model, _inputs(table, 3))


@pytest.mark.parametrize("batch", [1, 3, 8, 16])
@pytest.mark.parametrize("beam", [10, 20])
def test_unconstrained_bit_identical_before_and_after_fix(toy, batch, beam):
    """Default path (should_check_prefix=False): the fixed and the upstream method give
    bit-identical generated ids and probabilities (fixed seed and input)."""
    table, path = toy
    inputs = _inputs(table, batch)
    fixed_ids, fixed_p = _generate(_model(path, constrained=False, beam=beam, seed=7), inputs)
    old = _model(path, constrained=False, beam=beam, seed=7)
    old._beam_search_one_step = types.MethodType(_upstream_step(), old)
    old_ids, old_p = _generate(old, inputs)
    assert torch.equal(fixed_ids, old_ids)
    assert torch.equal(fixed_p, old_p)  # exact, not approximate
    assert fixed_ids.dtype == old_ids.dtype and fixed_p.dtype == old_p.dtype
