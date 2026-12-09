"""Shared fixtures for the pilot tests (CPU only, toy tensors)."""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

torch = pytest.importorskip("torch")


@pytest.fixture
def repo_root():
    return REPO_ROOT


@pytest.fixture
def sid_table():
    """[num_items=12, H=4] semantic-ID table with distinct, recognisable codes."""
    num_items, num_levels = 12, 4
    table = torch.arange(num_items * num_levels, dtype=torch.long).view(num_items, num_levels)
    return table % 256


def write_tfrecords(split_dir, rows, rows_per_shard=3):
    """Write GZIP TFRecord shards with ``user_id`` and ``sequence_data`` (int64 lists)."""
    tf = pytest.importorskip("tensorflow")
    os.makedirs(split_dir, exist_ok=True)
    options = tf.io.TFRecordOptions(compression_type="GZIP")
    for shard, start in enumerate(range(0, len(rows), rows_per_shard)):
        path = os.path.join(split_dir, f"data_{shard:03d}.tfrecord.gz")
        with tf.io.TFRecordWriter(path, options=options) as writer:
            for uid, seq in rows[start : start + rows_per_shard]:
                feature = {
                    "user_id": tf.train.Feature(int64_list=tf.train.Int64List(value=[uid])),
                    "sequence_data": tf.train.Feature(
                        int64_list=tf.train.Int64List(value=list(map(int, seq)))
                    ),
                }
                ex = tf.train.Example(features=tf.train.Features(feature=feature))
                writer.write(ex.SerializeToString())


def tiny_tiger(codebooks, d_model=16, seed=0):
    """A small ``SemanticIDEncoderDecoder`` built like the Hydra config does."""
    pytest.importorskip("tensorflow")  # the model module imports the data interfaces
    from torch import nn
    from transformers import T5Config, T5EncoderModel
    from transformers.models.t5.modeling_t5 import T5Stack

    from src.models.modules.semantic_id.tiger_generation_model import (
        SemanticIDEncoderDecoder,
    )

    torch.manual_seed(seed)
    vocab = int(codebooks.max().item()) + 1
    common = dict(vocab_size=vocab, d_model=d_model, num_heads=2, d_kv=8, d_ff=32,
                  num_layers=1, dropout_rate=0.15)
    encoder = T5EncoderModel(T5Config(**common))
    decoder = T5Stack(
        T5Config(**common, is_decoder=True, is_encoder_decoder=False),
        embed_tokens=nn.Embedding(vocab, d_model),
    )
    return SemanticIDEncoderDecoder(
        huggingface_model=encoder,
        decoder=decoder,
        postprocessor=None,
        aggregator=None,
        loss_function=nn.CrossEntropyLoss(),
        optimizer=None,
        scheduler=None,
        evaluator=None,
        weight_tying=True,
        compile=False,
        feature_to_model_input_map={"sequence_data": "input_ids", "user_id": "user_id"},
        codebooks=codebooks,
        num_hierarchies=int(codebooks.shape[0]),
        mlp_layers=2,
    )


def repo_collate(token_sequences, user_ids, sequence_length, num_hierarchies):
    """Run the repo's own ``collate_fn_train`` + ``NextKTokenMasking`` on given windows."""
    pytest.importorskip("tensorflow")
    from src.data.loading.components.collate_functions import collate_fn_train
    from src.data.loading.components.label_function import NextKTokenMasking

    batch = {
        "sequence_data": [t.clone() for t in token_sequences],
        "user_id": [torch.tensor([int(u)]) for u in user_ids],
    }
    labels = {"sequence_data": SimpleNamespace(transform=NextKTokenMasking(next_k=num_hierarchies))}
    return collate_fn_train(
        batch=batch,
        labels=labels,
        sequence_length=sequence_length,
        masking_token=-1,
        padding_token=-1,
    )


@pytest.fixture
def toy_histories():
    """user_ids (sorted) and histories with varied lengths, incl. one of length 1."""
    user_ids = np.array([3, 7, 10, 42], dtype=np.int64)
    histories = [
        np.array([0, 1, 2], dtype=np.int64),
        np.array([5], dtype=np.int64),
        np.array([4, 4, 9, 11, 3, 2, 8], dtype=np.int64),
        np.array([6, 7], dtype=np.int64),
    ]
    return user_ids, histories
