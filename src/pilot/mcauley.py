"""Amazon-2014 (McAuley Lab) Beauty -> GRID TFRecord layout, following P5's preprocessing.

Source files (https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html):
``reviews_Beauty_5.json.gz`` (5-core reviews) and ``meta_Beauty.json.gz`` (item metadata).

Sequential preprocessing = P5 ``preprocess/data_preprocess_amazon.ipynb``
(https://github.com/jeykigung/P5), ported step by step:

1. Read the reviews file in file order; drop ratings ``<= 0.0`` (keeps all); keep
   ``(reviewerID, asin, int(unixReviewTime))``.
2. Group by user in first-appearance order; sort each user's list by time with Python's
   stable sort, so equal timestamps keep file order (``get_interaction``).
3. 5-core filter (``filter_Kcore``; a no-op on the 5-core file, which is checked).
4. ``random.seed(2022)``; shuffle the user list; number users 1..U in shuffled order and items
   1..I by first appearance while walking the shuffled users (``id_map``).

GRID layout (one GZIP TFRecord row per user; ``src/pilot/data.py`` reads it):

* ``testing/``: the full sequence (the label is the last item);
* ``evaluation/``: the sequence without its last item;
* ``training/``: the sequence without its last two items;
* ``items/``: one row per item with ``id`` and ``text``.

Item and user ids are 0-based (P5 id - 1): the semantic-ID table is indexed directly by item
id (``map_sparse_id_to_semantic_id``) and has one column per item.

Comparison with GRID's own archive (Beauty, checked row by row): the item text format
``grid`` matches all 12,101 items exactly. GRID's ids and eval/test rows differ from this
module's output: GRID numbers users by first appearance in the reviews file (P5's ``id_map``
without the seed-2022 shuffle) and items by first appearance over those users, and keeps only
the last 21 items in ``evaluation/`` and ``testing/`` (``training/`` is not truncated).

CLI::

    python -m src.pilot.mcauley <out_dir> --raw-dir <dir> [--download] --item-text <format>
"""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import os
import random
import shutil
import time
import urllib.request
from collections import defaultdict
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

BASE_URL = "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/"
REVIEWS_FILE = "reviews_Beauty_5.json.gz"
META_FILE = "meta_Beauty.json.gz"
LINKS_PAGE = "https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html"

P5_SEED = 2022
USER_CORE = 5
ITEM_CORE = 5
RATING_SCORE = 0.0
EXPECTED = {"users": 22363, "items": 12101, "interactions": 198502}
ROWS_PER_SHARD = 4096


# ---------------------------------------------------------------------------------------
# Download with size + sha256
# ---------------------------------------------------------------------------------------

def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def file_record(path: str, url: str) -> Dict:
    return {"file": os.path.basename(path), "url": url, "size_bytes": os.path.getsize(path),
            "sha256": sha256_file(path)}


def download(url: str, dest: str, retries: int = 4) -> str:
    """Download ``url`` to ``dest`` (via a temporary file); retry with backoff."""
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    tmp = dest + ".part"
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 20)
            os.replace(tmp, dest)
            return dest
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** (attempt + 1))
    return dest


# ---------------------------------------------------------------------------------------
# Parsing (P5 uses ``eval`` per line; the files are Python/JSON literals)
# ---------------------------------------------------------------------------------------

def parse_line(line: bytes) -> Dict:
    """One record: JSON if possible, else a Python literal (same result as P5's ``eval``
    on these files, without executing code)."""
    text = line.decode("utf-8") if isinstance(line, bytes) else line
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return ast.literal_eval(text)


def iter_records(path: str) -> Iterator[Dict]:
    with gzip.open(path, "rb") as g:
        for line in g:
            if line.strip():
                yield parse_line(line)


# ---------------------------------------------------------------------------------------
# P5 sequential preprocessing (ported)
# ---------------------------------------------------------------------------------------

def read_interactions(records: Iterable[Dict], rating_score: float = RATING_SCORE
                      ) -> List[Tuple[str, str, int]]:
    """P5 ``Amazon()``: ``(user, item, time)`` in file order, dropping ``overall <= rating_score``."""
    out = []
    for r in records:
        if float(r["overall"]) <= rating_score:
            continue
        out.append((r["reviewerID"], r["asin"], int(r["unixReviewTime"])))
    return out


def get_interaction(datas: Sequence[Tuple[str, str, int]]) -> Dict[str, List[str]]:
    """P5 ``get_interaction``: per user (first-appearance order), items sorted by time with a
    stable sort (ties keep file order)."""
    user_seq: Dict[str, List[Tuple[str, int]]] = {}
    for user, item, t in datas:
        user_seq.setdefault(user, []).append((item, t))
    out: Dict[str, List[str]] = {}
    for user, item_time in user_seq.items():
        item_time.sort(key=lambda x: x[1])
        out[user] = [i for i, _ in item_time]
    return out


def check_kcore(user_items: Dict[str, List[str]], user_core: int, item_core: int):
    """P5 ``check_Kcore``."""
    user_count: Dict[str, int] = defaultdict(int)
    item_count: Dict[str, int] = defaultdict(int)
    for user, items in user_items.items():
        for item in items:
            user_count[user] += 1
            item_count[item] += 1
    ok = all(n >= user_core for n in user_count.values()) and \
        all(n >= item_core for n in item_count.values())
    return user_count, item_count, ok


def filter_kcore(user_items: Dict[str, List[str]], user_core: int = USER_CORE,
                 item_core: int = ITEM_CORE) -> Dict[str, List[str]]:
    """P5 ``filter_Kcore`` (iterative user/item k-core), including its in-place removal."""
    user_count, item_count, ok = check_kcore(user_items, user_core, item_core)
    while not ok:
        for user, num in list(user_count.items()):
            if user_count[user] < user_core:
                user_items.pop(user)
            else:
                for item in user_items[user]:  # P5 removes while iterating; kept as is
                    if item_count[item] < item_core:
                        user_items[user].remove(item)
        user_count, item_count, ok = check_kcore(user_items, user_core, item_core)
    return user_items


def id_map(user_items: Dict[str, List[str]], seed: int = P5_SEED
           ) -> Tuple[Dict[str, List[int]], Dict[str, Dict]]:
    """P5 ``id_map`` after ``random.seed(seed)``: 1-based ids, users in shuffled order, items
    by first appearance. Returns ``({p5_uid: [p5_iid, ...]}, datamaps)`` (ids as ints)."""
    rng_state = random.getstate()
    random.seed(seed)
    try:
        users = list(user_items.keys())
        random.shuffle(users)
    finally:
        random.setstate(rng_state)
    user2id: Dict[str, int] = {}
    item2id: Dict[str, int] = {}
    final: Dict[str, List[int]] = {}
    for user in users:
        if user not in user2id:
            user2id[user] = len(user2id) + 1
        iids = []
        for item in user_items[user]:
            if item not in item2id:
                item2id[item] = len(item2id) + 1
            iids.append(item2id[item])
        final[str(user2id[user])] = iids
    return final, {"user2id": user2id, "item2id": item2id}


def p5_sequences(records: Iterable[Dict], seed: int = P5_SEED):
    """Full P5 pipeline -> ``(sequences {p5_uid(str): [p5_iid]}, datamaps, kcore_was_noop)``."""
    user_items = get_interaction(read_interactions(records))
    _, _, already = check_kcore(user_items, USER_CORE, ITEM_CORE)
    user_items = filter_kcore(user_items)
    seqs, maps = id_map(user_items, seed)
    return seqs, maps, already


# ---------------------------------------------------------------------------------------
# GRID layout
# ---------------------------------------------------------------------------------------

def leave_one_out(seq: Sequence[int]) -> Dict[str, List[int]]:
    """``training`` = all but the last two, ``evaluation`` = all but the last, ``testing`` = all."""
    if len(seq) < 3:
        raise ValueError(f"sequence of length {len(seq)} is too short for leave-one-out")
    s = list(seq)
    return {"training": s[:-2], "evaluation": s[:-1], "testing": s}


def grid_rows(seqs: Dict[str, List[int]]) -> List[Tuple[int, List[int]]]:
    """``[(user_id, item_ids)]`` with 0-based ids (P5 id - 1), ordered by user id."""
    rows = [(int(uid) - 1, [i - 1 for i in items]) for uid, items in seqs.items()]
    rows.sort(key=lambda r: r[0])
    return rows


def grid_item_text(meta: Dict) -> str:
    """Item text exactly as in GRID's archive (``amazon_data/beauty/items``, ``text`` feature).

    Read from the archive and checked on all 12,101 Beauty items: title, brand, the first
    category path and price, each followed by ``"; "``. A missing brand is ``Unknown``; a
    missing title or price is ``nan`` (pandas missing value). Values are rendered with
    ``str()`` (price as a Python float, e.g. ``12.0``; categories as a Python list).
    """
    categories = meta.get("categories") or [[]]
    return (f"Title: {meta.get('title', 'nan')}; Brand: {meta.get('brand', 'Unknown')}; "
            f"Categories: {categories[0]}; Price: {meta.get('price', 'nan')}; ")


# Item text formats (``--item-text``).
ITEM_TEXT_FORMATS: Dict[str, Callable[[Dict], str]] = {"grid": grid_item_text}


def item_text(meta: Dict, fmt: str) -> str:
    if fmt not in ITEM_TEXT_FORMATS:
        raise ValueError(f"unknown item text format {fmt!r}; available: {sorted(ITEM_TEXT_FORMATS)}")
    return ITEM_TEXT_FORMATS[fmt](meta)


def read_meta(path: str, asins: Iterable[str]) -> Dict[str, Dict]:
    """Metadata records for ``asins`` (P5 ``Amazon_meta``: later duplicates overwrite)."""
    wanted = set(asins)
    out: Dict[str, Dict] = {}
    for rec in iter_records(path):
        if rec.get("asin") in wanted:
            out[rec["asin"]] = rec
    return out


def _tf():
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    return tf


def _int_feature(tf, values):
    return tf.train.Feature(int64_list=tf.train.Int64List(value=[int(v) for v in values]))


def write_sequence_split(split_dir: str, rows: Sequence[Tuple[int, List[int]]],
                         rows_per_shard: int = ROWS_PER_SHARD) -> List[str]:
    """GZIP TFRecord shards ``data_NNN.tfrecord.gz`` with ``user_id`` and ``sequence_data``."""
    tf = _tf()
    os.makedirs(split_dir, exist_ok=True)
    options = tf.io.TFRecordOptions(compression_type="GZIP")
    paths = []
    for shard, start in enumerate(range(0, len(rows), rows_per_shard)):
        path = os.path.join(split_dir, f"data_{shard:03d}.tfrecord.gz")
        with tf.io.TFRecordWriter(path, options=options) as w:
            for uid, seq in rows[start:start + rows_per_shard]:
                ex = tf.train.Example(features=tf.train.Features(feature={
                    "user_id": _int_feature(tf, [uid]),
                    "sequence_data": _int_feature(tf, seq)}))
                w.write(ex.SerializeToString())
        paths.append(path)
    return paths


def write_items(items_dir: str, texts: Sequence[Tuple[int, str]],
                rows_per_shard: int = ROWS_PER_SHARD) -> List[str]:
    """GZIP TFRecord shards with ``id`` (int64) and ``text`` (bytes), ordered by id."""
    tf = _tf()
    os.makedirs(items_dir, exist_ok=True)
    options = tf.io.TFRecordOptions(compression_type="GZIP")
    paths = []
    for shard, start in enumerate(range(0, len(texts), rows_per_shard)):
        path = os.path.join(items_dir, f"data_{shard:03d}.tfrecord.gz")
        with tf.io.TFRecordWriter(path, options=options) as w:
            for iid, text in texts[start:start + rows_per_shard]:
                ex = tf.train.Example(features=tf.train.Features(feature={
                    "id": _int_feature(tf, [iid]),
                    "text": tf.train.Feature(bytes_list=tf.train.BytesList(value=[text.encode("utf-8")]))}))
                w.write(ex.SerializeToString())
        paths.append(path)
    return paths


def counts_of(rows: Sequence[Tuple[int, List[int]]]) -> Dict[str, int]:
    items = {i for _, seq in rows for i in seq}
    return {"users": len(rows), "items": len(items), "interactions": sum(len(s) for _, s in rows)}


def acceptance_errors(counts: Dict[str, int], expected: Dict[str, int] = EXPECTED) -> List[str]:
    return [f"{k}: got {counts.get(k)}, expected {v}" for k, v in expected.items() if counts.get(k) != v]


def build(reviews_path: str, meta_path: str, out_dir: str, item_text_format: str,
          expected: Optional[Dict[str, int]] = EXPECTED, rows_per_shard: int = ROWS_PER_SHARD) -> Dict:
    """Run P5 preprocessing and write ``out_dir/{training,evaluation,testing,items}`` plus
    ``datamaps.json``. Raises ``ValueError`` (before writing anything) if the counts differ from
    ``expected`` or an item has no metadata."""
    seqs, maps, kcore_noop = p5_sequences(iter_records(reviews_path))
    rows = grid_rows(seqs)
    counts = counts_of(rows)
    if expected is not None:
        errors = acceptance_errors(counts, expected)
        if errors:
            raise ValueError("dataset counts differ from the expected values: " + "; ".join(errors))
    if item_text_format not in ITEM_TEXT_FORMATS:
        raise ValueError(f"unknown item text format {item_text_format!r}; "
                         f"available: {sorted(ITEM_TEXT_FORMATS)}")
    id2asin = {iid - 1: asin for asin, iid in maps["item2id"].items()}
    meta = read_meta(meta_path, id2asin.values())
    missing = [a for a in id2asin.values() if a not in meta]
    if missing:
        raise ValueError(f"{len(missing)} items have no metadata, e.g. {missing[:5]}")
    texts = [(iid, item_text(meta[id2asin[iid]], item_text_format)) for iid in sorted(id2asin)]

    splits = {"training": [], "evaluation": [], "testing": []}
    for uid, seq in rows:
        for name, part in leave_one_out(seq).items():
            splits[name].append((uid, part))
    for name, split_rows in splits.items():
        write_sequence_split(os.path.join(out_dir, name), split_rows, rows_per_shard)
    write_items(os.path.join(out_dir, "items"), texts, rows_per_shard)
    with open(os.path.join(out_dir, "datamaps.json"), "w", encoding="utf-8") as f:
        json.dump({"note": "0-based ids used in the TFRecords = P5 id - 1",
                   "user2id": {u: i - 1 for u, i in maps["user2id"].items()},
                   "item2id": {a: i - 1 for a, i in maps["item2id"].items()}}, f)
    return {"counts": counts, "kcore_filter_was_noop": kcore_noop, "item_text_format": item_text_format,
            "split_interactions": {k: sum(len(s) for _, s in v) for k, v in splits.items()},
            "example_item_text": texts[0][1] if texts else None}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir")
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--download", action="store_true", help="download both files into --raw-dir")
    ap.add_argument("--item-text", required=True, help=f"one of {sorted(ITEM_TEXT_FORMATS) or '(none yet)'}")
    ap.add_argument("--report", default=None, help="write a JSON report (files + counts) here")
    a = ap.parse_args(argv)
    files = []
    for name in (REVIEWS_FILE, META_FILE):
        path = os.path.join(a.raw_dir, name)
        if a.download:
            print("downloading", BASE_URL + name, flush=True)
            download(BASE_URL + name, path)
        files.append(file_record(path, BASE_URL + name))
        print(json.dumps(files[-1]), flush=True)
    result = build(os.path.join(a.raw_dir, REVIEWS_FILE), os.path.join(a.raw_dir, META_FILE),
                   a.out_dir, a.item_text)
    report = {"source_page": LINKS_PAGE, "files": files, **result}
    print(json.dumps(report, indent=2))
    if a.report:
        with open(a.report, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
