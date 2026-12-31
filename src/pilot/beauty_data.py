"""Amazon-2014 Beauty (McAuley Lab files) -> the repo's GRID TFRecord layout.

Source files (https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html):
``reviews_Beauty_5.json.gz`` (5-core reviews) and ``meta_Beauty.json.gz`` (item metadata).

Steps (P5's ``preprocess/data_preprocess_amazon.ipynb`` where GRID follows it; GRID's
archive where it differs, see ``DEVIATIONS.md``):

1. Read the reviews in file order; drop ratings ``<= 0.0`` (P5's rule; drops nothing here);
   keep ``(reviewerID, asin, int(unixReviewTime))``.
2. Group by user in first-appearance order; sort each user's reviews by time with Python's
   stable sort, so equal timestamps keep file order.
3. 5-core filter (P5's ``filter_Kcore``; a no-op on the 5-core file, which is reported).
4. Ids (GRID, 0-based): users numbered in first-appearance order (no P5 shuffle); items
   numbered by first appearance while walking those users' sequences in that order.
5. Leave-one-out rows, one per user: ``training`` = sequence without its last two items;
   ``evaluation`` = sequence without its last item, last 21 items kept; ``testing`` = last
   21 items of the sequence (GRID truncates evaluation/testing; training is not truncated).
6. Item text (GRID's template): ``Title: ..; Brand: ..; Categories: [..]; Price: ..; ``.

Output (GZIP TFRecords, GRID's shard layout)::

    <out>/training|evaluation|testing/partition_<k>.tfrecord.gz   users [128k, 128k+128)
    <out>/items/data_<k>.tfrecord.gz                              items [512k, 512k+512)
    <out>/datamaps.json                                           reviewerID/asin -> id

CLI::

    python -m src.pilot.beauty_data <out_dir> --raw-dir <dir> [--download] [--report r.json]
"""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import os
import shutil
import tempfile
import time
import urllib.request
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

LINKS_PAGE = "https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html"
# Download location the links page points to for the per-category files.
BASE_URL = "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/"
REVIEWS_FILE = "reviews_Beauty_5.json.gz"
META_FILE = "meta_Beauty.json.gz"
# sha256 of the two files as downloaded from BASE_URL (sizes 44,819,276 and 99,156,148 bytes).
# The CLI stops if a file differs.
EXPECTED_SHA256 = {
    REVIEWS_FILE: "e5925ec99023f1dc9c7d3dff7ef34cfeacd40d1b981b5525e1e4ba9c8abc18fe",
    META_FILE: "c7977dc0e0ead14ac7df8c1c6de74da00e4bebfad87a0f0c5763d4c5bc9b53a0",
}

RATING_SCORE = 0.0  # P5: reviews with overall <= RATING_SCORE are dropped
USER_CORE = 5
ITEM_CORE = 5
EVAL_MAX_ITEMS = 21  # GRID: evaluation/testing keep only the last 21 items
SPLIT_ROWS_PER_SHARD = 128  # GRID: partition_<k> holds users [128k, 128k + 128)
ITEM_ROWS_PER_SHARD = 512  # GRID: data_<k> holds items [512k, 512k + 512)
EXPECTED = {"users": 22363, "items": 12101, "interactions": 198502}
SPLITS = ("training", "evaluation", "testing")


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def file_record(path: str, url: str) -> Dict:
    """URL, size and sha256 of a downloaded file (written to the build report)."""
    return {"file": os.path.basename(path), "url": url,
            "size_bytes": os.path.getsize(path), "sha256": sha256_file(path)}


def download(url: str, dest: str, retries: int = 4) -> str:
    """Download ``url`` to ``dest`` (skipped if ``dest`` exists), retrying with backoff."""
    if os.path.exists(dest):
        return dest
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    tmp = dest + ".part"
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            os.replace(tmp, dest)
            return dest
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** (attempt + 1))
    return dest


def parse_line(line: bytes) -> Dict:
    """One record: strict JSON (reviews) or a Python literal (most metadata lines).

    ``ast.literal_eval`` only accepts literals, so no code from the file is executed.
    """
    try:
        return json.loads(line)
    except ValueError:
        return ast.literal_eval(line.decode("utf-8"))


def iter_records(path: str) -> Iterator[Dict]:
    with gzip.open(path, "rb") as f:
        for line in f:
            if line.strip():
                yield parse_line(line)


# ---------------------------------------------------------------------------
# Sequences (P5 steps 1-3)
# ---------------------------------------------------------------------------


def read_interactions(records: Iterable[Dict], rating_score: float = RATING_SCORE
                      ) -> List[Tuple[str, str, int]]:
    """``(user, item, time)`` in file order; ratings ``<= rating_score`` dropped (P5)."""
    out = []
    for r in records:
        if float(r["overall"]) <= rating_score:
            continue
        out.append((r["reviewerID"], r["asin"], int(r["unixReviewTime"])))
    return out


def user_sequences(interactions: Sequence[Tuple[str, str, int]]) -> Dict[str, List[str]]:
    """Items per user, users in first-appearance order, each list sorted by time.

    ``sorted`` is stable, so reviews with equal timestamps keep their file order.
    """
    grouped: Dict[str, List[Tuple[str, int]]] = {}
    for user, item, t in interactions:
        grouped.setdefault(user, []).append((item, t))
    return {u: [i for i, _ in sorted(v, key=lambda x: x[1])] for u, v in grouped.items()}


def _kcore_counts(user_items: Dict[str, List[str]]) -> Tuple[Dict[str, int], Dict[str, int]]:
    user_count: Dict[str, int] = {}
    item_count: Dict[str, int] = {}
    for user, items in user_items.items():
        for item in items:
            user_count[user] = user_count.get(user, 0) + 1
            item_count[item] = item_count.get(item, 0) + 1
    return user_count, item_count


def is_kcore(user_items: Dict[str, List[str]], user_core: int = USER_CORE,
             item_core: int = ITEM_CORE) -> bool:
    """P5 ``check_Kcore``: every user and every item has at least the core count."""
    user_count, item_count = _kcore_counts(user_items)
    return (all(n >= user_core for n in user_count.values())
            and all(n >= item_core for n in item_count.values()))


def filter_kcore(user_items: Dict[str, List[str]], user_core: int = USER_CORE,
                 item_core: int = ITEM_CORE) -> Dict[str, List[str]]:
    """P5 ``filter_Kcore``, ported verbatim on a copy of the input.

    Per pass, with the counts of the previous pass: users below ``user_core`` are dropped;
    for the other users, items below ``item_core`` are removed with ``list.remove`` while
    iterating over the same list (P5's code, kept as is: an item right after a removed one
    can survive the pass and is caught by a later pass). Repeats until k-core.
    """
    current = {u: list(v) for u, v in user_items.items()}
    user_count, item_count = _kcore_counts(current)
    while not is_kcore(current, user_core, item_core):
        for user in list(user_count):
            if user_count[user] < user_core:
                current.pop(user)
            else:
                for item in current[user]:
                    if item_count[item] < item_core:
                        current[user].remove(item)
        user_count, item_count = _kcore_counts(current)
    return current


# ---------------------------------------------------------------------------
# Ids and splits (GRID)
# ---------------------------------------------------------------------------


def assign_ids(user_items: Dict[str, List[str]]) -> Tuple[Dict[str, int], Dict[str, int]]:
    """0-based ids: users in dict (first-appearance) order, items by first appearance."""
    user2id = {u: k for k, u in enumerate(user_items)}
    item2id: Dict[str, int] = {}
    for items in user_items.values():
        for i in items:
            item2id.setdefault(i, len(item2id))
    return user2id, item2id


def split_rows(seq: Sequence[int], max_eval_items: int = EVAL_MAX_ITEMS) -> Dict[str, List[int]]:
    """Leave-one-out rows of one user (the label is the last item of each row)."""
    seq = list(seq)
    return {"training": seq[:-2],
            "evaluation": seq[:-1][-max_eval_items:],
            "testing": seq[-max_eval_items:]}


# ---------------------------------------------------------------------------
# Item text (GRID)
# ---------------------------------------------------------------------------


def item_text(meta: Dict) -> str:
    """GRID's item text: title, brand, first category path, price, each ending in ``"; "``.

    Missing brand -> ``Unknown``; missing title or price -> ``nan``. Values use ``str()``
    (price as a Python float such as ``12.0``, categories as a Python list).
    """
    categories = meta.get("categories") or [[]]
    return (f"Title: {meta.get('title', 'nan')}; Brand: {meta.get('brand', 'Unknown')}; "
            f"Categories: {categories[0]}; Price: {meta.get('price', 'nan')}; ")


def read_meta(path: str, asins: Iterable[str]) -> Dict[str, Dict]:
    """Metadata of ``asins``; a later duplicate record overwrites an earlier one."""
    wanted = set(asins)
    out: Dict[str, Dict] = {}
    for rec in iter_records(path):
        if rec.get("asin") in wanted:
            out[rec["asin"]] = rec
    return out


# ---------------------------------------------------------------------------
# TFRecords
# ---------------------------------------------------------------------------


def _tf():
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf

    return tf


def _shards(rows: Sequence, rows_per_shard: int) -> Iterator[Tuple[int, Sequence]]:
    for k in range(0, len(rows), rows_per_shard):
        yield k // rows_per_shard, rows[k:k + rows_per_shard]


def write_split(split_dir: str, rows: Sequence[Tuple[int, List[int]]],
                rows_per_shard: int = SPLIT_ROWS_PER_SHARD) -> List[str]:
    """``partition_<k>.tfrecord.gz`` with ``user_id`` and ``sequence_data`` (int64)."""
    tf = _tf()
    os.makedirs(split_dir, exist_ok=True)
    paths = []
    opts = tf.io.TFRecordOptions(compression_type="GZIP")
    for k, chunk in _shards(rows, rows_per_shard):
        path = os.path.join(split_dir, f"partition_{k}.tfrecord.gz")
        with tf.io.TFRecordWriter(path, opts) as w:
            for uid, seq in chunk:
                ex = tf.train.Example(features=tf.train.Features(feature={
                    "user_id": tf.train.Feature(int64_list=tf.train.Int64List(value=[uid])),
                    "sequence_data": tf.train.Feature(int64_list=tf.train.Int64List(value=seq)),
                }))
                w.write(ex.SerializeToString())
        paths.append(path)
    return paths


def write_items(items_dir: str, texts: Sequence[Tuple[int, str]],
                rows_per_shard: int = ITEM_ROWS_PER_SHARD) -> List[str]:
    """``data_<k>.tfrecord.gz`` with ``id`` (int64) and ``text`` (bytes)."""
    tf = _tf()
    os.makedirs(items_dir, exist_ok=True)
    paths = []
    opts = tf.io.TFRecordOptions(compression_type="GZIP")
    for k, chunk in _shards(texts, rows_per_shard):
        path = os.path.join(items_dir, f"data_{k}.tfrecord.gz")
        with tf.io.TFRecordWriter(path, opts) as w:
            for iid, text in chunk:
                ex = tf.train.Example(features=tf.train.Features(feature={
                    "id": tf.train.Feature(int64_list=tf.train.Int64List(value=[iid])),
                    "text": tf.train.Feature(bytes_list=tf.train.BytesList(value=[text.encode("utf-8")])),
                }))
                w.write(ex.SerializeToString())
        paths.append(path)
    return paths


def content_digest(split_dir: str) -> str:
    """sha256 over the serialized records of all shards in file-name order.

    Independent of the GZIP container bytes, so two builds compare equal iff every record
    (and its shard placement order) is identical.
    """
    tf = _tf()
    h = hashlib.sha256()
    for name in sorted(os.listdir(split_dir)):
        if not name.endswith(".tfrecord.gz"):
            continue
        h.update(name.encode() + b"\0")
        for rec in tf.data.TFRecordDataset(os.path.join(split_dir, name), compression_type="GZIP"):
            raw = rec.numpy()
            h.update(len(raw).to_bytes(8, "little") + raw)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


def counts_of(sequences: Sequence[Sequence[int]]) -> Dict[str, int]:
    return {"users": len(sequences), "items": len({i for s in sequences for i in s}),
            "interactions": sum(len(s) for s in sequences)}


def count_errors(counts: Dict[str, int], expected: Dict[str, int] = EXPECTED) -> List[str]:
    return [f"{k}: got {counts[k]}, expected {v}" for k, v in expected.items() if counts[k] != v]


def build(reviews_path: str, meta_path: str, out_dir: str,
          expected: Optional[Dict[str, int]] = EXPECTED,
          split_rows_per_shard: int = SPLIT_ROWS_PER_SHARD,
          item_rows_per_shard: int = ITEM_ROWS_PER_SHARD) -> Dict:
    """Build the dataset into ``out_dir`` and return a report.

    Raises ``ValueError`` before anything is written if the counts differ from ``expected``
    or an item has no metadata, and ``FileExistsError`` if ``out_dir`` is not empty. The
    output is written to a temporary sibling directory and renamed at the end, so a failed
    build leaves no partial dataset.
    """
    if os.path.isdir(out_dir) and os.listdir(out_dir):
        raise FileExistsError(f"{out_dir} exists and is not empty")
    interactions = read_interactions(iter_records(reviews_path))
    raw_users = user_sequences(interactions)
    user_items = filter_kcore(raw_users)
    user2id, item2id = assign_ids(user_items)
    seqs = [[item2id[i] for i in items] for items in user_items.values()]
    counts = counts_of(seqs)
    if expected is not None:
        errors = count_errors(counts, expected)
        if errors:
            raise ValueError("dataset counts differ from the expected values: " + "; ".join(errors))

    meta = read_meta(meta_path, item2id)
    missing = [a for a in item2id if a not in meta]
    if missing:
        raise ValueError(f"{len(missing)} items have no metadata, e.g. {missing[:5]}")
    texts = [(iid, item_text(meta[asin])) for asin, iid in item2id.items()]  # ids in order

    splits: Dict[str, List[Tuple[int, List[int]]]] = {s: [] for s in SPLITS}
    for uid, seq in enumerate(seqs):  # uid == user2id[user]: same dict order
        for name, row in split_rows(seq).items():
            splits[name].append((uid, row))

    parent = os.path.dirname(os.path.abspath(out_dir))
    os.makedirs(parent, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=".beauty_build_", dir=parent)
    try:
        for name, rows in splits.items():
            write_split(os.path.join(tmp, name), rows, split_rows_per_shard)
        write_items(os.path.join(tmp, "items"), texts, item_rows_per_shard)
        with open(os.path.join(tmp, "datamaps.json"), "w", encoding="utf-8") as f:
            json.dump({"user2id": user2id, "item2id": item2id}, f)
        if os.path.isdir(out_dir):
            os.rmdir(out_dir)  # empty, checked above
        os.replace(tmp, out_dir)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise

    lengths = [len(s) for s in seqs]
    return {
        "counts": counts,
        "expected": expected,
        "raw_reviews": len(interactions),
        "kcore_filter_was_noop": raw_users == user_items,
        "sequence_length": {"min": min(lengths), "max": max(lengths),
                            "mean": round(sum(lengths) / len(lengths), 4)},
        "split_interactions": {k: sum(len(r) for _, r in v) for k, v in splits.items()},
        "split_rows": {k: len(v) for k, v in splits.items()},
        "users_truncated_in_testing": sum(n > EVAL_MAX_ITEMS for n in lengths),
        "items_missing": {f: sum(f not in meta[a] for a in item2id)
                          for f in ("title", "brand", "price", "categories")},
        "example_item_text": texts[0][1],
        "content_sha256": {name: content_digest(os.path.join(out_dir, name))
                           for name in (*SPLITS, "items")},
    }


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("out_dir")
    p.add_argument("--raw-dir", required=True, help="directory of the two McAuley files")
    p.add_argument("--download", action="store_true", help="download missing files first")
    p.add_argument("--report", help="write the build report (incl. file records) as JSON")
    args = p.parse_args(argv)

    paths = {}
    for name in (REVIEWS_FILE, META_FILE):
        path = os.path.join(args.raw_dir, name)
        if args.download:
            download(BASE_URL + name, path)
        if not os.path.exists(path):
            p.error(f"missing {path} (pass --download)")
        paths[name] = path
    files = [file_record(paths[n], BASE_URL + n) for n in (REVIEWS_FILE, META_FILE)]
    for rec in files:
        print(f"[data] {rec['file']}  {rec['size_bytes']} bytes  sha256 {rec['sha256']}  {rec['url']}")
    bad = [f"{r['file']}: sha256 {r['sha256']}, expected {EXPECTED_SHA256[r['file']]}"
           for r in files if r["file"] in EXPECTED_SHA256 and r["sha256"] != EXPECTED_SHA256[r["file"]]]
    if bad:
        print("[data] STOP: downloaded file differs from the expected file: " + "; ".join(bad))
        return 1
    print("[data] sha256 check: PASS")

    try:
        report = build(paths[REVIEWS_FILE], paths[META_FILE], args.out_dir)
    except ValueError as e:
        print(f"[data] STOP: {e}")
        return 1
    report["files"] = files
    print(json.dumps({k: report[k] for k in ("counts", "expected", "kcore_filter_was_noop",
                                             "split_interactions", "users_truncated_in_testing")}))
    print("[data] counts check: PASS (exact match)")
    if args.report:
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
