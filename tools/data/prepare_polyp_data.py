#!/usr/bin/env python3
"""Lay out the five polyp datasets and write the split manifests of Section 6.1.

Input: the PraNet benchmark archives extracted under $CRISP_DATA_ROOT/raw
(``fetch_assets.py --group datasets`` does this):

    raw/TrainDataset/{image|images}/*.png  + {mask|masks}/*.png   (1450 = 900 Kvasir + 550 ClinicDB)
    raw/TestDataset/{CVC-300,CVC-ClinicDB,CVC-ColonDB,ETIS-LaribPolypDB,Kvasir}/{images,masks}

Output:

    $CRISP_DATA_ROOT/source/Kvasir-SEG/{images,masks}     symlinks into raw/
    $CRISP_DATA_ROOT/source/CVC-ClinicDB/{images,masks}
    $CRISP_DATA_ROOT/TestDataset -> raw/TestDataset
    <split-dir>/source_train.txt  source_val.txt  test_<dataset>.txt  SPLITS.json

The split is a pure function of the file stems and ``--seed``: 90 of the 900
Kvasir-SEG images, and whole CVC-ClinicDB video sequences that add up to 55 of
the 550 pool frames (frames of a sequence are near duplicates, so no sequence may
feed both training and validation). It is written once;
rerunning with the same data reproduces it byte for byte, and the tool refuses
to overwrite a different existing split. Commit <split-dir> to the repository.

Checks (any failure aborts): exact counts of Section 6.1, image/mask pairing,
train/val/test disjointness by ID, no CVC-ClinicDB sequence shared between train
and validation, and no byte-identical image shared between the source pool and any
test set.

Known limit, reported in SPLITS.json and not repairable here: the 62-frame
CVC-ClinicDB *seen* test of the PraNet benchmark is itself a random frame-level
sample of the same 29 videos, so it shares sequences with the training pool. The
unseen tests (CVC-300, CVC-ColonDB, ETIS) are other datasets and are unaffected.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from crisp.data.clinicdb_sequences import frame_to_sequence  # noqa: E402

DEFAULT_SPLIT_DIR = REPO / "experiments" / "splits" / "current_crisp"
POOL = {"Kvasir-SEG": 900, "CVC-ClinicDB": 550}
VAL = {"Kvasir-SEG": 90, "CVC-ClinicDB": 55}
TEST = {  # canonical identity -> (folder in PraNet TestDataset, expected count)
    "Kvasir-SEG": ("Kvasir", 100),
    "CVC-ClinicDB": ("CVC-ClinicDB", 62),
    "CVC-300": ("CVC-300", 60),
    "CVC-ColonDB": ("CVC-ColonDB", 380),
    "ETIS": ("ETIS-LaribPolypDB", 196),
}
IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def _subdir(root: Path, names: tuple[str, ...]) -> Path:
    for n in names:
        if (root / n).is_dir():
            return root / n
    raise SystemExit(f"none of {names} under {root}")


def _stems(directory: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for p in sorted(directory.iterdir()):
        if p.suffix.lower() in IMG_EXT and p.is_file():
            if p.stem in out:
                raise SystemExit(f"duplicate stem {p.stem} in {directory}")
            out[p.stem] = p
    return out


def _paired(root: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    images = _stems(_subdir(root, ("images", "image")))
    masks = _stems(_subdir(root, ("masks", "mask")))
    if images.keys() != masks.keys():
        raise SystemExit(f"image/mask mismatch in {root}: "
                         f"{sorted(images.keys() ^ masks.keys())[:5]}")
    return images, masks


def _source_dataset(stem: str) -> str:
    # PraNet's TrainDataset merges both pools: CVC-ClinicDB frames are numbered
    # (1..612), Kvasir-SEG images carry alphanumeric hashes.
    return "CVC-ClinicDB" if stem.isdigit() else "Kvasir-SEG"


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _link(target: Path, link: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() or link.exists():
        if link.resolve() != target.resolve():
            raise SystemExit(f"{link} exists and does not point to {target}")
        return
    link.symlink_to(target)


def _write_once(path: Path, lines: list[str]) -> str:
    text = "\n".join(lines) + "\n"
    if path.exists() and path.read_text() != text:
        raise SystemExit(f"{path} exists with different content; refusing to overwrite a split")
    path.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def select_validation_sequences(frames_per_sequence: dict[int, int], target: int, seed: int) -> list[int]:
    """Whole sequences whose frames sum to ``target`` exactly.

    Among all such sets of up to five sequences, those with the most sequences are
    preferred (more distinct polyps in validation) and one is drawn with ``seed``.
    """
    names = sorted(s for s, n in frames_per_sequence.items() if n > 0)
    for size in range(5, 0, -1):
        exact = [c for c in itertools.combinations(names, size)
                 if sum(frames_per_sequence[s] for s in c) == target]
        if exact:
            return list(random.Random(seed).choice(exact))
    sums = {sum(frames_per_sequence[s] for s in c)
            for size in range(1, 6) for c in itertools.combinations(names, size)}
    nearest = min(sums, key=lambda v: (abs(v - target), v))
    raise SystemExit(
        f"no set of whole CVC-ClinicDB sequences has {target} frames (nearest: {nearest}). "
        "Changing the count is a protocol change: edit VAL here, CURRENT_SOURCE_COUNT_PROFILE in "
        "crisp/data/source_manifest.py and Table 3 of the manuscript together.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=os.environ.get("CRISP_DATA_ROOT"))
    ap.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT_DIR)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args(argv)
    if args.data_root is None:
        raise SystemExit("set CRISP_DATA_ROOT or pass --data-root")
    data = args.data_root.expanduser().resolve()
    raw = data / "raw"

    # ---- source pool -------------------------------------------------------
    train_images, train_masks = _paired(raw / "TrainDataset")
    pool: dict[str, list[str]] = {name: [] for name in POOL}
    for stem in train_images:
        pool[_source_dataset(stem)].append(stem)
    got = {k: len(v) for k, v in pool.items()}
    if got != POOL:
        raise SystemExit(f"source pool counts {got} != {POOL}")
    for name, stems in pool.items():
        for sub, table in (("images", train_images), ("masks", train_masks)):
            for stem in stems:
                _link(table[stem], data / "source" / name / sub / table[stem].name)

    rng = random.Random(args.seed)
    train_ids, val_ids = [], []
    sequence_of = frame_to_sequence()
    clinic = [int(s) for s in pool["CVC-ClinicDB"]]
    clinic_test = [int(s) for s in _paired(raw / "TestDataset" / "CVC-ClinicDB")[0]]
    if sorted(clinic + clinic_test) != sorted(sequence_of):
        raise SystemExit("CVC-ClinicDB pool and test are not frames 1-612, each exactly once: "
                         "the sequence map does not apply to these files")
    available = {q: sum(sequence_of[f] == q for f in clinic) for q in set(sequence_of.values())}
    val_sequences = select_validation_sequences(available, VAL["CVC-ClinicDB"], args.seed)
    for name in POOL:  # fixed dataset order, sorted stems: reproducible
        stems = sorted(pool[name])
        if name == "CVC-ClinicDB":
            val = {s for s in stems if sequence_of[int(s)] in val_sequences}
        else:
            val = set(rng.sample(stems, VAL[name]))
        val_ids += [f"{name}/{s}" for s in stems if s in val]
        train_ids += [f"{name}/{s}" for s in stems if s not in val]

    # ---- tests ---------------------------------------------------------------
    test_ids: dict[str, list[str]] = {}
    test_root = raw / "TestDataset"
    for ident, (folder, count) in TEST.items():
        images, _ = _paired(test_root / folder)
        if len(images) != count:
            raise SystemExit(f"{folder}: {len(images)} images, expected {count}")
        test_ids[ident] = [f"{ident}/{s}" for s in sorted(images)]
    _link(test_root, data / "TestDataset")

    # ---- leakage checks ------------------------------------------------------
    def sequences(ids):
        return {sequence_of[int(i.split("/")[1])] for i in ids if i.startswith("CVC-ClinicDB/")}

    if sequences(train_ids) & sequences(val_ids):
        raise SystemExit("a CVC-ClinicDB sequence is in both train and validation")
    test_sequences = {sequence_of[f] for f in clinic_test}
    shared_train = test_sequences & sequences(train_ids)
    source_ids = set(train_ids) | set(val_ids)
    for ident, ids in test_ids.items():
        clash = source_ids & set(ids)
        if clash:
            raise SystemExit(f"test {ident} shares IDs with the source pool: {sorted(clash)[:5]}")
    source_hash = {_digest(p): s for s, p in train_images.items()}
    for ident, (folder, _) in TEST.items():
        images, _ = _paired(test_root / folder)
        dup = [s for s, p in images.items() if _digest(p) in source_hash]
        if dup:
            raise SystemExit(f"test {ident}: {len(dup)} images byte-identical to source images, e.g. {dup[:3]}")

    # ---- write ---------------------------------------------------------------
    args.split_dir.mkdir(parents=True, exist_ok=True)
    record = {"seed": args.seed, "rule": "Kvasir-SEG: random.Random(seed).sample over sorted stems; "
                      "CVC-ClinicDB: whole video sequences",
              "clinicdb": {
                  "validation_sequences": val_sequences,
                  "sequences_shared_train_val": 0,
                  "seen_test_frames_from_training_sequences":
                      sum(sequence_of[f] in shared_train for f in clinic_test),
                  "seen_test_frames": len(clinic_test)},
              "counts": {"train": len(train_ids), "val": len(val_ids),
                         **{f"test/{k}": len(v) for k, v in test_ids.items()}},
              "sha256": {}}
    record["sha256"]["source_train.txt"] = _write_once(args.split_dir / "source_train.txt", train_ids)
    record["sha256"]["source_val.txt"] = _write_once(args.split_dir / "source_val.txt", val_ids)
    for ident, ids in test_ids.items():
        fname = f"test_{ident}.txt"
        record["sha256"][fname] = _write_once(args.split_dir / fname, ids)
    (args.split_dir / "SPLITS.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
