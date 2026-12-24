"""CVC-ClinicDB frame -> video sequence map (612 frames, 29 sequences).

The ranges in ``clinicdb_sequences.csv`` are the frame/sequence correspondence
distributed with the dataset description (mirrored at datasetninja.com/cvc-612).
Neighbouring frames of a sequence are near duplicates, so splits and
cross-validation folds must never separate them.
"""
from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

N_FRAMES, N_SEQUENCES = 612, 29


@lru_cache(maxsize=1)
def frame_to_sequence() -> dict[int, int]:
    table: dict[int, int] = {}
    with Path(__file__).with_name("clinicdb_sequences.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            for frame in range(int(row["first_frame"]), int(row["last_frame"]) + 1):
                if frame in table:
                    raise ValueError(f"Frame {frame} is assigned to two sequences.")
                table[frame] = int(row["sequence"])
    if set(table) != set(range(1, N_FRAMES + 1)) or len(set(table.values())) != N_SEQUENCES:
        raise ValueError("clinicdb_sequences.csv must cover frames 1-612 with 29 sequences.")
    return table


def sequence_group(dataset: str, image_id: str) -> str:
    """Leakage group of an image: its video for CVC-ClinicDB, itself otherwise."""
    stem = str(image_id).rsplit("/", 1)[-1]
    if dataset == "CVC-ClinicDB":
        return f"CVC-ClinicDB/seq{frame_to_sequence()[int(stem)]:02d}"
    return f"{dataset}/{stem}"
