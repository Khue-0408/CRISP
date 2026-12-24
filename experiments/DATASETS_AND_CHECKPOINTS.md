# Datasets and checkpoints

## Datasets (public; obtain from the original sources)

| Dataset | Role | Images | Citation key |
|---|---|---|---|
| Kvasir-SEG | source pool 900 (train/val), seen test 100 | 1000 | jha2020kvasir |
| CVC-ClinicDB | source pool 550 (train/val), seen test 62 | 612 | bernal2015wmdova |
| CVC-300 | unseen test | 60 | vazquez2017endoluminal |
| CVC-ColonDB | unseen test | 380 | bernal2012polypappearance |
| ETIS-LaribPolypDB | unseen test | 196 | silva2014etis |

The 900/550 source pool and the 100/62 seen tests follow the widely used PraNet
partition. `tools/assets/fetch_assets.py` downloads the archives and
`tools/data/prepare_polyp_data.py` lays them out as
`$CRISP_DATA_ROOT/source/<dataset>/{images,masks}` and
`$CRISP_DATA_ROOT/TestDataset/<name>/{images,masks}`, checking counts,
disjointness and byte duplicates.

## Split manifests (created once, then frozen)

* `source_train.txt`: 1305 ids, `source_val.txt`: 145 ids (90 Kvasir-SEG, 55 CVC-ClinicDB).
  Every run stores their SHA-256 in `run.provenance.json`; commit the folder.
* **CVC-ClinicDB is split by video.** The 612 frames come from 29 sequences
  (`src/crisp/data/clinicdb_sequences.csv`). Whole sequences go to validation, never to
  both sides; the tool searches for at most five sequences whose pool frames sum to
  exactly 55 and stops with instructions if none exist. `SPLITS.json` lists them.
* **The 62-frame seen test set shares videos with training.** It is the frame-level
  sample of the PraNet partition, kept for comparability; no choice of training split
  can undo this. `SPLITS.json` reports how many test frames come from training videos.
  Seen-domain CVC-ClinicDB scores are therefore optimistic, equally for all arms; the
  claims of the paper rest on the unseen sets.
* CVC-300 patients are not in CVC-ClinicDB (EndoScene combines ClinicDB, 23 patients,
  and CVC-300, 13 other patients).
* The v1 split membership could not be recovered; v2 uses a new, fixed split.

## Teachers

| Teacher | Used by | Training data | Path |
|---|---|---|---|
| T01 UACANet-L, T02 Polyp-PVT | **default pool of every teacher arm** | our 1305-image source-train split, selected on source-val | `best.pt` of T01/T02 under `$CRISP_OUTPUT_ROOT/checkpoints` |
| T03 PraNet, seed 2031 | third member for E12/E13 (U-Net students) | idem | `best.pt` of T03 |
| public UACANet-L, Polyp-PVT | E10 only | as released by their authors: the 1450-image pool, hence our validation images; checkpoint selection not verifiable | `CRISP_TEACHER_UACANET_L_CKPT`, `CRISP_TEACHER_POLYP_PVT_CKPT` (assets.env) |

## Student initialisation

PraNet uses its Res2Net-50 ImageNet backbone; U-Net and U-Net++ are the
repository implementations. The initialisation is identical across arms of a
host; record any pretrained-weight file and its digest in the provenance.
