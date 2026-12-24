#!/usr/bin/env python3
"""Download, verify and place every external artifact listed in registry.yaml.

Run once on a login node that has internet access; compute nodes then only need
``--verify`` (no network). Idempotent: an artifact that is present and matches
its digest is not downloaded again.

    export CRISP_ASSET_ROOT=/path/to/assets      # large, persistent
    export CRISP_DATA_ROOT=/path/to/data
    python tools/assets/fetch_assets.py --group backbones teachers datasets
    python tools/assets/fetch_assets.py --verify  # anywhere, no network

Outputs
  $CRISP_ASSET_ROOT/assets.lock.json  name -> path, size, sha256, source, time
  $CRISP_ASSET_ROOT/assets.env        shell exports consumed by experiments/slurm/_env.sh

Google Drive sources need ``pip install gdown`` (only on the machine that
downloads). Nothing here hard-codes a cluster path.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import fnmatch
import hashlib
import json
import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
REGISTRY = Path(__file__).with_name("registry.yaml")
CHUNK = 1 << 20


class AssetError(RuntimeError):
    pass


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _roots() -> tuple[Path, Path]:
    asset_root = os.environ.get("CRISP_ASSET_ROOT")
    data_root = os.environ.get("CRISP_DATA_ROOT")
    if not asset_root:
        raise AssetError("Set CRISP_ASSET_ROOT (persistent directory for weights).")
    if not data_root:
        raise AssetError("Set CRISP_DATA_ROOT (directory for datasets).")
    return Path(asset_root).expanduser().resolve(), Path(data_root).expanduser().resolve()


def _dest(entry: dict, asset_root: Path, data_root: Path) -> Path:
    base = data_root if entry.get("root") == "data" else asset_root
    return base / entry["dest"]


def _check_digest(name: str, entry: dict, path: Path, lock: dict) -> str:
    digest = sha256_of(path)
    if entry.get("sha256") and digest != entry["sha256"]:
        raise AssetError(f"{name}: sha256 {digest} != registry {entry['sha256']}")
    prefix = entry.get("sha256_prefix")
    if prefix and not digest.startswith(prefix):
        raise AssetError(f"{name}: sha256 {digest} does not start with {prefix}")
    if entry.get("size") and path.stat().st_size != int(entry["size"]):
        raise AssetError(f"{name}: size {path.stat().st_size} != registry {entry['size']}")
    locked = lock.get(name, {}).get("sha256")
    if locked and locked != digest:
        raise AssetError(f"{name}: sha256 {digest} != assets.lock.json {locked} (file changed?)")
    return digest


def _download_url(url: str, out: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "crisp-fetch/1"})
    with urllib.request.urlopen(req, timeout=120) as resp, out.open("wb") as fh:
        shutil.copyfileobj(resp, fh, CHUNK)


def _gdown():
    try:
        import gdown  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise AssetError("Google Drive source needs `pip install gdown`.") from exc
    return gdown


def _pick_member(root: Path, pattern: str) -> Path:
    """Exactly one file whose relative POSIX path matches ``pattern`` (``**/`` = any depth)."""
    pat = pattern[3:] if pattern.startswith("**/") else pattern
    hits = sorted(p for p in root.rglob("*") if p.is_file() and (
        fnmatch.fnmatch(p.relative_to(root).as_posix(), pat)
        or fnmatch.fnmatch(p.relative_to(root).as_posix(), "*/" + pat)))
    if len(hits) != 1:
        raise AssetError(f"expected exactly one file matching {pattern!r} under {root}, "
                         f"found {[str(h) for h in hits][:5]}")
    return hits[0]


def _fetch_one(source: dict, out: Path, work: Path) -> None:
    kind = source["kind"]
    if kind == "url":
        _download_url(source["url"], out)
    elif kind == "gdrive":
        _gdown().download(id=source["id"], output=str(out), quiet=False)
    elif kind == "gdrive_folder":
        folder = work / "folder"
        _gdown().download_folder(id=source["id"], output=str(folder), quiet=False)
        shutil.move(str(_pick_member(folder, source["member_glob"])), out)
    elif kind == "url_archive":
        archive = work / "archive"
        _download_url(source["url"], archive)
        if not zipfile.is_zipfile(archive):
            raise AssetError("url_archive source did not return a zip archive (link may require a browser sign-in)")
        extracted = work / "extracted"
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(extracted)
        shutil.move(str(_pick_member(extracted, source["member_glob"])), out)
    else:
        raise AssetError(f"unknown source kind {kind!r}")
    if not out.is_file() or out.stat().st_size == 0:
        raise AssetError("download produced no file")


def fetch(name: str, entry: dict, asset_root: Path, data_root: Path, lock: dict, offline: bool) -> dict:
    dest = _dest(entry, asset_root, data_root)
    if dest.is_file():
        digest = _check_digest(name, entry, dest, lock)
        status = "present"
    else:
        if offline:
            raise AssetError(f"{name}: missing at {dest} and --verify forbids downloading")
        dest.parent.mkdir(parents=True, exist_ok=True)
        errors = []
        for source in entry["sources"]:
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                part = Path(tmp) / "download.part"
                try:
                    _fetch_one(source, part, Path(tmp))
                    digest = _check_digest(name, entry, part, lock)
                except Exception as exc:  # try the next mirror
                    errors.append(f"{source.get('kind')}: {exc}")
                    continue
                os.replace(part, dest)
                status = "downloaded"
                break
        else:
            raise AssetError(f"{name}: every source failed:\n  " + "\n  ".join(errors))
    if entry.get("extract_to"):
        target = (data_root if entry.get("root") == "data" else asset_root) / entry["extract_to"]
        marker = target / f".{name}.extracted"
        if not marker.exists():
            with zipfile.ZipFile(dest) as zf:
                zf.extractall(target)
            marker.write_text(digest + "\n")
    for link in entry.get("links", []):
        link_path = REPO / link
        link_path.parent.mkdir(parents=True, exist_ok=True)
        if link_path.is_symlink() or link_path.exists():
            if link_path.resolve() != dest.resolve():
                raise AssetError(f"{name}: {link_path} exists and does not point to {dest}")
        else:
            link_path.symlink_to(dest)
    record = {"path": str(dest), "size": dest.stat().st_size, "sha256": digest,
              "status": status, "checked_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}
    if name not in lock:
        record["first_seen"] = record["checked_at"]
    else:
        record["first_seen"] = lock[name].get("first_seen", record["checked_at"])
    return record


ENV_KEYS = {
    "res2net50_v1b_26w_4s": "CRISP_RES2NET50_IMAGENET",
    "pvt_v2_b2": "CRISP_PVT_V2_B2",
    "uacanet_l_public": "CRISP_TEACHER_UACANET_L_CKPT",
    "polyp_pvt_public": "CRISP_TEACHER_POLYP_PVT_CKPT",
    "pranet_public": "CRISP_REFERENCE_PRANET_CKPT",
}


def write_env(asset_root: Path, data_root: Path, lock: dict) -> Path:
    lines = ["# generated by tools/assets/fetch_assets.py; sourced by experiments/slurm/_env.sh",
             f"export CRISP_ASSET_ROOT={asset_root}", f"export CRISP_DATA_ROOT={data_root}"]
    for name, key in ENV_KEYS.items():
        if name in lock:
            lines.append(f"export {key}={lock[name]['path']}")
    env = asset_root / "assets.env"
    env.write_text("\n".join(lines) + "\n")
    return env


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", nargs="*", default=None,
                    help="groups to fetch (backbones teachers datasets reference); default: all but reference")
    ap.add_argument("--only", nargs="*", default=None, help="asset names to fetch")
    ap.add_argument("--verify", action="store_true", help="no network: check present files against the lock")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)

    registry = yaml.safe_load(REGISTRY.read_text())
    assets: dict = registry["assets"]
    if args.list:
        for name, e in assets.items():
            print(f"{name:24s} {e['group']:10s} verified={e.get('verified')}  {e['used_by']}")
        return 0

    asset_root, data_root = _roots()
    asset_root.mkdir(parents=True, exist_ok=True)
    lock_path = asset_root / "assets.lock.json"
    lock = json.loads(lock_path.read_text()) if lock_path.exists() else {}
    # The public teachers serve one reference arm (E10): a dead link must not
    # block the matrix, so --verify requires them only when asked for by group.
    default = {"backbones", "datasets"} if args.verify else {"backbones", "teachers", "datasets"}
    groups = set(args.group) if args.group else default
    selected = [n for n, e in assets.items()
                if (args.only and n in args.only) or (not args.only and e["group"] in groups)]
    if args.verify:
        unlocked = [n for n in selected if n not in lock]
        if unlocked:
            print(f"[FAIL] not in {lock_path}: {', '.join(unlocked)}. "
                  "Run fetch_assets.py on a login node.", file=sys.stderr)
            return 1

    failures = []
    for name in selected:
        try:
            lock[name] = fetch(name, assets[name], asset_root, data_root, lock, offline=args.verify)
            entry = lock[name]
            policy = "sha256" if assets[name].get("sha256") else (
                "prefix" if assets[name].get("sha256_prefix") else "trust-on-first-use")
            print(f"[ok] {name:24s} {entry['status']:10s} {entry['sha256'][:16]}… ({policy})")
        except AssetError as exc:
            failures.append(name)
            print(f"[FAIL] {name}: {exc}", file=sys.stderr)
    if args.verify:
        # Read-only: every Slurm array task runs this concurrently.
        return 1 if failures else 0
    tmp_lock = lock_path.with_suffix(f".tmp{os.getpid()}")
    tmp_lock.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")
    os.replace(tmp_lock, lock_path)
    env = write_env(asset_root, data_root, lock)
    print(f"lock: {lock_path}\nenv:  {env}")
    if failures:
        print("Failed: " + ", ".join(failures) + ". Place the file at its dest by hand and rerun; "
              "the digest is then recorded on first use.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
