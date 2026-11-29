"""Download the Citation-Integrity corpus (Sarol et al., 2024; MIT licence) into data/raw/.

    uv run python data/scripts/get_citation_integrity.py [--ref <commit|branch>] [--force]

Downloads, from github.com/ScienceNLP-Lab/Citation-Integrity at a pinned commit:
  Data/{train,dev,test}.jsonl                  -> <out>/            (citation-context task; unused)
  Data/multivers-format/{claims-*,corpus}.jsonl -> <out>/multivers-format/
  Data/annotations.zip                          -> <out>/annotations.zip, unzipped to <out>/annotations/
and writes <out>/SOURCE.json (commit, URLs, sha256, line counts). data/raw/ is git-ignored.
The default commit is the one checked on 29 Nov 2026, so reruns get identical files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path, PurePosixPath

import httpx

REPO = "ScienceNLP-Lab/Citation-Integrity"
DEFAULT_REF = "e9823957bb263db9ae402351b76d88ff1a723712"  # main on 29 Nov 2026 (2025-02-08)
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "data" / "raw" / "citation_integrity"

FILES = {
    "train.jsonl": "Data/train.jsonl",
    "dev.jsonl": "Data/dev.jsonl",
    "test.jsonl": "Data/test.jsonl",
    "multivers-format/claims-train.jsonl": "Data/multivers-format/claims-train.jsonl",
    "multivers-format/claims-dev.jsonl": "Data/multivers-format/claims-dev.jsonl",
    "multivers-format/claims-test.jsonl": "Data/multivers-format/claims-test.jsonl",
    "multivers-format/corpus.jsonl": "Data/multivers-format/corpus.jsonl",
    "annotations.zip": "Data/annotations.zip",
}
# Expected line counts at DEFAULT_REF (a cheap integrity check).
EXPECTED_LINES = {
    "train.jsonl": 2143,
    "dev.jsonl": 317,
    "test.jsonl": 606,
    "multivers-format/claims-train.jsonl": 2141,
    "multivers-format/claims-dev.jsonl": 316,
    "multivers-format/claims-test.jsonl": 606,
    "multivers-format/corpus.jsonl": 8515,
}


def raw_url(ref: str, path: str) -> str:
    return f"https://raw.githubusercontent.com/{REPO}/{ref}/{path}"


def download(client: httpx.Client, url: str, dest: Path) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    h = hashlib.sha256()
    with client.stream("GET", url) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_bytes():
                f.write(chunk)
                h.update(chunk)
    tmp.replace(dest)
    return h.hexdigest()


def safe_extract(zip_path: Path, out_dir: Path) -> int:
    """Extract, skipping macOS metadata and refusing paths that escape out_dir."""
    n = 0
    out_dir = out_dir.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            p = PurePosixPath(info.filename)
            if p.is_absolute() or ".." in p.parts:
                raise ValueError(f"unsafe path in zip: {info.filename}")
            if "__MACOSX" in p.parts or p.name == ".DS_Store" or p.name.startswith("._"):
                continue
            target = (out_dir / Path(*p.parts)).resolve()
            if out_dir not in target.parents and target != out_dir:
                raise ValueError(f"unsafe path in zip: {info.filename}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            n += 1
    return n


def count_lines(path: Path) -> int:
    with path.open("rb") as f:
        return sum(1 for line in f if line.strip())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ref", default=DEFAULT_REF, help="commit SHA or branch (default: pinned)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--force", action="store_true", help="re-download existing files")
    args = ap.parse_args(argv)

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    source = {"repo": REPO, "ref": args.ref, "files": {}}
    with httpx.Client(follow_redirects=True, timeout=120) as client:
        for local, remote in FILES.items():
            dest = out / local
            url = raw_url(args.ref, remote)
            if dest.exists() and not args.force:
                sha = hashlib.sha256(dest.read_bytes()).hexdigest()
                print(f"exists   {local}")
            else:
                sha = download(client, url, dest)
                print(f"fetched  {local}")
            entry = {"url": url, "sha256": sha}
            if local.endswith(".jsonl"):
                entry["lines"] = count_lines(dest)
                exp = EXPECTED_LINES.get(local)
                if args.ref == DEFAULT_REF and exp is not None and entry["lines"] != exp:
                    raise SystemExit(f"{local}: {entry['lines']} lines, expected {exp}")
            source["files"][local] = entry

    ann_dir = out / "annotations"
    if args.force and ann_dir.exists():
        shutil.rmtree(ann_dir)
    n = safe_extract(out / "annotations.zip", out)  # the zip's top-level folder is annotations/
    source["annotations_files_extracted"] = n
    (out / "SOURCE.json").write_text(json.dumps(source, indent=2) + "\n")
    print(f"extracted {n} files to {ann_dir}")
    print(f"wrote {out / 'SOURCE.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
