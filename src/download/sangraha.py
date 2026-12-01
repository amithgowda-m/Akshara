"""Sangraha Kannada parquet files: verified/kan and unverified/kan of ai4bharat/sangraha (CC BY 4.0)."""
import re

from huggingface_hub import HfApi

from .common import RAW, RemoteFile

REPO = "ai4bharat/sangraha"
LICENCE = "CC BY 4.0"
SUBSETS = {"sangraha_v": "verified/kan/", "sangraha_u": "unverified/kan/"}


def _shard_no(path: str) -> int:
    m = re.search(r"data-(\d+)\.parquet$", path)
    return int(m.group(1)) if m else 0


def plan(max_files=None, max_bytes=None, subsets=("sangraha_v", "sangraha_u")) -> list[RemoteFile]:
    info = HfApi().dataset_info(REPO, files_metadata=True)
    out = []
    for slug in subsets:
        prefix = SUBSETS[slug]
        files = sorted((s for s in info.siblings
                        if s.rfilename.startswith(prefix) and s.rfilename.endswith(".parquet")),
                       key=lambda s: _shard_no(s.rfilename))
        for s in files[:max_files] if max_files else files:
            url = f"https://huggingface.co/datasets/{REPO}/resolve/main/{s.rfilename}"
            out.append(RemoteFile(slug, url, RAW / slug / s.rfilename.rsplit("/", 1)[1], LICENCE, s.size))
    return out
