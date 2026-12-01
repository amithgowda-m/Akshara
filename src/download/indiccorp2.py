"""IndicCorp v2, Kannada split: data/kn.txt in ai4bharat/IndicCorpV2 (CC0 per the HF card).

The full file is ~19.6 GB. --max-bytes downloads only the first N bytes (an HTTP
Range request) and trims back to the last document break; ~1.5 GB of Kannada
text is roughly 50M tokens, enough for the "must hit" corpus size.
"""
from huggingface_hub import HfApi

from .common import RAW, RemoteFile

REPO = "ai4bharat/IndicCorpV2"
PATH = "data/kn.txt"
URL = f"https://huggingface.co/datasets/{REPO}/resolve/main/{PATH}"
LICENCE = "CC0 1.0"


def plan(max_files=None, max_bytes=None) -> list[RemoteFile]:
    size = None
    try:
        size = HfApi().get_paths_info(REPO, [PATH], repo_type="dataset")[0].size
    except Exception as e:
        print(f"  (indiccorp2: could not read size: {e})")
    if max_bytes and size and max_bytes >= size:
        max_bytes = None
    name = f"kn.first{max_bytes // (1 << 20)}MB.txt" if max_bytes else "kn.txt"
    return [RemoteFile("indiccorp2", URL, RAW / "indiccorp2" / name, LICENCE, size, max_bytes)]
