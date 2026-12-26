"""Fetch the two public BGE files into a new directory. No app imports or credentials."""
from __future__ import annotations

import argparse
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from pathlib import Path
from urllib.request import Request, urlopen

REPOSITORY = "Xenova/bge-small-zh-v1.5"
REVISION = "75c43b069aac4d136ba6bc1122f995fedcfd2781"
# HF LFS SHA-256 for ONNX; tokenizer verified against git blob cdb3043fc938fc918c06e66cf704c2ba58f88747.
FILES = {
    "tokenizer.json": (439125, "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26"),
    "onnx/model_quantized.onnx": (24010842, "15b717c382bcb518ba457b93ea6850ede7f4f1cd8937454aa06972366cd19bcc"),
}


def fetch(url: str, path: Path, size: int, sha256: str) -> None:
    # Small ranges allow retrying stalled mirror transfers without starting over.
    chunk_size = 500_000

    def read_chunk(start: int) -> bytes:
        end = min(start + chunk_size, size)
        headers = {"User-Agent": "bge-encoder-fetch/1.0"}
        if size > chunk_size:
            headers["Range"] = f"bytes={start}-{end - 1}"
        for attempt in range(3):
            try:
                with urlopen(Request(url, headers=headers), timeout=60) as response:
                    chunk = response.read(end - start + 1)
                if len(chunk) != end - start:
                    raise OSError(f"Unexpected range size: {path.name} at {start}")
                return chunk
            except (OSError, IncompleteRead):
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)

    with ThreadPoolExecutor(max_workers=4) as pool:
        data = b"".join(pool.map(read_chunk, range(0, size, chunk_size)))
    if len(data) != size or hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"Size or SHA-256 mismatch: {path.name}")
    with path.open("xb") as output:
        output.write(data)
    print(f"{sha256}  {path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path, help="New, empty destination directory")
    parser.add_argument("--host", choices=("hf-mirror.com", "huggingface.co"), default="hf-mirror.com")
    args = parser.parse_args()
    args.model_dir.mkdir(parents=True, exist_ok=False)
    for name, (size, sha256) in FILES.items():
        url = f"https://{args.host}/{REPOSITORY}/resolve/{REVISION}/{name}?download=true"
        fetch(url, args.model_dir / Path(name).name, size, sha256)


if __name__ == "__main__":
    main()
