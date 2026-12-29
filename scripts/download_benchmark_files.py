#!/usr/bin/env python3
"""Download the benchmark source files that this repository does not contain.

  python scripts/download_benchmark_files.py

Four of the 91 benchmark programs (llvmts-ms-agrep, llvmts-ms-cdecl, cbench-network-patricia and
mibench-network-patricia) have source files whose notices grant no permission to redistribute them (THIRD_PARTY.md).
This script downloads them from the public repositories and commits in data/benchmarks/downloads.json into
data/benchmarks/src/ and checks the SHA-256 of each file.  Files that are already there and correct are kept.
It needs only the Python standard library.
"""
import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    programs = json.loads((ROOT / "data/benchmarks/downloads.json").read_text())["programs"]
    new = kept = 0
    for name, p in programs.items():
        base = p["repository"].replace("https://github.com/", "https://raw.githubusercontent.com/")
        for f, want in p["files"].items():
            dst = ROOT / "data/benchmarks/src" / name / f
            if dst.exists():
                if sha256(dst.read_bytes()) != want:
                    sys.exit(f"{dst} exists but differs from the file used in the benchmark; move it away and run again")
                kept += 1
                continue
            url = f"{base}/{p['commit']}/{p['folder']}/{f}"
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    data = r.read()
            except OSError as e:
                sys.exit(f"could not download {url}: {e}")
            if sha256(data) != want:
                sys.exit(f"{url} does not match the expected SHA-256; nothing was written for it")
            dst.write_bytes(data)
            new += 1
        print(f"{name}: {len(p['files'])} file(s) from {p['repository']}")
    print(f"done: {new} downloaded, {kept} already there")


if __name__ == "__main__":
    main()
