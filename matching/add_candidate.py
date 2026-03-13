"""
matching/add_candidate.py  —  Add a parsed CV JSON to the candidates store.

Usage
-----
    # Add a single CV
    python matching/add_candidate.py --cv cvs/james_carter_parsed.json

    # Add all _parsed.json files in a folder
    python matching/add_candidate.py --folder cvs/
"""

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cv_to_text       import cv_to_text
from embedder         import encode
from candidate_store  import add_candidate


def process_one(json_path: str) -> bool:
    """Load a _parsed.json, encode it, and store it. Returns True on success."""
    if not os.path.isfile(json_path):
        print(f"[ERROR] File not found: {json_path}")
        return False

    # ── Load CV JSON ──────────────────────────────────────────────────────
    with open(json_path, "r", encoding="utf-8") as f:
        cv_json = json.load(f)

    # ── Derive candidate_id from filename ─────────────────────────────────
    # e.g.  cvs/cv_01_james_carter_parsed.json  →  cv_01_james_carter
    basename     = os.path.basename(json_path)                 # cv_01_james_carter_parsed.json
    candidate_id = basename.replace("_parsed.json", "").replace(".json", "")

    # ── Reconstruct text + encode ─────────────────────────────────────────
    text      = cv_to_text(cv_json)
    if not text.strip():
        print(f"[WARN] Empty text for {candidate_id} — skipping.")
        return False

    print(f"[INFO] Encoding: {candidate_id}")
    print(f"       Text preview: {text[:120]}...")

    embedding = encode(text)

    # ── Store ─────────────────────────────────────────────────────────────
    add_candidate(candidate_id, cv_json, embedding)
    return True


def main():
    parser = argparse.ArgumentParser(description="Add parsed CV(s) to the candidates store")
    group  = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--cv",     type=str, help="Path to a single _parsed.json file")
    group.add_argument("--folder", type=str, help="Folder containing *_parsed.json files")
    parser.add_argument("--store", type=str, default="candidates.json",
                        help="Path to the candidates store (default: candidates.json)")
    args = parser.parse_args()

    if args.cv:
        process_one(args.cv)

    elif args.folder:
        pattern = os.path.join(args.folder, "*_parsed.json")
        files   = sorted(glob.glob(pattern))
        if not files:
            print(f"[WARN] No *_parsed.json files found in '{args.folder}'")
            return
        print(f"[INFO] Found {len(files)} parsed CV(s) in '{args.folder}'")
        ok = fail = 0
        for f in files:
            if process_one(f):
                ok += 1
            else:
                fail += 1
        print(f"\n[Done] ✓ {ok} added   ✗ {fail} failed")


if __name__ == "__main__":
    main()