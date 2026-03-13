"""
matching/candidate_store.py  —  Manage the candidates.json store.
Compatible with Python 3.8+
"""

import json
import os
from typing import List, Dict, Any, Optional

STORE_PATH = "candidates.json"


def load_store(path: str = STORE_PATH) -> List[Dict]:
    """Load all candidates from the JSON store. Returns [] if file doesn't exist."""
    if not os.path.isfile(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_store(candidates: List[Dict], path: str = STORE_PATH) -> None:
    """Persist the full candidates list to disk."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(candidates, f, indent=2, ensure_ascii=False)


def add_candidate(candidate_id: str, cv_json: Dict, embedding: List[float],
                  path: str = STORE_PATH) -> None:
    """Add or update a candidate in the store."""
    candidates = load_store(path)
    candidates = [c for c in candidates if c["candidate_id"] != candidate_id]
    candidates.append({
        "candidate_id": candidate_id,
        "cv_json":      cv_json,
        "embedding":    embedding,
    })
    save_store(candidates, path)
    print(f"[Store] Saved candidate '{candidate_id}'  "
          f"(total in store: {len(candidates)})")


def get_all_candidates(path: str = STORE_PATH) -> List[Dict]:
    """Return all candidates with their embeddings."""
    return load_store(path)


def remove_candidate(candidate_id: str, path: str = STORE_PATH) -> bool:
    """Remove a candidate by ID. Returns True if found and removed."""
    candidates = load_store(path)
    filtered   = [c for c in candidates if c["candidate_id"] != candidate_id]
    if len(filtered) == len(candidates):
        return False
    save_store(filtered, path)
    print(f"[Store] Removed candidate '{candidate_id}'")
    return True