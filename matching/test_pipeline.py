"""
test_pipeline.py  —  Test complet du pipeline :
cv_parsed.json → texte → embedding → candidates.json

Usage (depuis la racine pfe1/):
    python matching\test_pipeline.py
"""

import json
import os
import sys

# ── Chemins absolus basés sur la position du script ──────────────────────────
# current_dir = .../pfe1/matching/
# root_dir    = .../pfe1/
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir    = os.path.abspath(os.path.join(current_dir, ".."))

# Ajouter matching/ au path pour les imports
sys.path.insert(0, current_dir)

from cv_to_text      import cv_to_text
from embedder        import encode
from candidate_store import add_candidate, get_all_candidates

# ── CONFIG ────────────────────────────────────────────────────────────────────
JSON_PATH  = os.path.join(root_dir, "CV_OCR_NER/cvs", "cv_01_James_Carter_parsed.json")
STORE_PATH = os.path.join(root_dir, "candidates.json")

# ── ÉTAPE 1 : Charger le JSON ─────────────────────────────────────────────────
print("\n" + "="*60)
print("  ÉTAPE 1 — Chargement du JSON")
print("="*60)

if not os.path.isfile(JSON_PATH):
    raise FileNotFoundError(f"Fichier introuvable : {JSON_PATH}")

with open(JSON_PATH, "r", encoding="utf-8") as f:
    cv_json = json.load(f)

print(f"✓ JSON chargé depuis : {JSON_PATH}")
print(f"  Contenu : {json.dumps(cv_json, indent=2)}")

# ── ÉTAPE 2 : Reconstruire le texte ──────────────────────────────────────────
print("\n" + "="*60)
print("  ÉTAPE 2 — Reconstruction du texte")
print("="*60)

texte = cv_to_text(cv_json)
print(f"✓ Texte reconstruit :")
print(f"  {texte}")

# ── ÉTAPE 3 : Encoder avec SBERT ─────────────────────────────────────────────
print("\n" + "="*60)
print("  ÉTAPE 3 — Encodage SBERT")
print("="*60)

embedding = encode(texte)
print(f"✓ Embedding généré : {len(embedding)} dimensions")
print(f"  Aperçu : {embedding[:5]} ...")

# ── ÉTAPE 4 : Stocker dans candidates.json ───────────────────────────────────
print("\n" + "="*60)
print("  ÉTAPE 4 — Stockage dans candidates.json")
print("="*60)

candidate_id = "cv_01_James_Carter"
add_candidate(candidate_id, cv_json, embedding, path=STORE_PATH)
print(f"✓ Candidat '{candidate_id}' ajouté dans {STORE_PATH}")

# ── VÉRIFICATION ──────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  VÉRIFICATION — Contenu du store")
print("="*60)

all_candidates = get_all_candidates(path=STORE_PATH)
print(f"✓ Nombre de candidats dans le store : {len(all_candidates)}")
for c in all_candidates:
    print(f"  - {c['candidate_id']}  |  embedding: {len(c['embedding'])} dims")

print("\n✅ Pipeline complet — SUCCÈS !")
print(f"   Le fichier candidates.json est prêt pour le matching.\n")