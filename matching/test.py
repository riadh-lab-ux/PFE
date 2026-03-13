"""
matching/test_local.py  —  Test matching sans API Flask.
Lit une offre JSON + tous les CVs JSON et affiche le ranking.

Usage:
    python matching/test_local.py --offre offre_1.json
    python matching/test_local.py --offre offre_2.json
    python matching/test_local.py --offre offre_3.json
    python matching/test_local.py --offre offre_4.json
"""

import argparse
import glob
import json
import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir    = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.insert(0, current_dir)

from cv_to_text import cv_to_text, offer_to_text
from embedder   import encode, cosine_similarity

# ── ARGS ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--offre", type=str, required=True,
                    help="Nom du fichier offre dans matching/offres/ (ex: offre_1.json)")
parser.add_argument("--cvs",   type=str, default=None,
                    help="Dossier contenant les CVs JSON (defaut: cvs/)")
args = parser.parse_args()

# ── DOSSIER CVs ───────────────────────────────────────────────────────────────
CVS_DIR = args.cvs if args.cvs else os.path.join(root_dir, "CV_OCR_NER/cvs")

# ── CHARGER L'OFFRE ───────────────────────────────────────────────────────────
offre_path = args.offre if os.path.isabs(args.offre) else os.path.join(current_dir, "offres", args.offre)

if not os.path.isfile(offre_path):
    raise FileNotFoundError(f"Offre introuvable : {offre_path}")

with open(offre_path, "r", encoding="utf-8") as f:
    offer_json = json.load(f)

offre_text = offer_to_text(offer_json)

print(f"\n{'='*65}")
print(f"  OFFRE : {offer_json.get('titre', '—')}")
print(f"{'='*65}")
print(f"  Description  : {offer_json.get('description','')[:80]}...")
print(f"  Compétences  : {', '.join(offer_json.get('competences', []))}")
print(f"  Expérience   : {offer_json.get('experience_requise', '—')}")
print(f"  Diplôme      : {offer_json.get('diplome', '—')}")
print(f"\n  Texte SBERT  : {offre_text[:120]}...")

# ── CHARGER LES CVs ───────────────────────────────────────────────────────────
print(f"\n[INFO] Chargement des CVs depuis {CVS_DIR} ...")

json_files = sorted(glob.glob(os.path.join(CVS_DIR, "*_parsed.json")))
if not json_files:
    json_files = sorted(glob.glob(os.path.join(CVS_DIR, "*.json")))

if not json_files:
    raise FileNotFoundError(f"Aucun CV JSON trouvé dans {CVS_DIR}")

print(f"[INFO] {len(json_files)} CV(s) trouvé(s)\n")

# ── ENCODER L'OFFRE ───────────────────────────────────────────────────────────
print("[INFO] Encodage de l'offre ...")
offre_embedding = encode(offre_text)

# ── SCORER CHAQUE CANDIDAT ────────────────────────────────────────────────────
print("[INFO] Scoring des candidats ...\n")
scored = []

for json_path in json_files:
    with open(json_path, "r", encoding="utf-8") as f:
        cv_json = json.load(f)

    candidate_id = os.path.basename(json_path).replace("_parsed.json", "").replace(".json", "")
    name         = cv_json.get("personal_info", {}).get("name", candidate_id)
    cv_text      = cv_to_text(cv_json)

    if not cv_text.strip():
        print(f"  [WARN] CV vide pour {name} — ignoré")
        continue

    cv_embedding = encode(cv_text)
    score        = cosine_similarity(offre_embedding, cv_embedding)

    scored.append({
        "candidate_id": candidate_id,
        "name":         name,
        "score":        round(float(score), 4),
        "cv_json":      cv_json,
    })

# ── TRIER PAR SCORE ───────────────────────────────────────────────────────────
scored.sort(key=lambda x: x["score"], reverse=True)

# ── AFFICHER RÉSULTATS ────────────────────────────────────────────────────────
print(f"\n{'='*65}")
print(f"  RÉSULTATS — {offer_json.get('titre', '')}")
print(f"{'='*65}")
print(f"  {'Rank':<6} {'Nom':<25} {'Score':<10} {'Compatibilité'}")
print(f"  {'-'*6} {'-'*25} {'-'*10} {'-'*20}")

for i, r in enumerate(scored, start=1):
    bar   = "█" * int(r["score"] * 20)
    medal = "🥇" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else "  "
    print(f"  #{i:<5} {r['name']:<25} {r['score']:<10.4f} {bar} {medal}")

# ── TOP 3 DÉTAILS ─────────────────────────────────────────────────────────────
print(f"\n{'='*65}")
print(f"  TOP 3 — DÉTAILS")
print(f"{'='*65}")

for i, r in enumerate(scored[:3], start=1):
    exp    = r["cv_json"].get("experience", [])
    skills = r["cv_json"].get("skills", [])
    edu    = r["cv_json"].get("education", [])

    print(f"\n  #{i} {r['name']}  (score: {r['score']})")
    if exp:
        pos = exp[0].get("position", "—")
        comp = exp[0].get("company", "—")
        print(f"     Poste   : {pos} at {comp}")
    if skills:
        print(f"     Skills  : {skills[0][:70]}")
    if edu:
        print(f"     Diplôme : {edu[0].get('degree', '—')}")

print(f"\n{'='*65}\n")