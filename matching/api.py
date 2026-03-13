
import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

from flask import Flask, request, jsonify
from cv_to_text import cv_to_text, offer_to_text
from embedder   import encode, cosine_similarity

app = Flask(__name__)

# ── HEALTH CHECK ──────────────────────────────────────────────────────────────
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


# ── MATCHING ENDPOINT ─────────────────────────────────────────────────────────
@app.route("/match", methods=["POST"])
def match():
    """
    Receive offre + candidates from Symfony.
    Return ranked candidates by similarity score.
    """
    data = request.get_json()

    # ── Validate input ────────────────────────────────────────────────────────
    if not data:
        return jsonify({"success": False, "error": "No JSON body provided"}), 400

    offre      = data.get("offre", {})
    candidates = data.get("candidates", [])

    if not offre:
        return jsonify({"success": False, "error": "offre is required"}), 400

    if not candidates:
        return jsonify({"success": False, "error": "candidates list is empty"}), 400

    offre_id = offre.get("offre_id")

    print(f"\n[INFO] Matching offre_id={offre_id} | {len(candidates)} candidates", flush=True)

    # ── Encode offre ──────────────────────────────────────────────────────────
    offre_text      = offer_to_text(offre)
    offre_embedding = encode(offre_text)

    print(f"[INFO] Offre text : {offre_text[:100]}...", flush=True)

    # ── Score each candidate ──────────────────────────────────────────────────
    scored = []
    for candidate in candidates:
        candidate_id = candidate.get("candidate_id", "unknown")
        cv_json      = candidate.get("cv_json", {})

        # Reconstruct text from cv_json
        cv_text = cv_to_text(cv_json)

        if not cv_text.strip():
            print(f"[WARN] Empty text for {candidate_id} — skipping", flush=True)
            continue

        # Encode CV
        cv_embedding = encode(cv_text)

        # Compute similarity
        score = cosine_similarity(offre_embedding, cv_embedding)

        scored.append({
            "candidate_id": candidate_id,
            "score":        round(float(score), 4),
        })

        print(f"  {candidate_id:30s} → score {score:.4f}", flush=True)

    # ── Sort by score descending ──────────────────────────────────────────────
    scored.sort(key=lambda x: x["score"], reverse=True)

    # ── Add rank ──────────────────────────────────────────────────────────────
    for i, item in enumerate(scored, start=1):
        item["rank"] = i

    print(f"[INFO] Best: {scored[0]['candidate_id']} (score={scored[0]['score']})", flush=True)

    return jsonify({
        "success":  True,
        "offre_id": offre_id,
        "ranking":  scored,
    }), 200


# ── RUN ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("[INFO] Starting Flask API on http://localhost:5000", flush=True)
    print("[INFO] Endpoints:", flush=True)
    print("         GET  /health  — check if API is running", flush=True)
    print("         POST /match   — match candidates to job offer", flush=True)
    app.run(host="0.0.0.0", port=5000, debug=False)