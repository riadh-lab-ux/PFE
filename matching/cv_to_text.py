"""
matching/cv_to_text.py  —  Reconstruct text from parsed CV JSON.
Compatible with Python 3.8+
"""

from typing import Dict, List


def cv_to_text(cv_json: Dict) -> str:
    """
    Convert a parsed CV JSON into a single text string suitable for SBERT.
    Excludes personal info (name, email, location) — noise for matching.
    """
    parts: List[str] = []

    # ── Experience ────────────────────────────────────────────────────────
    experience = cv_json.get("experience", [])
    if experience:
        exp_parts = []
        for exp in experience:
            position = exp.get("position", "")
            company  = exp.get("company", "")
            if position:
                exp_parts.append(position)
            if company:
                exp_parts.append(f"at {company}")
        if exp_parts:
            parts.append("Experience: " + ", ".join(exp_parts))

    # ── Skills ────────────────────────────────────────────────────────────
    skills = cv_json.get("skills", [])
    if skills:
        skills_text = ", ".join(skills)
        parts.append(f"Skills: {skills_text}")

    # ── Education ─────────────────────────────────────────────────────────
    education = cv_json.get("education", [])
    if education:
        edu_parts = []
        for edu in education:
            degree  = edu.get("degree", "")
            college = edu.get("college", "")
            year    = edu.get("graduation_year", "")
            entry   = " ".join(filter(None, [degree, college, year]))
            if entry:
                edu_parts.append(entry)
        if edu_parts:
            parts.append("Education: " + "; ".join(edu_parts))

    # ── Years of experience ───────────────────────────────────────────────
    yoe = cv_json.get("years_of_experience")
    if yoe:
        parts.append(f"Years of experience: {yoe}")

    return " | ".join(parts)


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sample = {
        "personal_info": {
            "name": "James Carter",
            "email": "james.carter@gmail.com",
            "location": "San Francisco, CA"
        },
        "education": [
            {
                "degree": "Bachelor of Science in Computer Science",
                "college": "Stanford University",
                "graduation_year": "2017"
            }
        ],
        "experience": [
            {"position": "Senior Software Engineer", "company": "Google LLC"},
            {"position": "Software Engineer",        "company": "Dropbox"}
        ],
        "skills": ["Python, Go, Kubernetes, Docker, PostgreSQL, Redis, GCP"]
    }

    text = cv_to_text(sample)
    print("Reconstructed text:")
    print(text)


def offer_to_text(offer_json: Dict) -> str:
    """
    Convert a structured job offer JSON into a text string for SBERT.
    """
    parts: List[str] = []

    titre       = offer_json.get("titre", "")
    description = offer_json.get("description", "")
    competences = offer_json.get("competences", [])
    experience  = offer_json.get("experience_requise", "")
    diplome     = offer_json.get("diplome", "")

    if titre:
        parts.append(f"Job title: {titre}")
    if description:
        parts.append(f"Description: {description}")
    if competences:
        parts.append(f"Required skills: {', '.join(competences)}")
    if experience:
        parts.append(f"Experience required: {experience}")
    if diplome:
        parts.append(f"Education required: {diplome}")

    return " | ".join(parts)