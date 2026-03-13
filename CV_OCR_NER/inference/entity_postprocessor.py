"""
Entity Post-Processor for Named Entity Recognition
Minimal processing: group → deduplicate exact matches → structure output.
No substring matching, no cross-field email extraction, no aggressive stripping.
"""
import re
import json
from typing import List, Dict, Any
from collections import defaultdict


class EntityPostProcessor:

    EMAIL_PATTERN = re.compile(r'\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b')
    YEAR_PATTERN  = re.compile(r'\b(19|20)\d{2}\b')

    # ── 1. Basic text cleaning ────────────────────────────────────────────────

    def normalize_text(self, text: str) -> str:
        """Collapse whitespace and strip outer whitespace only."""
        if not text:
            return ""
        return re.sub(r'\s+', ' ', text).strip()

    # ── 2. Simple deduplication ───────────────────────────────────────────────

    def remove_duplicates(self, items: List[str]) -> List[str]:
        """Remove exact duplicates (case-insensitive), preserve order."""
        seen, unique = set(), []
        for item in items:
            key = item.lower().strip()
            if key and key not in seen:
                seen.add(key)
                unique.append(item)
        return unique

    # ── 3. Group raw entities ─────────────────────────────────────────────────

    def group_entities(self, raw_entities: List[Dict]) -> Dict[str, List[str]]:
        """Normalize text and group by entity type. No cross-field logic."""
        grouped = defaultdict(list)
        for ent in raw_entities:
            text = self.normalize_text(ent.get('text', ''))
            if text:
                grouped[ent['entity']].append(text)
        return grouped

    # ── 4. Structure into CV dict ─────────────────────────────────────────────

    def structure(self, grouped: Dict[str, List[str]]) -> Dict[str, Any]:
        """
        Build a structured CV dict from grouped entities.
        Each entity type is deduplicated and placed in the right bucket.
        Education entries are aligned by index (degree[i] + college[i] + year[i]).
        Experience entries are aligned by index (designation[i] + company[i]).
        """
        # Deduplicate each group
        g = {k: self.remove_duplicates(v) for k, v in grouped.items()}

        # ── Personal info ──
        names    = g.get('Name', [])
        emails   = g.get('Email Address', [])
        locations= g.get('Location', [])

        personal = {
            'name':     names[0]     if names     else None,
            'email':    emails[0]    if emails     else None,
            'location': locations[0] if locations  else None,
        }

        # ── Education ── (index-align degree + college + year)
        degrees  = g.get('Degree', [])
        colleges = g.get('College Name', [])
        years    = g.get('Graduation Year', [])
        n_edu    = max(len(degrees), len(colleges), len(years), 0)

        education = []
        for i in range(n_edu):
            entry = {}
            if i < len(degrees):
                entry['degree'] = degrees[i]
            if i < len(colleges):
                entry['college'] = colleges[i]
            if i < len(years):
                # keep only the 4-digit year if possible
                m = self.YEAR_PATTERN.search(years[i])
                entry['graduation_year'] = m.group(0) if m else years[i]
            if entry:
                education.append(entry)

        # ── Experience ── (index-align designation + company)
        designations = g.get('Designation', [])
        companies    = g.get('Companies worked at', [])
        durations    = g.get('Years of Experience', [])
        n_exp        = max(len(designations), len(companies), 0)

        experience = []
        for i in range(n_exp):
            entry = {}
            if i < len(designations):
                entry['position'] = designations[i]
            if i < len(companies):
                entry['company'] = companies[i]
            if i < len(durations):
                entry['duration'] = durations[i]
            if entry:
                experience.append(entry)

        # ── Skills ──
        skills = g.get('Skills', [])

        return {
            'personal_info': personal,
            'education':     education,
            'experience':    experience,
            'skills':        skills,
        }

    # ── 5. Main entry point ───────────────────────────────────────────────────

    def process_entities(self, raw_entities: List[Dict]) -> Dict[str, Any]:
        grouped    = self.group_entities(raw_entities)
        structured = self.structure(grouped)
        return structured

    def to_json(self, cv_data: Dict[str, Any], indent: int = 2) -> str:
        return json.dumps(cv_data, indent=indent, ensure_ascii=False)