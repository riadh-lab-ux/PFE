# Documentation Intégration Symfony
## API Matching — Version 1.0

---

## 1. Vue d'Ensemble

L'API Matching reçoit une offre d'emploi et une liste de candidats, calcule le score de similarité entre chaque CV et l'offre, et retourne les candidats classés du plus compatible au moins compatible.

```
Symfony → POST /match → Ranking des candidats
```

---

## 2. Structure d'Input

```json
{
  "offre": {
    "offre_id": 1,
    "titre": "Senior Software Engineer",
    "description": "We are looking for a Senior Software Engineer...",
    "competences": ["Python", "Docker", "Kubernetes"],
    "experience_requise": "3+ years",
    "diplome": "Bachelor in Computer Science"
  },
  "candidates": [
    {
      "candidate_id": "james_carter",
      "cv_json": {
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
          {
            "position": "Senior Software Engineer",
            "company": "Google LLC"
          }
        ],
        "skills": [
          "Python, Go, Kubernetes, Docker, PostgreSQL"
        ]
      }
    },
    {
      "candidate_id": "ayush_srivastava",
      "cv_json": {
        "personal_info": {
          "name": "Ayush Srivastava",
          "email": "srivastavs61@gmail.com",
          "location": null
        },
        "education": [
          {
            "college": "JSSATE"
          }
        ],
        "experience": [
          {
            "position": "Web Developer"
          }
        ],
        "skills": [
          "ReactJS, JavaScript, HTML, CSS, Flask, Python"
        ]
      }
    }
  ]
}
```

---

## 3. Structure d'Output

```json
{
  "success": true,
  "offre_id": 1,
  "ranking": [
    {
      "rank": 1,
      "candidate_id": "james_carter",
      "score": 0.87
    },
    {
      "rank": 2,
      "candidate_id": "ayush_srivastava",
      "score": 0.54
    }
  ]
}
```

---

## 4. Description des Champs

### Input — `offre`

| Champ | Type | Description |
|-------|------|-------------|
| `offre_id` | int | Identifiant de l'offre |
| `titre` | string | Titre du poste |
| `description` | string | Description du poste |
| `competences` | array | Liste des compétences requises |
| `experience_requise` | string | Expérience requise |
| `diplome` | string | Diplôme requis |

### Input — `candidates`

| Champ | Type | Description |
|-------|------|-------------|
| `candidate_id` | string | Identifiant unique du candidat |
| `cv_json` | object | JSON produit par le modèle NER |

### Input — `cv_json`

| Champ | Type | Description |
|-------|------|-------------|
| `personal_info.name` | string\|null | Nom complet du candidat |
| `personal_info.email` | string\|null | Adresse email |
| `personal_info.location` | string\|null | Localisation |
| `education[].degree` | string, optionnel | Intitulé du diplôme |
| `education[].college` | string, optionnel | Nom de l'établissement |
| `education[].graduation_year` | string, optionnel | Année d'obtention |
| `experience[].position` | string, optionnel | Intitulé du poste |
| `experience[].company` | string, optionnel | Nom de l'entreprise |
| `skills` | array | Liste des compétences |

### Output — `ranking`

| Champ | Type | Description |
|-------|------|-------------|
| `success` | bool | `true` si la requête a réussi |
| `offre_id` | int | Identifiant de l'offre (retourné tel quel) |
| `rank` | int | Position dans le classement (1 = meilleur) |
| `candidate_id` | string | Identifiant du candidat |
| `score` | float | Score de similarité entre 0 et 1 |