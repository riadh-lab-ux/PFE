# STRUCTURE PROJET CV-NER

## 📁 Structure Recommandée

```
CV_OCR_NER/
│
├── 📂 training/                    ← Tout le code d'ENTRAÎNEMENT
│   ├── data/
│   │   └── Resumes.json           ← Dataset annoté
│   ├── utils.py                   ← Fonctions training (TON FICHIER ORIGINAL)
│   └── train.py                   ← Script training (TON FICHIER ORIGINAL)
│
├── 📂 inference/                   ← Tout le code d'INFÉRENCE/TEST
│   ├── utils.py                   ← OCR + Sliding window (NOUVEAU)
│   ├── entity_postprocessor.py    ← Nettoyage entités (NOUVEAU)
│   └── test_cv.py                 ← Script pour tester CVs (NOUVEAU)
│
├── 📂 cvs/                        ← Tes PDF de test
│   ├── 21.pdf
│   ├── 81.pdf
│   └── ...
│
├── model-state.bin                ← Modèle entraîné
├── requirements.txt               ← Dépendances
└── README.md                      ← Documentation
```


## 📝 COMMENT UTILISER

### 1. Entraîner le modèle

```bash
cd CV_OCR_NER/

# Une seule fois, pour créer model-state.bin
python training/train.py -e 10 -o ./
```

**Résultat:** Crée `model-state.bin`

---

### 2. Tester sur un CV

```bash
# Édite le fichier pour choisir le PDF
nano inference/test_cv.py
# Change: PDF_PATH = "cvs/81.pdf"

# Lance le test
python inference/test_cv.py
```

**Résultat:** Crée `cvs/81_parsed.json`

---

## 🎯 RÉSUMÉ

| Dossier | Usage | Fichiers |
|---------|-------|----------|
| **training/** | Entraîner modèle | utils.py, train.py |
| **inference/** | Tester modèle | utils.py, entity_postprocessor.py, test_cv.py |
| **cvs/** | PDFs de test | Tes CVs |
| **Racine** | Modèle | model-state.bin |

**Règle:** Ne JAMAIS importer training dans inference et vice-versa!

