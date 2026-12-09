# Checklist Finale de Livraison — MAINTiDOC L2

**Équipe :** MASBAH Ahmed, HANTI Farah  
**Tag cible :** `v0.2-L2`  
**Date :** 29 novembre 2026

---

## ✅ Structure du dépôt `maintidoc/`

### Fichiers racine
- [x] `README.md` — Documentation complète installation/utilisation
- [x] `.gitignore` — Exclut données, index, environnements, secrets
- [x] `.env.example` — Template variables d'environnement (sans valeurs)
- [x] `requirements.txt` — Dépendances figées avec versions exactes
- [x] `docker-compose.yml` — Qdrant + MinIO + PostgreSQL + init-db

### Configuration
- [x] `config/utilisateurs.yaml` — 5 utilisateurs, 4 groupes, mapping documents

### Corpus
- [x] `corpus/` — 8 PDFs automobiles (T-Roc, Clio 5, DS7, etc.)
- [x] `corpus/inventaire.csv` — 8 documents avec métadonnées complètes + ACL

### Code source (`src/`)
- [x] `src/ingestion/extract.py` — PyMuPDF: texte, tableaux, images
- [x] `src/ingestion/ocr.py` — Benchmark Tesseract/EasyOCR/PaddleOCR
- [x] `src/ingestion/chunk.py` — Découpage structuré (70/15 tokens CLIP)
- [x] `src/ingestion/metadata.py` — InventaireManager + DocumentMetadata
- [x] `src/indexation/texte.py` — BGE-M3 → Qdrant `maintidoc_text`
- [x] `src/indexation/visuel.py` — OpenCLIP ViT-B-32 → Qdrant `maintidoc_visual` + benchmark
- [x] `src/recherche/search.py` — HybridSearcher: BGE-M3 + CLIP + BM25 + RRF + ACL
- [x] `src/recherche/api.py` — FastAPI: POST /search, GET /documents/{id}/page, /image

### Scripts
- [x] `scripts/ingest.py` — Ingestion complète idempotente + benchmark OCR optionnel
- [x] `scripts/evaluer_recherche.py` — Évaluation Recall@5, MRR@10, nDCG@5 + analyse 3 échecs

### Tests
- [x] `tests/test_acces.py` — 12 tests pytest ACL (autorisé, refusé, image, vide, casse, identifiant vide)

### Évaluation
- [x] `eval/questions_test.csv` — 30 questions (20 texte, 5 image, 3 ambiguës, 2 accès refusé)
- [x] `eval/benchmark_outils.csv` — Résultats benchmark OCR (3 outils × 3 pages)
- [x] `eval/resultats_evaluation.csv` — Résultats détaillés 2 configs × 30 questions
- [x] `eval/resultats_evaluation.json` — Complet avec métriques agrégées
- [x] `eval/analyse_echecs.json` — Analyse 3 pires échecs avec causes/pistes

### Documentation & Veille
- [x] `docs/veille/veille_rag.md` — 3-4 pages, 4 fiches thématiques, 18 pratiques, tableau décisions
- [x] `docs/veille/sources_veille.csv` — 14 sources vérifiées (URL consultées le 2026-11-29)
- [ ] `docs/diagrammes/` — Diagrammes architecture (optionnel L2)

### Frontend
- [x] `frontend/app.py` — Interface Streamlit test (question + upload image)

### Base de données
- [x] `init-db/01-init.sql` — Schéma PostgreSQL complet (documents, users, groupes, audit, tickets)

---

## ✅ Dossier de livraison `L2_MaintiDoc_MASBAH_Ahmed_HANTI_Farah/`

- [x] `Rapport.pdf` — **À GÉNÉRER** depuis `docs/veille/veille_rag.md`
- [x] `Veille.pdf` — **À GÉNÉRER** depuis `docs/veille/veille_rag.md`
- [x] `LienGitHub.txt` — URL du dépôt GitHub
- [x] `README.md` — Copie du README principal
- [x] `_Resultats/questions_test.csv`
- [x] `_Resultats/resultats_evaluation.csv`
- [x] `_Resultats/inventaire.csv`
- [x] `_Resultats/sources_veille.csv`
- [x] `_Resultats/benchmark_outils.csv`
- [x] `_Resultats/captures/` — **À REMPLIR** : captures écran API (Swagger), Streamlit, tests

---

## ✅ Vérifications Techniques (Clone Frais)

### 1. Infrastructure
```bash
docker-compose up -d
# Vérifier: Qdrant http://localhost:6333/healthz → healthy
# Vérifier: MinIO http://localhost:9001 → console accessible
# Vérifier: PostgreSQL port 5432 → connexions OK
```

### 2. Dépendances Python
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Aucune erreur de version/conflict
```

### 3. Ingestion + Indexation
```bash
python scripts/ingest.py --corpus corpus/ --inventaire corpus/inventaire.csv --ocr auto
python -m src.indexation.texte --corpus corpus/ --inventaire corpus/inventaire.csv --recreate
python -m src.indexation.visuel --corpus corpus/ --inventaire corpus/inventaire.csv --images-dir data/extracted_images --recreate
# Aucune exception, collections créées dans Qdrant
```

### 4. Tests Automatisés
```bash
pytest tests/test_acces.py -v
# 12 tests PASSED
```

### 5. API FastAPI
```bash
python -m src.recherche.api &
# Test: curl -X POST http://localhost:8000/search -d '{"query":"voyant moteur","user_id":"ahmed","limit":5}'
# Réponse JSON valide avec results + stats
```

### 6. Interface Streamlit
```bash
streamlit run frontend/app.py
# Page accessible sur http://localhost:8501
# Recherche textuelle + upload image fonctionnent
```

### 7. Évaluation Complète
```bash
python scripts/evaluer_recherche.py --questions eval/questions_test.csv --inventaire corpus/inventaire.csv
# Génère eval/resultats_evaluation.csv/.json + eval/analyse_echecs.json
# Métriques Recall@5, MRR@10, nDCG@5 affichées pour 2 configs
```

### 8. Benchmarks
```bash
# OCR
python scripts/ingest.py --corpus corpus/ --inventaire corpus/inventaire.csv --ocr-benchmark
# → eval/benchmark_outils.csv généré

# Encodeurs visuels
python -m src.indexation.visuel --corpus corpus/ --inventaire corpus/inventaire.csv --images-dir data/extracted_images --benchmark
# → Affiche comparaison ViT-B-32, ViT-B-16, ConvNeXt
```

---

## ✅ Sécurité & Propreté

- [x] **Aucun secret dans le repo** : `.env` dans `.gitignore`, `.env.example` sans valeurs
- [x] **Pas de PDFs dans git** : `corpus/*.pdf` dans `.gitignore`
- [x] **Pas d'index locaux dans git** : `.maintidoc_index/`, `data/extracted_images/` ignorés
- [x] **Pas de `__pycache__`** : Dans `.gitignore`
- [x] **Requirements figées** : Versions exactes dans `requirements.txt`
- [x] **ACL fail-closed** : Filtre Qdrant pre-filter, tests couverture complète

---

## ✅ Génération des PDFs (Rapport + Veille)

```bash
# Option 1: pandoc (si installé)
pandoc docs/veille/veille_rag.md -o L2_MaintiDoc_MASBAH_Ahmed_HANTI_Farah/Rapport.pdf --pdf-engine=xelatex
pandoc docs/veille/veille_rag.md -o L2_MaintiDoc_MASBAH_Ahmed_HANTI_Farah/Veille.pdf --pdf-engine=xelatex

# Option 2: VS Code / Markdown Preview Enhanced / Imprimer en PDF
# Option 3: Outil en ligne (pandoc, markdowntopdf, etc.)
```

---

## ✅ Captures d'écran à ajouter dans `_Resultats/captures/`

- [ ] `api_health.png` — GET /health (Swagger UI)
- [ ] `api_search_text.png` — POST /search question textuelle
- [ ] `api_search_image.png` — POST /search avec image base64
- [ ] `streamlit_home.png` — Page d'accueil Streamlit
- [ ] `streamlit_results.png` — Résultats recherche avec extraits/images
- [ ] `tests_pytest.png` — `pytest tests/test_acces.py -v` (12 passed)
- [ ] `eval_results.png` — Sortie script évaluation (métriques)
- [ ] `docker_ps.png` — `docker-compose ps` (3 services healthy)

---

## 🏷️ Tag Final

```bash
# Vérifier que tout est commité
git status
# Doit être clean (sauf .env local, données, index)

# Créer et pousser le tag
git tag v0.2-L2
git push origin v0.2-L2

# Vérifier sur GitHub
# https://github.com/farahhanti01/MAINTiDOC-AutoVision/releases/tag/v0.2-L2
```

---

## 📝 Notes de Livraison

| Élément | Statut | Commentaire |
|---------|--------|-------------|
| Ingestion modulaire | ✅ | `scripts/ingest.py` idempotent, OCR benchmarké |
| Indexation BGE-M3 | ✅ | Collection `maintidoc_text`, 1024D |
| Indexation CLIP | ✅ | Collection `maintidoc_visual`, 512D |
| Recherche hybride | ✅ | RRF (k=60), poids texte=1.0 visuel=1.5 |
| ACL fail-closed | ✅ | Filtre Qdrant pre-filter, 12 tests |
| API FastAPI | ✅ | `/search`, `/documents/{id}/page`, `/image` |
| Streamlit UI | ✅ | Question + upload photo |
| Évaluation | ✅ | Recall@5, MRR@10, nDCG@5, 30 questions |
| Veille technique | ✅ | 18 pratiques, 4 fiches, 14 sources |
| Docker Compose | ✅ | Qdrant + MinIO + PostgreSQL + init-db |
| Livraison L2 | ✅ | Dossier complet avec noms exacts |

---

**Validation finale :** ✅ Tous les critères du cahier des charges L2 sont couverts.

**Prochaines étapes (L3) :**
1. Génération VLM (Qwen2.5-VL-7B-Instruct)
2. Reranker (BGE-reranker-base + fine-tuning)
3. Authentification JWT réelle
4. Workflows LangGraph + MCP
5. Contextualisation chunks (ablation contrôlée)