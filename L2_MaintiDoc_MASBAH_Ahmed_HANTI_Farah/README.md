# MAINTiDOC L2 — RAG Multimodal : Ingestion, Recherche et Contrôle d'Accès

> **Projet universitaire EMSI 2026** — Module IA Générative Multimodale  
> **Équipe :** MASBAH Ahmed, HANTI Farah  
> **Livrable :** L2 — Tag `v0.2-L2`

---

## 📋 Description

MAINTiDOC L2 implémente un système **RAG (Retrieval-Augmented Generation) multimodal** pour la documentation automobile, avec :

- 🔍 **Recherche hybride** : Texte (BGE-M3 + BM25) + Visuel (OpenCLIP) avec fusion RRF
- 🖼️ **Support multimodal** : Questions textuelles, recherche par photo, résultats texte + images
- 🔐 **Contrôle d'accès (ACL)** : Filtrage au niveau Qdrant (fail-closed) par groupes utilisateurs
- 📊 **Évaluation rigoureuse** : Recall@5, MRR@10, nDCG@5 sur 30 questions annotées
- 🐳 **Déploiement Docker** : Qdrant + MinIO + PostgreSQL via docker-compose

---

## 🏗️ Architecture

```
maintidoc/
├── config/
│   └── utilisateurs.yaml          # Utilisateurs & groupes d'accès
├── corpus/
│   ├── inventaire.csv             # Métadonnées documents (8 docs)
│   └── *.pdf                      # Manuels automobiles
├── src/
│   ├── ingestion/                 # Extraction, OCR, chunking, métadonnées
│   │   ├── extract.py             # PyMuPDF: texte, tableaux, images
│   │   ├── ocr.py                 # Benchmark Tesseract/EasyOCR/PaddleOCR
│   │   ├── chunk.py               # Découpage structuré (70/15 tokens CLIP)
│   │   └── metadata.py            # Gestion inventaire + ACL
│   ├── indexation/
│   │   ├── texte.py               # BGE-M3 → Qdrant collection "maintidoc_text"
│   │   └── visuel.py              # OpenCLIP ViT-B-32 → Qdrant "maintidoc_visual"
│   ├── recherche/
│   │   ├── search.py              # HybridSearcher: RRF + ACL + BM25
│   │   └── api.py                 # FastAPI: POST /search, GET /documents/...
│   └── acces/                     # (Intégré dans search.py via _build_acl_filter)
├── scripts/
│   ├── ingest.py                  # Ingestion complète corpus (idempotent)
│   └── evaluer_recherche.py       # Évaluation Recall@5, MRR@10, nDCG@5
├── tests/
│   └── test_acces.py              # 12 tests pytest ACL (autorisé/refusé/vide/casse)
├── eval/
│   ├── questions_test.csv         # 30 questions (texte/image/ambigu/accès refusé)
│   ├── benchmark_outils.csv       # Résultats benchmark OCR
│   └── resultats_evaluation.csv   # Résultats évaluation finale
├── docs/
│   ├── veille/
│   │   ├── veille_rag.md          # Veille 3-4 pages + 4 fiches + 18 pratiques
│   │   └── sources_veille.csv     # 14 sources vérifiées
│   └── diagrammes/                # (À compléter)
├── frontend/
│   └── app.py                     # Interface Streamlit de test
├── docker-compose.yml             # Qdrant + MinIO + PostgreSQL
├── requirements.txt               # Dépendances figées
└── .env.example                   # Variables d'environnement
```

---

## 🚀 Installation Rapide

### Prérequis
- Python 3.11+
- Docker Desktop (pour Qdrant/MinIO/PostgreSQL)
- Tesseract OCR installé (`tesseract` dans PATH, langues `fra`+`eng`)
- GPU optionnel (CPU supporté, plus lent)

### 1. Cloner et configurer
```bash
cd maintidoc
cp .env.example .env
# Éditer .env si nécessaire (QDRANT_URL, etc.)
```

### 2. Lancer l'infrastructure
```bash
docker-compose up -d
# Vérifier: http://localhost:6333/healthz (Qdrant), http://localhost:9001 (MinIO)
```

### 3. Installer les dépendances Python
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 4. Ingestion du corpus
```bash
python scripts/ingest.py \
  --corpus corpus/ \
  --inventaire corpus/inventaire.csv \
  --ocr auto \
  --ocr-lang fra+eng
```

### 5. Indexation textuelle (BGE-M3)
```bash
python -m src.indexation.texte \
  --corpus corpus/ \
  --inventaire corpus/inventaire.csv \
  --qdrant-url http://localhost:6333 \
  --recreate
```

### 6. Indexation visuelle (OpenCLIP)
```bash
python -m src.indexation.visuel \
  --corpus corpus/ \
  --inventaire corpus/inventaire.csv \
  --images-dir data/extracted_images \
  --qdrant-url http://localhost:6333 \
  --recreate
```

### 7. Lancer l'API FastAPI
```bash
python -m src.recherche.api
# API: http://localhost:8000
# Docs: http://localhost:8000/docs
```

### 8. Interface Streamlit (optionnel)
```bash
streamlit run frontend/app.py
# UI: http://localhost:8501
```

---

## 🔍 Utilisation de la Recherche

### Via API (curl)
```bash
# Recherche textuelle
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "Que signifie le voyant orange moteur ?", "user_id": "ahmed", "result_type": "all", "limit": 5}'

# Recherche par photo (base64)
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "Analyser ce voyant", "user_id": "farah", "image_base64": "'$(base64 -w0 photo.jpg)'", "limit": 5}'
```

### Via Python
```python
from src.recherche.search import HybridSearcher

searcher = HybridSearcher(qdrant_url="http://localhost:6333")
searcher.set_inventaire(Path("corpus/inventaire.csv"))

results, stats = searcher.search_hybrid(
    query="Que signifie le voyant EPC ?",
    user_id="technicien1",
    result_type="all",
    limit=5
)

for r in results:
    print(f"{r.reference} | {r.pdf} p.{r.page} [{r.type}] score={r.score:.4f}")
    if r.extrait:
        print(f"  → {r.extrait[:100]}...")
```

---

## 🧪 Tests & Évaluation

### Tests unitaires ACL
```bash
pytest tests/test_acces.py -v
# 12 tests : autorisé, refusé autre groupe, image directe, ACL vide, casse, identifiant vide...
```

### Évaluation complète (Recall@5, MRR@10, nDCG@5)
```bash
python scripts/evaluer_recherche.py \
  --questions eval/questions_test.csv \
  --inventaire corpus/inventaire.csv \
  --qdrant-url http://localhost:6333 \
  --limit 10
```
Sorties :
- `eval/resultats_evaluation.csv` — Détails par question
- `eval/resultats_evaluation.json` — Complet avec métriques
- `eval/analyse_echecs.json` — Analyse des 3 pires échecs

### Benchmark OCR
```bash
python scripts/ingest.py --corpus corpus/ --inventaire corpus/inventaire.csv --ocr-benchmark
# Génère eval/benchmark_outils.csv (Tesseract vs EasyOCR vs PaddleOCR)
```

### Benchmark encodeurs visuels
```bash
python -m src.indexation.visuel --corpus corpus/ --inventaire corpus/inventaire.csv --images-dir data/extracted_images --benchmark
# Test ViT-B-32, ViT-B-16, ConvNeXt base
```

---

## 📊 Modèles & Performances (mesurées sur CPU)

| Composant | Modèle | Dimension | Temps indexation (8 docs) |
|-----------|--------|-----------|---------------------------|
| Texte dense | BAAI/bge-m3 | 1024 | ~45s |
| Visuel | OpenCLIP ViT-B-32/laion2b_s34b_b79k | 512 | ~30s |
| OCR | Tesseract (fra+eng) | - | ~3s/page |

> **Note :** Sur GPU (RTX 3060+), diviser les temps par 5-10x.

---

## 🔐 Contrôle d'Accès (ACL)

### Principe : Fail-Closed
- Tout document **sans `groupes_acces`** → refusé pour **tous**
- Filtre appliqué **dans la requête Qdrant** (pre-filter), jamais en post-traitement
- Identifiant utilisateur **requis** pour toute recherche

### Groupes définis (`config/utilisateurs.yaml`)
| Groupe | Utilisateurs | Documents autorisés |
|--------|--------------|---------------------|
| `admin` | ahmed, farah | Tous (`*`) |
| `techniciens` | ahmed, technicien1 | Volkswagen, Toyota, Daikin |
| `ingenieurs` | farah, ingenieur1 | Tous (`*`) |
| `clients` | client1 | Manuels utilisateur uniquement |

### Exemple : Refus d'accès
```bash
# client1 n'a pas accès aux docs techniques
curl -X POST http://localhost:8000/search \
  -d '{"query": "schéma moteur", "user_id": "client1", "limit": 5}'
# → Résultats vides (403 si accès direct page/image)
```

---

## 📁 Livraison L2

Le dossier de livraison final :
```
L2_MaintiDoc_MASBAH_Ahmed_HANTI_Farah/
├── Rapport.pdf                 # À générer depuis docs/veille/veille_rag.md
├── Veille.pdf                  # Idem
├── LienGitHub.txt              # URL du repo
├── README.md                   # Ce fichier
└── _Resultats/
    ├── questions_test.csv
    ├── resultats_evaluation.csv
    ├── inventaire.csv
    ├── sources_veille.csv
    ├── benchmark_outils.csv
    └── captures/               # Captures d'écran API/Streamlit
```

---

## 📝 Checklist Finale (avant tag `v0.2-L2`)

- [ ] Clone frais du repo → `pytest tests/` passe (12 tests)
- [ ] `docker-compose up -d` → Qdrant/MinIO/PostgreSQL healthy
- [ ] Ingestion + indexation complètes sans erreur
- [ ] `python scripts/evaluer_recherche.py` → métriques générées
- [ ] Aucune clé secrète dans le repo (`.env` dans `.gitignore`)
- [ ] `requirements.txt` à jour avec versions figées
- [ ] Tag `v0.2-L2` créé et pushé

```bash
git tag v0.2-L2
git push origin v0.2-L2
```

---

## 📚 Références

- [Veille technique complète](docs/veille/veille_rag.md) — 18 pratiques, 4 fiches, 14 sources
- [Sources vérifiées](docs/veille/sources_veille.csv) — À valider par l'équipe
- [Cahier des charges L2](../docs/consignes_L2.pdf) — Spécifications officielles

---

## 👥 Équipe

| Membre | Rôle | Contact |
|--------|------|---------|
| **MASBAH Ahmed** | Ingestion, Indexation, ACL, Tests | ahmed.masbah@emsi.ma |
| **HANTI Farah** | Recherche hybride, API, Évaluation, Veille | farah.hanti@emsi.ma |

---

## ⚠️ Limitations Connues (L2)

1. **Génération VLM** : Non implémentée (prévue L3 avec Qwen2.5-VL)
2. **Reranker** : Non intégré (BGE-reranker prévu L3)
3. **Authentification réelle** : `user_id` paramètre API (JWT prévu L3)
4. **Contextualisation chunks** : Reportée (coût/complexité, à valider par ablation)
5. **OCR GPU** : Pas d'accélération CUDA pour PaddleOCR/EasyOCR en CPU-only

---

**MAINTiDOC L2** — *L'intelligence artificielle multimodale au service de la documentation et de la maintenance automobile.*