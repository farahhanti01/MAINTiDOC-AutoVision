# MAINTiDOC AutoVision

### Assistant documentaire multimodal et agentique pour la maintenance automobile

**MAINTiDOC AutoVision** est un projet universitaire d'intelligence artificielle générative multimodale visant à développer un assistant intelligent capable d'exploiter des manuels techniques automobiles, d'analyser des photographies et des voyants de tableau de bord, et de fournir des réponses contextualisées accompagnées de références documentaires vérifiables.

Le projet combine **Retrieval-Augmented Generation (RAG)**, modèles Vision-Language (VLM), orchestration agentique avec **LangGraph** et intégration d'outils externes via **Model Context Protocol (MCP)**.

> **Statut :** Projet en cours de structuration et de développement.
>
> **Important :** MAINTiDOC AutoVision est un outil d'assistance documentaire. Il ne constitue pas un système de diagnostic automobile garanti et ne remplace pas les recommandations du constructeur ni l'intervention d'un professionnel qualifié.

---

## 1. Objectifs du projet

L'objectif principal est de concevoir un système capable d'assister les utilisateurs dans la compréhension des informations techniques liées à la maintenance automobile.

Les objectifs spécifiques sont :

- Interroger des manuels automobiles en langage naturel.
- Analyser des photographies, voyants et éléments visuels.
- Rechercher des informations dans un corpus documentaire multimodal.
- Générer des réponses fondées sur des sources vérifiables.
- Identifier les situations nécessitant une clarification.
- Consulter des historiques fictifs de maintenance via MCP.
- Préparer des tickets de maintenance soumis à validation humaine.
- Améliorer la pertinence documentaire par fine-tuning d'un reranker.
- Évaluer la qualité, la sécurité et les performances du système.
- Déployer un prototype reproductible avec Docker Compose.

## 2. Périmètre automobile

Le projet se concentre sur l'exploitation de la documentation technique automobile.

**Périmètre envisagé :**
- Constructeurs : Volkswagen et Toyota, sous réserve de validation.
- Modèles et années : à définir selon les documents disponibles.
- Langue documentaire privilégiée : français.
- Sources : manuels officiels, documents PDF et données autorisées.

**Types de données :**
- Manuels d'utilisation et d'entretien.
- Documentation des voyants de tableau de bord.
- Photographies de voyants et de défauts.
- Figures, tableaux et schémas techniques.
- Historiques fictifs d'interventions.

Le cahier des charges prévoit un corpus cible de **30 à 50 documents autorisés** couvrant deux familles d'équipements.

## 3. Fonctionnalités prévues

### 3.1 Assistant documentaire intelligent

L'utilisateur pourra poser une question telle que :

*« Que signifie ce voyant orange sur le tableau de bord de mon véhicule ? »*

Le système recherchera les passages pertinents dans les manuels autorisés et produira une réponse accompagnée de références aux documents, pages et figures.

### 3.2 Analyse multimodale

L'assistant exploitera conjointement :

- Les questions textuelles.
- Les photographies fournies par l'utilisateur.
- Les passages documentaires.
- Les images et figures extraites des manuels.

Un modèle Vision-Language à poids ouverts sera utilisé pour analyser les informations visuelles.

### 3.3 Recherche documentaire multimodale

Le moteur RAG intégrera :

1. Extraction de texte, tableaux et images.
2. OCR pour les documents scannés.
3. Découpage en passages documentaires.
4. Génération d'embeddings textuels et visuels.
5. Indexation dans Qdrant.
6. Recherche textuelle et visuelle avec filtrage des accès.
7. Fusion des résultats par Reciprocal Rank Fusion.
8. Reranking des passages pertinents.
9. Génération et vérification des réponses sourcées.

### 3.4 Orchestration agentique

LangGraph permettra de coordonner les différentes étapes du traitement :

- Vérification des permissions.
- Analyse de la question et de l'image.
- Recherche documentaire.
- Consultation éventuelle de l'historique.
- Vérification des preuves.
- Génération d'une réponse ou d'une clarification.
- Préparation éventuelle d'un ticket.
- Attente de validation humaine avant toute création.

### 3.5 Intégration MCP

Un serveur MCP de démonstration exposera trois outils :

| Outil | Fonction |
|---|---|
| `get_equipment_history` | Consulter l'historique des interventions |
| `get_open_tickets` | Consulter les tickets ouverts |
| `create_ticket` | Créer un ticket après approbation explicite |

Les historiques et les tickets seront fictifs. Les autorisations seront vérifiées côté serveur.

### 3.6 Fine-tuning ciblé

Le projet prévoit l'adaptation d'un petit reranker multilingue, sans fine-tuning du VLM dans le périmètre initial.

Trois configurations seront comparées :

1. Recherche sans reranker.
2. Recherche avec reranker préentraîné.
3. Recherche avec reranker adapté.

Les expériences et métriques seront suivies avec MLflow.

---

## 4. Architecture technique

L'architecture proposée repose sur une séparation modulaire des responsabilités.

```mermaid
flowchart TD
    U["Utilisateur"] --> UI["Interface Streamlit"]
    UI --> API["API FastAPI"]
    API --> AUTH["Authentification et autorisation"]
    AUTH --> LG["Workflow LangGraph"]

    LG --> RAG["RAG multimodal"]
    LG --> VLM["Modèle Vision-Language"]
    LG --> MCP["Client MCP"]

    RAG --> Q["Qdrant"]
    RAG --> RR["Reranker multilingue"]

    MCP --> MS["Serveur MCP"]
    MS --> PG["PostgreSQL"]

    RAG --> OBJ["MinIO"]
    VLM --> CHECK["Vérification des preuves"]
    RR --> CHECK
    MS --> CHECK

    CHECK --> OUT["Réponse sourcée ou clarification"]
    CHECK --> APPROVAL["Validation humaine"]
    APPROVAL --> MS
```

Les contrôles d'accès s'appliquent également à la récupération et à l'affichage des documents. La création d'un ticket nécessite une approbation liée à l'utilisateur et au contenu exact.

### Technologies proposées

| Domaine | Technologies |
|---|---|
| Langage | Python |
| Backend | FastAPI, Pydantic |
| Frontend | Streamlit |
| Orchestration | LangChain, LangGraph |
| Modèle multimodal | Qwen2.5-VL-7B-Instruct |
| Inférence | Transformers, éventuellement vLLM |
| Base vectorielle | Qdrant |
| Embeddings textuels | BGE-M3 |
| Embeddings visuels | Encodeur multilingue compatible CLIP |
| Extraction PDF | PyMuPDF, OCR |
| Base de données | PostgreSQL |
| Stockage de fichiers | MinIO |
| Outils externes | MCP |
| Fine-tuning | Transformers |
| Suivi des expériences | MLflow |
| Déploiement | Docker, Docker Compose |
| CI/CD | GitHub Actions |

Ces technologies constituent la stack proposée. Les versions et compatibilités exactes seront validées pendant le développement.

---

## 5. Structure du dépôt

```text
MAINTiDOC-AutoVision/
├── .github/          # Workflows CI et modèles GitHub
├── backend/          # API FastAPI et services applicatifs
├── frontend/         # Interface Streamlit
├── ingestion/        # Extraction PDF, OCR et préparation
├── rag/              # Recherche hybride et reranking
├── vision/           # Analyse multimodale et VLM
├── agents/           # Workflows LangGraph
├── mcp_server/       # Historique et tickets de démonstration
├── training/         # Fine-tuning du reranker
├── evaluation/       # Évaluation et benchmarks
├── prompts/          # Prompts versionnés
├── data/             # Manifestes et échantillons autorisés
├── tests/            # Tests unitaires, intégration et sécurité
├── scripts/          # Scripts utilitaires
├── infra/            # Docker et monitoring
├── docs/             # Documentation technique
├── notebooks/        # Expérimentations
├── .gitignore
├── README.md
└── MAINTIDOC_PLAN.md
```

Les dossiers correspondent à l'architecture cible. Leur présence ne signifie pas que leurs fonctionnalités sont déjà implémentées.

Les PDF complets, datasets volumineux et poids de modèles ne seront pas systématiquement stockés dans GitHub. Leur stockage et leur distribution respecteront les licences applicables.

---

## 6. Installation et exécution

### Prérequis du prototype RAG

- Python 3.11 ou plus récent
- Accès Internet au premier lancement pour télécharger les poids OpenCLIP
- GPU facultatif ; l'exécution CPU est prise en charge, mais peut être lente
- Manuels PDF dont l'utilisation est autorisée

### Cloner le dépôt

```bash
git clone https://github.com/farahhanti01/MAINTiDOC-AutoVision.git
cd MAINTiDOC-AutoVision
```

**Remarque :** le dépôt étant privé, le clonage nécessite un accès GitHub autorisé.

### Installer les dépendances (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install pymupdf pillow torch open-clip-torch qdrant-client openai langchain-text-splitters
```

Pour l’OCR, installe aussi **Tesseract OCR** sur Windows et les données de langue `fra` et `eng`, puis vérifie que `tesseract.exe` est accessible dans `PATH`. PyMuPDF l’utilise pour reconnaître les pages scannées.

### Tests automatiques du contrôle d’accès

Après l’installation des dépendances, lance les tests avec :

```powershell
python -m unittest discover -s tests -v
```

Les tests vérifient l’accès autorisé, le refus d’un utilisateur non autorisé, le refus par défaut sans ACL, la normalisation des identifiants et le rejet d’une identité vide.

### Rechercher dans un ou plusieurs manuels

Place les PDF localement dans `data/samples/`, puis fournis tous les chemins avant les options :

```powershell
python rag/rag.py "data/samples/manuel1.pdf" "data/samples/manuel2.pdf" --inventaire data/inventaire.csv --utilisateur utilisateur1 --question "Que signifie ce voyant ?" --sources-seules --k 5
```

L’inventaire CSV (`data/inventaire.csv`) associe chaque PDF à ses métadonnées : la colonne `fichier` doit contenir son nom exact, les autres colonnes (par exemple `constructeur`, `modele`, `annee`, `langue`, `version`) sont recopiées dans les métadonnées de chaque passage et image. La colonne `utilisateurs_autorises` définit l’ACL par document; liste les identifiants séparés par `;` ou `,` (ex. `utilisateur1;utilisateur2`). Une ACL absente ou vide refuse l’accès à tous. Les fichiers JSON sont aussi acceptés (`--inventaire chemin/inventaire.json`), avec `utilisateurs_autorises` sous forme de liste. L’option `--utilisateur` est obligatoire; seuls les documents autorisant cet identifiant sont recherchés et renvoyés.

**Limite de sécurité :** dans le prototype CLI, `--utilisateur` est une identité déclarée par l’appelant, pas une authentification. Ne l’expose pas directement à des utilisateurs non fiables; dans l’API future, l’identifiant devra provenir de la session authentifiée côté serveur.

L’OCR est activé en mode `auto` : les pages qui contiennent moins de 40 caractères de texte extrait sont reconnues avec Tesseract. Utilise `--ocr always` pour OCRiser toutes les pages, ou `--ocr off` pour le désactiver. La langue par défaut est `fra+eng` (`--langue-ocr` pour la modifier). Le mode `auto` nécessite Tesseract et ses données de langue installés ; une configuration manquante produit un message d’erreur explicite.

Le mode `--sources-seules` effectue la recherche sans génération et affiche les passages avec leur PDF et leur page. Les vecteurs CLIP des passages texte et des images extraites sont stockés dans une collection Qdrant; BM25 parcourt aussi les pages textuelles et Reciprocal Rank Fusion (RRF) fusionne les rangs. La sortie expose `rang_clip`, `rang_bm25` et le score de fusion pour faciliter le diagnostic. Par défaut, le client Qdrant utilise son stockage local embarqué dans `.maintidoc_rag/`; réutilise les mêmes chemins pour réutiliser cet index. Pour utiliser un serveur Qdrant, passe `--qdrant-url http://localhost:6333` ou définis `QDRANT_URL`; si nécessaire, définis également `QDRANT_API_KEY` dans l’environnement. Une collection distincte est créée par corpus. Les changements de PDF ou d’inventaire créent un nouvel index afin d’éviter de réutiliser des métadonnées périmées. La première exécution après cette mise à jour réindexe les PDF dans Qdrant (les anciens index Chroma ne sont pas migrés automatiquement). Les fichiers PDF et index locaux sont exclus de Git.

Pour demander une réponse rédigée par l'API OpenAI, retire `--sources-seules` et définis `OPENAI_API_KEY` dans l'environnement. Cette option transmet les extraits et images sélectionnés à l'API et peut entraîner des frais.

**Limite actuelle :** ce prototype en ligne de commande n'est pas encore l'application complète prévue (API FastAPI, interface Streamlit, workflows agentiques et déploiement Docker restent à développer).

---

## 7. Plan de développement

Le projet est organisé en six sprints.

| Sprint | Objectif principal |
|---|---|
| Sprint 1 | Cadrage, architecture et corpus documentaire |
| Sprint 2 | Ingestion, OCR et recherche multimodale |
| Sprint 3 | VLM, génération sourcée, API et interface |
| Sprint 4 | LangGraph, MCP et approbation humaine |
| Sprint 5 | Fine-tuning, évaluation et sécurité |
| Sprint 6 | Docker, CI/CD, documentation et soutenance |

Le détail des responsabilités, tâches, dépendances, critères d'acceptation et checklists est disponible dans [MAINTIDOC_PLAN.md](MAINTIDOC_PLAN.md).

---

## 8. Évaluation et sécurité

Le cahier des charges prévoit environ **150 scénarios d'évaluation**, répartis entre :

- Questions documentaires textuelles.
- Questions nécessitant une image ou un schéma.
- Consultation MCP.
- Sources absentes ou contradictoires.
- Contrôle d'accès et validation humaine.
- Tentatives d'injection de prompt.

### Indicateurs

- Recall@5, nDCG@5 et MRR@10.
- Exactitude et fidélité des réponses.
- Validité des citations.
- Qualité de la gestion de l'incertitude.
- Pertinence des appels MCP.
- Résistance aux injections.
- Latences et consommation de ressources.

### Objectifs initiaux du cahier des charges

| Indicateur | Objectif proposé |
|---|---|
| Citations soutenant les affirmations | ≥ 90 % |
| Créations sans approbation dans les tests | 0 |
| Fuites entre groupes dans les tests | 0 |
| Latence p95 des demandes simples | < 30 secondes |

Ces valeurs sont des **objectifs à évaluer**, et non des performances déjà obtenues.

Les limites initiales prévues comprennent également trois appels MCP maximum, six appels au modèle maximum et 60 secondes de traitement automatique maximum par demande, hors attente humaine.

---

## 9. Démonstration prévue

La démonstration finale devra illustrer :

1. Une question accompagnée d'une photographie automobile.
2. Une réponse citant un manuel, une page et une figure.
3. Une consultation d'historique via MCP.
4. La préparation et l'approbation d'un ticket.
5. Une demande de clarification pour une image ambiguë.
6. Le refus d'un accès documentaire non autorisé.
7. Le blocage d'une tentative d'injection.
8. La présentation des résultats d'évaluation et des limites.

---

## 10. Équipe

Projet réalisé par :

**Farah HANTI**  
**MASBAH Ahmed**

La répartition détaillée des responsabilités figure dans le plan de développement.

---

## 11. État du projet

**Phase actuelle :** structuration du dépôt, planification et cadrage technique.

Les modules fonctionnels, expériences et résultats seront documentés au fur et à mesure de leur réalisation et de leur validation.

Ce README sera mis à jour à chaque étape importante du développement.

---

## 12. Références

- Cahier des charges universitaire : *Projet intégrateur d'IA générative multimodale — MAINTiDOC*.
- [LangChain](https://python.langchain.com/)
- [LangGraph](https://github.com/langchain-ai/langgraph)
- [Qdrant](https://qdrant.tech/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [Streamlit](https://streamlit.io/)
- [MLflow](https://mlflow.org/)
- [Model Context Protocol](https://modelcontextprotocol.io/)

---

**MAINTiDOC AutoVision — L'intelligence artificielle multimodale au service de la documentation et de la maintenance automobile.**
