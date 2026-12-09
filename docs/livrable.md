# Contexte

Je réalise le **Livrable 2 « RAG multimodal : ingestion, recherche et contrôle d'accès »** du projet MaintiDoc (module IA générative multimodale, EMSI 2026). Le sujet complet est dans `docs/consignes_L2.pdf` (lis-le en premier et respecte-le à la lettre : noms de fichiers, structure du dépôt, grille d'évaluation).

MaintiDoc est un assistant documentaire multimodal pour la maintenance. Domaine du corpus : <climatisation Daikin SkyAir/VRV | automobile | autre>. Le corpus est dans `corpus/`, avec `inventaire.csv` (colonnes attendues : document_id, version, format, equipement_id, famille, groupes d'accès…). Nom d'équipe : <NOM_EQUIPE>.

La génération de réponse par le modèle vision-langage n'est PAS demandée (semaine 3), ni le reranking.

# Règles de travail

1. Commence par explorer le dépôt et le corpus, puis propose-moi un **plan en étapes** et attends ma validation avant de coder.
2. Avance **petit d'abord** : chaîne complète sur 5 documents, puis tout le corpus.
3. Un commit par étape, messages clairs en français. Tag final : `v0.2-L2`.
4. Aucun secret dans le dépôt : `.env.example` sans valeurs, `.env` dans `.gitignore`.
5. Versions figées dans `requirements.txt`.
6. Si le GPU est limité, utilise des modèles plus petits et dis-le dans le README.
7. Ne fabrique jamais de résultats : tous les chiffres (temps, mémoire, Recall@5, etc.) doivent venir de mesures réelles exécutées sur ma machine. Si tu ne peux pas mesurer, dis-le et laisse un champ à compléter.

# Structure du dépôt à produire

```
maintidoc/
├── README.md, .gitignore, .env.example, requirements.txt, docker-compose.yml
├── config/utilisateurs.yaml
├── src/{ingestion,indexation,recherche,acces}/
├── scripts/{ingest.py,evaluer_recherche.py}
├── tests/test_acces.py
├── eval/{questions_test.csv,benchmark_outils.csv}
├── docs/{diagrammes/,veille/veille_rag.md,veille/sources_veille.csv}
└── corpus/
```

# Étapes à réaliser

## 1. Infrastructure
- `docker-compose.yml` avec Qdrant (et PostgreSQL + MinIO si déjà prévus au livrable 1, sinon stockage local des images avec chemin documenté).
- Config via variables d'environnement.

## 2. Ingestion (src/ingestion, scripts/ingest.py)
- `python scripts/ingest.py --corpus corpus/` relance tout, de façon idempotente.
- PyMuPDF : texte, tableaux, images de chaque PDF.
- OCR local pour les documents `format = pdf_scanne` : **benchmark d'au moins 2 outils** (ex. Tesseract, EasyOCR, PaddleOCR) sur les scannés du corpus.
- Découpage en éléments (passages, tableaux, figures/schémas, pages entières si utile), selon la structure du document ; taille des passages justifiée par écrit.
- Métadonnées par élément : document_id, version, page, element_id, type_element, equipement_id, famille, groupes_acces (repris de inventaire.csv).
- Chaque figure sauvegardée comme image avec lien vers sa page d'origine.

## 3. Indexation (src/indexation)
- Index texte : BGE-M3 (passages, tableaux, OCR) dans Qdrant.
- Index visuel : encodeur multilingue compatible CLIP pour figures/schémas/photos, requêtes en français. **Benchmark d'au moins 2 modèles.**
- Métadonnées en payload Qdrant pour le filtrage.
- Mesurer et consigner le temps d'indexation et les versions des modèles (pour le README).

## 4. Recherche (src/recherche)
- Fonction `search(question, photo=None, user)` + endpoint FastAPI `POST /search`.
- Recherche texte + recherche visuelle, recherche par photo si fournie, fusion RRF, **5 meilleurs résultats** avec document, page, type d'élément, extrait ou miniature, score.
- Page de test Streamlit.

## 5. Contrôle d'accès (src/acces)
- ≥ 2 utilisateurs fictifs dans des groupes différents (`config/utilisateurs.yaml`).
- Filtre par groupe **appliqué dans la requête Qdrant (avant la recherche)**, jamais après.
- Endpoints d'ouverture de page/image qui refusent (403) sans accès.
- `tests/test_acces.py` : ≥ 3 tests pytest (dont une question ciblant directement un document d'un autre groupe, et l'accès direct à une image interdite). `pytest tests/` doit passer.

## 6. Évaluation (scripts/evaluer_recherche.py)
- `eval/questions_test.csv` : 20 questions au format
  `question_id,question,photo,utilisateur,elements_attendus,type_question`
  dont ≥ 5 avec photo, ≥ 3 ambiguës/contradictoires, ≥ 1 cas « accès refusé ». Propose un brouillon basé sur mon corpus réel ; je le validerai.
- Comparer : texte seul vs texte + images fusionnés (élément attendu dans le top 5 ?).
- **Bonus** : calculer Recall@5 et MRR@10 pour les deux configurations.
- Sortie : `resultats_evaluation.csv`. Aide-moi à analyser 3 échecs (question, résultat, cause probable, piste).

## 7. Veille (docs/veille)
- Squelette de `veille_rag.md` (3 à 4 pages) : méthode, ≥ 4 fiches thématiques (4 questions chacune), tableau de synthèse ≥ 6 pratiques avec décision (appliquée / reportée / écartée), sources numérotées [S1]…
- `sources_veille.csv` au format : source_id,titre,auteur_ou_organisation,type,date_publication,url,themes,consulte_le,verifie_par
- IMPORTANT : tu ne dois proposer que des sources dont tu as pu vérifier l'URL. Marque `verifie_par` comme vide : c'est moi qui ouvre et lis chaque source avant de la valider. Les décisions « appliquées » doivent correspondre à du code réel.

## 8. README et livraison
- README : installation, commandes d'ingestion / recherche / évaluation, modèles utilisés (version, temps d'indexation), note sur les ressources.
- Prépare le dossier de dépôt `L2_MaintiDoc_<NOM_EQUIPE>/` avec les noms exacts du sujet (Rapport.pdf, Veille.pdf, LienGitHub.txt, README.md, `_Resultats/` avec questions_test.csv, resultats_evaluation.csv, inventaire.csv à jour, sources_veille.csv, benchmark_outils.csv, captures/).
- Génère un squelette du rapport (sections 2.7) à compléter, et une checklist finale de vérification (clone neuf, pytest, aucun secret, tag).

# Premier pas

Lis les consignes et explore le dépôt, puis donne-moi : (1) l'état actuel vs la structure attendue, (2) le plan détaillé, (3) les questions dont tu as besoin (matériel/GPU, corpus, outils déjà choisis au livrable 1). N'écris pas de code avant ma validation.