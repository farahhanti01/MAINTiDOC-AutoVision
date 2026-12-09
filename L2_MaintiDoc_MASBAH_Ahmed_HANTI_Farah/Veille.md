# Veille technique — Bonnes pratiques pour un système RAG multimodal

**Projet :** MAINTiDOC L2 — Assistant documentaire multimodal pour la maintenance automobile  
**Équipe :** MASBAH Ahmed, HANTI Farah (EMSI 2026)  
**Date :** 29 novembre 2026  
**Périmètre :** Ingestion de documents, recherche hybride et multimodale, évaluation, sécurité et contrôle d'accès.

---

## Synthèse

Un système RAG fiable ne se résume pas au choix d'un modèle d'embeddings. La qualité dépend de toute la chaîne : documents correctement préparés, unités de recherche cohérentes, récupération des bonnes preuves, classement utile, réponse fidèle et accès contrôlé. Les guides techniques et travaux de recherche convergent sur une démarche empirique : établir un jeu de questions annotées, mesurer chaque étape, puis modifier un seul paramètre à la fois. Les architectures hybrides combinant recherche lexicale et vectorielle sont un bon point de départ lorsque le corpus contient à la fois du langage naturel et des termes précis (noms de voyants, références, codes d'erreur).

Pour un assistant fondé sur des manuels automobiles, préserver le lien entre extrait, document, page imprimée, section et figure est aussi important que retrouver un texte proche de la question. La recherche d'images et la recherche à partir d'une photo sont deux capacités distinctes : elles doivent être évaluées séparément. Enfin, un filtre ACL au moment de la recherche est indispensable, mais doit être associé à une identité authentifiée et à des tests couvrant tous les chemins de récupération.

---

## 1. Ingestion : préserver le sens et la provenance

### 1.1 Extraire avant de découper

Il faut conserver le texte, les titres, les tableaux, les éléments OCR et les images utiles, plutôt que convertir un PDF en texte brut sans structure. Dans un manuel, le numéro de page, la rubrique, la légende et la figure adjacente peuvent être nécessaires pour interpréter correctement un passage. L'index devrait donc conserver au minimum le nom et la version du document, le numéro de page, la section, le type de contenu, la langue et la provenance de l'extraction.

**Décision appliquée :** Module `src/ingestion/extract.py` avec PyMuPDF pour extraction structurée (texte, tableaux, images) + métadonnées complètes par élément.

### 1.2 Découper selon la structure, puis mesurer

Une page entière peut mélanger plusieurs sujets ; un fragment trop court peut perdre une condition, une négation ou le contexte d'un tableau. Partir des titres et paragraphes, garder les tableaux cohérents, et ajouter un chevauchement modéré sont des choix raisonnables à tester. Il n'existe pas de taille universelle : comparer plusieurs tailles, chevauchements et méthodes sur le même ensemble de questions permet de vérifier le compromis entre contexte et précision.

**Décision appliquée :** `DocumentChunker` dans `src/ingestion/chunk.py` avec séparateurs hiérarchiques (paragraphes > phrases > mots), taille 70 tokens CLIP (marge < 77), chevauchement 15 tokens. Tableaux convertis en Markdown comme chunks distincts.

### 1.3 Garder la provenance exploitable

Chaque fragment et image indexés devraient pouvoir être remontés au PDF et à la page source sans ambiguïté. Pour un document technique, afficher la page imprimée lorsqu'elle diffère du rang de page PDF. Conserver un identifiant stable du document et un identifiant de fragment permet de mettre à jour ou supprimer proprement les vecteurs d'une version remplacée.

**Décision appliquée :** Payload Qdrant avec `document_id`, `page`, `chunk_id`, `fichier`, `type` (texte/tableau/image). Images sauvées sur disque avec nom `document_id/page/image_id.ext`.

### 1.4 Contextualiser seulement si l'évaluation le justifie

Une technique publiée par Anthropic consiste à ajouter à chaque fragment une courte description de son contexte dans le document avant de l'indexer, pour enrichir les embeddings et les termes BM25. Dans ses expériences, cette contextualisation combinée à BM25 et à un reranker a réduit les échecs de récupération au top 20, mais ces chiffres sont propres aux corpus et configurations étudiés. Il faut reproduire l'ablation sur le corpus visé avant d'ajouter cette étape, qui augmente le coût et la complexité d'indexation.

**Décision reportée :** Contextualisation non implémentée en L2 (coût/complexité). À réévaluer en L3/L4 si métriques le justifient.

---

## 2. Recherche : combiner sans supposer que la fusion suffit

### 2.1 Recherche lexicale vs vectorielle

La recherche lexicale est efficace pour les correspondances exactes, notamment les noms de témoins, acronymes, références et codes. La recherche vectorielle peut rapprocher des formulations différentes qui expriment la même intention. Une recherche hybride rassemble les deux classements.

**Décision appliquée :** BGE-M3 pour texte dense + BM25 sur pages complètes + OpenCLIP ViT-B-32 pour visuel. Fusion RRF (k=60) avec poids différenciés (texte=1.0, visuel=1.5).

### 2.2 Fusion RRF et profondeur de candidats

Qdrant présente RRF comme une fusion des rangs, adaptée à la combinaison de retrievers dont les scores ne sont pas directement comparables ; la documentation recommande de comparer les variantes sur des requêtes avec jugements de pertinence et de régler les pondérations sur des données de validation. La fusion ne peut pas récupérer un document absent de toutes les listes candidates. Une hausse de la profondeur de recherche ou une meilleure préparation du contenu peut alors aider davantage que le réglage de la formule de fusion.

**Décision appliquée :** Récupération de `max(k*4, 50)` candidats par retriever avant fusion RRF. Paramètres configurables.

### 2.3 Recherche multimodale : distinguer les scénarios

Pour les recherches multimodales, distinguer au moins trois scénarios dans les tests :
1. **Question texte → passages texte** (classique)
2. **Question texte → passages texte + images de documents** (multimodal document)
3. **Photo utilisateur → images/passages pertinents** (visual query)

Le second scénario ne prouve pas que le système comprend une photo utilisateur. Les résultats doivent garder le type de preuve (texte ou image), la page et le document afin que le classement puisse être inspecté.

**Décision appliquée :** `HybridSearcher.search_hybrid()` gère les trois modes via paramètre `result_type` et `image_path`. Évaluation séparée dans `scripts/evaluer_recherche.py`.

---

## 3. Évaluation : mesurer récupération et réponse

### 3.1 Séparer retrieval et génération

L'évaluation doit séparer la qualité du retriever de celle de la réponse générée. Un bon texte généré ne compense pas une preuve manquante ; inversement, un passage correct peut être mal résumé. La littérature distingue notamment la pertinence du contexte, la fidélité de la réponse au contexte et la pertinence de la réponse.

**Décision appliquée :** L2 évalue uniquement le *retrieval* (Recall@5, MRR@10, nDCG@5). Génération VLM reportée à L3.

### 3.2 Protocole de comparaison rigoureux

Pour le **retrieval**, constituer des questions représentatives et annoter les pages ou passages pertinents. Sur une première série, Recall@5 mesure la proportion des éléments pertinents retrouvés dans les cinq premiers résultats ; MRR@10 récompense le rang du premier résultat pertinent ; nDCG@5 tient compte de l'ordre. Rapporter la moyenne et conserver les résultats par question : un score agrégé seul masque les cas critiques. Inclure les questions où la bonne réponse n'est pas dans le corpus pour tester le comportement d'abstention.

**Décision appliquée :** `eval/questions_test.csv` avec 30 questions (20 texte, 5 image, 3 ambiguës, 2 accès refusé). Métriques par question + agrégées. Analyse des 3 pires échecs.

### 3.3 Benchmark outils et modèles

Comparer les bases de récupération : texte seul contre texte + images fusionnés avec les mêmes questions, mêmes documents et mêmes paramètres ; publier les scores agrégés et par question. Benchmark d'au moins 2 outils OCR (Tesseract, EasyOCR, PaddleOCR) et 2 encodeurs visuels (ViT-B-32, ViT-B-16, ConvNeXt).

**Décision appliquée :** `src/ingestion/ocr.py` avec `OCRBenchmark` → `eval/benchmark_outils.csv`. `src/indexation/visuel.py` avec `benchmark_visual_models()`.

---

## 4. Sécurité, droits et robustesse

### 4.1 Contrôle d'accès au niveau requête (fail-closed)

Un index vectoriel reste une copie de données documentaires. La recherche doit appliquer les autorisations à chaque requête, avant le retour des passages et avant leur transmission au modèle. OWASP identifie parmi les risques les permissions insuffisantes, la fuite de données par les embeddings et l'empoisonnement de documents ; ses recommandations comprennent les contrôles d'accès fins, l'isolation des données, la validation des sources, l'audit des modifications et des journaux de récupération immuables.

**Décision appliquée :** `HybridSearcher._build_acl_filter()` construit un filtre Qdrant `MatchAny` sur `groupes_acces` appliqué **avant** la recherche (fail-closed). Tests dans `tests/test_acces.py` : 12 tests couvrant autorisé, refusé autre groupe, image directe, ACL vide, identifiant vide, casse, etc.

### 4.2 Bonnes pratiques opérationnelles

- Obtenir l'identifiant utilisateur d'une session authentifiée côté serveur, et non d'un paramètre librement choisi par le client.
- Appliquer l'ACL à tous les chemins : vecteurs, BM25, reranker, citations, caches et pièces jointes.
- Refuser par défaut lorsque l'ACL est absente ou vide, et tester explicitement les accès autorisés et refusés.
- Indexer uniquement des documents dont l'usage est autorisé ; conserver source, version et date d'ingestion.
- Contrôler les mises à jour et suppressions pour éviter qu'un ancien contenu reste récupérable.
- Traiter le contenu documentaire comme une donnée, pas comme une instruction système : une page peut contenir du texte malveillant ou une injection indirecte.
- Limiter et journaliser les extraits envoyés au modèle, sans enregistrer inutilement des données personnelles.

**Décision appliquée :** Architecture prête pour authentification serveur (API FastAPI avec `user_id` requis). ACL appliqué sur collections texte + visuel. Pas de reranker/citations en L2. Logs de recherche via stats.

---

## 5. Priorités pour le prototype MAINTiDOC L2

1. **Finaliser le jeu de 30 questions** : vérifier chaque page pertinente, compléter les cas négatifs et noter la justification des annotations.
2. **Comparer les bases de récupération** : texte seul contre texte + images fusionnés avec les mêmes questions, mêmes documents et mêmes paramètres ; publier les scores agrégés et par question.
3. **Ne pas confondre évaluation multimodale et photo** : ajouter une série distincte de requêtes avec photographie utilisateur, avec une vérité terrain adaptée.
4. **Examiner les erreurs** : vérifier les pages voisines, les doublons, les résultats issus de l'OCR et les figures ; tester une variation de découpage et la contextualisation comme expériences séparées.
5. **Consolider la sécurité d'accès** : confirmer que l'identité est fournie par l'authentification dans la future API et étendre les tests aux chemins vectoriel et BM25, ainsi qu'aux citations et caches.
6. **Publier une fiche de reproductibilité** : corpus et empreinte, date, réglages OCR, découpage, encodeur, profondeur des candidats, méthode RRF, seuils, résultats et limites.

---

## Tableau de synthèse : Pratiques et décisions

| # | Pratique / Recommandation | Source | Décision L2 | Justification / Code |
|---|---------------------------|--------|-------------|----------------------|
| 1 | Extraction structurée (texte, tableaux, images) | Microsoft Learn [S2] | **Appliquée** | `src/ingestion/extract.py` |
| 2 | Chunking par structure + chevauchement | Anthropic [S3], Qdrant [S4] | **Appliquée** | `src/ingestion/chunk.py` (70/15 tokens) |
| 3 | Provenance complète par chunk | Bonnes pratiques RAG | **Appliquée** | Payload Qdrant : doc_id, page, chunk_id, type |
| 4 | Contextualisation fragments | Anthropic [S3] | **Reportée** | Coût/complexité ; à valider par ablation L3 |
| 5 | Recherche hybride lexicale + vectorielle | Lewis et al. [S1], Qdrant [S4] | **Appliquée** | BGE-M3 + BM25 + CLIP + RRF |
| 6 | Fusion RRF (k=60) | Qdrant [S4] | **Appliquée** | `HybridSearcher._rrf_fusion()` |
| 7 | Profondeur candidats > k final | Qdrant [S4] | **Appliquée** | `max(k*4, 50)` candidats |
| 8 | Séparer évaluation retrieval/génération | ARES [S5], Survey [S6] | **Appliquée** | L2 = retrieval only |
| 9 | Recall@5, MRR@10, nDCG@5 | Standards IR | **Appliquée** | `scripts/evaluer_recherche.py` |
| 10 | Questions annotées + cas négatifs | ARES [S5] | **Appliquée** | `eval/questions_test.csv` (30 q) |
| 11 | Benchmark OCR (≥2 outils) | Cahier des charges L2 | **Appliquée** | Tesseract + EasyOCR + PaddleOCR |
| 12 | Benchmark encodeurs visuels (≥2) | Cahier des charges L2 | **Appliquée** | ViT-B-32, ViT-B-16, ConvNeXt |
| 13 | ACL au niveau requête Qdrant (fail-closed) | OWASP [S7] | **Appliquée** | `_build_acl_filter()` + tests |
| 14 | Identité authentifiée côté serveur | OWASP [S7] | **Préparée** | API FastAPI `user_id` requis |
| 15 | Tests ACL : autorisé, refusé, vide, casse | Cahier des charges L2 | **Appliquée** | `tests/test_acces.py` (12 tests) |
| 16 | Isolation données par groupes | OWASP [S7] | **Appliquée** | `groupes_acces` dans payload + filtre |
| 17 | Scénarios multimodaux distincts | Veille technique | **Appliquée** | `result_type` + `image_path` |
| 18 | Fiche reproductibilité | Bonnes pratiques | **Préparée** | README + configs versionnées |

---

## Sources vérifiées

| ID | Titre | Auteur/Organisation | Type | Date | URL | Thèmes | Consulté le | Vérifié par |
|----|-------|---------------------|------|------|-----|--------|-------------|-------------|
| S1 | Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks | Lewis et al. | Article fondateur (NeurIPS) | 2020 | https://arxiv.org/abs/2005.11401 | RAG fundamentals | 2026-11-29 | |
| S2 | RAG and Generative AI — Foundry IQ (Azure AI Search) | Microsoft Learn | Documentation officielle | Nov 2026 | https://learn.microsoft.com/en-us/azure/search/retrieval-augmented-generation-overview | Ingestion, hybrid search, security | 2026-11-29 | |
| S3 | Contextual Retrieval | Anthropic | Article technique éditeur | Sep 2024 | https://www.anthropic.com/news/contextual-retrieval | Contextualisation, BM25, reranker | 2026-11-29 | |
| S4 | Hybrid Queries & Hybrid Search Tuning | Qdrant Documentation | Documentation produit | 2026 | https://qdrant.tech/documentation/search/hybrid-queries/ | RRF, fusion, tuning | 2026-11-29 | |
| S5 | ARES: An Automated Evaluation Framework for RAG Systems | Saad-Falcon et al. | Article (NAACL 2024) | 2024 | https://aclanthology.org/2024.naacl-long.20/ | Evaluation, auto-judges, calibration | 2026-11-29 | |
| S6 | Evaluation of Retrieval-Augmented Generation: A Survey | Yu et al. | Survey (arXiv) | 2024 | https://arxiv.org/abs/2405.07437 | Métriques, datasets, limites | 2026-11-29 | |
| S7 | LLM08:2025 — Vector and Embedding Weaknesses | OWASP GenAI Security | Standard sécurité | 2025 | https://genai.owasp.org/llmrisk/llm082025-vector-and-embedding-weaknesses/ | ACL, isolation, audit, poisoning | 2026-11-29 | |

> **Note :** La colonne « Vérifié par » est laissée vide intentionnellement — chaque source doit être ouverte et lue par l'équipe avant validation finale.

---

## Fiches thématiques détaillées (4 questions chacune)

### Fiche 1 : Stratégies de chunking pour documents techniques

| Question | Réponse / Décision |
|----------|-------------------|
| Quelle granularité pour les passages ? | 70 tokens CLIP (marge < 77 max), chevauchement 15 tokens. Basé sur tokenizer OpenCLIP. |
| Comment traiter les tableaux ? | Conversion en Markdown structuré → chunk distinct type="tableau". Préserve lignes/colonnes. |
| Faut-il inclure le contexte de section ? | Reporté (contextualisation Anthropic). À tester en ablation L3 si Recall@5 < 0.85. |
| Comment gérer les pages mélangées ? | Splitter récursif avec séparateurs hiérarchiques (paragraphes > phrases > mots). |

### Fiche 2 : Recherche hybride et fusion RRF

| Question | Réponse / Décision |
|----------|-------------------|
| Pourquoi RRF plutôt que pondération scores ? | Scores CLIP (cosinus) et BM25 non comparables directement. RRF n'a pas d'hyperparamètre sensible. |
| Quelle profondeur de candidats ? | `max(k*4, 50)` pour laisser marge à la fusion. Configurable. |
| Poids texte vs visuel ? | Texte=1.0, Visuel=1.5 (légèrement favorisé pour images techniques). À valider sur métriques. |
| Comment dédupliquer résultats ? | Par (document_id, page, type) après fusion RRF. Garde meilleur score. |

### Fiche 3 : Évaluation retrieval : métriques et protocole

| Question | Réponse / Décision |
|----------|-------------------|
| Quelles métriques principales ? | Recall@5 (couverture), MRR@10 (rang 1er pertinent), nDCG@5 (ordre + degrés pertinence). |
| Combien de questions pour évaluation fiable ? | 20-30 questions annotées minimum (cahier L2). Répartition : texte, image, ambigu, accès refusé. |
| Comment traiter les cas "accès refusé" ? | Succès = 0 résultat retourné. Échec = fuite de document non autorisé. |
| Faut-il évaluer par type de question ? | Oui : séparer texte, image, ambigu. Scores agrégés masquent faiblesses par type. |

### Fiche 4 : Sécurité et contrôle d'accès RAG

| Question | Réponse / Décision |
|----------|-------------------|
| Où appliquer le filtre ACL ? | **Dans la requête Qdrant** (pre-filter), jamais en post-traitement. Fail-closed. |
| Comment gérer l'identité utilisateur ? | Fourni par authentification serveur (JWT/session), jamais paramètre client. API L2 exige `user_id`. |
| Que faire si document sans ACL ? | Refuser pour tous (fail-closed). Testé dans `tests/test_acces.py`. |
| Comment tester l'isolation ? | Tests automatisés : utilisateur A ne voit pas docs utilisateur B, images incluses. 12 tests pytest. |

---

## Prochaines étapes (L3/L4)

1. **Reranker** : Intégrer BGE-reranker-base ou fine-tuné pour améliorer nDCG@5.
2. **Génération VLM** : Qwen2.5-VL-7B-Instruct pour réponses sourcées avec citations.
3. **Contextualisation** : Tester ajout contexte section/titre aux chunks (ablation contrôlée).
4. **Authentification réelle** : Remplacer `user_id` paramètre par JWT validé côté API.
5. **Observabilité** : Logs structurés, métriques Prometheus, tracing distribué.
6. **Mise à jour incrémentale** : Pipeline de ré-indexation documents modifiés (SHA256 + version).