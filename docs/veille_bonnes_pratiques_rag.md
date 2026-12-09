# Veille technique — bonnes pratiques pour un système RAG

**Date de consultation des sources : 29 novembre 2026**

**Périmètre :** ingestion de documents, recherche hybride et multimodale, évaluation, sécurité et exploitation.

**Longueur visée :** 3 à 4 pages en mise en page A4 standard, bibliographie comprise.

## Synthèse

Un système RAG fiable ne se résume pas au choix d’un modèle d’embeddings. La qualité dépend de toute la chaîne : documents correctement préparés, unités de recherche cohérentes, récupération des bonnes preuves, classement utile, réponse fidèle et accès contrôlé. Les guides techniques et travaux de recherche convergent sur une démarche empirique : établir un jeu de questions annotées, mesurer chaque étape, puis modifier un seul paramètre à la fois. Les architectures hybrides combinant recherche lexicale et vectorielle sont un bon point de départ lorsque le corpus contient à la fois du langage naturel et des termes précis, comme des noms de voyants, des références ou des codes d’erreur.[1][2][4]

Pour un assistant fondé sur des manuels automobiles, préserver le lien entre extrait, document, page imprimée, section et figure est aussi important que retrouver un texte proche de la question. La recherche d’images et la recherche à partir d’une photo sont deux capacités distinctes : elles doivent être évaluées séparément. Enfin, un filtre ACL au moment de la recherche est indispensable, mais doit être associé à une identité authentifiée et à des tests couvrant tous les chemins de récupération.[2][7]

## 1. Ingestion : préserver le sens et la provenance

**Extraire avant de découper.** Il faut conserver le texte, les titres, les tableaux, les éléments OCR et les images utiles, plutôt que convertir un PDF en texte brut sans structure. Dans un manuel, le numéro de page, la rubrique, la légende et la figure adjacente peuvent être nécessaires pour interpréter correctement un passage. L’index devrait donc conserver au minimum le nom et la version du document, le numéro de page, la section, le type de contenu, la langue et la provenance de l’extraction. Microsoft décrit le découpage et la vectorisation comme des étapes de préparation du corpus, et recommande de sélectionner la stratégie d’indexation selon les contenus et les requêtes visés.[2]

**Découper selon la structure, puis mesurer.** Une page entière peut mélanger plusieurs sujets; un fragment trop court peut perdre une condition, une négation ou le contexte d’un tableau. Partir des titres et paragraphes, garder les tableaux cohérents, et ajouter un chevauchement modéré sont des choix raisonnables à tester. Il n’existe pas de taille universelle : comparer plusieurs tailles, chevauchements et méthodes sur le même ensemble de questions permet de vérifier le compromis entre contexte et précision. Il faut également éviter que des fragments quasi identiques dominent le top-k.

**Garder la provenance exploitable.** Chaque fragment et image indexés devraient pouvoir être remontés au PDF et à la page source sans ambiguïté. Pour un document technique, afficher la page imprimée lorsqu’elle diffère du rang de page PDF. Conserver un identifiant stable du document et un identifiant de fragment permet de mettre à jour ou supprimer proprement les vecteurs d’une version remplacée.

**Contextualiser seulement si l’évaluation le justifie.** Une technique publiée par Anthropic consiste à ajouter à chaque fragment une courte description de son contexte dans le document avant de l’indexer, pour enrichir les embeddings et les termes BM25. Dans ses expériences, cette contextualisation combinée à BM25 et à un reranker a réduit les échecs de récupération au top 20, mais ces chiffres sont propres aux corpus et configurations étudiés par l’éditeur. Il faut reproduire l’ablation sur le corpus visé avant d’ajouter cette étape, qui augmente le coût et la complexité d’indexation.[3]

## 2. Recherche : combiner sans supposer que la fusion suffit

La recherche lexicale est efficace pour les correspondances exactes, notamment les noms de témoins, acronymes, références et codes. La recherche vectorielle peut rapprocher des formulations différentes qui expriment la même intention. Une recherche hybride rassemble les deux classements. Qdrant présente RRF comme une fusion des rangs, adaptée à la combinaison de retrievers dont les scores ne sont pas directement comparables; la documentation recommande de comparer les variantes sur des requêtes avec jugements de pertinence et de régler les pondérations sur des données de validation, non sur le jeu final de test.[4]

**Démarche recommandée :**

- mesurer d’abord chaque retriever séparément : lexical, vectoriel dense, puis recherche d’image si elle est utilisée;
- fusionner ensuite les listes avec RRF, en maintenant identiques le corpus et les questions;
- récupérer assez de candidats en amont pour ne pas éliminer les bons passages avant le reranking;
- ajouter un reranker uniquement si une mesure démontre une amélioration qui vaut son coût et sa latence;
- analyser les erreurs par type : termes exacts, paraphrases, tableaux, OCR, figure ou pages voisines.

La fusion ne peut pas récupérer un document absent de toutes les listes candidates. Une hausse de la profondeur de recherche ou une meilleure préparation du contenu peut alors aider davantage que le réglage de la formule de fusion.[4]

Pour les recherches multimodales, distinguer au moins trois scénarios dans les tests : **question texte vers passages texte**, **question texte vers passages et images de documents**, et **photo fournie par l’utilisateur vers images/passages pertinents**. Le second scénario ne prouve pas que le système comprend une photo utilisateur. Les résultats doivent garder le type de preuve (texte ou image), la page et le document afin que le classement puisse être inspecté.

## 3. Évaluation : mesurer récupération et réponse

L’évaluation doit séparer la qualité du retriever de celle de la réponse générée. Un bon texte généré ne compense pas une preuve manquante; inversement, un passage correct peut être mal résumé. La littérature d’évaluation RAG distingue notamment la pertinence du contexte, la fidélité de la réponse au contexte et la pertinence de la réponse.[5][6]

Pour le **retrieval**, constituer des questions représentatives et annoter les pages ou passages pertinents. Sur une première série, Recall@5 mesure la proportion des éléments pertinents retrouvés dans les cinq premiers résultats; MRR@5 récompense le rang du premier résultat pertinent; nDCG@5 tient compte de l’ordre et peut représenter des degrés de pertinence. Rapporter la moyenne et conserver les résultats par question : un score agrégé seul masque les cas critiques. Inclure les questions où la bonne réponse n’est pas dans le corpus pour tester le comportement d’abstention.

Pour la **génération**, évaluer séparément : exactitude par rapport au manuel, fidélité à la preuve, qualité et validité des citations, réponse à la question, et abstention lorsque les preuves manquent ou se contredisent. ARES utilise des juges automatiques pour la pertinence du contexte, la fidélité et la pertinence de réponse, avec un petit ensemble d’annotations humaines pour calibrer l’évaluation; ses auteurs soulignent ainsi l’intérêt de vérifier les juges plutôt que de considérer leur score comme une vérité terrain.[5] Faire relire manuellement un échantillon, en particulier les erreurs à risque pour l’entretien automobile.

**Protocole de comparaison :** fixer le corpus, les annotations, le top-k et les paramètres; comparer une seule modification à la fois; réserver des questions à la validation et garder un jeu final non utilisé pour le réglage. Documenter la version des documents, du modèle, des paramètres de découpage, de l’OCR et de l’index. Rejouer les mêmes tests après toute modification du pipeline.

## 4. Sécurité, droits et robustesse

Un index vectoriel reste une copie de données documentaires. La recherche doit appliquer les autorisations à chaque requête, avant le retour des passages et avant leur transmission au modèle. OWASP identifie parmi les risques les permissions insuffisantes, la fuite de données par les embeddings et l’empoisonnement de documents; ses recommandations comprennent les contrôles d’accès fins, l’isolation des données, la validation des sources, l’audit des modifications et des journaux de récupération immuables.[7]

En pratique :

- obtenir l’identifiant utilisateur d’une session authentifiée côté serveur, et non d’un paramètre librement choisi par le client;
- appliquer l’ACL à tous les chemins : vecteurs, BM25, reranker, citations, caches et pièces jointes;
- refuser par défaut lorsque l’ACL est absente ou vide, et tester explicitement les accès autorisés et refusés;
- indexer uniquement des documents dont l’usage est autorisé; conserver source, version et date d’ingestion;
- contrôler les mises à jour et suppressions pour éviter qu’un ancien contenu reste récupérable;
- traiter le contenu documentaire comme une donnée, pas comme une instruction système : une page peut contenir du texte malveillant ou une injection indirecte;
- limiter et journaliser les extraits envoyés au modèle, sans enregistrer inutilement des données personnelles.

Un filtre Qdrant permet d’inclure des conditions de payload dans une requête, mais un filtre de base de données n’authentifie pas l’appelant. La sécurité dépend aussi du point d’entrée applicatif, de la construction fiable du filtre et des tests d’isolation.[4][7]

## 5. Priorités proposées pour le prototype MAINTiDOC

1. **Finaliser le jeu de 20 questions** : vérifier chaque page pertinente, compléter les cas négatifs et noter la justification des annotations.
2. **Comparer les bases de récupération** : texte seul contre texte + images de manuel avec les mêmes questions, mêmes documents et mêmes paramètres; publier les scores agrégés et par question.
3. **Ne pas confondre évaluation multimodale et photo** : ajouter une série distincte de requêtes avec photographie utilisateur, avec une vérité terrain adaptée. Préciser que `type=tous` mesure l’accès combiné aux contenus texte/image depuis une question textuelle si c’est le scénario exécuté.
4. **Examiner les erreurs** : vérifier les pages voisines, les doublons, les résultats issus de l’OCR et les figures; tester une variation de découpage et la contextualisation comme expériences séparées.
5. **Consolider la sécurité d’accès** : confirmer que l’identité est fournie par l’authentification dans la future API et étendre les tests aux chemins vectoriel et BM25, ainsi qu’aux citations et caches.
6. **Publier une fiche de reproductibilité** : corpus et empreinte, date, réglages OCR, découpage, encodeur, profondeur des candidats, méthode RRF, seuils, résultats et limites.

## Sources vérifiées

1. Lewis, P. et al. (2020). [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401). NeurIPS 2020. Article fondateur présentant l’association d’un retriever et d’un générateur.
2. Microsoft Learn. [RAG and Generative AI — Foundry IQ (Azure AI Search)](https://learn.microsoft.com/en-us/azure/search/retrieval-augmented-generation-overview). Page officielle, mise à jour en novembre 2026; recommandations liées à la préparation de contenu, la recherche hybride et la sécurité, dans le contexte Azure.
3. Anthropic (19 septembre 2024). [Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval). Article technique éditeur; résultats expérimentaux à interpréter comme propres aux corpus et essais publiés.
4. Qdrant Documentation. [Hybrid Queries](https://qdrant.tech/documentation/search/hybrid-queries/) et [Hybrid Search Tuning](https://qdrant.tech/documentation/search-tuning/hybrid-search/). Documentation produit consultée le 29 novembre 2026; fusion, recherche de candidats et réglage.
5. Saad-Falcon, J. et al. (2024). [ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems](https://aclanthology.org/2024.naacl-long.20/). NAACL 2024, pages 338–354, DOI: 10.18653/v1/2024.naacl-long.20.
6. Yu, H. et al. (2024). [Evaluation of Retrieval-Augmented Generation: A Survey](https://arxiv.org/abs/2405.07437). arXiv:2405.07437; synthèse des dimensions, jeux de données et limites d’évaluation RAG.
7. OWASP GenAI Security Project. [LLM08:2025 — Vector and Embedding Weaknesses](https://genai.owasp.org/llmrisk/llm082025-vector-and-embedding-weaknesses/). Risques et recommandations de sécurité concernant les magasins vectoriels et les pipelines RAG.
