"""Module de recherche hybride (texte + visuel) avec fusion RRF et contrôle d'accès."""

import time
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field
from uuid import uuid5, NAMESPACE_URL

import torch
import open_clip
import yaml
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models

from src.ingestion.metadata import DocumentMetadata, InventaireManager


@dataclass
class SearchResult:
    """Résultat de recherche unifié."""
    pdf: str
    page: int
    type: str  # "texte", "tableau", "image"
    document_id: str
    score: float
    distance: Optional[float] = None
    rang_clip: Optional[int] = None
    rang_bm25: Optional[int] = None
    extrait: Optional[str] = None
    image_path: Optional[str] = None
    reference: str = ""
    # Métadonnées additionnelles
    constructeur: str = ""
    modele: str = ""
    annee: str = ""
    equipement_id: str = ""
    famille: str = ""
    groupes_acces: list[str] = field(default_factory=list)


@dataclass
class SearchStats:
    """Statistiques de recherche."""
    query: str
    user: str
    total_candidates: int
    results_returned: int
    duration_ms: float
    text_candidates: int = 0
    visual_candidates: int = 0


class HybridSearcher:
    """
    Recherche hybride texte + image avec :
    - Encodage BGE-M3 pour texte
    - Encodage OpenCLIP pour images
    - BM25 sur texte complet des pages
    - Fusion RRF (Reciprocal Rank Fusion)
    - Filtrage ACL au niveau Qdrant (fail-closed)
    """

    def __init__(
        self,
        # Modèles
        text_model_name: str = "BAAI/bge-m3",
        visual_model_name: str = "ViT-B-32",
        visual_pretrained: str = "laion2b_s34b_b79k",
        # Qdrant
        qdrant_url: str = "http://localhost:6333",
        qdrant_api_key: Optional[str] = None,
        qdrant_client: Optional[QdrantClient] = None,
        text_collection: str = "maintidoc_text",
        visual_collection: str = "maintidoc_visual",
        access_config_path: Optional[Path] = None,
        user_groups: Optional[dict[str, list[str]]] = None,
        # BM25
        bm25_index_path: Optional[Path] = None,
        # Device
        device: Optional[str] = None,
    ):
        # Device
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        print(f"🔧 Initialisation HybridSearcher sur {self.device}")

        # Modèle textuel (BGE-M3)
        print(f"   📝 Chargement {text_model_name}...")
        self.text_model = SentenceTransformer(text_model_name, device=self.device)
        self.text_dim = self.text_model.get_sentence_embedding_dimension()

        # Modèle visuel (OpenCLIP)
        print(f"   🖼️  Chargement {visual_model_name}/{visual_pretrained}...")
        self.clip_model, _, self.clip_preprocess = open_clip.create_model_and_transforms(
            visual_model_name, pretrained=visual_pretrained, device=self.device
        )
        self.clip_model.eval()
        self.clip_tokenizer = open_clip.get_tokenizer(visual_model_name)
        self.visual_dim = self.clip_model.visual.output_dim

        # Qdrant : le mode local utilise `path`, pas une URL `file:`.
        if qdrant_client is not None:
            self.qdrant = qdrant_client
        elif qdrant_url.startswith("file:"):
            self.qdrant = QdrantClient(path=qdrant_url[5:])
        else:
            self.qdrant = QdrantClient(
                url=qdrant_url,
                api_key=qdrant_api_key,
                https=qdrant_url.startswith("https://"),
            )
        self.models = models
        self.text_collection = text_collection
        self.visual_collection = visual_collection

        # Vérifier collections
        for coll in [text_collection, visual_collection]:
            if not self.qdrant.collection_exists(coll):
                print(f"   ⚠️  Collection manquante: {coll}")

        # Résoudre les groupes de l'utilisateur avant de construire le filtre ACL.
        self.user_groups = {
            str(user).strip().casefold(): [str(group).strip().casefold() for group in groups]
            for user, groups in (user_groups or {}).items()
        }
        config_path = access_config_path or Path(__file__).resolve().parents[2] / "config" / "utilisateurs.yaml"
        if user_groups is None and config_path.exists():
            config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
            self.user_groups = {
                str(entry["id"]).strip().casefold(): [str(group).strip().casefold() for group in entry.get("groupes", [])]
                for entry in config.get("utilisateurs", [])
                if entry.get("actif", True) and entry.get("id")
            }

        # BM25 index (optionnel - charger depuis fichier)
        self.bm25_index = None
        self.bm25_pages = {}  # page_key -> (page_text, metadata)
        if bm25_index_path and bm25_index_path.exists():
            self._load_bm25_index(bm25_index_path)

        # Inventaire pour métadonnées
        self.inventaire_manager = None

    def set_inventaire(self, inventaire_path: Path):
        """Définit l'inventaire pour enrichir les résultats."""
        self.inventaire_manager = InventaireManager(inventaire_path)
        self.inventaire_manager.load()

    def _build_acl_filter(self, user_id: str, result_type: str = "all") -> models.Filter:
        """
        Construit le filtre ACL Qdrant (fail-closed).
        Le filtre est appliqué AVANT la recherche dans Qdrant.
        """
        if not user_id or not user_id.strip():
            raise ValueError("Identifiant utilisateur requis pour la recherche (fail-closed)")

        user_id = user_id.strip().casefold()
        groupes = self.user_groups.get(user_id, [])

        # Condition: un groupe de l'utilisateur doit être dans groupes_acces.
        conditions = [
            self.models.FieldCondition(
                key="groupes_acces",
                match=self.models.MatchAny(any=groupes),
            )
        ]

        # Filtrer par type si demandé
        if result_type != "all":
            conditions.append(
                self.models.FieldCondition(
                    key="type",
                    match=self.models.MatchValue(value=result_type),
                )
            )

        return self.models.Filter(must=conditions)

    def _encode_text(self, text: str) -> list[float]:
        """Encode un texte avec BGE-M3."""
        embedding = self.text_model.encode(
            [text],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embedding[0].tolist()

    def _encode_image(self, image_path: Path) -> list[float]:
        """Encode une image avec OpenCLIP."""
        from PIL import Image
        with Image.open(image_path) as img:
            tensor = self.clip_preprocess(img.convert("RGB")).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            features = self.clip_model.encode_image(tensor)
            features = torch.nn.functional.normalize(features, dim=-1)

        return features[0].cpu().tolist()

    def _encode_text_clip(self, text: str) -> list[float]:
        """Encode un texte avec CLIP (pour recherche text->image)."""
        tokens = self.clip_tokenizer([text]).to(self.device)
        with torch.inference_mode():
            features = self.clip_model.encode_text(tokens)
            features = torch.nn.functional.normalize(features, dim=-1)
        return features[0].cpu().tolist()

    def _rrf_fusion(
        self,
        results_lists: list[list[SearchResult]],
        k: int = 60,
        weights: list[float] = None
    ) -> list[SearchResult]:
        """
        Fusion Reciprocal Rank Fusion (RRF) de plusieurs listes de résultats.

        Args:
            results_lists: Liste de listes de SearchResult (déjà triées par score)
            k: Constante RRF (défaut 60)
            weights: Poids par liste (défaut 1.0 pour toutes)

        Returns:
            Liste fusionnée triée par score RRF
        """
        if weights is None:
            weights = [1.0] * len(results_lists)

        # Accumuler scores RRF par chunk_id
        rrf_scores = {}
        result_map = {}  # chunk_id -> SearchResult (le meilleur)

        for list_idx, (results, weight) in enumerate(zip(results_lists, weights)):
            for rank, result in enumerate(results, 1):
                chunk_id = f"{result.document_id}-p{result.page}-{result.type}"
                rrf_score = weight / (k + rank)

                if chunk_id in rrf_scores:
                    rrf_scores[chunk_id] += rrf_score
                    # Garder le résultat avec le meilleur rang original
                    if rank < (result_map[chunk_id].rang_clip or 999):
                        result_map[chunk_id] = result
                else:
                    rrf_scores[chunk_id] = rrf_score
                    result_map[chunk_id] = result

        # Trier par score RRF décroissant
        fused = sorted(
            result_map.values(),
            key=lambda r: rrf_scores.get(f"{r.document_id}-p{r.page}-{r.type}", 0),
            reverse=True
        )

        # Mettre à jour les scores
        for result in fused:
            chunk_id = f"{result.document_id}-p{result.page}-{result.type}"
            result.score = rrf_scores[chunk_id]

        return fused

    def search_text(
        self,
        query: str,
        user_id: str,
        limit: int = 20,
        result_type: str = "all"  # "texte", "tableau", "all"
    ) -> list[SearchResult]:
        """Recherche textuelle pure (BGE-M3 + BM25)."""
        start = time.perf_counter()

        # Filtre ACL
        acl_filter = self._build_acl_filter(user_id, result_type)

        # 1. Recherche vectorielle BGE-M3
        query_vector = self._encode_text(query)

        # Nombre de candidats = max(limit * 4, 50) pour avoir de la marge pour RRF
        candidates_limit = max(limit * 4, 50)

        vector_results = self.qdrant.query_points(
            collection_name=self.text_collection,
            query=query_vector,
            query_filter=acl_filter,
            limit=candidates_limit,
            with_payload=True,
            with_vectors=False,
        ).points

        # Convertir en SearchResult
        results = []
        for rank, point in enumerate(vector_results, 1):
            payload = point.payload
            result = SearchResult(
                pdf=payload.get("fichier", ""),
                page=payload.get("page", 0),
                type=payload.get("type", "texte"),
                document_id=payload.get("document_id", ""),
                score=point.score,
                distance=1.0 - point.score,
                rang_clip=rank,
                constructeur=payload.get("constructeur", ""),
                modele=payload.get("modele", ""),
                annee=payload.get("annee", ""),
                equipement_id=payload.get("equipement_id", ""),
                famille=payload.get("famille", ""),
                groupes_acces=payload.get("groupes_acces", []),
            )
            results.append(result)

        # 2. BM25 si index disponible
        if self.bm25_index and query.strip() and result_type != "image":
            bm25_results = self._search_bm25(query, user_id, candidates_limit)
            # Fusionner avec résultats vectoriels (déduplication par page+type)
            results = self._merge_text_results(results, bm25_results)

        duration = (time.perf_counter() - start) * 1000
        return results[:limit]

    def _search_bm25(self, query: str, user_id: str, limit: int) -> list[SearchResult]:
        """Recherche BM25 sur texte complet des pages."""
        if not self.bm25_index:
            return []

        # Filtrer pages autorisées
        allowed_pages = set()
        groupes = set(self.user_groups.get(user_id.strip().casefold(), []))
        for page_key, (_, meta) in self.bm25_pages.items():
            if meta and groupes.intersection(g.casefold() for g in meta.get("groupes_acces", [])):
                allowed_pages.add(page_key)

        # Recherche BM25
        page_scores = self.bm25_index.search(query, limit, allowed_pages)

        results = []
        for rank, (page_key, score) in enumerate(page_scores, 1):
            if page_key in self.bm25_pages:
                page_text, meta = self.bm25_pages[page_key]
                result = SearchResult(
                    pdf=meta.get("fichier", ""),
                    page=meta.get("page", 0),
                    type="texte",
                    document_id=meta.get("document_id", ""),
                    score=score,
                    rang_bm25=rank,
                    extrait=page_text[:500],
                    constructeur=meta.get("constructeur", ""),
                    modele=meta.get("modele", ""),
                    annee=meta.get("annee", ""),
                    equipement_id=meta.get("equipement_id", ""),
                    famille=meta.get("famille", ""),
                    groupes_acces=meta.get("groupes_acces", []),
                )
                results.append(result)

        return results

    def _merge_text_results(self, vector_results: list, bm25_results: list) -> list:
        """Fusionne résultats vectoriels et BM25 (déduplication par page+type)."""
        seen = set()
        merged = []

        # Priorité aux résultats vectoriels (meilleure sémantique)
        for r in vector_results:
            key = (r.document_id, r.page, r.type)
            if key not in seen:
                seen.add(key)
                merged.append(r)

        # Ajouter BM25 seulement si nouvelle page
        for r in bm25_results:
            key = (r.document_id, r.page, r.type)
            if key not in seen:
                seen.add(key)
                merged.append(r)

        return merged

    def search_visual(
        self,
        query: str,
        user_id: str,
        limit: int = 20,
        image_path: Optional[Path] = None
    ) -> list[SearchResult]:
        """Recherche visuelle (texte->image ou image->image)."""
        start = time.perf_counter()

        # Filtre ACL (type=image)
        acl_filter = self._build_acl_filter(user_id, "image")

        # Encoder la requête
        if image_path and image_path.exists():
            query_vector = self._encode_image(image_path)
        else:
            query_vector = self._encode_text_clip(query)

        candidates_limit = max(limit * 4, 50)

        results = self.qdrant.query_points(
            collection_name=self.visual_collection,
            query=query_vector,
            query_filter=acl_filter,
            limit=candidates_limit,
            with_payload=True,
            with_vectors=False,
        ).points

        search_results = []
        for rank, point in enumerate(results, 1):
            payload = point.payload
            result = SearchResult(
                pdf=payload.get("fichier", ""),
                page=payload.get("page", 0),
                type="image",
                document_id=payload.get("document_id", ""),
                score=point.score,
                distance=1.0 - point.score,
                rang_clip=rank,
                image_path=f"{payload.get('document_id', '')}/{payload.get('chunk_id', '')}.{payload.get('image_format', 'png')}",
                constructeur=payload.get("constructeur", ""),
                modele=payload.get("modele", ""),
                annee=payload.get("annee", ""),
                equipement_id=payload.get("equipement_id", ""),
                famille=payload.get("famille", ""),
                groupes_acces=payload.get("groupes_acces", []),
            )
            search_results.append(result)

        duration = (time.perf_counter() - start) * 1000
        return search_results[:limit]

    def search_hybrid(
        self,
        query: str = "",
        user_id: str = "",
        image_path: Optional[Path] = None,
        result_type: str = "all",  # "texte", "image", "all"
        limit: int = 5,
    ) -> tuple[list[SearchResult], SearchStats]:
        """
        Recherche hybride complète avec fusion RRF.

        Args:
            query: Question textuelle
            user_id: Identifiant utilisateur (requis pour ACL)
            image_path: Chemin image pour recherche par photo
            result_type: Type de résultats demandés
            limit: Nombre de résultats finaux

        Returns:
            (resultats_fusionnés, stats)
        """
        start = time.perf_counter()

        if not user_id or not user_id.strip():
            raise ValueError("Identifiant utilisateur requis (fail-closed)")

        if not query.strip() and image_path is None:
            raise ValueError("Fournissez une question ou une image")

        # Listes de candidats pour RRF
        candidate_lists = []
        weights = []

        # 1. Recherche textuelle (BGE-M3 + BM25)
        if query.strip() and result_type != "image":
            text_results = self.search_text(query, user_id, limit=50, result_type=result_type)
            candidate_lists.append(text_results)
            weights.append(1.0)  # Poids standard

        # 2. Recherche visuelle (CLIP)
        if result_type != "texte":
            visual_results = self.search_visual(query, user_id, limit=50, image_path=image_path)
            candidate_lists.append(visual_results)
            weights.append(1.5)  # Légèrement plus de poids pour le visuel

        # Fusion RRF
        if candidate_lists:
            fused = self._rrf_fusion(candidate_lists, k=60, weights=weights)
        else:
            fused = []

        # Déduplication finale par (pdf, page, type) et limiter
        final_results = []
        seen_pages = set()

        for result in fused:
            key = (result.pdf, result.page, result.type)
            if key not in seen_pages:
                seen_pages.add(key)
                final_results.append(result)
                if len(final_results) >= limit:
                    break

        # Assigner références S1, S2...
        for i, result in enumerate(final_results, 1):
            result.reference = f"S{i}"

        duration = (time.perf_counter() - start) * 1000

        stats = SearchStats(
            query=query,
            user=user_id,
            total_candidates=sum(len(l) for l in candidate_lists),
            results_returned=len(final_results),
            duration_ms=duration,
            text_candidates=len(candidate_lists[0]) if candidate_lists else 0,
            visual_candidates=len(candidate_lists[1]) if len(candidate_lists) > 1 else 0,
        )

        return final_results, stats


def main():
    """Test CLI."""
    import argparse
    import sys

    ROOT = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(ROOT))

    parser = argparse.ArgumentParser(description="Recherche hybride MAINTiDOC")
    parser.add_argument("--query", default="")
    parser.add_argument("--user", required=True)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--type", choices=["texte", "image", "all"], default="all")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--qdrant-url", default="http://localhost:6333")
    parser.add_argument("--text-collection", default="maintidoc_text")
    parser.add_argument("--visual-collection", default="maintidoc_visual")
    parser.add_argument("--inventaire", type=Path)

    args = parser.parse_args()

    searcher = HybridSearcher(
        qdrant_url=args.qdrant_url,
        text_collection=args.text_collection,
        visual_collection=args.visual_collection,
    )

    if args.inventaire:
        searcher.set_inventaire(args.inventaire)

    results, stats = searcher.search_hybrid(
        query=args.query,
        user_id=args.user,
        image_path=args.image,
        result_type=args.type,
        limit=args.limit,
    )

    print(f"\n🔍 Résultats pour: {args.query or 'image'}")
    print(f"⏱️  {stats.duration_ms:.1f}ms | {stats.total_candidates} candidats -> {stats.results_returned} résultats")

    for r in results:
        print(f"\n  {r.reference} | {r.pdf} p.{r.page} [{r.type}] score={r.score:.4f}")
        if r.extrait:
            print(f"     {r.extrait[:150]}...")


if __name__ == "__main__":
    main()