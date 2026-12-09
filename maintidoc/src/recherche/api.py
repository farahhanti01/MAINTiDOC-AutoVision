"""API FastAPI pour la recherche MAINTiDOC L2."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional
import base64
import tempfile
import os

from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.recherche.search import HybridSearcher, SearchResult, SearchStats
from src.ingestion.metadata import InventaireManager


# Configuration globale
SEARCHER: Optional[HybridSearcher] = None
INVENTAIRE_PATH: Optional[Path] = None


class SearchRequest(BaseModel):
    """Requête de recherche."""
    query: str = Field(default="", description="Question textuelle")
    user_id: str = Field(..., description="Identifiant utilisateur (requis pour ACL)")
    result_type: str = Field(default="all", pattern="^(texte|image|all)$", description="Type de résultats")
    limit: int = Field(default=5, ge=1, le=20, description="Nombre de résultats")
    image_base64: Optional[str] = Field(default=None, description="Image en base64 (optionnel)")


class SearchResponse(BaseModel):
    """Réponse de recherche."""
    results: list[dict]
    stats: dict
    query: str
    user_id: str


class HealthResponse(BaseModel):
    """Réponse health check."""
    status: str
    collections: dict
    models: dict


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Gestion du cycle de vie de l'application."""
    global SEARCHER, INVENTAIRE_PATH

    # Chargement au démarrage
    print("🚀 Démarrage API MAINTiDOC L2...")

    # Chemins par défaut (peuvent être surchargés par variables d'env)
    import os
    qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
    text_collection = os.getenv("TEXT_COLLECTION", "maintidoc_text")
    visual_collection = os.getenv("VISUAL_COLLECTION", "maintidoc_visual")
    inventaire_path = Path(os.getenv("INVENTAIRE_PATH", "corpus/inventaire.csv"))
    text_model = os.getenv("TEXT_MODEL", "BAAI/bge-m3")
    visual_model = os.getenv("VISUAL_MODEL", "ViT-B-32")
    visual_pretrained = os.getenv("VISUAL_PRETRAINED", "laion2b_s34b_b79k")

    INVENTAIRE_PATH = inventaire_path

    try:
        SEARCHER = HybridSearcher(
            text_model_name=text_model,
            visual_model_name=visual_model,
            visual_pretrained=visual_pretrained,
            qdrant_url=qdrant_url,
            text_collection=text_collection,
            visual_collection=visual_collection,
        )

        if inventaire_path.exists():
            SEARCHER.set_inventaire(inventaire_path)
            print(f"✅ Inventaire chargé: {inventaire_path}")
        else:
            print(f"⚠️  Inventaire non trouvé: {inventaire_path}")

        print("✅ API prête")
    except Exception as e:
        print(f"❌ Erreur initialisation: {e}")
        SEARCHER = None

    yield

    # Nettoyage à l'arrêt
    print("🛑 Arrêt API MAINTiDOC L2")


app = FastAPI(
    title="MAINTiDOC L2 - Recherche Multimodale",
    description="API de recherche hybride (texte + image) avec contrôle d'accès pour documentation automobile",
    version="0.2.0",
    lifespan=lifespan,
)

# CORS pour développement
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_searcher() -> HybridSearcher:
    """Dépendance pour récupérer le searcher initialisé."""
    if SEARCHER is None:
        raise HTTPException(status_code=503, detail="Service non initialisé")
    return SEARCHER


@app.get("/health", response_model=HealthResponse)
async def health_check(searcher: HybridSearcher = Depends(get_searcher)):
    """Vérification de santé de l'API."""
    collections_status = {}
    for coll_name in [searcher.text_collection, searcher.visual_collection]:
        try:
            info = searcher.qdrant.get_collection(coll_name)
            collections_status[coll_name] = {
                "exists": True,
                "points": info.points_count,
                "vectors": info.config.params.vectors.size if info.config.params.vectors else 0,
            }
        except Exception:
            collections_status[coll_name] = {"exists": False}

    return HealthResponse(
        status="healthy" if SEARCHER else "degraded",
        collections=collections_status,
        models={
            "text_model": searcher.text_model._model_name if hasattr(searcher.text_model, '_model_name') else "BAAI/bge-m3",
            "visual_model": f"{searcher.model_name}/{searcher.pretrained}",
            "device": searcher.device,
        },
    )


@app.post("/search", response_model=SearchResponse)
async def search_endpoint(request: SearchRequest, searcher: HybridSearcher = Depends(get_searcher)):
    """
    Recherche hybride texte + image avec ACL.

    - **query**: Question en langage naturel
    - **user_id**: Identifiant utilisateur (vérifié contre ACL des documents)
    - **result_type**: "texte", "image" ou "all"
    - **limit**: Nombre de résultats (1-20)
    - **image_base64**: Image encodée en base64 pour recherche par photo
    """
    # Décoder image si fournie
    image_path = None
    temp_file = None

    if request.image_base64:
        try:
            image_data = base64.b64decode(request.image_base64)
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
            temp_file.write(image_data)
            temp_file.close()
            image_path = Path(temp_file.name)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Image base64 invalide: {e}")

    try:
        # Recherche
        results, stats = searcher.search_hybrid(
            query=request.query,
            user_id=request.user_id,
            image_path=image_path,
            result_type=request.result_type,
            limit=request.limit,
        )

        # Convertir résultats en dict
        results_dict = []
        for r in results:
            results_dict.append({
                "reference": r.reference,
                "pdf": r.pdf,
                "page": r.page,
                "type": r.type,
                "document_id": r.document_id,
                "score": round(r.score, 6),
                "distance": round(r.distance, 6) if r.distance else None,
                "rang_clip": r.rang_clip,
                "rang_bm25": r.rang_bm25,
                "extrait": r.extrait,
                "image_path": r.image_path,
                "constructeur": r.constructeur,
                "modele": r.modele,
                "annee": r.annee,
                "equipement_id": r.equipement_id,
                "famille": r.famille,
                "groupes_acces": r.groupes_acces,
            })

        return SearchResponse(
            results=results_dict,
            stats={
                "total_candidates": stats.total_candidates,
                "results_returned": stats.results_returned,
                "duration_ms": round(stats.duration_ms, 1),
                "text_candidates": stats.text_candidates,
                "visual_candidates": stats.visual_candidates,
            },
            query=request.query,
            user_id=request.user_id,
        )

    finally:
        # Nettoyer fichier temporaire
        if temp_file and os.path.exists(temp_file.name):
            os.unlink(temp_file.name)


@app.post("/search/upload", response_model=SearchResponse)
async def search_upload(
    query: str = Form(default=""),
    user_id: str = Form(...),
    result_type: str = Form(default="all"),
    limit: int = Form(default=5),
    image: UploadFile = File(None),
    searcher: HybridSearcher = Depends(get_searcher),
):
    """
    Recherche avec upload de fichier image (multipart/form-data).
    Alternative à /search pour les clients qui préfèrent l'upload de fichier.
    """
    image_path = None
    temp_file = None

    if image:
        try:
            content = await image.read()
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=f".{image.filename.split('.')[-1]}")
            temp_file.write(content)
            temp_file.close()
            image_path = Path(temp_file.name)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Erreur lecture image: {e}")

    try:
        results, stats = searcher.search_hybrid(
            query=query,
            user_id=user_id,
            image_path=image_path,
            result_type=result_type,
            limit=limit,
        )

        results_dict = []
        for r in results:
            results_dict.append({
                "reference": r.reference,
                "pdf": r.pdf,
                "page": r.page,
                "type": r.type,
                "document_id": r.document_id,
                "score": round(r.score, 6),
                "distance": round(r.distance, 6) if r.distance else None,
                "rang_clip": r.rang_clip,
                "rang_bm25": r.rang_bm25,
                "extrait": r.extrait,
                "image_path": r.image_path,
                "constructeur": r.constructeur,
                "modele": r.modele,
                "annee": r.annee,
                "equipement_id": r.equipement_id,
                "famille": r.famille,
                "groupes_acces": r.groupes_acces,
            })

        return SearchResponse(
            results=results_dict,
            stats={
                "total_candidates": stats.total_candidates,
                "results_returned": stats.results_returned,
                "duration_ms": round(stats.duration_ms, 1),
                "text_candidates": stats.text_candidates,
                "visual_candidates": stats.visual_candidates,
            },
            query=query,
            user_id=user_id,
        )

    finally:
        if temp_file and os.path.exists(temp_file.name):
            os.unlink(temp_file.name)


@app.get("/documents/{document_id}/page/{page_number}")
async def get_document_page(
    document_id: str,
    page_number: int,
    user_id: str,
    searcher: HybridSearcher = Depends(get_searcher),
):
    """
    Récupère le contenu d'une page (texte + images) pour un utilisateur autorisé.
    Vérifie l'ACL avant de retourner le contenu.
    """
    # Vérifier ACL via une recherche factice
    acl_filter = searcher._build_acl_filter(user_id, "all")

    # Chercher un point de ce document/page pour vérifier l'accès
    points = searcher.qdrant.scroll(
        collection_name=searcher.text_collection,
        scroll_filter=searcher.models.Filter(must=[
            *acl_filter.must,
            searcher.models.FieldCondition(key="document_id", match=searcher.models.MatchValue(value=document_id)),
            searcher.models.FieldCondition(key="page", match=searcher.models.MatchValue(value=page_number)),
        ]),
        limit=1,
        with_payload=True,
        with_vectors=False,
    )

    if not points[0]:
        raise HTTPException(status_code=403, detail="Accès refusé à ce document/page")

    # Récupérer tout le contenu de la page
    text_points = searcher.qdrant.scroll(
        collection_name=searcher.text_collection,
        scroll_filter=searcher.models.Filter(must=[
            *acl_filter.must,
            searcher.models.FieldCondition(key="document_id", match=searcher.models.MatchValue(value=document_id)),
            searcher.models.FieldCondition(key="page", match=searcher.models.MatchValue(value=page_number)),
        ]),
        limit=100,
        with_payload=True,
        with_vectors=False,
    )

    image_points = searcher.qdrant.scroll(
        collection_name=searcher.visual_collection,
        scroll_filter=searcher.models.Filter(must=[
            *acl_filter.must,
            searcher.models.FieldCondition(key="document_id", match=searcher.models.MatchValue(value=document_id)),
            searcher.models.FieldCondition(key="page", match=searcher.models.MatchValue(value=page_number)),
        ]),
        limit=50,
        with_payload=True,
        with_vectors=False,
    )

    # Construire réponse
    texts = []
    for point in text_points[0]:
        p = point.payload
        texts.append({
            "chunk_id": p.get("chunk_id"),
            "text": p.get("document"),
            "type": p.get("type"),
            "chunk_index": p.get("chunk_index"),
        })

    images = []
    for point in image_points[0]:
        p = point.payload
        images.append({
            "image_id": p.get("chunk_id"),
            "page": p.get("page"),
            "width": p.get("image_width"),
            "height": p.get("image_height"),
            "format": p.get("image_format"),
        })

    return {
        "document_id": document_id,
        "page": page_number,
        "texts": texts,
        "images": images,
    }


@app.get("/documents/{document_id}/image/{image_id}")
async def get_document_image(
    document_id: str,
    image_id: str,
    user_id: str,
    searcher: HybridSearcher = Depends(get_searcher),
):
    """
    Récupère une image spécifique (vérification ACL).
    Retourne les métadonnées + chemin pour MinIO ou stockage local.
    """
    acl_filter = searcher._build_acl_filter(user_id, "image")

    points = searcher.qdrant.scroll(
        collection_name=searcher.visual_collection,
        scroll_filter=searcher.models.Filter(must=[
            *acl_filter.must,
            searcher.models.FieldCondition(key="document_id", match=searcher.models.MatchValue(value=document_id)),
            searcher.models.FieldCondition(key="chunk_id", match=searcher.models.MatchValue(value=image_id)),
        ]),
        limit=1,
        with_payload=True,
        with_vectors=False,
    )

    if not points[0]:
        raise HTTPException(status_code=403, detail="Accès refusé à cette image")

    payload = points[0][0].payload
    return {
        "image_id": payload.get("chunk_id"),
        "document_id": payload.get("document_id"),
        "page": payload.get("page"),
        "width": payload.get("image_width"),
        "height": payload.get("image_height"),
        "format": payload.get("image_format"),
        "path": f"{payload.get('document_id')}/{payload.get('chunk_id')}.{payload.get('image_format', 'png')}",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)