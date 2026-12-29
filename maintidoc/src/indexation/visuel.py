"""Indexation visuelle avec encodeur CLIP-compatible dans Qdrant."""

import time
from pathlib import Path
from typing import Optional
from dataclasses import dataclass
from uuid import uuid5, NAMESPACE_URL
from PIL import Image

import torch
import open_clip
from qdrant_client import QdrantClient, models

from src.ingestion.metadata import DocumentMetadata, InventaireManager
from src.ingestion.extract import extract_images_to_files


@dataclass
class VisualIndexStats:
    """Statistiques d'indexation visuelle."""
    documents_indexed: int = 0
    images_indexed: int = 0
    duration_seconds: float = 0.0
    model_name: str = ""
    pretrained: str = ""
    embedding_dim: int = 0


class VisualIndexer:
    """Indexeur visuel avec OpenCLIP (compatible CLIP)."""

    # Modèles recommandés pour recherche multilingue français
    RECOMMENDED_MODELS = {
        "ViT-B-32": "laion2b_s34b_b79k",        # Standard, bon équilibre
        "ViT-B-16": "laion2b_s34b_b88k",        # Meilleure qualité, plus lent
        "ViT-L-14": "laion2b_s32b_b82k",        # Haute qualité, lourd
        "ViT-H-14": "laion2b_s32b_b79k",        # Très haute qualité, très lourd
        "convnext_base": "laion2b_s13b_b82k",   # CNN-based, rapide
        "convnext_large_d": "laion2b_s29b_b131k_ft_soup",  # Meilleur CNN
    }

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        qdrant_url: str = "http://localhost:6333",
        qdrant_api_key: Optional[str] = None,
        collection_name: str = "maintidoc_visual",
        batch_size: int = 16,
        device: Optional[str] = None,
    ):
        """
        Args:
            model_name: Architecture OpenCLIP (ViT-B-32, ViT-L-14, convnext_base, etc.)
            pretrained: Poids préentraînés (laion2b_s34b_b79k, etc.)
            qdrant_url: URL Qdrant
            qdrant_api_key: Clé API optionnelle
            collection_name: Nom collection Qdrant
            batch_size: Batch size pour encodage
            device: "cuda", "cpu" ou None (auto)
        """
        self.model_name = model_name
        self.pretrained = pretrained
        self.collection_name = collection_name
        self.batch_size = batch_size

        # Device
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        print(f"🔧 Chargement modèle visuel: {model_name}/{pretrained} sur {self.device}")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self.device
        )
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.embedding_dim = self.model.visual.output_dim
        print(f"   ✅ Dimension embeddings: {self.embedding_dim}")

        # Qdrant client
        self.qdrant = QdrantClient(
            url=qdrant_url,
            api_key=qdrant_api_key,
            https=qdrant_url.startswith("https://"),
        )
        self.models = models

    def create_collection(self, recreate: bool = False):
        """Crée la collection Qdrant pour les images."""
        if self.qdrant.collection_exists(self.collection_name):
            if recreate:
                print(f"🗑️  Suppression collection existante: {self.collection_name}")
                self.qdrant.delete_collection(self.collection_name)
            else:
                print(f"ℹ️  Collection existe déjà: {self.collection_name}")
                return

        print(f"📦 Création collection: {self.collection_name}")
        self.qdrant.create_collection(
            collection_name=self.collection_name,
            vectors_config=self.models.VectorParams(
                size=self.embedding_dim,
                distance=self.models.Distance.COSINE,
            ),
        )
        print(f"   ✅ Collection créée")

    def _build_payload(self, image_info, meta: DocumentMetadata, page_num: int) -> dict:
        """Construit le payload Qdrant pour une image."""
        return {
            "chunk_id": image_info.image_id,
            "document": f"{meta.document_id}/{image_info.image_id}.{image_info.format}",
            "document_id": meta.document_id,
            "version": meta.version,
            "format": meta.format,
            "equipement_id": meta.equipement_id,
            "famille": meta.famille,
            "groupes_acces": meta.groupes_acces,
            "fichier": meta.fichier,
            "constructeur": meta.constructeur,
            "modele": meta.modele,
            "annee": meta.annee,
            "langue": meta.langue,
            "page": page_num,
            "type": "image",
            "image_width": image_info.width,
            "image_height": image_info.height,
            "image_format": image_info.format,
        }

    def encode_image(self, image_path: Path) -> list[float]:
        """Encode une image en vecteur."""
        with Image.open(image_path) as img:
            tensor = self.preprocess(img.convert("RGB")).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            features = self.model.encode_image(tensor)
            features = torch.nn.functional.normalize(features, dim=-1)

        return features[0].cpu().tolist()

    def encode_images_batch(self, image_paths: list[Path]) -> list[list[float]]:
        """Encode un batch d'images."""
        tensors = []
        for p in image_paths:
            with Image.open(p) as img:
                tensors.append(self.preprocess(img.convert("RGB")))

        batch = torch.stack(tensors).to(self.device)

        with torch.inference_mode():
            features = self.model.encode_image(batch)
            features = torch.nn.functional.normalize(features, dim=-1)

        return features.cpu().tolist()

    def index_document(
        self,
        pdf_path: Path,
        meta: DocumentMetadata,
        images_dir: Path,
    ) -> int:
        """
        Indexe les images d'un document.

        Returns:
            Nombre d'images indexées
        """
        doc_start = time.perf_counter()
        print(f"   [{time.strftime('%H:%M:%S')}] 🖼️  Indexation visuelle: {meta.fichier} ({meta.document_id})", flush=True)

        # Extraire images
        doc_images_dir = images_dir / meta.document_id
        t_extract = time.perf_counter()
        extracted = extract_images_to_files(pdf_path, doc_images_dir, meta.document_id, verbose=True)
        print(
            f"      [{time.strftime('%H:%M:%S')}] ✅ Extraction terminée en {time.perf_counter() - t_extract:.1f}s "
            f"({len(extracted)} images)",
            flush=True,
        )

        if not extracted:
            print(f"      ⚠️  Aucune image trouvée", flush=True)
            return 0

        # Encoder et indexer par batchs
        indexed = 0
        total_batches = (len(extracted) + self.batch_size - 1) // self.batch_size
        t_encode = time.perf_counter()
        print(
            f"      [{time.strftime('%H:%M:%S')}] 🧠 Encodage + upsert de {len(extracted)} images "
            f"en {total_batches} batchs (taille={self.batch_size}, device={self.device})...",
            flush=True,
        )
        for batch_idx, i in enumerate(range(0, len(extracted), self.batch_size), 1):
            t_batch = time.perf_counter()
            batch = extracted[i:i + self.batch_size]
            image_paths = [doc_images_dir / f"{img.image_id}.{img.format}" for img in batch]

            # Vérifier que les fichiers existent
            valid_batch = []
            valid_paths = []
            for img, p in zip(batch, image_paths):
                if p.exists():
                    valid_batch.append(img)
                    valid_paths.append(p)

            if not valid_paths:
                continue

            # Encoder
            embeddings = self.encode_images_batch(valid_paths)

            # Préparer points
            points = []
            for img, embedding in zip(valid_batch, embeddings):
                payload = self._build_payload(img, meta, img.page_number)
                point_id = str(uuid5(NAMESPACE_URL, img.image_id))
                points.append(self.models.PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload=payload,
                ))

            # Insérer
            self.qdrant.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True,
            )
            indexed += len(points)
            if batch_idx == 1 or batch_idx % 10 == 0 or batch_idx == total_batches:
                elapsed = time.perf_counter() - t_encode
                rate = indexed / max(elapsed, 0.001)
                eta = (len(extracted) - indexed) / max(rate, 0.001)
                print(
                    f"      [{time.strftime('%H:%M:%S')}]   Batch {batch_idx}/{total_batches} "
                    f"({indexed}/{len(extracted)} images, {time.perf_counter() - t_batch:.1f}s, "
                    f"{rate:.1f} img/s, ETA ~{eta:.0f}s)",
                    flush=True,
                )

        print(
            f"      [{time.strftime('%H:%M:%S')}] ✅ {indexed} images indexées "
            f"(total doc {time.perf_counter() - doc_start:.1f}s)",
            flush=True,
        )
        return indexed

    def index_corpus(
        self,
        corpus_dir: Path,
        inventaire_path: Path,
        images_dir: Path,
        recreate_collection: bool = False,
    ) -> VisualIndexStats:
        """
        Indexe tout le corpus visuellement.

        Returns:
            VisualIndexStats avec métriques
        """
        start_time = time.perf_counter()

        # Charger inventaire
        inv_manager = InventaireManager(inventaire_path)
        inventaire = inv_manager.load()

        # Créer collection
        self.create_collection(recreate=recreate_collection)

        # Indexer chaque document
        total_images = 0
        docs_done = 0

        total_docs = len(inventaire)
        for doc_idx, (doc_id, meta) in enumerate(inventaire.items(), 1):
            pdf_path = corpus_dir / meta.fichier
            if not pdf_path.exists():
                print(f"   [{doc_idx}/{total_docs}] ⏭️  {meta.fichier} - FICHIER MANQUANT", flush=True)
                continue

            print(f"\n[{doc_idx}/{total_docs}] Document: {doc_id}", flush=True)
            try:
                nb = self.index_document(pdf_path, meta, images_dir)
                total_images += nb
                docs_done += 1
            except Exception as e:
                print(f"      ❌ ERREUR: {e}", flush=True)

        duration = time.perf_counter() - start_time

        stats = VisualIndexStats(
            documents_indexed=docs_done,
            images_indexed=total_images,
            duration_seconds=duration,
            model_name=self.model_name,
            pretrained=self.pretrained,
            embedding_dim=self.embedding_dim,
        )

        print(f"\n📊 INDEXATION VISUELLE TERMINÉE")
        print(f"   Documents: {stats.documents_indexed}")
        print(f"   Images: {stats.images_indexed}")
        print(f"   Durée: {stats.duration_seconds:.1f}s")
        print(f"   Modèle: {stats.model_name}/{stats.pretrained} ({stats.embedding_dim}D)")

        return stats

    def encode_text(self, texts: list[str]) -> list[list[float]]:
        """Encode des textes pour recherche textuelle vers images (CLIP text encoder)."""
        tokens = self.tokenizer(texts).to(self.device)
        with torch.inference_mode():
            features = self.model.encode_text(tokens)
            features = torch.nn.functional.normalize(features, dim=-1)
        return features.cpu().tolist()


def benchmark_visual_models(
    corpus_dir: Path,
    inventaire_path: Path,
    images_dir: Path,
    qdrant_url: str = "http://localhost:6333",
    models_to_test: list[tuple[str, str]] = None,
) -> list[dict]:
    """
    Benchmark plusieurs modèles visuels.

    Args:
        models_to_test: Liste de (model_name, pretrained) à tester

    Returns:
        Liste de résultats avec métriques
    """
    if models_to_test is None:
        models_to_test = [
            ("ViT-B-32", "laion2b_s34b_b79k"),
            ("ViT-B-16", "laion2b_s34b_b88k"),
            ("convnext_base", "laion2b_s13b_b82k"),
        ]

    results = []

    for model_name, pretrained in models_to_test:
        print(f"\n🔬 Test modèle: {model_name}/{pretrained}")
        try:
            indexer = VisualIndexer(
                model_name=model_name,
                pretrained=pretrained,
                qdrant_url=qdrant_url,
                collection_name=f"benchmark_{model_name.replace('-', '_')}",
            )

            stats = indexer.index_corpus(corpus_dir, inventaire_path, images_dir, recreate_collection=True)

            results.append({
                "model": model_name,
                "pretrained": pretrained,
                "embedding_dim": stats.embedding_dim,
                "images_indexed": stats.images_indexed,
                "duration_seconds": stats.duration_seconds,
                "images_per_second": stats.images_indexed / max(stats.duration_seconds, 0.001),
                "status": "success",
            })

            # Nettoyer collection de benchmark
            indexer.qdrant.delete_collection(indexer.collection_name)

        except Exception as e:
            results.append({
                "model": model_name,
                "pretrained": pretrained,
                "status": "error",
                "error": str(e),
            })

    return results


def main():
    """Point d'entrée CLI pour test."""
    import argparse
    import sys

    ROOT = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(ROOT))

    parser = argparse.ArgumentParser(description="Indexation visuelle MAINTiDOC")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--inventaire", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--qdrant-url", default="http://localhost:6333")
    parser.add_argument("--collection", default="maintidoc_visual")
    parser.add_argument("--model", default="ViT-B-32")
    parser.add_argument("--pretrained", default="laion2b_s34b_b79k")
    parser.add_argument("--recreate", action="store_true")
    parser.add_argument("--benchmark", action="store_true", help="Lancer benchmark multi-modèles")

    args = parser.parse_args()

    if args.benchmark:
        results = benchmark_visual_models(
            args.corpus, args.inventaire, args.images_dir, args.qdrant_url
        )
        print("\n📊 RÉSULTATS BENCHMARK:")
        for r in results:
            if r["status"] == "success":
                print(f"   {r['model']}/{r['pretrained']}: {r['images_per_second']:.1f} img/s, {r['duration_seconds']:.1f}s total")
            else:
                print(f"   {r['model']}/{r['pretrained']}: ERREUR - {r['error']}")
    else:
        indexer = VisualIndexer(
            model_name=args.model,
            pretrained=args.pretrained,
            qdrant_url=args.qdrant_url,
            collection_name=args.collection,
        )

        stats = indexer.index_corpus(
            corpus_dir=args.corpus,
            inventaire_path=args.inventaire,
            images_dir=args.images_dir,
            recreate_collection=args.recreate,
        )

        print(f"\n✅ Terminé: {stats.images_indexed} images en {stats.duration_seconds:.1f}s")


if __name__ == "__main__":
    main()