"""Indexation textuelle avec BGE-M3 dans Qdrant."""

import time
import hashlib
from pathlib import Path
from typing import Optional
from dataclasses import dataclass
from uuid import uuid5, NAMESPACE_URL

import torch
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models

from src.ingestion.metadata import DocumentMetadata, InventaireManager
from src.ingestion.chunk import DocumentChunker, TextChunk, create_table_chunks
from src.ingestion.extract import extract_pdf_content


@dataclass
class IndexStats:
    """Statistiques d'indexation."""
    documents_indexed: int = 0
    chunks_indexed: int = 0
    tables_indexed: int = 0
    duration_seconds: float = 0.0
    model_name: str = ""
    embedding_dim: int = 0


class TextIndexer:
    """Indexeur textuel avec BGE-M3."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        qdrant_url: str = "http://localhost:6333",
        qdrant_api_key: Optional[str] = None,
        collection_name: str = "maintidoc_text",
        batch_size: int = 32,
        device: Optional[str] = None,
    ):
        """
        Args:
            model_name: Modèle Sentence Transformers (BGE-M3 recommandé)
            qdrant_url: URL Qdrant
            qdrant_api_key: Clé API Qdrant (optionnel)
            collection_name: Nom de la collection Qdrant
            batch_size: Taille des batchs pour l'encodage
            device: "cuda", "cpu" ou None (auto)
        """
        self.model_name = model_name
        self.collection_name = collection_name
        self.batch_size = batch_size

        # Device
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        print(f"🔧 Chargement modèle textuel: {model_name} sur {self.device}")
        self.model = SentenceTransformer(model_name, device=self.device)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        print(f"   ✅ Dimension embeddings: {self.embedding_dim}")

        # Qdrant client
        self.qdrant = QdrantClient(
            url=qdrant_url,
            api_key=qdrant_api_key,
            https=qdrant_url.startswith("https://"),
        )
        self.models = models

        # Chunker
        self.chunker = DocumentChunker(chunk_size_tokens=512, chunk_overlap_tokens=50)

    def create_collection(self, recreate: bool = False):
        """Crée la collection Qdrant pour les textes."""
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
            # Index pour filtrage rapide sur métadonnées
            optimizers_config=self.models.OptimizersConfigDiff(
                indexing_threshold=10000,
            ),
        )
        print(f"   ✅ Collection créée")

    def _build_payload(self, chunk: TextChunk, meta: DocumentMetadata, page_num: int, chunk_type: str = "texte") -> dict:
        """Construit le payload Qdrant pour un chunk."""
        payload = {
            "chunk_id": chunk.chunk_id,
            "document": chunk.text,
            "document_id": meta.document_id,
            "version": meta.version,
            "format": meta.format,
            "equipement_id": meta.equipement_id,
            "famille": meta.famille,
            "groupes_acces": meta.groupes_acces,  # Liste pour filtrage
            "fichier": meta.fichier,
            "constructeur": meta.constructeur,
            "modele": meta.modele,
            "annee": meta.annee,
            "langue": meta.langue,
            "page": page_num,
            "type": chunk_type,  # "texte" ou "tableau"
            "chunk_index": chunk.chunk_index,
            "token_count": chunk.token_count,
            "char_start": chunk.char_start,
            "char_end": chunk.char_end,
        }
        return payload

    def index_document(
        self,
        pdf_path: Path,
        meta: DocumentMetadata,
        ocr_mode: str = "auto",
        ocr_lang: str = "fra+eng",
    ) -> tuple[int, int]:
        """
        Indexe un document complet.

        Returns:
            (nb_chunks_texte, nb_chunks_tableaux)
        """
        doc_start = time.perf_counter()
        print(f"   [{time.strftime('%H:%M:%S')}] 📄 Indexation: {meta.fichier} ({meta.document_id})", flush=True)

        all_chunks = []
        all_payloads = []
        ocr_pages = 0

        # Extraction page par page
        t_extract = time.perf_counter()
        for page_content in extract_pdf_content(pdf_path, ocr_mode, ocr_lang, verbose=True):
            page_num = page_content.page_number
            if page_content.ocr_used:
                ocr_pages += 1

            # Chunks texte
            text_chunks = self.chunker.chunk_page_text(
                page_content.text,
                page_num,
                meta.document_id
            )

            for chunk in text_chunks:
                all_chunks.append(chunk)
                all_payloads.append(self._build_payload(chunk, meta, page_num, "texte"))

            # Chunks tableaux
            if page_content.tables:
                table_chunks = create_table_chunks(
                    page_content.tables, page_num, meta.document_id
                )
                for chunk in table_chunks:
                    all_chunks.append(chunk)
                    all_payloads.append(self._build_payload(chunk, meta, page_num, "tableau"))

        extract_dt = time.perf_counter() - t_extract
        print(
            f"      [{time.strftime('%H:%M:%S')}] ✅ Extraction terminée en {extract_dt:.1f}s "
            f"({len(all_chunks)} chunks, {ocr_pages} page(s) OCR)",
            flush=True,
        )

        if not all_chunks:
            print(f"      ⚠️  Aucun chunk extrait", flush=True)
            return 0, 0

        # Encodage par batchs
        texts = [c.text for c in all_chunks]
        embeddings = []
        total_batches = (len(texts) + self.batch_size - 1) // self.batch_size
        t_encode = time.perf_counter()
        print(
            f"      [{time.strftime('%H:%M:%S')}] 🧠 Encodage de {len(texts)} chunks "
            f"en {total_batches} batchs (taille={self.batch_size}, device={self.device})...",
            flush=True,
        )

        for batch_idx, i in enumerate(range(0, len(texts), self.batch_size), 1):
            t_batch = time.perf_counter()
            batch_texts = texts[i:i + self.batch_size]
            batch_embeddings = self.model.encode(
                batch_texts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            embeddings.extend(batch_embeddings)
            elapsed = time.perf_counter() - t_encode
            done = len(embeddings)
            rate = done / max(elapsed, 0.001)
            eta = (len(texts) - done) / max(rate, 0.001)
            print(
                f"      [{time.strftime('%H:%M:%S')}]   Batch encodage {batch_idx}/{total_batches} "
                f"({done}/{len(texts)} chunks, {time.perf_counter() - t_batch:.1f}s, "
                f"{rate:.1f} chunks/s, ETA ~{eta:.0f}s)",
                flush=True,
            )

        # Préparer points Qdrant
        points = []
        for chunk, payload, embedding in zip(all_chunks, all_payloads, embeddings):
            point_id = str(uuid5(NAMESPACE_URL, chunk.chunk_id))
            points.append(self.models.PointStruct(
                id=point_id,
                vector=embedding.tolist(),
                payload=payload,
            ))

        # Insertion par batchs
        upsert_size = 100
        total_upserts = (len(points) + upsert_size - 1) // upsert_size
        t_upsert = time.perf_counter()
        print(
            f"      [{time.strftime('%H:%M:%S')}] 📤 Envoi vers Qdrant ({len(points)} points en {total_upserts} batchs)...",
            flush=True,
        )
        for u_idx, i in enumerate(range(0, len(points), upsert_size), 1):
            batch = points[i:i + upsert_size]
            self.qdrant.upsert(
                collection_name=self.collection_name,
                points=batch,
                wait=True,
            )
            if u_idx == total_upserts or u_idx % 5 == 0:
                print(
                    f"      [{time.strftime('%H:%M:%S')}]   Batch Qdrant {u_idx}/{total_upserts} "
                    f"({min(i + upsert_size, len(points))}/{len(points)} points)",
                    flush=True,
                )

        nb_texte = sum(1 for p in all_payloads if p["type"] == "texte")
        nb_tableaux = sum(1 for p in all_payloads if p["type"] == "tableau")
        print(
            f"      [{time.strftime('%H:%M:%S')}] ✅ {nb_texte} chunks texte, {nb_tableaux} tableaux indexés "
            f"(upsert {time.perf_counter() - t_upsert:.1f}s, total doc {time.perf_counter() - doc_start:.1f}s)",
            flush=True,
        )

        return nb_texte, nb_tableaux

    def index_corpus(
        self,
        corpus_dir: Path,
        inventaire_path: Path,
        ocr_mode: str = "auto",
        ocr_lang: str = "fra+eng",
        recreate_collection: bool = False,
    ) -> IndexStats:
        """
        Indexe tout le corpus.

        Returns:
            IndexStats avec métriques
        """
        start_time = time.perf_counter()

        # Charger inventaire
        inv_manager = InventaireManager(inventaire_path)
        inventaire = inv_manager.load()

        # Créer collection
        self.create_collection(recreate=recreate_collection)

        # Indexer chaque document
        total_chunks = 0
        total_tables = 0
        docs_done = 0

        total_docs = len(inventaire)
        for doc_idx, (doc_id, meta) in enumerate(inventaire.items(), 1):
            pdf_path = corpus_dir / meta.fichier
            if not pdf_path.exists():
                print(f"   [{doc_idx}/{total_docs}] ⏭️  {meta.fichier} - FICHIER MANQUANT", flush=True)
                continue

            print(f"\n[{doc_idx}/{total_docs}] Document: {doc_id}", flush=True)
            try:
                nb_texte, nb_tables = self.index_document(pdf_path, meta, ocr_mode, ocr_lang)
                total_chunks += nb_texte
                total_tables += nb_tables
                docs_done += 1
            except Exception as e:
                print(f"      ❌ ERREUR: {e}", flush=True)

        duration = time.perf_counter() - start_time

        stats = IndexStats(
            documents_indexed=docs_done,
            chunks_indexed=total_chunks,
            tables_indexed=total_tables,
            duration_seconds=duration,
            model_name=self.model_name,
            embedding_dim=self.embedding_dim,
        )

        print(f"\n📊 INDEXATION TEXTUELLE TERMINÉE")
        print(f"   Documents: {stats.documents_indexed}")
        print(f"   Chunks texte: {stats.chunks_indexed}")
        print(f"   Tableaux: {stats.tables_indexed}")
        print(f"   Durée: {stats.duration_seconds:.1f}s")
        print(f"   Modèle: {stats.model_name} ({stats.embedding_dim}D)")

        return stats


def main():
    """Point d'entrée CLI pour test."""
    import argparse
    import sys

    ROOT = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(ROOT))

    parser = argparse.ArgumentParser(description="Indexation textuelle MAINTiDOC")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--inventaire", type=Path, required=True)
    parser.add_argument("--qdrant-url", default="http://localhost:6333")
    parser.add_argument("--collection", default="maintidoc_text")
    parser.add_argument("--model", default="BAAI/bge-m3")
    parser.add_argument("--ocr", choices=["off", "auto", "always"], default="auto")
    parser.add_argument("--ocr-lang", default="fra+eng")
    parser.add_argument("--recreate", action="store_true")

    args = parser.parse_args()

    indexer = TextIndexer(
        model_name=args.model,
        qdrant_url=args.qdrant_url,
        collection_name=args.collection,
    )

    stats = indexer.index_corpus(
        corpus_dir=args.corpus,
        inventaire_path=args.inventaire,
        ocr_mode=args.ocr,
        ocr_lang=args.ocr_lang,
        recreate_collection=args.recreate,
    )

    print(f"\n✅ Terminé: {stats.chunks_indexed} chunks en {stats.duration_seconds:.1f}s")


if __name__ == "__main__":
    main()