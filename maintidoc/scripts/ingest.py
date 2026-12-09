#!/usr/bin/env python
"""Script d'ingestion principal MAINTiDOC L2.

Usage:
    python scripts/ingest.py --corpus corpus/ --inventaire corpus/inventaire.csv
    python scripts/ingest.py --corpus corpus/ --inventaire corpus/inventaire.csv --ocr-benchmark
    python scripts/ingest.py --corpus corpus/ --inventaire corpus/inventaire.csv --force-reindex
"""

import argparse
import sys
import time
from pathlib import Path

# Ajouter le répertoire racine au path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ingestion.extract import extract_pdf_content, extract_images_to_files, get_pdf_metadata
from src.ingestion.ocr import OCRBenchmark
from src.ingestion.chunk import DocumentChunker, create_table_chunks
from src.ingestion.metadata import InventaireManager, DocumentMetadata


def ingest_corpus(
    corpus_dir: Path,
    inventaire_path: Path,
    index_dir: Path,
    images_dir: Path,
    ocr_mode: str = "auto",
    ocr_lang: str = "fra+eng",
    force_reindex: bool = False,
    run_ocr_benchmark: bool = False,
    benchmark_pages: int = 3,
):
    """
    Ingestion complète du corpus.

    Args:
        corpus_dir: Dossier contenant les PDFs
        inventaire_path: CSV d'inventaire
        index_dir: Dossier pour index Qdrant (géré par indexation)
        images_dir: Dossier pour stocker les images extraites
        ocr_mode: off, auto, always
        ocr_lang: Langues Tesseract
        force_reindex: Force la réindexation même si index existe
        run_ocr_benchmark: Lance benchmark OCR sur quelques pages
        benchmark_pages: Nb pages à benchmarker par document scanné
    """
    print(f"\n{'='*60}")
    print(f"🚀 MAINTiDOC L2 - Ingestion du corpus")
    print(f"{'='*60}")
    print(f"📁 Corpus: {corpus_dir}")
    print(f"📋 Inventaire: {inventaire_path}")
    print(f"🖼️  Images: {images_dir}")
    print(f"⚙️  OCR: {ocr_mode} ({ocr_lang})")

    # 1. Charger l'inventaire
    print(f"\n📖 Chargement de l'inventaire...")
    inv_manager = InventaireManager(inventaire_path)
    inventaire = inv_manager.load()
    print(f"   ✅ {len(inventaire)} documents dans l'inventaire")

    # Vérifier fichiers présents
    missing = []
    for doc_id, meta in inventaire.items():
        pdf_path = corpus_dir / meta.fichier
        if not pdf_path.exists():
            missing.append(meta.fichier)

    if missing:
        print(f"   ⚠️  Fichiers manquants: {missing}")

    # 2. Benchmark OCR si demandé
    if run_ocr_benchmark:
        print(f"\n🔬 Benchmark OCR sur {benchmark_pages} pages/doc scanné...")
        benchmark = OCRBenchmark(index_dir / "eval" / "benchmark_outils.csv")
        scanned_docs = [m for m in inventaire.values() if m.format == "pdf_scanne"]

        for meta in scanned_docs:
            pdf_path = corpus_dir / meta.fichier
            if not pdf_path.exists():
                continue
            print(f"   📄 {meta.fichier}...")
            for page in range(1, min(benchmark_pages + 1, meta.pages_estimees + 1)):
                benchmark.benchmark_page(pdf_path, page)

        benchmark.save_csv()
        print(f"   ✅ Benchmark terminé")

    # 3. Traitement de chaque document
    print(f"\n🔄 Traitement des documents...")
    total_chunks = 0
    total_images = 0
    total_tables = 0

    chunker = DocumentChunker(chunk_size_tokens=70, chunk_overlap_tokens=15)

    for doc_id, meta in inventaire.items():
        pdf_path = corpus_dir / meta.fichier
        if not pdf_path.exists():
            print(f"   ⏭️  {meta.fichier} - IGNORÉ (fichier manquant)")
            continue

        print(f"\n   📄 {meta.fichier} ({meta.document_id})")
        start_doc = time.perf_counter()

        # Métadonnées PDF
        pdf_meta = get_pdf_metadata(pdf_path)
        print(f"      📑 {pdf_meta['page_count']} pages")

        # Extraction images
        doc_images_dir = images_dir / meta.document_id
        extracted_images = extract_images_to_files(pdf_path, doc_images_dir, meta.document_id)
        total_images += len(extracted_images)
        print(f"      🖼️  {len(extracted_images)} images extraites")

        # Extraction contenu page par page
        doc_chunks = 0
        doc_tables = 0

        for page_content in extract_pdf_content(pdf_path, ocr_mode, ocr_lang):
            # Chunks texte
            text_chunks = chunker.chunk_page_text(
                page_content.text,
                page_content.page_number,
                meta.document_id
            )
            doc_chunks += len(text_chunks)

            # Chunks tableaux
            if page_content.tables:
                table_chunks = create_table_chunks(
                    page_content.tables,
                    page_content.page_number,
                    meta.document_id
                )
                doc_chunks += len(table_chunks)
                doc_tables += len(table_chunks)

        total_chunks += doc_chunks
        total_tables += doc_tables

        duration = time.perf_counter() - start_doc
        print(f"      ✂️  {doc_chunks} chunks (dont {doc_tables} tableaux) en {duration:.1f}s")

    print(f"\n{'='*60}")
    print(f"📊 RÉSUMÉ INGESTION")
    print(f"{'='*60}")
    print(f"   Documents traités: {len(inventaire) - len(missing)}")
    print(f"   Chunks texte+tableaux: {total_chunks}")
    print(f"   Images extraites: {total_images}")
    print(f"   Tableaux détectés: {total_tables}")
    print(f"\n✅ Ingestion terminée. Prochaine étape: indexation (src/indexation/)")


def main():
    parser = argparse.ArgumentParser(description="Ingestion corpus MAINTiDOC L2")
    parser.add_argument("--corpus", type=Path, required=True, help="Dossier corpus (PDFs)")
    parser.add_argument("--inventaire", type=Path, required=True, help="CSV inventaire")
    parser.add_argument("--index-dir", type=Path, default=ROOT / ".maintidoc_index", help="Dossier index")
    parser.add_argument("--images-dir", type=Path, default=ROOT / "data" / "extracted_images", help="Dossier images")
    parser.add_argument("--ocr", choices=["off", "auto", "always"], default="auto", help="Mode OCR")
    parser.add_argument("--ocr-lang", default="fra+eng", help="Langues Tesseract")
    parser.add_argument("--force-reindex", action="store_true", help="Force réindexation")
    parser.add_argument("--ocr-benchmark", action="store_true", help="Lancer benchmark OCR")
    parser.add_argument("--benchmark-pages", type=int, default=3, help="Pages par doc pour benchmark")

    args = parser.parse_args()

    # Vérifications
    if not args.corpus.exists():
        parser.error(f"Corpus introuvable: {args.corpus}")
    if not args.inventaire.exists():
        parser.error(f"Inventaire introuvable: {args.inventaire}")

    # Créer dossiers
    args.index_dir.mkdir(parents=True, exist_ok=True)
    args.images_dir.mkdir(parents=True, exist_ok=True)

    try:
        ingest_corpus(
            corpus_dir=args.corpus,
            inventaire_path=args.inventaire,
            index_dir=args.index_dir,
            images_dir=args.images_dir,
            ocr_mode=args.ocr,
            ocr_lang=args.ocr_lang,
            force_reindex=args.force_reindex,
            run_ocr_benchmark=args.ocr_benchmark,
            benchmark_pages=args.benchmark_pages,
        )
    except Exception as e:
        print(f"\n❌ ERREUR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()