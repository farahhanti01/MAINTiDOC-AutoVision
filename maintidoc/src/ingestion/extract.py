"""Extraction de contenu depuis PDF avec PyMuPDF."""

import fitz  # pymupdf
import time
from pathlib import Path
from typing import Iterator, Optional
from dataclasses import dataclass
from PIL import Image
import io


@dataclass
class PageContent:
    """Contenu extrait d'une page PDF."""
    page_number: int
    text: str
    tables: list[list[list[str]]]  # Liste de tableaux (lignes x colonnes)
    images: list[dict]  # Métadonnées images extraites
    ocr_used: bool = False


@dataclass
class ExtractedImage:
    """Image extraite avec métadonnées."""
    image_id: str
    page_number: int
    image_bytes: bytes
    format: str
    width: int
    height: int
    bbox: tuple[float, float, float, float]  # x0, y0, x1, y1


def extract_pdf_content(
    pdf_path: Path,
    ocr_mode: str = "auto",
    ocr_lang: str = "fra+eng",
    verbose: bool = False,
) -> Iterator[PageContent]:
    """
    Extrait le contenu d'un PDF page par page.

    Args:
        pdf_path: Chemin vers le fichier PDF
        ocr_mode: "off", "auto" (si peu de texte), "always"
        ocr_lang: Langues Tesseract (ex: "fra+eng")
        verbose: Affiche la progression (pages, OCR, tableaux lents)

    Yields:
        PageContent pour chaque page
    """
    doc = fitz.open(pdf_path)
    total_pages = len(doc)
    start_extract = time.perf_counter()

    if verbose:
        print(
            f"      [{time.strftime('%H:%M:%S')}] Extraction PDF: {total_pages} pages (OCR={ocr_mode})",
            flush=True,
        )

    try:
        for page_num, page in enumerate(doc, 1):
            t_page = time.perf_counter()
            # Extraction texte standard
            text = page.get_text("text", sort=True)

            # Détection si OCR nécessaire
            use_ocr = False
            if ocr_mode == "always":
                use_ocr = True
            elif ocr_mode == "auto" and len(text.strip()) < 40:
                use_ocr = True

            if use_ocr:
                if verbose:
                    print(
                        f"      [{time.strftime('%H:%M:%S')}]   ⏳ OCR page {page_num}/{total_pages} ({ocr_lang})...",
                        flush=True,
                    )
                t_ocr = time.perf_counter()
                try:
                    textpage = page.get_textpage_ocr(language=ocr_lang, dpi=300, full=(ocr_mode == "always"))
                    text = page.get_text("text", textpage=textpage, sort=True)
                    ocr_used = True
                    if verbose:
                        print(
                            f"      [{time.strftime('%H:%M:%S')}]   ✅ OCR page {page_num}/{total_pages} fini en {time.perf_counter() - t_ocr:.1f}s ({len(text.strip())} car.)",
                            flush=True,
                        )
                except Exception as e:
                    print(f"⚠️ OCR échoué page {page_num}: {e}", flush=True)
                    ocr_used = False
            else:
                ocr_used = False

            # Extraction tableaux
            tables = []
            t_tab = time.perf_counter()
            try:
                tabs = page.find_tables()
                for table in tabs:
                    tables.append(table.extract())
            except Exception:
                pass
            tab_dt = time.perf_counter() - t_tab
            if verbose and tab_dt > 2.0:
                print(
                    f"      [{time.strftime('%H:%M:%S')}]   ⚠️ Tableaux page {page_num}/{total_pages} lent: {tab_dt:.1f}s ({len(tables)} tableau(x))",
                    flush=True,
                )

            # Extraction images
            images = []
            for img_info in page.get_images(full=True):
                xref = img_info[0]
                try:
                    base_image = doc.extract_image(xref)
                    images.append({
                        "xref": xref,
                        "ext": base_image["ext"],
                        "width": base_image["width"],
                        "height": base_image["height"],
                        "bbox": page.get_image_bbox(img_info) if page.get_image_bbox(img_info) else (0, 0, 0, 0)
                    })
                except Exception:
                    pass

            if verbose and (page_num == 1 or page_num % 25 == 0 or page_num == total_pages):
                elapsed = time.perf_counter() - start_extract
                print(
                    f"      [{time.strftime('%H:%M:%S')}]   Page {page_num}/{total_pages} ({elapsed:.1f}s écoulées, dernière={time.perf_counter() - t_page:.1f}s)",
                    flush=True,
                )

            yield PageContent(
                page_number=page_num,
                text=text,
                tables=tables,
                images=images,
                ocr_used=ocr_used
            )
    finally:
        doc.close()


def extract_images_to_files(
    pdf_path: Path,
    output_dir: Path,
    document_id: str,
    verbose: bool = False,
) -> list[ExtractedImage]:
    """
    Extrait toutes les images d'un PDF et les sauvegarde sur disque.

    Returns:
        Liste des ExtractedImage avec chemins locaux
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(pdf_path)
    total_pages = len(doc)
    start_extract = time.perf_counter()
    extracted = []

    if verbose:
        print(
            f"      [{time.strftime('%H:%M:%S')}] Extraction images PDF: {total_pages} pages",
            flush=True,
        )

    try:
        for page_num, page in enumerate(doc, 1):
            for img_info in page.get_images(full=True):
                xref = img_info[0]
                try:
                    base_image = doc.extract_image(xref)
                    img_bytes = base_image["image"]
                    ext = base_image["ext"]

                    # Générer nom de fichier
                    img_id = f"{document_id}-p{page_num}-i{xref}"
                    filename = f"{img_id}.{ext}"
                    filepath = output_dir / filename

                    # Sauvegarder
                    filepath.write_bytes(img_bytes)

                    # Ouvrir pour dimensions
                    with Image.open(io.BytesIO(img_bytes)) as img:
                        width, height = img.size

                    bbox = page.get_image_bbox(img_info)
                    bbox_tuple = (bbox.x0, bbox.y0, bbox.x1, bbox.y1) if bbox else (0, 0, 0, 0)

                    extracted.append(ExtractedImage(
                        image_id=img_id,
                        page_number=page_num,
                        image_bytes=img_bytes,
                        format=ext,
                        width=width,
                        height=height,
                        bbox=bbox_tuple
                    ))
                except Exception as e:
                    print(f"⚠️ Erreur extraction image p{page_num} xref{xref}: {e}", flush=True)

            if verbose and (page_num == 1 or page_num % 25 == 0 or page_num == total_pages):
                elapsed = time.perf_counter() - start_extract
                print(
                    f"      [{time.strftime('%H:%M:%S')}]   Page {page_num}/{total_pages} ({len(extracted)} images, {elapsed:.1f}s)",
                    flush=True,
                )
    finally:
        doc.close()

    return extracted


def get_pdf_metadata(pdf_path: Path) -> dict:
    """Extrait les métadonnées du PDF."""
    doc = fitz.open(pdf_path)
    try:
        meta = doc.metadata
        return {
            "title": meta.get("title", ""),
            "author": meta.get("author", ""),
            "subject": meta.get("subject", ""),
            "creator": meta.get("creator", ""),
            "producer": meta.get("producer", ""),
            "creation_date": meta.get("creationDate", ""),
            "mod_date": meta.get("modDate", ""),
            "page_count": doc.page_count,
        }
    finally:
        doc.close()