"""Module OCR avec benchmark de plusieurs outils."""

import time
import csv
from pathlib import Path
from typing import Optional
from dataclasses import dataclass
from PIL import Image
import io

# OCR Tools
try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False

try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False

try:
    from paddleocr import PaddleOCR
    PADDLEOCR_AVAILABLE = True
except ImportError:
    PADDLEOCR_AVAILABLE = False


@dataclass
class OCRResult:
    """Résultat d'une extraction OCR."""
    tool: str
    text: str
    confidence: float
    duration_ms: float
    page_number: int


class OCRBenchmark:
    """Benchmark comparatif des outils OCR."""

    def __init__(self, output_csv: Path):
        self.output_csv = output_csv
        self.results = []
        self._easyocr_reader = None
        self._paddleocr = None

    def _get_easyocr_reader(self, langs: list[str]):
        """Lazy load EasyOCR reader."""
        if self._easyocr_reader is None and EASYOCR_AVAILABLE:
            self._easyocr_reader = easyocr.Reader(langs, gpu=False)
        return self._easyocr_reader

    def _get_paddleocr(self, lang: str):
        """Lazy load PaddleOCR."""
        if self._paddleocr is None and PADDLEOCR_AVAILABLE:
            self._paddleocr = PaddleOCR(use_angle_cls=True, lang=lang, use_gpu=False)
        return self._paddleocr

    def run_tesseract(self, image: Image.Image, lang: str = "fra+eng") -> OCRResult:
        """OCR avec Tesseract."""
        if not TESSERACT_AVAILABLE:
            return OCRResult("tesseract", "", 0.0, 0.0, 0)

        start = time.perf_counter()
        try:
            # Configuration Tesseract
            config = f"--psm 6 -l {lang}"
            data = pytesseract.image_to_data(image, config=config, output_type=pytesseract.Output.DICT)
            text = " ".join([w for w in data["text"] if w.strip()])
            confidences = [c for c in data["conf"] if c > 0]
            avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
            duration = (time.perf_counter() - start) * 1000
            return OCRResult("tesseract", text, avg_conf / 100.0, duration, 0)
        except Exception as e:
            duration = (time.perf_counter() - start) * 1000
            return OCRResult("tesseract", f"ERROR: {e}", 0.0, duration, 0)

    def run_easyocr(self, image: Image.Image, langs: list[str] = None) -> OCRResult:
        """OCR avec EasyOCR."""
        if not EASYOCR_AVAILABLE:
            return OCRResult("easyocr", "", 0.0, 0.0, 0)

        if langs is None:
            langs = ["fr", "en"]

        start = time.perf_counter()
        try:
            reader = self._get_easyocr_reader(langs)
            # EasyOCR attend un chemin ou array numpy
            import numpy as np
            img_array = np.array(image)
            results = reader.readtext(img_array)
            text = " ".join([r[1] for r in results])
            confidences = [r[2] for r in results]
            avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
            duration = (time.perf_counter() - start) * 1000
            return OCRResult("easyocr", text, avg_conf, duration, 0)
        except Exception as e:
            duration = (time.perf_counter() - start) * 1000
            return OCRResult("easyocr", f"ERROR: {e}", 0.0, duration, 0)

    def run_paddleocr(self, image: Image.Image, lang: str = "fr") -> OCRResult:
        """OCR avec PaddleOCR."""
        if not PADDLEOCR_AVAILABLE:
            return OCRResult("paddleocr", "", 0.0, 0.0, 0)

        start = time.perf_counter()
        try:
            ocr = self._get_paddleocr(lang)
            import numpy as np
            img_array = np.array(image)
            results = ocr.ocr(img_array, cls=True)
            text_parts = []
            confidences = []
            if results and results[0]:
                for line in results[0]:
                    text_parts.append(line[1][0])
                    confidences.append(line[1][1])
            text = " ".join(text_parts)
            avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
            duration = (time.perf_counter() - start) * 1000
            return OCRResult("paddleocr", text, avg_conf, duration, 0)
        except Exception as e:
            duration = (time.perf_counter() - start) * 1000
            return OCRResult("paddleocr", f"ERROR: {e}", 0.0, duration, 0)

    def benchmark_page(self, pdf_path: Path, page_num: int, dpi: int = 300) -> list[OCRResult]:
        """Lance le benchmark sur une page PDF."""
        import fitz
        doc = fitz.open(pdf_path)
        page = doc[page_num - 1]

        # Rendre la page en image
        pix = page.get_pixmap(dpi=dpi)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        doc.close()

        results = []
        results.append(self.run_tesseract(img))
        results.append(self.run_easyocr(img))
        results.append(self.run_paddleocr(img))

        for r in results:
            r.page_number = page_num
            self.results.append(r)

        return results

    def save_csv(self):
        """Sauvegarde les résultats en CSV."""
        self.output_csv.parent.mkdir(parents=True, exist_ok=True)
        with self.output_csv.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["tool", "page_number", "text", "confidence", "duration_ms"])
            for r in self.results:
                writer.writerow([r.tool, r.page_number, r.text[:500], r.confidence, r.duration_ms])
        print(f"✅ Benchmark OCR sauvegardé: {self.output_csv}")


def ocr_pdf_page(pdf_path: Path, page_num: int, tool: str = "tesseract",
                 lang: str = "fra+eng", dpi: int = 300) -> str:
    """
    OCR une page PDF avec l'outil spécifié.
    Retourne le texte extrait.
    """
    import fitz
    doc = fitz.open(pdf_path)
    page = doc[page_num - 1]
    pix = page.get_pixmap(dpi=dpi)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    doc.close()

    benchmark = OCRBenchmark(Path("/tmp/benchmark.csv"))

    if tool == "tesseract":
        result = benchmark.run_tesseract(img, lang)
    elif tool == "easyocr":
        result = benchmark.run_easyocr(img)
    elif tool == "paddleocr":
        result = benchmark.run_paddleocr(img)
    else:
        raise ValueError(f"Outil OCR inconnu: {tool}")

    return result.text