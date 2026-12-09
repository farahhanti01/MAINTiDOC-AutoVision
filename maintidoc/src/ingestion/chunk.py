"""Découpage intelligent des documents en passages (chunks)."""

import re
from pathlib import Path
from typing import Iterator
from dataclasses import dataclass
from langchain_text_splitters import RecursiveCharacterTextSplitter
from open_clip.tokenizer import SimpleTokenizer


@dataclass
class TextChunk:
    """Un morceau de texte avec métadonnées de position."""
    chunk_id: str
    text: str
    page_number: int
    chunk_index: int
    char_start: int
    char_end: int
    token_count: int


class DocumentChunker:
    """
    Découpe un document en chunks selon la structure.
    Utilise les titres/paragraphes comme points de coupure naturels.
    """

    # Séparateurs par priorité (structure du document)
    SEPARATORS = [
        "\n\n\n",  # Sauts de page/section majeurs
        "\n\n",    # Paragraphes
        "\n",      # Lignes
        ". ",      # Phrases
        "? ",
        "! ",
        "; ",
        ", ",
        " ",       # Mots
        "",        # Caractères
    ]

    def __init__(self,
                 chunk_size_tokens: int = 70,
                 chunk_overlap_tokens: int = 15,
                 model_name: str = "ViT-B-32"):
        """
        Args:
            chunk_size_tokens: Taille max en tokens CLIP (défaut 70 pour marge < 77)
            chunk_overlap_tokens: Chevauchement en tokens
            model_name: Modèle CLIP pour le tokenizer
        """
        self.chunk_size_tokens = chunk_size_tokens
        self.chunk_overlap_tokens = chunk_overlap_tokens
        self.tokenizer = SimpleTokenizer()

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size_tokens,
            chunk_overlap=chunk_overlap_tokens,
            length_function=self._token_length,
            separators=self.SEPARATORS,
            keep_separator=True,
        )

    def _token_length(self, text: str) -> int:
        """Compte les tokens CLIP."""
        return len(self.tokenizer.encode(text))

    def chunk_page_text(self, text: str, page_number: int, document_id: str) -> list[TextChunk]:
        """
        Découpe le texte d'une page en chunks.
        Retourne liste de TextChunk avec IDs uniques.
        """
        if not text or not text.strip():
            return []

        # Nettoyer le texte
        text = self._clean_text(text)

        # Découper
        chunks = self.splitter.split_text(text)

        # Créer TextChunk avec métadonnées
        result = []
        char_pos = 0
        for i, chunk_text in enumerate(chunks):
            # Trouver position dans texte original
            char_start = text.find(chunk_text, char_pos)
            if char_start == -1:
                char_start = char_pos
            char_end = char_start + len(chunk_text)
            char_pos = char_end

            token_count = self._token_length(chunk_text)
            chunk_id = f"{document_id}-p{page_number}-t{i}"

            result.append(TextChunk(
                chunk_id=chunk_id,
                text=chunk_text,
                page_number=page_number,
                chunk_index=i,
                char_start=char_start,
                char_end=char_end,
                token_count=token_count
            ))

        return result

    def chunk_full_document(self, pages_text: dict[int, str], document_id: str) -> list[TextChunk]:
        """
        Découpe tout un document (toutes les pages).
        pages_text: {page_number: text}
        """
        all_chunks = []
        for page_num in sorted(pages_text.keys()):
            chunks = self.chunk_page_text(pages_text[page_num], page_num, document_id)
            all_chunks.extend(chunks)
        return all_chunks

    def _clean_text(self, text: str) -> str:
        """Nettoie le texte extrait."""
        # Normaliser espaces
        text = re.sub(r'[ \t]+', ' ', text)
        # Supprimer lignes vides multiples
        text = re.sub(r'\n{3,}', '\n\n', text)
        # Supprimer caractères de contrôle
        text = ''.join(c for c in text if c.isprintable() or c in '\n\t')
        return text.strip()


def create_table_chunks(tables: list[list[list[str]]], page_number: int, document_id: str) -> list[TextChunk]:
    """
    Convertit les tableaux en chunks textuels structurés.
    Chaque tableau devient un chunk avec format Markdown.
    """
    chunks = []
    for table_idx, table in enumerate(tables):
        if not table or not table[0]:
            continue

        # Convertir en Markdown
        md_lines = []
        # En-tête
        md_lines.append(" | ".join(str(cell) for cell in table[0]))
        md_lines.append(" | ".join("---" for _ in table[0]))
        # Données
        for row in table[1:]:
            md_lines.append(" | ".join(str(cell) for cell in row))

        table_text = "\n".join(md_lines)
        chunk_id = f"{document_id}-p{page_number}-table{table_idx}"

        # Estimer tokens (approximatif)
        tokenizer = SimpleTokenizer()
        token_count = len(tokenizer.encode(table_text))

        chunks.append(TextChunk(
            chunk_id=chunk_id,
            text=f"[TABLEAU]\n{table_text}",
            page_number=page_number,
            chunk_index=table_idx,
            char_start=0,
            char_end=len(table_text),
            token_count=token_count
        ))

    return chunks