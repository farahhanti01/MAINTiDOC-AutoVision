"""Gestion des métadonnées et inventaire pour l'ingestion."""

import csv
import json
import hashlib
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, asdict
from datetime import datetime


@dataclass
class DocumentMetadata:
    """Métadonnées complètes d'un document."""
    document_id: str
    version: str
    format: str  # pdf_numerique, pdf_scanne, etc.
    equipement_id: str
    famille: str  # automobile, climatisation, etc.
    groupes_acces: list[str]  # ex: ["techniciens", "ingenieurs"]
    fichier: str
    constructeur: str = ""
    modele: str = ""
    annee: str = ""
    langue: str = "fr"
    pages_estimees: int = 0
    notes: str = ""
    sha256: str = ""
    date_ingestion: str = ""

    def to_qdrant_payload(self) -> dict:
        """Convertit en payload Qdrant (aplatit les listes)."""
        payload = asdict(self)
        # Qdrant n'accepte pas les listes dans les filtres simples, on sérialise
        payload["groupes_acces"] = ",".join(self.groupes_acces)
        return payload

    @classmethod
    def from_qdrant_payload(cls, payload: dict) -> "DocumentMetadata":
        """Reconstruit depuis un payload Qdrant."""
        data = payload.copy()
        if "groupes_acces" in data and isinstance(data["groupes_acces"], str):
            data["groupes_acces"] = [g.strip() for g in data["groupes_acces"].split(",") if g.strip()]
        return cls(**data)


class InventaireManager:
    """Gère l'inventaire CSV des documents."""

    REQUIRED_COLUMNS = [
        "document_id", "version", "format", "equipement_id",
        "famille", "groupes_acces", "fichier"
    ]

    def __init__(self, csv_path: Path):
        self.csv_path = Path(csv_path)
        self._cache: dict[str, DocumentMetadata] = {}
        self._loaded = False

    def load(self) -> dict[str, DocumentMetadata]:
        """Charge l'inventaire depuis le CSV."""
        if self._loaded:
            return self._cache

        if not self.csv_path.exists():
            raise FileNotFoundError(f"Inventaire introuvable: {self.csv_path}")

        with self.csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Normaliser les clés
                row = {k.strip().lower(): v.strip() for k, v in row.items() if v and v.strip()}

                # Parser groupes_acces
                groupes = []
                if "groupes_acces" in row:
                    groupes = [g.strip() for g in row["groupes_acces"].split(";") if g.strip()]

                meta = DocumentMetadata(
                    document_id=row.get("document_id", ""),
                    version=row.get("version", "1.0"),
                    format=row.get("format", "pdf_numerique"),
                    equipement_id=row.get("equipement_id", ""),
                    famille=row.get("famille", "automobile"),
                    groupes_acces=groupes,
                    fichier=row.get("fichier", ""),
                    constructeur=row.get("constructeur", ""),
                    modele=row.get("modele", ""),
                    annee=row.get("annee", ""),
                    langue=row.get("langue", "fr"),
                    pages_estimees=int(row.get("pages_estimees", 0)) if row.get("pages_estimees", "").isdigit() else 0,
                    notes=row.get("notes", ""),
                )
                self._cache[meta.document_id] = meta

        self._loaded = True
        return self._cache

    def get(self, document_id: str) -> Optional[DocumentMetadata]:
        """Récupère les métadonnées d'un document."""
        if not self._loaded:
            self.load()
        return self._cache.get(document_id)

    def get_by_filename(self, filename: str) -> Optional[DocumentMetadata]:
        """Récupère par nom de fichier (insensible à la casse)."""
        if not self._loaded:
            self.load()
        filename_lower = filename.lower()
        for meta in self._cache.values():
            if meta.fichier.lower() == filename_lower:
                return meta
        return None

    def compute_sha256(self, file_path: Path) -> str:
        """Calcule le SHA256 d'un fichier."""
        with file_path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    def enrich_with_file_info(self, corpus_dir: Path) -> int:
        """Enrichit les métadonnées avec info fichiers réels (SHA256, date)."""
        if not self._loaded:
            self.load()

        updated = 0
        for meta in self._cache.values():
            file_path = corpus_dir / meta.fichier
            if file_path.exists():
                sha = self.compute_sha256(file_path)
                if meta.sha256 != sha:
                    meta.sha256 = sha
                    meta.date_ingestion = datetime.now().isoformat()
                    updated += 1
        return updated

    def save(self, output_path: Optional[Path] = None):
        """Sauvegarde l'inventaire (optionnel, pour mise à jour)."""
        path = output_path or self.csv_path
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "document_id", "version", "format", "equipement_id",
                "famille", "groupes_acces", "fichier", "constructeur",
                "modele", "annee", "langue", "pages_estimees", "notes",
                "sha256", "date_ingestion"
            ])
            writer.writeheader()
            for meta in self._cache.values():
                row = asdict(meta)
                row["groupes_acces"] = ";".join(meta.groupes_acces)
                writer.writerow(row)


def load_inventaire_json(json_path: Path) -> dict[str, DocumentMetadata]:
    """Charge un inventaire depuis JSON (format flexible)."""
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    documents = []
    if isinstance(data, dict) and "documents" in data:
        documents = data["documents"]
    elif isinstance(data, list):
        documents = data
    elif isinstance(data, dict):
        documents = [{"document_id": k, **v} for k, v in data.items()]

    result = {}
    for doc in documents:
        groupes = doc.get("groupes_acces", [])
        if isinstance(groupes, str):
            groupes = [g.strip() for g in groupes.split(";") if g.strip()]
        elif not isinstance(groupes, list):
            groupes = []

        meta = DocumentMetadata(
            document_id=doc.get("document_id", doc.get("fichier", "").replace(".pdf", "")),
            version=doc.get("version", "1.0"),
            format=doc.get("format", "pdf_numerique"),
            equipement_id=doc.get("equipement_id", ""),
            famille=doc.get("famille", "automobile"),
            groupes_acces=groupes,
            fichier=doc.get("fichier", ""),
            constructeur=doc.get("constructeur", ""),
            modele=doc.get("modele", ""),
            annee=doc.get("annee", ""),
            langue=doc.get("langue", "fr"),
            pages_estimees=doc.get("pages_estimees", 0),
            notes=doc.get("notes", ""),
        )
        result[meta.document_id] = meta

    return result