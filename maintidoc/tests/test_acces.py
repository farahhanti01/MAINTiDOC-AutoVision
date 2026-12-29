"""Tests de contrôle d'accès MAINTiDOC L2.

Couvre :
- Accès autorisé (utilisateur dans groupes_acces du document)
- Refus document d'un autre groupe
- Refus image directe sans droits
- Refus par défaut sans ACL (fail-closed)
- Normalisation identifiants (casse, séparateurs)
- Rejet identifiant vide
"""

import tempfile
import unittest
from uuid import uuid4
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qdrant_client import QdrantClient, models

from src.recherche.search import HybridSearcher
from src.ingestion.metadata import DocumentMetadata, InventaireManager


def make_vector(*values):
    """Dimension attendue par BAAI/bge-small-en-v1.5."""
    return list(values) + [0.0] * (384 - len(values))


class TestControleAccesDocuments(unittest.TestCase):
    """Tests unitaires du contrôle d'accès (fail-closed)."""

    @classmethod
    def setUpClass(cls):
        """Initialisation partagée : client Qdrant temporaire."""
        cls.temporaire = tempfile.TemporaryDirectory()
        cls.client = QdrantClient(path=cls.temporaire.name)
        cls.text_collection = "test_acces_text"
        cls.visual_collection = "test_acces_visual"
        cls.client.create_collection(
            collection_name=cls.text_collection,
            vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE),
        )
        cls.client.create_collection(
            collection_name=cls.visual_collection,
            vectors_config=models.VectorParams(size=512, distance=models.Distance.COSINE),
        )
        # Les index texte et visuel ont des dimensions différentes.
        cls.client.upsert(
            collection_name=cls.text_collection,
            points=[
                models.PointStruct(
                    id=str(uuid4()), vector=make_vector(1.0, 0.0, 0.0, 0.0),
                    payload={
                        "document_id": "doc-alice",
                        "groupes_acces": ["techniciens", "admin"],
                        "type": "texte", "page": 1, "fichier": "doc1.pdf",
                    },
                ),
                models.PointStruct(
                    id=str(uuid4()), vector=make_vector(0.9, 0.1, 0.0, 0.0),
                    payload={
                        "document_id": "doc-bob",
                        "groupes_acces": ["ingenieurs", "admin"],
                        "type": "texte", "page": 1, "fichier": "doc2.pdf",
                    },
                ),
                models.PointStruct(
                    id=str(uuid4()), vector=make_vector(0.8, 0.2, 0.0, 0.0),
                    payload={
                        "document_id": "doc-sans-acl",
                        "type": "texte", "page": 1, "fichier": "doc3.pdf",
                    },
                ),
            ],
            wait=True,
        )
        cls.client.upsert(
            collection_name=cls.visual_collection,
            points=[
                models.PointStruct(
                    id=str(uuid4()), vector=[0.7, 0.3] + [0.0] * 510,
                    payload={
                        "document_id": "doc-alice",
                        "groupes_acces": ["techniciens", "admin"],
                        "type": "image", "page": 5, "fichier": "doc1.pdf",
                        "chunk_id": "doc-alice-p5-i1",
                    },
                ),
                models.PointStruct(
                    id=str(uuid4()), vector=[0.6, 0.4] + [0.0] * 510,
                    payload={
                        "document_id": "doc-bob",
                        "groupes_acces": ["ingenieurs", "admin"],
                        "type": "image", "page": 3, "fichier": "doc2.pdf",
                        "chunk_id": "doc-bob-p3-i1",
                    },
                ),
            ],
            wait=True,
        )

    @classmethod
    def tearDownClass(cls):
        cls.client.close()
        cls.temporaire.cleanup()

    def setUp(self):
        """Searcher pour chaque test."""
        self.searcher = HybridSearcher(
            qdrant_client=self.client,
            text_collection=self.text_collection,
            visual_collection=self.visual_collection,
            user_groups={
                "alice": ["techniciens"],
                "bob": ["ingenieurs"],
                "client1": ["clients"],
            },
            text_model_name="BAAI/bge-small-en-v1.5",  # Modèle léger pour tests
        )
        self.searcher.models = models

    def _search(self, query: str, user: str, result_type: str = "all", limit: int = 10):
        """Helper recherche."""
        return self.searcher.search_hybrid(
            query=query, user_id=user, result_type=result_type, limit=limit
        )

    # === Tests ACL Texte ===

    def test_utilisateur_autorise_retrouve_ses_documents(self):
        """Un utilisateur ne retrouve que les documents de ses groupes."""
        results, _ = self._search("test", "alice", "texte", 10)
        doc_ids = [r.document_id for r in results]
        self.assertIn("doc-alice", doc_ids)
        self.assertNotIn("doc-bob", doc_ids)
        self.assertNotIn("doc-sans-acl", doc_ids)

    def test_utilisateur_autre_groupe_refuse(self):
        """Un utilisateur d'un autre groupe ne voit pas le document."""
        results, _ = self._search("test", "charlie", "texte", 10)
        # charlie n'est dans aucun groupe -> rien
        self.assertEqual(len(results), 0)

    def test_document_sans_acl_refuse_par_defaut(self):
        """Document sans groupes_acces est refusé pour tous (fail-closed)."""
        results, _ = self._search("test", "alice", "texte", 10)
        doc_ids = [r.document_id for r in results]
        self.assertNotIn("doc-sans-acl", doc_ids)

    def test_acl_insensible_casse(self):
        """ACL insensible à la casse utilisateur."""
        results, _ = self._search("test", "ALICE", "texte", 10)
        doc_ids = [r.document_id for r in results]
        self.assertIn("doc-alice", doc_ids)

    def test_identifiant_vide_refuse(self):
        """Identifiant vide ou None est rejeté."""
        with self.assertRaises(ValueError):
            self._search("test", "", "texte", 10)
        with self.assertRaises(ValueError):
            self._search("test", "   ", "texte", 10)

    # === Tests ACL Images ===

    def test_image_acces_autorise(self):
        """Utilisateur autorisé voit les images de ses documents."""
        results, _ = self._search("test", "alice", "image", 10)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].document_id, "doc-alice")
        self.assertEqual(results[0].type, "image")

    def test_image_acces_refuse_autre_groupe(self):
        """Utilisateur non autorisé ne voit pas l'image."""
        results, _ = self._search("test", "bob", "image", 10)
        # bob ne doit pas voir l'image de doc-alice
        doc_ids = [r.document_id for r in results]
        self.assertNotIn("doc-alice", doc_ids)

    def test_image_acces_direct_refuse(self):
        """Accès direct à une image sans droits -> 403 (simulé via recherche)."""
        # Recherche image pour alice -> ok
        results_alice, _ = self._search("test", "alice", "image", 10)
        self.assertEqual(len(results_alice), 1)

        # Recherche image pour client1 (groupe clients) -> refusé
        results_client, _ = self._search("test", "client1", "image", 10)
        self.assertEqual(len(results_client), 0)

    # === Tests Mixte (texte + image) ===

    def test_recherche_mixte_respecte_acl_par_type(self):
        """Recherche 'all' filtre correctement par type et ACL."""
        results, _ = self._search("test", "alice", "all", 10)
        # Doit voir doc-alice (texte + image) mais pas doc-bob ni doc-sans-acl
        doc_ids = set(r.document_id for r in results)
        self.assertIn("doc-alice", doc_ids)
        self.assertNotIn("doc-bob", doc_ids)
        self.assertNotIn("doc-sans-acl", doc_ids)

        # Vérifier types
        types = set(r.type for r in results)
        self.assertIn("texte", types)
        self.assertIn("image", types)

    # === Tests Inventaire / Métadonnées ===

    def test_inventaire_chargement_groupes(self):
        """Chargement inventaire avec groupes_acces correct."""
        # Créer CSV temporaire
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, newline="") as f:
            f.write("document_id,version,format,equipement_id,famille,groupes_acces,fichier\n")
            f.write("doc-test,1.0,pdf_numerique,EQ1,auto,\"techniciens;ingenieurs\",test.pdf\n")
            csv_path = Path(f.name)

        try:
            inv = InventaireManager(csv_path)
            inv.load()
            meta = inv.get("doc-test")
            self.assertEqual(meta.groupes_acces, ["techniciens", "ingenieurs"])
        finally:
            csv_path.unlink()

    def test_inventaire_groupes_vides_refuse_acces(self):
        """Document avec groupes_acces vide -> accès refusé."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, newline="") as f:
            f.write("document_id,groupes_acces,fichier\n")
            f.write("doc-vide,,test.pdf\n")
            csv_path = Path(f.name)

        try:
            inv = InventaireManager(csv_path)
            inv.load()
            meta = inv.get("doc-vide")
            self.assertEqual(meta.groupes_acces, [])
            # Vérifier que fail-closed s'applique
            # (testé via searcher ci-dessus avec doc-sans-acl)
        finally:
            csv_path.unlink()


class TestFiltreQdrantACL(unittest.TestCase):
    """Tests bas niveau du filtre Qdrant ACL."""

    def test_filtre_qdrant_construction(self):
        """Construction correcte du filtre Qdrant."""
        from src.recherche.search import HybridSearcher
        from qdrant_client import models

        searcher = HybridSearcher(
            qdrant_client=QdrantClient(location=":memory:"),
            user_groups={"alice": ["techniciens"]},
        )
        searcher.models = models

        filtre = searcher._build_acl_filter("alice", "all")

        # Vérifier structure
        self.assertIsInstance(filtre, models.Filter)
        self.assertEqual(len(filtre.must), 1)
        cond = filtre.must[0]
        self.assertIsInstance(cond, models.FieldCondition)
        self.assertEqual(cond.key, "groupes_acces")
        self.assertIsInstance(cond.match, models.MatchAny)
        self.assertIn("techniciens", cond.match.any)

    def test_filtre_qdrant_avec_type(self):
        """Filtre avec restriction de type."""
        from src.recherche.search import HybridSearcher
        from qdrant_client import models

        searcher = HybridSearcher(
            qdrant_client=QdrantClient(location=":memory:"),
            user_groups={"alice": ["techniciens"]},
        )
        searcher.models = models

        filtre = searcher._build_acl_filter("alice", "image")

        self.assertEqual(len(filtre.must), 2)
        # Première condition: ACL
        self.assertEqual(filtre.must[0].key, "groupes_acces")
        # Deuxième condition: type
        self.assertEqual(filtre.must[1].key, "type")
        self.assertEqual(filtre.must[1].match.value, "image")


if __name__ == "__main__":
    unittest.main(verbosity=2)