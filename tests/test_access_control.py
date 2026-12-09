import tempfile
import unittest
from uuid import uuid4

from qdrant_client import QdrantClient, models

from rag.rag import PolitiqueAccesDocuments, normaliser_liste_autorisations


class TestControleAccesDocuments(unittest.TestCase):
    def setUp(self):
        self.temporaire = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporaire.cleanup)
        self.client = QdrantClient(path=self.temporaire.name)
        self.addCleanup(self.client.close)
        self.collection = "test_acces"
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=models.VectorParams(
                size=2, distance=models.Distance.COSINE
            ),
        )
        self.client.upsert(
            collection_name=self.collection,
            points=[
                models.PointStruct(
                    id=str(uuid4()), vector=[1.0, 0.0],
                    payload={"document_id": "doc-alice", "utilisateurs_autorises": ["alice"]},
                ),
                models.PointStruct(
                    id=str(uuid4()), vector=[0.9, 0.1],
                    payload={"document_id": "doc-bob", "utilisateurs_autorises": ["bob"]},
                ),
                models.PointStruct(
                    id=str(uuid4()), vector=[0.8, 0.2],
                    payload={"document_id": "doc-sans-acl"},
                ),
            ],
            wait=True,
        )

    def rechercher_pour(self, utilisateur):
        return self.client.query_points(
            collection_name=self.collection,
            query=[1.0, 0.0],
            query_filter=PolitiqueAccesDocuments.filtre_qdrant(
                utilisateur, models
            ),
            limit=10,
            with_payload=True,
        ).points

    def test_un_utilisateur_ne_retrouve_que_ses_documents(self):
        points = self.rechercher_pour("alice")
        self.assertEqual([point.payload["document_id"] for point in points], ["doc-alice"])

    def test_un_document_d_un_autre_utilisateur_est_refuse(self):
        points = self.rechercher_pour("charlie")
        self.assertEqual(points, [])

    def test_un_document_sans_acl_est_refuse_par_defaut(self):
        points = self.rechercher_pour("alice")
        self.assertNotIn("doc-sans-acl", [point.payload["document_id"] for point in points])

    def test_acl_insensible_a_la_casse_et_separee_par_point_virgule(self):
        acl = normaliser_liste_autorisations("Alice; BOB")
        self.assertEqual(acl, ["alice", "bob"])
        self.assertTrue(PolitiqueAccesDocuments.autorise(
            "ALICE", {"utilisateurs_autorises": acl}
        ))

    def test_identifiant_absent_est_refuse(self):
        with self.assertRaises(ValueError):
            PolitiqueAccesDocuments.filtre_qdrant("", models)


if __name__ == "__main__":
    unittest.main()
