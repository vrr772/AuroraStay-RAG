import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


path = Path(__file__).resolve().parents[1] / "backend_files" / "rag_utils.py"
spec = importlib.util.spec_from_file_location("rag_utils", path)
rag_utils = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rag_utils)


class CoverageTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            SimpleNamespace(
                page_content="ASH-MIA Brickell, Miami FL: Fitness and pool availability varies.",
                metadata={"source": "policy.pdf"},
            )
        ]

    def test_missing_property_and_amenity_are_identified_without_claiming_unavailability(self):
        query = "Does Austin North have a pool and cabana?"
        result = rag_utils.corpus_coverage(query, self.chunks, "Austin North", ["pool", "cabana"])
        self.assertIn('"Austin North"', result)
        self.assertIn('"cabana"', result)
        self.assertIn("not proof about actual hotel offerings", result)

    def test_does_not_flag_property_with_equivalent_words_or_available_amenity(self):
        query = "Does Miami Brickell have a pool and cabana?"
        self.assertIsNone(
            rag_utils.corpus_coverage(query, self.chunks, "Miami Brickell", ["pool", "cabana"])
        )
        self.assertIsNone(
            rag_utils.corpus_coverage("Does Austin North have a pool?", self.chunks, "Austin North", ["pool"])
        )

    def test_rejects_nonverbatim_or_malformed_model_terms(self):
        with self.assertRaises(ValueError):
            rag_utils.corpus_coverage("Does Austin North have a pool?", self.chunks, "Dallas", ["pool"])
        with self.assertRaises(ValueError):
            rag_utils.corpus_coverage("Does Austin North have a pool?", self.chunks, "Austin North", "pool")

    def test_coverage_counts_toward_requested_evidence_limit(self):
        chunks = self.chunks

        class Store:
            index = SimpleNamespace(ntotal=len(chunks))
            index_to_docstore_id = {0: 0}
            docstore = SimpleNamespace(search=lambda index: chunks[index])

            def similarity_search_with_score(self, query, k):
                return [(chunks[0], 0.0)]

        rewrite = {
            "queries": ["pool availability", "hotel amenities", "cabana reservations"],
            "property_name": "Austin North",
            "amenities": ["pool", "cabana"],
        }
        with patch.object(rag_utils, "retrieval_models", return_value=(object(), object())):
            with patch.object(rag_utils, "json_reply", side_effect=[rewrite, {"ids": [0]}]):
                result = rag_utils.retrieve("Does Austin North have a pool and cabana?", k=1, vectorstore=Store())
        self.assertEqual(len(result), 1)
        self.assertIn("Derived index-coverage check", result[0])


if __name__ == "__main__":
    unittest.main()
