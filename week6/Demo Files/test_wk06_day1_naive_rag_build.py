import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from wk06_day1_naive_rag_build import (
    RagSettings,
    ask_rag,
    chunk_documents,
    index_signature,
    load_cached_index,
    save_cached_index,
    validate_settings,
)


class ChunkingTests(unittest.TestCase):
    def test_character_chunks_use_requested_overlap(self):
        settings = RagSettings(chunking="character", chunk_size=4, overlap=1)

        chunks = chunk_documents({"policy": "abcdefgh"}, settings)

        self.assertEqual(
            ["abcd", "defg", "gh"],
            [chunk["text"] for chunk in chunks],
        )
        self.assertEqual(
            ["policy#0", "policy#1", "policy#2"],
            [chunk["chunk_id"] for chunk in chunks],
        )

    def test_sentence_and_section_chunking_create_stable_ids(self):
        sentence_settings = RagSettings(chunking="sentence")
        section_settings = RagSettings(chunking="section")
        docs = {"policy": "# Policy\n\n## One\nFirst sentence. Second sentence.\n\n## Two\nAnother fact."}

        sentences = chunk_documents(docs, sentence_settings)
        sections = chunk_documents(docs, section_settings)

        self.assertEqual(["policy#0", "policy#1", "policy#2"], [c["chunk_id"] for c in sentences])
        self.assertEqual(["policy#0", "policy#1"], [c["chunk_id"] for c in sections])

    def test_non_character_chunk_settings_do_not_change_index_signature(self):
        first = RagSettings(chunking="section", chunk_size=500, overlap=50)
        second = RagSettings(chunking="section", chunk_size=1000, overlap=200)

        self.assertEqual(index_signature(first), index_signature(second))

    def test_invalid_character_overlap_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_settings(RagSettings(chunk_size=50, overlap=50))

    def test_cached_index_round_trips_settings_and_corpus_fingerprint(self):
        settings = RagSettings(chunking="sentence")
        index = [
            {
                "chunk_id": "policy#0",
                "source": "policy",
                "text": "Policy detail.",
                "embedding": [1.0, 0.0],
            }
        ]
        with TemporaryDirectory() as temp_dir:
            cache_path = Path(temp_dir) / "index.json"
            with patch(
                "wk06_day1_naive_rag_build.index_cache_path",
                return_value=cache_path,
            ):
                save_cached_index(settings, index)
                loaded = load_cached_index(settings)

        self.assertIsNotNone(loaded)
        self.assertEqual(index, loaded)

    def test_ask_rag_uses_selected_settings_and_reports_retrieval(self):
        client = SimpleNamespace(
            embeddings=SimpleNamespace(
                create=Mock(
                    return_value=SimpleNamespace(
                        data=[SimpleNamespace(embedding=[1.0, 0.0])],
                        usage=SimpleNamespace(prompt_tokens=5),
                    )
                )
            ),
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=Mock(
                        return_value=SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    message=SimpleNamespace(
                                        content="The policy says yes [policy#0]."
                                    )
                                )
                            ],
                            usage=SimpleNamespace(
                                prompt_tokens=20,
                                completion_tokens=8,
                            ),
                        )
                    )
                )
            ),
        )
        index = [
            {
                "chunk_id": "policy#0",
                "source": "policy",
                "text": "The policy says yes.",
                "embedding": [1.0, 0.0],
            }
        ]
        settings = RagSettings(top_k=1, temperature=0.4)

        with patch("wk06_day1_naive_rag_build.h.get_client", return_value=client):
            result = ask_rag("Does policy allow this?", index, settings)

        client.chat.completions.create.assert_called_once()
        call = client.chat.completions.create.call_args.kwargs
        self.assertEqual("gpt-4o-mini", call["model"])
        self.assertEqual(0.4, call["temperature"])
        self.assertIn("[policy#0]", call["messages"][1]["content"])
        self.assertEqual(["policy#0"], [hit["chunk_id"] for hit in result["hits"]])
        self.assertEqual(5, result["embed_tokens"])
        self.assertEqual(20, result["tokens_in"])
        self.assertEqual(8, result["tokens_out"])
        self.assertFalse(result["checks"]["invalid_cites"])


if __name__ == "__main__":
    unittest.main()
