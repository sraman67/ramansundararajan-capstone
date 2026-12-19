# python -m pip install pytest
# run to test cmd
# python -m pytest -q test_question_cache.py
from question_cache import get_cached_answer, save_cached_answer


def test_question_cache_round_trip(tmp_path):
    db_file = tmp_path / "test_results.db"
    question = "What is retrieval-augmented generation?"
    answer = "It combines retrieval with text generation."

    assert get_cached_answer(question, db_file) is None

    save_cached_answer(question, answer, db_file)

    assert get_cached_answer(question, db_file) == answer


def test_question_cache_matches_whitespace_changes(tmp_path):
    db_file = tmp_path / "test_results.db"
    save_cached_answer("What is RAG?", "A retrieval-augmented generation system.", db_file)

    assert get_cached_answer("  What   is RAG?  ", db_file) == (
        "A retrieval-augmented generation system."
    )
