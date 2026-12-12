"""Тесты единого формата промпта и парсеров ответа."""

from llmproject.prompt_format import (
    RERANK_INSTRUCTION,
    build_rerank_prompt,
    parse_partial,
    parse_permutation,
)


def _passages(n=3):
    return [(f"p{i}", f"passage {i} text") for i in range(1, n + 1)]


def test_prompt_contains_query_and_numbered_passages():
    prompt = build_rerank_prompt("what is golgi", _passages(3))
    assert prompt.startswith(RERANK_INSTRUCTION)
    assert "Query: what is golgi" in prompt
    lines = prompt.split("\n")
    assert "1: passage 1 text" in lines[-3]
    assert "3: passage 3 text" in lines[-1]


def test_prompt_is_deterministic():
    a = build_rerank_prompt("q", _passages(2))
    b = build_rerank_prompt("q", _passages(2))
    assert a == b


def test_parse_permutation_strict():
    assert parse_permutation("3,1,2", 3) == [3, 1, 2]
    assert parse_permutation("1,2,3\n", 3) == [1, 2, 3]
    assert parse_permutation("1, 2, 3.", 3) == [1, 2, 3]
    assert parse_permutation("1,2", 3) is None
    assert parse_permutation("1,2,2", 3) is None
    assert parse_permutation("1,2,x", 3) is None
    assert parse_permutation("", 3) is None


def test_parse_partial_completes_and_reports_kept():
    assert parse_partial("3,1,2", 5) == ([3, 1, 2, 4, 5], 3)
    assert parse_partial("2,1", 4) == ([2, 1, 3, 4], 2)
    assert parse_partial("3,1,2,2,99,bad", 4) == ([3, 1, 2, 4], 3)
    assert parse_partial("1,2,3,4", 4) == ([1, 2, 3, 4], 4)


def test_parse_partial_rejects_garbage():
    """Пустой/мусорный ответ — невалиден, а не «оставить как есть»."""
    assert parse_partial("", 4) == ([], 0)
    assert parse_partial("no numbers here", 4) == ([], 0)
