"""Offline similarity properties and public novelty-check routing."""

import json
from io import BytesIO
from math import nextafter

from hypothesis import given, settings, strategies as st
import pytest

from src.core.config import Config
from src.core.novelty_checker import NoveltyChecker


titles = st.text(max_size=200)
coordinates = st.floats(min_value=-1, max_value=1, allow_nan=False, allow_infinity=False)


@settings(max_examples=200)
@given(titles, titles)
def test_jaccard_symmetry_and_range(a, b):
    checker = NoveltyChecker()
    score = checker._jaccard_similarity(a, b)
    assert 0 <= score <= 1
    assert score == checker._jaccard_similarity(b, a)


@settings(max_examples=200)
@given(titles)
def test_jaccard_self_similarity(text):
    assert NoveltyChecker()._jaccard_similarity(f"anchor {text}", f"anchor {text}") == 1


@st.composite
def vector_pairs(draw):
    size = draw(st.integers(min_value=2, max_value=50))
    vectors = st.lists(coordinates, min_size=size, max_size=size)
    return draw(vectors), draw(vectors)


@settings(max_examples=100)
@given(vector_pairs())
def test_cosine_symmetry_and_range(vectors):
    a, b = vectors
    score = NoveltyChecker._cosine_similarity(a, b)
    assert -1 - 1e-9 <= score <= 1 + 1e-9
    assert score == pytest.approx(NoveltyChecker._cosine_similarity(b, a), abs=1e-9)


def test_cosine_reference_cases():
    direction = [1.0, 2.0, 3.0]
    for left, right, expected in (
        (direction, direction, 1.0),
        ([1.0, 0.0], [0.0, 1.0], 0.0),
        (direction, [-1.0, -2.0, -3.0], -1.0),
        ([], [], 0.0),
        (direction, [1.0], 0.0),
    ):
        assert NoveltyChecker._cosine_similarity(left, right) == pytest.approx(expected)


def test_semantic_thresholds_are_inclusive():
    checker = NoveltyChecker()
    similar = checker.SEMANTIC_SIMILAR_THRESHOLD
    exists = checker.SEMANTIC_EXISTS_THRESHOLD
    assert checker._semantic_score_to_status(nextafter(similar, 0.0)) == "novel"
    assert checker._semantic_score_to_status(similar) == "similar"
    assert checker._semantic_score_to_status(nextafter(exists, 0.0)) == "similar"
    assert checker._semantic_score_to_status(exists) == "exists"


@pytest.mark.parametrize("provider,key,embedding_fails,method", [
    ("groq", "fixture-key", False, "jaccard"),
    ("gemini", "", False, "jaccard"),
    ("gemini", "fixture-key", False, "semantic"),
    ("gemini", "fixture-key", True, "jaccard"),
])
def test_public_novelty_check_routes_and_returns_matching_papers(monkeypatch, provider, key, embedding_fails, method):
    checker = NoveltyChecker()
    monkeypatch.setattr(Config, "LLM_PROVIDER", provider)
    monkeypatch.setattr(Config, "LLM_API_KEY", key)
    matching = {"title": "Graph Embeddings", "url": "https://example.invalid/graph"}
    unrelated = {"title": "Tree Indexes", "url": "https://example.invalid/tree"}
    embedding_inputs = []

    def respond(request, timeout):
        if request.full_url.startswith(checker.SEMANTIC_SCHOLAR_URL + "?"):
            return BytesIO(json.dumps({"data": [matching, unrelated]}).encode())
        assert request.full_url.startswith(checker.GEMINI_EMBED_URL + "?")
        title = json.loads(request.data)["content"]["parts"][0]["text"]
        embedding_inputs.append(title)
        if embedding_fails:
            raise OSError("fixture embedding unavailable")
        vector = [1.0, 0.0] if title == matching["title"] else [0.0, 1.0]
        return BytesIO(json.dumps({"embedding": {"values": vector}}).encode())

    monkeypatch.setattr("urllib.request.urlopen", respond)
    result = checker.check(matching["title"])

    assert result == {"status": "exists", "papers": [matching], "max_similarity": 1.0, "method": method}
    if method == "semantic":
        assert embedding_inputs == [matching["title"], matching["title"], unrelated["title"]]
    elif embedding_fails:
        assert embedding_inputs == [matching["title"]]
    else:
        assert embedding_inputs == []
