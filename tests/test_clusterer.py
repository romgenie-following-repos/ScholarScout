"""Offline behavior of the review-mode paper clusterer."""
import pytest

from src.core.clusterer import PaperClusterer
from src.core.config import Config
from src.core.models import Paper


def make_paper(title: str, abstract: str = "", category: str = "cs.AI") -> Paper:
    return Paper(
        id=f"test_{title}",
        title=title,
        category=category,
        authors="Author A",
        abstract=abstract,
        link="https://example.test/paper",
        submitted_date="2026-01-01",
        source="test",
        citations=0,
    )


@pytest.mark.parametrize("paper_count", [0, 1, 2, 3])
def test_at_or_below_cluster_limit_preserves_each_paper(paper_count):
    papers = [
        make_paper("Sparse attention", category="cs.CL"),
        make_paper("Robotics sensors", category="cs.RO"),
        make_paper("Graph evaluation"),
    ]
    expected = [
        {"name": "cs.CL", "papers": [papers[0]], "keywords": []},
        {"name": "cs.RO", "papers": [papers[1]], "keywords": []},
        {"name": "cs.AI", "papers": [papers[2]], "keywords": []},
    ]

    assert PaperClusterer().cluster(papers[:paper_count], n_clusters=3) == expected[:paper_count]


def test_keyword_clusters_preserve_membership_and_use_the_smallest_fallback(monkeypatch):
    monkeypatch.setattr(Config, "LLM_API_KEY", "")
    attention = make_paper("Transformers attention", "semantic models")
    sensors = make_paper("Robotics sensors", "robot control")
    translation = make_paper("Transformers translation", "semantic models")
    navigation = make_paper("Robotics navigation", "robot control")
    optimization = make_paper("Transformers optimization", "semantic models")
    unmatched = make_paper("River algae", "aquatic biology")

    groups = PaperClusterer().cluster(
        [attention, sensors, translation, navigation, optimization, unmatched], n_clusters=2,
    )

    assert [group["papers"] for group in groups] == [
        [attention, translation, optimization],
        [sensors, navigation, unmatched],
    ]
    assert [group["name"] for group in groups] == ["Transformers attention", "Robotics sensors"]
    assert [group["keywords"][0] for group in groups] == ["transformers", "robotics"]
