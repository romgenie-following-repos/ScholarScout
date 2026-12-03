import json
import urllib.request
from datetime import datetime, timezone
from io import BytesIO

from src.core.fetchers.dblp_fetcher import DBLPFetcher


def test_dblp_applies_both_bounds_when_only_the_publication_year_is_known(monkeypatch):
    snapshot = [
        ("older", "2023"),
        ("first", "2024"),
        ("last", "2025"),
        ("newer", "2026"),
        ("undated", ""),
    ]
    hits = [
        {"info": {"key": title, "title": title, "year": year}}
        for title, year in snapshot
    ]
    requests = []

    def respond(request, timeout):
        requests.append(request.full_url)
        return BytesIO(json.dumps({"result": {"hits": {"hit": hits}}}).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", respond)
    fetcher = DBLPFetcher(
        start_date=datetime(2024, 6, 1, tzinfo=timezone.utc),
        end_date=datetime(2025, 2, 1, tzinfo=timezone.utc),
    )

    papers = fetcher.fetch_papers("cs.SE", max_results=10)

    assert [(paper.id, paper.submitted_date) for paper in papers] == [
        ("DBLP:first", "2024-01-01"),
        ("DBLP:last", "2025-01-01"),
        ("DBLP:undated", ""),
    ]
    assert len(requests) == 1
