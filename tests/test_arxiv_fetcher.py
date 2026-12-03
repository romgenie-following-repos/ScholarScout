import urllib.request
from datetime import datetime
from io import BytesIO
from urllib.parse import parse_qs, urlsplit
from xml.etree import ElementTree as ET

from src.core.fetchers.arxiv_fetcher import ArxivFetcher


def test_arxiv_applies_the_date_window_before_the_result_limit(monkeypatch):
    recent_results = [
        (f"newer-{day}", f"2025-02-{day:02d}T12:00:00Z")
        for day in (4, 3, 2, 1)
    ]
    matching_minutes = [
        ("after-window", "2025-01-03T00:09:50Z"),
        ("end-boundary", "2025-01-03T00:09:40Z"),
        ("start-boundary", "2025-01-02T00:03:20Z"),
        ("before-window", "2025-01-02T00:03:10Z"),
    ]
    expected_query = "cat:cs.SE AND submittedDate:[202501020003 TO 202501030009]"
    requests = []

    def respond(url, timeout):
        params = parse_qs(urlsplit(url).query)
        query = params["search_query"][0]
        limit = int(params["max_results"][0])
        requests.append((query, limit))
        results = matching_minutes if query == expected_query else recent_results + matching_minutes
        feed = ET.Element("feed", xmlns="http://www.w3.org/2005/Atom")
        for identifier, published in results[:limit]:
            entry = ET.SubElement(feed, "entry")
            ET.SubElement(entry, "id").text = f"https://arxiv.org/abs/{identifier}"
            ET.SubElement(entry, "published").text = published
            ET.SubElement(entry, "title").text = identifier
            ET.SubElement(entry, "summary").text = "Synthetic abstract"
        return BytesIO(ET.tostring(feed, encoding="utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", respond)
    fetcher = ArxivFetcher(
        start_date=datetime.fromisoformat("2025-01-02T02:03:20+02:00"),
        end_date=datetime.fromisoformat("2025-01-02T19:09:40-05:00"),
    )

    papers = fetcher.fetch_papers("cs.SE", max_results=4)

    assert [(paper.id, paper.submitted_date) for paper in papers] == [
        ("end-boundary", "2025-01-03"),
        ("start-boundary", "2025-01-02"),
    ]
    assert requests == [(expected_query, 4)]
