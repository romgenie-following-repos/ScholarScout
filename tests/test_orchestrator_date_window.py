import json
import urllib.request
from datetime import datetime, timezone
from io import BytesIO
from urllib.parse import parse_qs, urlsplit

from src.core import orchestrator
from src.core.config import Config


def test_widening_an_exhausted_category_keeps_the_next_category_window(
    tmp_path, monkeypatch, mock_llm_client,
):
    start = datetime(2025, 2, 15, tzinfo=timezone.utc)
    end = datetime(2025, 2, 28, 23, 59, 59, tzinfo=timezone.utc)
    cache_file = tmp_path / "papers.json"
    monkeypatch.setattr(Config, "START_DATE", start)
    monkeypatch.setattr(Config, "END_DATE", end)
    monkeypatch.setattr(Config, "CATEGORIES", ["cs.SE", "cs.PL"])
    monkeypatch.setattr(Config, "CACHE_EXPIRY_DAYS", 0)
    monkeypatch.setattr(Config, "CACHE_FILE", cache_file)
    monkeypatch.setattr(Config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(Config, "PROGRESS_FILE", tmp_path / "progress.jsonl")
    monkeypatch.setattr(Config, "get_ideas_per_category", staticmethod(lambda: 1))
    monkeypatch.setenv("SCOUT_FORCE_REFRESH", "0")
    monkeypatch.setattr(orchestrator, "LLMClient", lambda **_options: mock_llm_client)
    monkeypatch.setattr(orchestrator.time, "sleep", lambda _seconds: None)
    cache_file.write_text(json.dumps({
        str(i): {"id": str(i), "title": f"Paper {i}", "category": "cs.SE", "_used_count": 2}
        for i in range(7)
    }))

    queries = []

    def respond(url, timeout):
        queries.append(parse_qs(urlsplit(url).query)["search_query"][0])
        return BytesIO(b'<feed xmlns="http://www.w3.org/2005/Atom"/>')

    monkeypatch.setattr(urllib.request, "urlopen", respond)
    pipeline = orchestrator.Orchestrator()
    pipeline._source_routes["cs"] = ["arXiv"]
    pipeline.run_pipeline()

    assert queries == [
        "cat:cs.SE AND submittedDate:[202502010000 TO 202502282359]",
        "cat:cs.PL AND submittedDate:[202502150000 TO 202502282359]",
    ]
    assert pipeline.all_fetchers["arXiv"].start_date == start
