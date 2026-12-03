import json
import urllib.request
from datetime import datetime, timezone
from io import BytesIO
from urllib.parse import parse_qs, urlsplit

from src.core import orchestrator
from src.core.config import Config


def test_category_fetches_keep_their_requested_windows(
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
    monkeypatch.setattr(Config, "OUTPUT_CSV", tmp_path / "ideas.csv")
    monkeypatch.setattr(Config, "SNAPSHOT_FILE", tmp_path / "snapshot.json")
    monkeypatch.setattr(Config, "get_ideas_per_category", staticmethod(lambda: 1))
    monkeypatch.setenv("SCOUT_FORCE_REFRESH", "0")
    monkeypatch.setattr(orchestrator, "LLMClient", lambda **_options: mock_llm_client)
    monkeypatch.setattr(orchestrator.time, "sleep", lambda _seconds: None)
    exhausted = {
        str(i): {
            "id": str(i), "title": f"Paper {i}", "category": "cs.SE", "_used_count": 2,
            "submitted": start.date().isoformat() if i < 3 else end.date().isoformat(),
        }
        for i in range(7)
    }
    outside_window = {
        f"{label}-{i}": {
            "id": f"{label}-{i}", "title": f"Paper {label} {i}", "category": "cs.PL",
            "submitted": submitted, "_used_count": 0,
        }
        for label, submitted in (("before", "2025-02-14"), ("after", "2025-03-01"))
        for i in range(7)
    }
    cache = exhausted | outside_window
    cache_file.write_text(json.dumps(cache), encoding="utf-8")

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
    assert json.loads(cache_file.read_text(encoding="utf-8")) == cache
