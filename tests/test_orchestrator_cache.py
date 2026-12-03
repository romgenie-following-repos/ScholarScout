import json

from src.core import orchestrator
from src.core.config import Config


def test_failed_cache_write_preserves_the_previous_snapshot(
    tmp_path, monkeypatch, mock_llm_client,
):
    cache_file = tmp_path / "papers.json"
    monkeypatch.setattr(Config, "CACHE_EXPIRY_DAYS", 0)
    monkeypatch.setattr(Config, "CACHE_FILE", cache_file)
    monkeypatch.setattr(Config, "PROGRESS_FILE", tmp_path / "progress.jsonl")
    monkeypatch.setattr(orchestrator, "LLMClient", lambda **_options: mock_llm_client)

    previous = {"previous": {"title": "Café", "submitted": "2025-02-15"}}
    cache_file.write_text(json.dumps(previous, ensure_ascii=False), encoding="utf-8")
    previous_bytes = cache_file.read_bytes()
    events = []
    pipeline = orchestrator.Orchestrator(emit_fn=events.append)

    pipeline.save_cache({"incomplete": {"title": "Another paper", "invalid": object()}})

    assert [event["event"] for event in events] == ["cache_error"]
    assert cache_file.read_bytes() == previous_bytes
    assert pipeline.load_cache() == previous

    updated = {"updated": {"title": "Résumé", "submitted": "2025-02-16"}}
    pipeline.save_cache(updated)
    assert pipeline.load_cache() == updated
    assert not list(tmp_path.glob(".papers.json.*"))
