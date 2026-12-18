import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from parallax_bench.adapters.base import Doc
from parallax_bench.adapters.chat import ChatClient
from parallax_bench.config import get_system, redacted_config

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmark/build/make_queries.py"


def response(text, reason="stop"):
    choice = {"message": {"content": text}, "finish_reason": reason}
    return httpx.Response(200, json={"choices": [choice]})


@pytest.mark.parametrize("provider, url", [
    ("openai", "https://api.openai.com/v1/chat/completions"),
    ("gemini", "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"),
])
def test_hosted_answer(monkeypatch, tmp_path, provider, url):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(provider.upper() + "_MODEL", "test-model")
    monkeypatch.setenv(provider.upper() + "_API_KEY", "fixture-key")
    cfg = get_system(provider, ROOT / "systems.example.toml")
    system = cfg.instantiate()
    assert system.describe()["llm"] == {"provider": provider, "model": "test-model"}
    assert "fixture-key" not in json.dumps([system.describe(), redacted_config(cfg.config)])
    replies = iter(["Fourteen days [D1]", "Insufficient evidence [D2]"])

    def post(endpoint, *, headers, json, timeout):
        assert endpoint == url
        assert headers == {"Authorization": "Bearer fixture-key"}
        assert json["model"] == "test-model"
        prompt = json["messages"][0]["content"]
        assert "How many days?" in prompt and "Fourteen days." in prompt
        return response(next(replies))

    monkeypatch.setattr(httpx, "post", post)
    system.index([Doc("D1", "en", "Fourteen days.")], "en")
    system.index([Doc("D1", "cs", "Čtrnáct dnů.")], "cs")
    assert system.generate("unmatched", ["en"], "direct").text == ""
    answer = system.generate("How many days?", ["en", "cs"], "direct")
    assert answer.cited_doc_ids == answer.retrieved_doc_ids == ["D1"]
    assert answer.text == "Fourteen days [D1]"
    assert system.generate("How many days?", ["en"], "direct").cited_doc_ids == []


@pytest.mark.parametrize("bad", [
    httpx.Response(401, text="private details"),
    httpx.Response(200, json={"choices": []}),
    response("partial", "length"),
    response(None),
])
def test_failures(monkeypatch, bad):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        ChatClient("openai", "test")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: bad)
    with pytest.raises(RuntimeError) as error:
        ChatClient("openai", "test").complete("question")
    assert "private details" not in str(error.value)
    assert "fixture-key" not in str(error.value)


@pytest.mark.parametrize("provider", ["openai", "gemini", "anthropic"])
def test_query_builder(monkeypatch, tmp_path, provider):
    out = tmp_path / "queries.jsonl"
    args = [str(SCRIPT), "--data-version", "smoke", "--out", str(out), "--queries-per-doc", "1"]
    replies = iter(['["Question?"]', "Otázka?", "Frage?"] * 10)
    if provider == "anthropic":
        def create(**kwargs):
            assert kwargs["model"] == "claude-opus-5"
            return SimpleNamespace(content=[SimpleNamespace(type="text", text=next(replies))])

        client = SimpleNamespace(messages=SimpleNamespace(create=create))
        monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=lambda: client))
        label = "claude-opus-5"
    else:
        args.extend(["--provider", provider, "--model", "test"])
        monkeypatch.setenv(provider.upper() + "_API_KEY", "fixture-key")
        monkeypatch.setattr(httpx, "post", lambda *a, **kw: response(next(replies)))
        label = provider + "/test"
    monkeypatch.setattr(sys, "argv", args)
    runpy.run_path(str(SCRIPT), run_name="__main__")
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == len((tmp_path / "qrels.txt").read_text().splitlines()) == 30
    assert [r["text"] for r in rows[:3]] == ["Otázka?", "Question?", "Frage?"]
    assert all(r["generator"] == r["translator"] and r["generator"].startswith(label) for r in rows)
