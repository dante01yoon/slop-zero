from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from proxy.client import ProxySettings, WorkerProxyClient
from worker.core.locking import lock_segments

SLOP = (
    "In today's fast-paced digital world, caching plays a pivotal role in modern systems. It's worth noting "
    "that our cache not only cut latency by 40%, but also fostered seamless growth to 12,500 users. "
    "In conclusion, leveraging a holistic cache unlocks the full potential of every team."
)
CLEAN = (
    "Caching matters. Our cache cut latency by 40%, and we now serve 12500 users. A team that caches "
    "well ships faster pages, spends less on databases, and sleeps through the night more often."
)


class FakeLLMServer:
    """Answers /chat/completions with canned replies; rejects sampling parameters when `strict`."""

    def __init__(self, replies: list[str], strict: bool = False, finish_reason: str = "stop", ollama: bool = False) -> None:
        self.requests: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                # Hosted endpoints may answer unknown paths with a 200 web page
                self.send_response(200)
                self.send_header("Content-Type", "application/json" if ollama else "text/html")
                self.end_headers()
                self.wfile.write(b'{"version": "0.0"}' if ollama else b"<html>version</html>")

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(body)
                if self.path == "/api/chat":
                    message = {"message": {"content": replies.pop(0)}, "done_reason": finish_reason}
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(json.dumps(message).encode())
                    return
                rejected = strict and "temperature" in body
                reply = {} if rejected else {
                    "choices": [{"message": {"content": replies.pop(0)}, "finish_reason": finish_reason}]
                }
                self.send_response(400 if rejected else 200)
                self.end_headers()
                self.wfile.write(json.dumps(reply).encode())

            def log_message(self, *args: object) -> None:
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()


def _client(**settings: str) -> WorkerProxyClient:
    return WorkerProxyClient(ProxySettings(_env_file=None, **settings))


@pytest.fixture(autouse=True)
def _no_cloud_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # As on a machine without the `worker` extra, even when these tests run where it is installed
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    for name in ("COMPUTE_PROVIDER", "GCP_PROJECT_ID", "AWS_INSTANCE_ID", "WORKER_BASE_URL"):
        monkeypatch.delenv(name, raising=False)


async def test_evaluates_in_process_when_nothing_is_configured() -> None:
    client = _client(slop_zero_api_key="left-over-remote-key")

    report = await client.post_json("/v1/evaluate", {"text": SLOP})
    plan = await client.post_json("/v1/suggest-edits", {"text": SLOP})

    assert not report["passed"]
    assert list(report["detectors"]) == ["slop_heuristics"]
    assert "not that a person wrote it" in report["note"]
    assert any("pivotal" in s["matched"] for s in plan["suggestions"])
    assert (await client.status())["worker"]["status"] == "ok"
    assert (await client.stop())["status"] == "RUNNING"


async def test_rewrites_through_an_endpoint_that_rejects_sampling_parameters() -> None:
    llm = FakeLLMServer([f"<think>shorten it</think>\n{CLEAN}"], strict=True)
    client = _client(llm_base_url=llm.url, llm_model="any-model")

    res = await client.post_json(
        "/v1/humanize", {"text": SLOP, "min_similarity": 0.3, "max_lexical_overlap": 0.5}
    )

    assert res["passed"]
    assert res["text"] == CLEAN
    assert res["similarity_method"] == "lexical"
    assert llm.requests[-1]["model"] == "any-model"


async def test_a_rewrite_that_drops_a_number_is_discarded_and_retried() -> None:
    llm = FakeLLMServer([CLEAN.replace("40%", "a lot"), CLEAN])
    client = _client(llm_base_url=llm.url)

    res = await client.post_json(
        "/v1/humanize", {"text": SLOP, "min_similarity": 0.3, "max_lexical_overlap": 0.5}
    )

    assert res["text"] == CLEAN
    assert res["iterations_used"] == 2
    assert "exact terms: 40" in llm.requests[1]["messages"][1]["content"]


@pytest.mark.parametrize(
    ("source", "rewrite", "missing"),
    [
        ("It grew to 12,500 users in 2024.", "In 2024 it reached 12500 users.", []),
        ("Subió a 1.250 usuarios.", "Llegó a 1250 usuarios.", []),
        ("We fixed 3 bugs in 80GB of logs.", "Three bugs hid in 80 GB of logs.", []),
        ("Latency fell 12.5%.", "Latency fell 125%.", ["12.5"]),
        ("GPT4 answered 42 times.", "The model answered often.", ["42"]),
    ],
)
def test_numbers_must_survive(source: str, rewrite: str, missing: list[str]) -> None:
    assert lock_segments(source).verify_preserved(rewrite, []) == missing


async def test_ollama_gets_a_bounded_context_and_must_not_truncate() -> None:
    llm = FakeLLMServer([CLEAN], ollama=True)

    res = await _client(llm_base_url=llm.url).post_json(
        "/v1/humanize", {"text": SLOP, "min_similarity": 0.3, "max_lexical_overlap": 0.5}
    )

    assert res["text"] == CLEAN
    assert llm.requests[0]["options"]["num_ctx"] == 4096
    assert llm.requests[0]["truncate"] is False
    assert llm.requests[0]["keep_alive"] == "0"
    assert 0 < llm.requests[0]["options"]["num_predict"] < 4096


async def test_text_that_does_not_fit_the_context_never_reaches_ollama() -> None:
    llm = FakeLLMServer([], ollama=True)

    with pytest.raises(RuntimeError, match="413.*LLM_CONTEXT_TOKENS"):
        await _client(llm_base_url=llm.url).post_json("/v1/humanize", {"text": SLOP * 60})

    assert llm.requests == []


async def test_unreachable_or_truncating_llm_is_reported_not_returned() -> None:
    with pytest.raises(RuntimeError, match=r"502.*127\.0\.0\.1:9/v1 \(m\) failed"):
        await _client(llm_base_url="http://127.0.0.1:9/v1", llm_model="m").post_json(
            "/v1/humanize", {"text": SLOP}
        )

    truncating = FakeLLMServer(["Caching mat"], finish_reason="length")
    with pytest.raises(RuntimeError, match="token limit"):
        await _client(llm_base_url=truncating.url).post_json("/v1/humanize", {"text": SLOP})
