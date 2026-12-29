"""record_systemone.py against a stubbed server: what it writes, and when it refuses to."""

import http.server
import importlib.util
import io
import json
import pathlib
import socket
import threading
import urllib.error
from typing import ClassVar

import pytest

SCRIPT = pathlib.Path(__file__).parents[2] / "examples/notebooks/fixtures/systemone/record_systemone.py"


@pytest.fixture
def recorder():
    spec = importlib.util.spec_from_file_location("record_systemone", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(recorder, monkeypatch, tmp_path, reply):
    """Run the recorder with ``reply(body)`` standing in for the server."""
    monkeypatch.setattr(recorder, "post", lambda url, body, timeout, api_key: reply(body))
    code = recorder.main(["--out-dir", str(tmp_path), "--url", "https://secret-host.internal/v1?token=abc"])
    return code, sorted(p.name for p in tmp_path.iterdir())


def answer_all(body):
    return {"model": "m-1", "answers": {q: {"type": "noul", "noul": 0.7} for q in body["questions"]}}


def test_writes_model_and_version_but_not_the_endpoint(recorder, monkeypatch, tmp_path):
    code, files = run(recorder, monkeypatch, tmp_path, answer_all)
    assert (code, files) == (0, ["provenance.json", "responses.jsonl"])
    provenance = (tmp_path / "provenance.json").read_text()
    assert "secret-host" not in provenance and "token" not in provenance
    assert json.loads(provenance)["model_id"] == "m-1"


def test_a_refusal_is_recorded_as_missing(recorder, monkeypatch, tmp_path):
    calls = {"n": 0}

    def reply(body):
        calls["n"] += 1
        if calls["n"] == 1:
            raise urllib.error.HTTPError("u", 422, "Unprocessable", {}, io.BytesIO(b"cannot decide"))
        return answer_all(body)

    code, _ = run(recorder, monkeypatch, tmp_path, reply)
    assert code == 0
    first = json.loads((tmp_path / "responses.jsonl").read_text().splitlines()[0])
    assert first["response"] == {"answers": {}}
    assert first["refusal"]["http_status"] == 422
    assert json.loads((tmp_path / "provenance.json").read_text())["refused"] == 1


def test_an_empty_answer_fails_and_writes_nothing(recorder, monkeypatch, tmp_path):
    code, files = run(recorder, monkeypatch, tmp_path, lambda body: {"model": "m-1", "answers": {}})
    assert (code, files) == (3, [])


def test_a_run_with_no_answers_fails(recorder, monkeypatch, tmp_path):
    def refuse(body):
        raise urllib.error.HTTPError("u", 422, "Unprocessable", {}, io.BytesIO(b"no"))

    code, files = run(recorder, monkeypatch, tmp_path, refuse)
    assert (code, files) == (3, [])


@pytest.mark.parametrize(
    "url, safe",
    [
        ("http://remote-host.example/v1/systemone", False),
        ("http://remote-host.example:8000/v1/systemone", False),
        ("https://remote-host.example/v1/systemone", True),
        ("http://localhost:8000/v1/systemone", True),
        ("http://127.0.0.1:8000/v1/systemone", True),
        ("http://[::1]:8000/v1/systemone", True),
        ("https://localhost:8000/v1/systemone", True),
        ("http://127.0.0.1.evil.example/v1/systemone", False),
        ("http://127.0.0.2:8000/v1/systemone", True),  # still 127.0.0.0/8, still this machine
        # urlsplit(...).hostname disagrees with the host urllib actually connects to for
        # this one on some supported Python versions: it reports "::1", not the real,
        # remote host (#733 review).
        ("http://[::1].evil.example/v1/systemone", False),
        ("http://[::1:8000/v1", False),  # malformed (unbalanced bracket): refuse, don't raise
        ("http://LOCALHOST:8000/v1/systemone", True),  # hostnames are case-insensitive
        ("http://[::ffff:127.0.0.1]:8000/v1/systemone", True),  # IPv4-mapped, still this machine
        # Userinfo-style tricks must stay refused: the regex has no branch for
        # "user@host", so a literal "@" anywhere in the host never matches it.
        ("http://evil.example@127.0.0.1/v1/systemone", False),
        ("http://127.0.0.1@evil.example/v1/systemone", False),
        ("http://192.0.2.1/v1/systemone", False),  # a real-looking remote IP, not this machine
    ],
)
def test_url_safe_for_key(recorder, url, safe):
    assert recorder.url_safe_for_key(url) is safe


def test_refuses_to_start_with_a_key_and_a_remote_http_url(recorder, monkeypatch, tmp_path):
    """#733: an http:// URL to a remote host would send TYPESAFE_API_KEY in plaintext."""
    monkeypatch.setenv("TYPESAFE_API_KEY", "secret-token")
    posted = []
    monkeypatch.setattr(recorder, "post", lambda url, body, timeout, api_key: posted.append(1))
    code = recorder.main([
        "--out-dir", str(tmp_path), "--url", "http://remote-host.example/v1/systemone",
    ])
    assert code == 4
    assert posted == []
    assert list(tmp_path.iterdir()) == []


def test_runs_with_a_key_and_an_https_url(recorder, monkeypatch, tmp_path):
    monkeypatch.setenv("TYPESAFE_API_KEY", "secret-token")
    code, files = run(recorder, monkeypatch, tmp_path, answer_all)
    assert (code, files) == (0, ["provenance.json", "responses.jsonl"])


def test_runs_with_no_key_and_a_remote_http_url(recorder, monkeypatch, tmp_path):
    """There is nothing to protect with no key set, so an unsafe --url is not the guard's
    business; it must not block a run that was never going to send one (#733 review)."""
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    posted = []
    monkeypatch.setattr(
        recorder, "post",
        lambda url, body, timeout, api_key: posted.append(api_key) or answer_all(body),
    )
    code = recorder.main([
        "--out-dir", str(tmp_path), "--url", "http://remote-host.example/v1/systemone",
    ])
    assert code == 0
    assert len(posted) == 100
    assert posted[0] is None


def test_runs_with_a_key_and_a_loopback_http_url(recorder, monkeypatch, tmp_path):
    monkeypatch.setenv("TYPESAFE_API_KEY", "secret-token")
    posted = []
    monkeypatch.setattr(recorder, "post", lambda url, body, timeout, api_key: posted.append(1) or answer_all(body))
    code = recorder.main([
        "--out-dir", str(tmp_path), "--url", "http://127.0.0.1:8000/v1/systemone",
    ])
    assert code == 0
    assert len(posted) == 100


def _drain_request_body(handler):
    """Read the request body before responding. Otherwise the server can close the
    socket while the client is still writing it, which Windows reports to the client
    as the response connection being aborted rather than as a clean response (flaky)."""
    length = int(handler.headers.get("Content-Length") or 0)
    if length:
        handler.rfile.read(length)


class _RedirectToSecondPath(http.server.BaseHTTPRequestHandler):
    """Redirects /first to /second on this *same* server (not an unreachable host), so a
    client that followed it despite _NoRedirectHandler would actually show up here as a
    second request - a redirect to an unreachable host would prove nothing either way."""

    seen_second_request = False
    first_request_auth_header = None

    def _handle(self):
        _drain_request_body(self)
        if self.path == "/first":
            type(self).first_request_auth_header = self.headers.get("Authorization")
            self.send_response(302)
            self.send_header("Location", "/second")
            self.end_headers()
        else:
            type(self).seen_second_request = True
            self.send_response(200)
            self.end_headers()

    do_GET = _handle
    do_POST = _handle

    def log_message(self, *args):
        pass


def test_post_does_not_follow_a_redirect(recorder):
    """A 302 must surface as an error, not a second request with the same headers (#733)."""
    _RedirectToSecondPath.seen_second_request = False
    _RedirectToSecondPath.first_request_auth_header = None
    server = http.server.HTTPServer(("127.0.0.1", 0), _RedirectToSecondPath)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/first"
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            recorder.post(url, {"state": "s", "questions": {}}, 5, "secret-token")
        assert exc_info.value.code == 302
        # The original request did carry the key; the point is it goes no further.
        assert _RedirectToSecondPath.first_request_auth_header == "Bearer secret-token"
        assert _RedirectToSecondPath.seen_second_request is False
    finally:
        server.shutdown()
        thread.join()


class _StandInProxy(http.server.BaseHTTPRequestHandler):
    """Stands in for HTTP_PROXY; records whether it ever received a request, and answers
    as the target itself with an empty JSON object so a test that lets the request reach
    it can also assert on what post() returns."""

    received: ClassVar[list] = []

    def _handle(self):
        _drain_request_body(self)
        type(self).received.append(dict(self.headers))
        body = b"{}"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = _handle
    do_POST = _handle

    def log_message(self, *args):
        pass


def _unused_port():
    """A loopback port nothing is listening on, so connecting to it fails fast."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def test_post_does_not_use_an_http_proxy_for_the_key(recorder, monkeypatch):
    """#733 review: HTTP_PROXY must not receive a key meant for a loopback --url. The real
    target is deliberately nothing (an unused port), so any request the proxy would have
    forwarded for it fails fast instead of needing a second real server."""
    _StandInProxy.received = []
    proxy = http.server.HTTPServer(("127.0.0.1", 0), _StandInProxy)
    thread = threading.Thread(target=proxy.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{proxy.server_port}")
    try:
        url = f"http://127.0.0.1:{_unused_port()}/v1/systemone"
        with pytest.raises((urllib.error.URLError, OSError)):
            recorder.post(url, {"state": "s", "questions": {}}, 5, "secret-token")
        assert _StandInProxy.received == []
    finally:
        proxy.shutdown()
        thread.join()


def test_post_still_uses_an_http_proxy_with_no_key(recorder, monkeypatch):
    """With no key there is nothing to protect, so dropping HTTP_PROXY would only break a
    network that needs it to reach the target - the guard is not this call's business when
    api_key is falsy (#733 review)."""
    _StandInProxy.received = []
    proxy = http.server.HTTPServer(("127.0.0.1", 0), _StandInProxy)
    thread = threading.Thread(target=proxy.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{proxy.server_port}")
    try:
        url = f"http://127.0.0.1:{_unused_port()}/v1/systemone"
        response = recorder.post(url, {"state": "s", "questions": {}}, 5, None)
        assert response == {}
        assert len(_StandInProxy.received) == 1
        assert "Authorization" not in _StandInProxy.received[0]
    finally:
        proxy.shutdown()
        thread.join()
