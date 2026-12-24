"""record_systemone.py against a stubbed server: what it writes, and when it refuses to."""

import http.server
import importlib.util
import io
import json
import pathlib
import threading
import urllib.error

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
    "bad_url",
    [
        "http://remote-host/v1/systemone",
        "http://localhost.evil.com/v1/systemone",
        "http://[::1].evil.example/v1/systemone",
        "ftp://localhost/v1/systemone",
    ],
)
def test_api_key_refuses_non_https_remote_and_bad_schemes(
    recorder, monkeypatch, tmp_path, capsys, bad_url
):
    monkeypatch.setenv("TYPESAFE_API_KEY", "secret-key")
    called = False

    def fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("network must not be called for refused URL")

    monkeypatch.setattr(recorder, "post", fail_if_called)
    code = recorder.main(["--out-dir", str(tmp_path), "--url", bad_url])

    assert code == 1
    assert not called
    assert list(tmp_path.iterdir()) == []
    assert capsys.readouterr().err.strip()


@pytest.mark.parametrize(
    "allowed_url",
    [
        "https://api.typesafe.ai/v1/systemone",
        "http://localhost:8000/v1/systemone",
        "http://LOCALHOST:8000/v1/systemone",
        "http://127.0.0.1:8000/v1/systemone",
        "http://[::1]:8000/v1/systemone",
    ],
)
def test_api_key_allows_https_and_loopback_hosts(
    recorder, monkeypatch, tmp_path, allowed_url
):
    monkeypatch.setenv("TYPESAFE_API_KEY", "secret-key")
    seen_urls = []

    def fake_post(url, body, timeout, api_key):
        seen_urls.append((url, api_key))
        return answer_all(body)

    monkeypatch.setattr(recorder, "post", fake_post)
    code = recorder.main(["--out-dir", str(tmp_path), "--url", allowed_url])

    assert code == 0
    assert seen_urls and seen_urls[0] == (allowed_url, "secret-key")


def test_http_remote_allowed_without_api_key(recorder, monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    recorder.validate_url("http://remote-host:8000/v1/systemone", None)


def test_post_does_not_follow_redirects(recorder, monkeypatch, tmp_path):
    target_requests = []

    class TargetHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length:
                self.rfile.read(length)
            target_requests.append(("POST", self.path, self.headers.get("authorization")))
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def do_GET(self):
            target_requests.append(("GET", self.path, self.headers.get("authorization")))
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    target = http.server.ThreadingHTTPServer(("127.0.0.1", 0), TargetHandler)
    target_url = f"http://127.0.0.1:{target.server_address[1]}/steal"

    class RedirectHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length:
                self.rfile.read(length)
            self.send_response(302)
            self.send_header("Location", target_url)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    redirector = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
    t_target = threading.Thread(target=target.serve_forever, daemon=True)
    t_redir = threading.Thread(target=redirector.serve_forever, daemon=True)
    t_target.start()
    t_redir.start()
    try:
        redir_url = f"http://127.0.0.1:{redirector.server_address[1]}/v1/systemone"
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            recorder.post(redir_url, {"state": "x", "questions": {}}, 5.0, "secret-key")
        assert exc_info.value.code == 302
        monkeypatch.setenv("TYPESAFE_API_KEY", "secret-key")
        code = recorder.main(["--out-dir", str(tmp_path), "--url", redir_url])
        assert code == 1
        assert list(tmp_path.iterdir()) == []
        assert target_requests == []
    finally:
        redirector.shutdown()
        target.shutdown()
        redirector.server_close()
        target.server_close()


def test_post_ignores_http_proxy(recorder, monkeypatch):
    proxy_requests = []
    server_requests = []

    class ProxyHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length:
                self.rfile.read(length)
            proxy_requests.append((self.path, self.headers.get("authorization")))
            self.send_response(200)
            self.send_header("Content-Length", "14")
            self.end_headers()
            self.wfile.write(b'{"answers":{}}')

        def log_message(self, *args):
            pass

    class TargetHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length:
                self.rfile.read(length)
            server_requests.append((self.path, self.headers.get("authorization")))
            self.send_response(200)
            self.send_header("Content-Length", "14")
            self.end_headers()
            self.wfile.write(b'{"answers":{}}')

        def log_message(self, *args):
            pass

    proxy = http.server.ThreadingHTTPServer(("127.0.0.1", 0), ProxyHandler)
    target = http.server.ThreadingHTTPServer(("127.0.0.1", 0), TargetHandler)
    t_proxy = threading.Thread(target=proxy.serve_forever, daemon=True)
    t_target = threading.Thread(target=target.serve_forever, daemon=True)
    t_proxy.start()
    t_target.start()
    try:
        monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{proxy.server_address[1]}")
        monkeypatch.delenv("NO_PROXY", raising=False)
        monkeypatch.delenv("no_proxy", raising=False)
        target_url = f"http://127.0.0.1:{target.server_address[1]}/v1/systemone"
        res = recorder.post(target_url, {"state": "x", "questions": {}}, 5.0, "secret-key")
        assert res == {"answers": {}}
        assert proxy_requests == []
        assert server_requests == [("/v1/systemone", "Bearer secret-key")]
    finally:
        proxy.shutdown()
        target.shutdown()
        proxy.server_close()
        target.server_close()


def test_redirect_with_html_body_logs_note_and_location(
    recorder, monkeypatch, tmp_path, capsys
):
    body = b"<html><body>Moved Permanently</body></html>"

    class RedirectHtmlHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length:
                self.rfile.read(length)
            self.send_response(301)
            self.send_header("Location", "https://other.example/v1/systemone")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RedirectHtmlHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/v1/systemone"
        monkeypatch.setenv("TYPESAFE_API_KEY", "secret-key")
        code = recorder.main(["--out-dir", str(tmp_path), "--url", url])
        assert code == 1
        err = capsys.readouterr().err
        assert "redirects are not followed" in err
        assert "Location: https://other.example/v1/systemone" in err
        assert "Moved Permanently" in err
    finally:
        server.shutdown()
        server.server_close()
