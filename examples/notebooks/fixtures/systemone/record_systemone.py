"""Record real System One answers for tickets.jsonl into responses.jsonl.

Run once against a System One server to replace the synthetic placeholders:

    strands-decider serve StrandsAgents/strands-decider-2B-qwen3.5-v1-2610 --port 8000
    python record_systemone.py

For each ticket it POSTs ``{"state", "questions"}`` to ``--url``, sending only
the questions in that ticket's ``asked`` list, and stores the response as
returned. Any server with the System One interface works: strands-decider,
OpenJev or Jev. For a hosted Jev, pass ``--url https://api.typesafe.ai/v1/systemone``
and ``--model``, with the API key in ``TYPESAFE_API_KEY``.

A refusal (HTTP 422, the server declining the request) is recorded as a
ticket with no answers, so the evaluation counts its questions as missing.

With ``TYPESAFE_API_KEY`` set, ``--url`` must be ``https://`` or a loopback
host (``localhost``, ``127.0.0.1``, ``::1``): the script refuses to start
otherwise, rather than send the key in plaintext to a remote host. A redirect
response is never followed, so the key cannot be replayed to a different host
that way either.

Stdlib only. Nothing is written until every ticket has a response, so a failed
run leaves the fixture untouched. The provenance records the model and version,
never the endpoint URL, which can name a private host or carry a token. Exit
codes:

    1  a request failed: server not running, wrong URL, HTTP error other than 422, timeout
    2  a response was not a System One response, or answered a question it was not asked
    3  a 200 response answered none of its questions, or the run has no answers at all
    4  TYPESAFE_API_KEY is set but --url is not https:// or a loopback host
"""

import argparse
import datetime
import importlib.metadata
import ipaddress
import json
import os
import pathlib
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
DEFAULT_URL = "http://localhost:8000/v1/systemone"
REFUSED = 422  # the server declined the request; its questions count as missing


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _is_loopback_host(host):
    """Whether ``host`` (already split out of a URL) is localhost or a loopback IP."""
    if not host:
        return False
    if host == "localhost":
        return True
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False  # not an IP literal, and not "localhost"
    if addr.is_loopback:
        return True
    # Whether an IPv4-mapped IPv6 address (::ffff:a.b.c.d) counts as loopback when
    # a.b.c.d does changed across Python patch releases (e.g. true on 3.11.15 but
    # not 3.11.9), so check the unwrapped address ourselves instead of relying on
    # whichever behavior the running interpreter happens to have (#733 review).
    mapped = getattr(addr, "ipv4_mapped", None)
    return mapped is not None and mapped.is_loopback


_HOST_RE = re.compile(r"(?:\[([^\[\]]+)\]|([^:@\[\]]+))(?::\d+)?")


def url_safe_for_key(url):
    """Whether an API key may be sent to ``url``: https, or a loopback host on any scheme.

    Reads the host ``urllib.request.Request`` will actually connect to, not
    ``urlsplit(url).hostname``: on some supported Python versions the two
    disagree for a host like ``[::1].evil.example``, where ``urlsplit`` stops
    at the closing bracket and reports ``::1`` while urllib looks up the whole
    name in DNS and connects to whatever it resolves to (#733).
    """
    try:
        if urllib.parse.urlsplit(url).scheme == "https":
            return True
        host = urllib.request.Request(url).host or ""
    except ValueError:
        return False  # malformed URL: not confirmed safe, so refuse
    match = _HOST_RE.fullmatch(host)
    return bool(match) and _is_loopback_host((match[1] or match[2]).lower())


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Turn a redirect response into an HTTPError instead of following it - otherwise
    urllib resends every header, including Authorization, to whatever host and scheme
    the response named (#733)."""

    def redirect_request(self, *args, **kwargs):
        return None


def post(url, body, timeout, api_key):
    headers = {"content-type": "application/json"}
    if api_key:
        headers["authorization"] = f"Bearer {api_key}"
    if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
        raise ValueError(f"--url must be an http:// or https:// URL, got {url!r}")
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers=headers, method="POST"
    )
    # Built per call, not at import, so HTTP_PROXY set after import still takes effect
    # (and so a test can set it first). When a key is sent, the http entry is dropped:
    # urllib does not exempt a loopback URL from it, so a request this function
    # approved as safe would otherwise still go to the proxy in plaintext (#733).
    # With no key there is nothing to protect, so the proxy is left alone - a network
    # that requires it to reach the target keeps working (#733 review).
    # https/no_proxy are unaffected either way.
    proxies = urllib.request.getproxies()
    if api_key:
        proxies = {scheme: proxy for scheme, proxy in proxies.items() if scheme != "http"}
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler(proxies),
        _NoRedirectHandler,
    )
    # The scheme is checked above, so B310's file:// risk does not apply. Redirects
    # are not followed (_NoRedirectHandler), so a response cannot retarget the request.
    # nosemgrep: python.lang.security.audit.dynamic-urllib-use-detected.dynamic-urllib-use-detected
    with opener.open(req, timeout=timeout) as resp:  # nosec B310
        return json.loads(resp.read().decode())


def local_decider_version():
    try:
        return importlib.metadata.version("strands-decider")
    except importlib.metadata.PackageNotFoundError:
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--url",
        default=DEFAULT_URL,
        help=f"System One endpoint (default {DEFAULT_URL})",
    )
    ap.add_argument(
        "--model", help="model field to send; omit to use the server's default"
    )
    ap.add_argument(
        "--timeout", type=float, default=120.0, help="seconds per request (default 120)"
    )
    ap.add_argument(
        "--decider-version",
        help="strands-decider version the server runs; defaults to the version installed here, if any",
    )
    ap.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=HERE,
        help="where to write responses.jsonl and provenance.json (default: next to this script)",
    )
    args = ap.parse_args(argv)

    questions = json.loads((HERE / "questions.json").read_text())
    tickets = read_jsonl(HERE / "tickets.jsonl")
    api_key = os.environ.get("TYPESAFE_API_KEY")
    if api_key and not url_safe_for_key(args.url):
        print(
            f"TYPESAFE_API_KEY is set but --url {args.url!r} is neither https:// nor a "
            "loopback host (localhost, 127.0.0.1, ::1); refusing to send the key in "
            "plaintext to a remote host. Use an https:// --url, or unset "
            "TYPESAFE_API_KEY to send no key.",
            file=sys.stderr,
        )
        return 4

    lines, models, refused, answered = [], [], 0, 0
    for n, ticket in enumerate(tickets, 1):
        body = {
            "state": ticket["state"],
            "questions": {q: questions[q] for q in ticket["asked"]},
        }
        if args.model:
            body["model"] = args.model
        try:
            response = post(args.url, body, args.timeout, api_key)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:500]
            if exc.code == REFUSED:
                print(f"{ticket['id']}: refused (HTTP 422); recorded as missing: {detail[:200]}")
                refused += 1
                lines.append(json.dumps({
                    "id": ticket["id"],
                    "response": {"answers": {}},
                    "refusal": {"http_status": exc.code, "detail": detail},
                }))
                continue
            print(
                f"{ticket['id']}: HTTP {exc.code} from {args.url}: {detail}",
                file=sys.stderr,
            )
            return 1
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(
                f"{ticket['id']}: could not reach {args.url} ({exc}). Is the server running?",
                file=sys.stderr,
            )
            return 1
        except ValueError as exc:
            print(f"{ticket['id']}: response is not JSON ({exc})", file=sys.stderr)
            return 2

        answers = response.get("answers") if isinstance(response, dict) else None
        if not isinstance(answers, dict):
            print(
                f"{ticket['id']}: response has no 'answers' object: {str(response)[:300]}",
                file=sys.stderr,
            )
            return 2
        extra = sorted(set(answers) - set(ticket["asked"]))
        if extra:
            print(
                f"{ticket['id']}: answered questions it was not asked: {extra}",
                file=sys.stderr,
            )
            return 2
        if ticket["asked"] and not answers:
            print(
                f"{ticket['id']}: the server answered none of {ticket['asked']} without refusing. "
                "That is a broken server or model, not a measurement; nothing was written.",
                file=sys.stderr,
            )
            return 3
        missing = sorted(set(ticket["asked"]) - set(answers))
        if missing:
            print(f"{ticket['id']}: no answer for {missing}; recorded as missing")
        answered += len(answers)
        models.append(response.get("model"))
        lines.append(json.dumps({"id": ticket["id"], "response": response}))
        print(f"[{n}/{len(tickets)}] {ticket['id']}", end="\r", flush=True)
    print()
    if answered == 0:
        print("no ticket got any answer; nothing was written", file=sys.stderr)
        return 3

    names = sorted({m for m in models if m})
    model = names[0] if len(names) == 1 else (names or None)
    version = args.decider_version or local_decider_version()
    provenance = {
        "model_id": model,
        "response_model": model,
        "hand_authored": False,
        "synthetic": False,
        "recorded": datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"
        ),
        "strands_decider_version": version,
        "refused": refused,
        "note": (
            "Recorded from a live System One server with record_systemone.py. "
            f"strands_decider_version is {'the version given or installed on the recording machine' if version else 'unknown'}."
        ),
    }
    (args.out_dir / "responses.jsonl").write_text("\n".join(lines) + "\n")
    (args.out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"recorded {len(lines)} responses from {model} to responses.jsonl ({refused} refused)")
    print(
        "review the diff before committing it; it changes every number the notebook prints."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
