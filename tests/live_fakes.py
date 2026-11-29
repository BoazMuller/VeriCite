"""Offline helpers for the live-pipeline tests: a routing HTTP mock (no network), a minimal PDF
builder, and scripted Anthropic messages for the resolution agent's tool-use turns."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path

import httpx
from anthropic.types import Message

from vericite.fetch.http import HttpClient, RateLimiter

FIXTURES = Path(__file__).parent / "fixtures" / "live"


def fixture(name: str) -> str:
    return (FIXTURES / name).read_text()


Handler = Callable[[httpx.Request], httpx.Response]


class Router:
    """httpx MockTransport handler: the first (regex on the full URL, response) that matches.

    Unmatched requests get a 404 and are recorded in ``unmatched``; every request is recorded
    in ``requests``.
    """

    def __init__(self):
        self.routes: list[tuple[re.Pattern, Handler | httpx.Response]] = []
        self.requests: list[httpx.Request] = []
        self.unmatched: list[str] = []

    def add(self, pattern: str, response: Handler | httpx.Response | dict | str | bytes, **kw):
        if isinstance(response, dict | list):
            response = httpx.Response(200, json=response, **kw)
        elif isinstance(response, str):
            response = httpx.Response(200, text=response, **kw)
        elif isinstance(response, bytes):
            response = httpx.Response(200, content=response, **kw)
        self.routes.append((re.compile(pattern), response))
        return self

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        url = str(request.url)
        for pattern, response in self.routes:
            if pattern.search(url):
                if callable(response):
                    return response(request)
                return httpx.Response(
                    response.status_code,
                    headers=response.headers,
                    content=response.content,
                )
        self.unmatched.append(url)
        return httpx.Response(404, json={"error": "not found"})

    def hosts(self) -> set[str]:
        return {r.url.host for r in self.requests}

    def count(self, pattern: str) -> int:
        return sum(bool(re.search(pattern, str(r.url))) for r in self.requests)


def http_client(router: Router, cache_dir: Path | None, sleeps: list | None = None) -> HttpClient:
    sleeps = sleeps if sleeps is not None else []
    limiter = RateLimiter(clock=lambda: 0.0, sleep=sleeps.append)
    return HttpClient(
        cache_dir,
        transport=httpx.MockTransport(router),
        limiter=limiter,
        sleep=sleeps.append,
    )


def make_pdf(pages: list[list[str]]) -> bytes:
    """A minimal valid PDF (Helvetica, one page per list of lines)."""
    page_ids = [4 + 2 * i for i in range(len(pages))]
    kids = " ".join(f"{p} 0 R" for p in page_ids)
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, lines in enumerate(pages):
        esc = [ln.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)") for ln in lines]
        stream = "BT /F1 10 Tf 12 TL 50 780 Td " + " ".join(f"({ln}) Tj T*" for ln in esc) + " ET"
        data = stream.encode("latin-1")
        objs.append(
            (
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font "
                f"<< /F1 3 0 R >> >> /Contents {page_ids[i] + 1} 0 R >>"
            ).encode()
        )
        objs.append(b"<< /Length %d >>\nstream\n" % len(data) + data + b"\nendstream")
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for k, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % k + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return bytes(out)


def body_sentences(topic: str, n: int = 60) -> list[str]:
    """``n`` distinct, readable sentences (enough body text to count as a full text)."""
    return [
        f"In experiment {i}, the {topic} cohort showed a response rate of {i + 10} percent "
        f"after {i % 7 + 2} days of observation."
        for i in range(n)
    ]


def tool_message(
    calls: list[tuple[str, dict]], *, ids: list[str] | None = None, **usage
) -> Message:
    """An assistant turn that asks for client-side tools (stop_reason tool_use)."""
    content: list[dict] = [{"type": "thinking", "thinking": "", "signature": "sig-turn"}]
    for i, (name, tool_input) in enumerate(calls):
        content.append(
            {
                "type": "tool_use",
                "id": ids[i] if ids else f"toolu_{i:02d}",
                "name": name,
                "input": tool_input,
            }
        )
    return Message.model_validate(
        {
            "id": "msg_tool",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-5-5",
            "content": content,
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "usage": {
                "input_tokens": usage.get("input_tokens", 1500),
                "output_tokens": usage.get("output_tokens", 120),
                "output_tokens_details": {"thinking_tokens": 60},
            },
        }
    )


def answer_payload(
    candidate_id: str | None = "c1",
    status: str = "match",
    explanation: str | None = None,
) -> dict:
    return {
        "status": status,
        "candidate_id": candidate_id,
        "reason": "Same title, authors and year.",
        "mismatch_explanation": explanation,
    }


def openalex_result(
    title: str, year: int, doi: str | None, *, work_id: str = "W1", authors=("Ada Lovelace",)
) -> dict:
    return {
        "id": f"https://openalex.org/{work_id}",
        "doi": f"https://doi.org/{doi}" if doi else None,
        "title": title,
        "display_name": title,
        "publication_year": year,
        "type": "article",
        "ids": {"openalex": f"https://openalex.org/{work_id}"},
        "authorships": [{"author": {"display_name": a}} for a in authors],
        "primary_location": {"source": {"display_name": "Journal of Tests"}},
        "open_access": {"is_oa": False, "oa_url": None},
        "best_oa_location": None,
        "locations": [],
    }


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
