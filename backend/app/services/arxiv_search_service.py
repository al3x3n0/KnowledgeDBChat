"""
ArXiv search service (interactive research use-cases).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple
from urllib.parse import urlparse, urlunparse

import httpx

from app.services.confidential_data import require_public
from app.services.internet_rewrite import prepare_public_request

ARXIV_API_URL = "https://export.arxiv.org/api/query"


def arxiv_search_params(
    query: str,
    start: int = 0,
    max_results: int = 10,
    sort_by: str = "relevance",
    sort_order: str = "descending",
) -> dict[str, Any]:
    """Build the same request for policy checks and the HTTP client."""
    return {
        "search_query": query.strip(),
        "start": max(0, int(start)),
        "max_results": max(1, min(int(max_results), 50)),
        "sortBy": sort_by,
        "sortOrder": sort_order,
    }


def arxiv_page_url(url: str) -> str | None:
    """Only fetch stored arXiv links over HTTPS, including old HTTP entry IDs."""
    parsed = urlparse(str(url or "").strip())
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in {"http", "https"}:
        return None
    if parsed.username or parsed.password or parsed.port not in (None, 80, 443):
        return None
    if host != "arxiv.org" and not host.endswith(".arxiv.org"):
        return None
    return urlunparse(("https", host, parsed.path, "", parsed.query, ""))


async def fetch_arxiv_page(url: str) -> str:
    """Shared by interactive and background repository discovery."""
    entry_url = arxiv_page_url(url)
    if not entry_url:
        return ""
    await require_public("fetch_url", {"url": entry_url})
    async with httpx.AsyncClient(
        timeout=20.0, headers={"User-Agent": "KnowledgeDBChat-RepoScout"}
    ) as client:
        resp = await client.get(entry_url)
        return resp.text if resp.status_code == 200 else ""


@dataclass
class ArxivSearchResult:
    total_results: int
    start: int
    max_results: int
    items: List[Dict[str, Any]]


class ArxivSearchService:
    def __init__(self, api_url: str = ARXIV_API_URL) -> None:
        self.api_url = api_url.rstrip("/")

    async def search(
        self,
        *,
        query: str,
        start: int = 0,
        max_results: int = 10,
        sort_by: str = "relevance",
        sort_order: str = "descending",
    ) -> ArxivSearchResult:
        q = query.strip()
        if not q:
            raise ValueError("Query is required")

        params = arxiv_search_params(q, start, max_results, sort_by, sort_order)

        # Also covers direct API calls, research runners and queries assembled
        # from a reference document's title/author after tool dispatch.
        request = await prepare_public_request(
            "search_arxiv", {"url": self.api_url, "params": params}
        )
        params = request["params"]
        async with httpx.AsyncClient(
            headers={"User-Agent": "KnowledgeDBChat-ArxivSearch"},
            timeout=30.0,
        ) as client:
            resp = await client.get(self.api_url, params=params)
            resp.raise_for_status()

        total, items = self._parse_feed(resp.text)
        return ArxivSearchResult(
            total_results=total,
            start=params["start"],
            max_results=params["max_results"],
            items=items,
        )

    @staticmethod
    def _parse_feed(feed_xml: str) -> Tuple[int, List[Dict[str, Any]]]:
        items: List[Dict[str, Any]] = []
        try:
            root = ET.fromstring(feed_xml)
        except ET.ParseError:
            return 0, items

        ns = {
            "atom": "http://www.w3.org/2005/Atom",
            "arxiv": "http://arxiv.org/schemas/atom",
            "opensearch": "http://a9.com/-/spec/opensearch/1.1/",
        }

        total_text = (
            root.findtext("opensearch:totalResults", default="0", namespaces=ns) or "0"
        )
        try:
            total = int(total_text)
        except Exception:
            total = 0

        for entry in root.findall("atom:entry", ns):
            entry_url = (
                entry.findtext("atom:id", default="", namespaces=ns) or ""
            ).strip()
            if not entry_url:
                continue

            title = (
                entry.findtext("atom:title", default="", namespaces=ns) or ""
            ).strip()
            summary = (
                entry.findtext("atom:summary", default="", namespaces=ns) or ""
            ).strip()
            published = (
                entry.findtext("atom:published", default="", namespaces=ns) or ""
            ).strip()
            updated = (
                entry.findtext("atom:updated", default="", namespaces=ns) or ""
            ).strip()

            authors = [
                (author.findtext("atom:name", default="", namespaces=ns) or "").strip()
                for author in entry.findall("atom:author", ns)
            ]
            authors = [a for a in authors if a]

            categories = [
                cat.get("term")
                for cat in entry.findall("atom:category", ns)
                if cat.get("term")
            ]

            primary_category = None
            primary_node = entry.find("arxiv:primary_category", ns)
            if primary_node is not None:
                primary_category = primary_node.get("term")

            doi = (
                entry.findtext("arxiv:doi", default="", namespaces=ns) or ""
            ).strip() or None
            comments = (
                entry.findtext("arxiv:comment", default="", namespaces=ns) or ""
            ).strip() or None

            pdf_url = None
            for link in entry.findall("atom:link", ns):
                if link.get("title") == "pdf" or link.get("type") == "application/pdf":
                    pdf_url = link.get("href")

            # Everything after /abs/: an old-style id (hep-th/9901001v1) keeps
            # its archive, which the last URL segment alone would drop.
            stripped = entry_url.rstrip("/")
            if "/abs/" in stripped:
                paper_id = stripped.split("/abs/", 1)[1]
            else:
                paper_id = stripped.split("/")[-1]

            items.append(
                {
                    "id": paper_id,
                    "entry_url": entry_url,
                    "pdf_url": pdf_url,
                    "title": title or paper_id,
                    "summary": summary,
                    "authors": authors,
                    "published": published,
                    "updated": updated,
                    "categories": categories,
                    "primary_category": primary_category,
                    "doi": doi,
                    "comments": comments,
                }
            )

        return total, items
