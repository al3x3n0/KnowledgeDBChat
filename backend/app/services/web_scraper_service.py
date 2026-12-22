"""
Web scraping utilities for fetching and extracting readable text from web pages.
"""

from __future__ import annotations

import asyncio
import ipaddress
import re
import socket
import urllib.request
from collections import deque
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from urllib.parse import urljoin, urlparse, urlunparse

import httpcore
import httpx
from bs4 import BeautifulSoup
from loguru import logger

from app.services.confidential_data import EgressBlocked, internet_call_scope
from app.services.internet_rewrite import prepare_public_request


def host_is_allowlisted(host: str, allowed: List[str]) -> bool:
    """Whether `host` is one of `allowed` or a subdomain of one."""
    host = (host or "").strip().lower()
    for entry in allowed:
        entry = (entry or "").strip().lower()
        if entry and (host == entry or host.endswith("." + entry)):
            return True
    return False


async def internal_scrape_allowed_hosts(db: Any) -> List[str]:
    """Hosts an active web source names, which a non-admin may reach even
    when they resolve to a private address.

    The chat tool and URL ingestion each carried a copy of this lookup.
    """
    from sqlalchemy import select

    from app.models.document import DocumentSource

    rows = await db.execute(
        select(DocumentSource).where(
            DocumentSource.source_type == "web", DocumentSource.is_active.is_(True)
        )
    )
    hosts: List[str] = []
    for source in rows.scalars().all():
        cfg = source.config or {}
        for domain in cfg.get("allowed_domains") or []:
            if str(domain or "").strip():
                hosts.append(str(domain).strip().lower())
        for base in cfg.get("base_urls") or []:
            try:
                base_host = (urlparse(str(base)).hostname or "").lower()
            except Exception:
                base_host = ""
            if base_host:
                hosts.append(base_host)
    return hosts


PRIVATE_NETWORK_REFUSAL = (
    "allow_private_networks requires admin role (or an active web source allowlist)"
)


async def private_network_access(
    db: Any, url: str, *, asked: bool, admin: bool
) -> Tuple[bool, List[str], Optional[str]]:
    """Who may reach a private address, decided once for a scrape.

    Returns (allow every private address, hosts allowed to be private,
    refusal). An admin who asks may reach private networks; anyone else may
    reach only the hosts an active web source names -- those hosts, not
    whatever a page on one of them links to. Asking without being an admin,
    for a URL on no such host, is refused.

    The chat tool and URL ingestion each made this decision, and each read
    the allowlist twice to do it.
    """
    hosts = await internal_scrape_allowed_hosts(db)
    if not asked:
        return False, hosts, None
    if admin:
        return True, hosts, None
    if host_is_allowlisted((urlparse(url).hostname or "").lower(), hosts):
        return False, hosts, None
    return False, hosts, PRIVATE_NETWORK_REFUSAL


class PinnedNetworkBackend(httpcore.AsyncNetworkBackend):
    """Resolve once, check every address, connect to one that was checked.

    The URL check resolved the hostname and the HTTP client then resolved it
    again to connect. A DNS server that answers with a public address the
    first time and a private one the second (DNS rebinding) passed the check
    and reached the private one. Here the check and the connection use the
    same answer. TLS still verifies against the hostname: httpcore takes the
    SNI name from the request, not from the address connected to.

    `allowed(host, ip)` returns whether `ip` may be reached for `host`.
    """

    def __init__(
        self,
        allowed: Callable[[str, Any], bool],
        inner: Optional[httpcore.AsyncNetworkBackend] = None,
    ):
        self._allowed = allowed
        self._inner = inner or httpcore.AnyIOBackend()

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: Optional[float] = None,
        local_address: Optional[str] = None,
        socket_options: Any = None,
    ) -> httpcore.AsyncNetworkStream:
        try:
            infos = await asyncio.get_running_loop().getaddrinfo(
                host, port, type=socket.SOCK_STREAM
            )
        except OSError as exc:
            raise httpcore.ConnectError(f"Failed to resolve {host}: {exc}") from exc
        addresses = []
        for info in infos:
            ip = ipaddress.ip_address(info[4][0].split("%", 1)[0])
            if not self._allowed(host, ip):
                raise httpcore.ConnectError(f"Disallowed IP address for {host}: {ip}")
            addresses.append(str(ip))
        if not addresses:
            raise httpcore.ConnectError(f"No address for {host}")
        return await self._inner.connect_tcp(
            addresses[0],
            port,
            timeout=timeout,
            local_address=local_address,
            socket_options=socket_options,
        )

    async def connect_unix_socket(self, *args: Any, **kwargs: Any) -> Any:
        raise httpcore.ConnectError("Unix sockets are not reachable from the scraper")

    async def sleep(self, seconds: float) -> None:
        await self._inner.sleep(seconds)


class WebScraperService:
    DEFAULT_TIMEOUT_S = 20.0
    DEFAULT_MAX_BYTES = 2_000_000
    DEFAULT_MAX_CONTENT_CHARS = 50_000
    DEFAULT_USER_AGENT = "KnowledgeDBChat/1.0"
    MAX_REDIRECTS = 5

    def __init__(
        self,
        *,
        client: Optional[httpx.AsyncClient] = None,
        enforce_network_safety: bool = True,
    ):
        self._client = client
        self._owns_client = client is None
        self._enforce_network_safety = enforce_network_safety

    async def _get_client(
        self, *, timeout_s: float, headers: Dict[str, str]
    ) -> httpx.AsyncClient:
        if self._client is None:
            transport = None
            if self._enforce_network_safety and not urllib.request.getproxies():
                # The connection checks the address it connects to; see
                # PinnedNetworkBackend. httpx exposes no parameter for the
                # backend, so it is set on the transport's pool.
                #
                # Not behind a proxy: there the proxy resolves the name and
                # this process never sees an address, so the URL check is the
                # only check -- and httpx ignores proxy settings whenever a
                # transport is given, so pinning would silently route around
                # a proxy the deployment relies on.
                transport = httpx.AsyncHTTPTransport()
                transport._pool._network_backend = PinnedNetworkBackend(
                    self._address_allowed
                )
            self._client = httpx.AsyncClient(
                timeout=timeout_s,
                follow_redirects=False,
                headers=headers,
                transport=transport,
            )
        return self._client

    def _address_allowed(self, host: str, ip: Any) -> bool:
        """The rule `_validate_safe_url` applies, for one resolved address."""
        private_ok = bool(getattr(self, "_fetch_allows_private", False)) or (
            host_is_allowlisted(
                host.lower(), getattr(self, "_private_hosts", None) or []
            )
        )
        return self._is_allowed_ip(ip, allow_private_networks=private_ok)

    async def aclose(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
        self._client = None

    @internet_call_scope()
    async def scrape(
        self,
        url: str,
        *,
        follow_links: bool = False,
        max_pages: int = 1,
        max_depth: int = 0,
        same_domain_only: bool = True,
        include_links: bool = True,
        allow_private_networks: bool = False,
        max_content_chars: int = DEFAULT_MAX_CONTENT_CHARS,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_bytes: int = DEFAULT_MAX_BYTES,
        headers: Optional[Dict[str, str]] = None,
        private_hosts: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        # Hosts that may resolve to a private address although
        # `allow_private_networks` is off. Per host: deciding once from the
        # start URL and applying it to every hop let an allowlisted internal
        # page carry a non-admin, by a link, to any other private host.
        self._private_hosts = [
            h.strip().lower() for h in (private_hosts or []) if h and h.strip()
        ]
        if max_pages < 1 or max_pages > 25:
            raise ValueError("max_pages must be between 1 and 25")
        if max_depth < 0 or max_depth > 5:
            raise ValueError("max_depth must be between 0 and 5")
        if max_content_chars < 1 or max_content_chars > 500_000:
            raise ValueError("max_content_chars must be between 1 and 500000")
        if max_bytes < 1024 or max_bytes > 25_000_000:
            raise ValueError("max_bytes must be between 1024 and 25000000")

        normalized_url = self._normalize_url(url)
        request_headers = dict(headers or {})
        normalized_url = await self._prepare_url(normalized_url, request_headers)
        if self._enforce_network_safety:
            self._validate_safe_url(
                normalized_url, allow_private_networks=allow_private_networks
            )

        root_netloc = urlparse(normalized_url).netloc.lower()

        pages: List[Dict[str, Any]] = []
        errors: List[Dict[str, str]] = []
        visited: Set[str] = set()
        queue: deque[Tuple[str, int]] = deque([(normalized_url, 0)])

        while queue and len(pages) < max_pages:
            current_url, depth = queue.popleft()
            if current_url in visited:
                continue
            visited.add(current_url)

            try:
                # Links are always read: the crawl needs them whether or
                # not the caller wants them back. Tied to `include_links`,
                # a caller that did not want links listed could not crawl,
                # and URL ingestion -- which never wants them -- ingested
                # exactly one page whatever it was asked for.
                page = await self._scrape_single(
                    current_url,
                    include_links=True,
                    allow_private_networks=allow_private_networks,
                    max_content_chars=max_content_chars,
                    timeout_s=timeout_s,
                    max_bytes=max_bytes,
                    headers=request_headers,
                )
                pages.append(page)
            except EgressBlocked:
                # Do not log or return a refused URL, including redirect targets.
                raise
            except Exception as e:
                logger.warning(f"Web scrape failed for {current_url}: {e}")
                errors.append({"url": current_url, "error": str(e)})
                continue

            page_links = page.get("links", [])
            if not include_links:
                page["links"] = []

            if not follow_links or depth >= max_depth:
                continue

            discovered = 0
            for link in page_links:
                if discovered >= 200:
                    break
                if link in visited:
                    continue
                if same_domain_only and urlparse(link).netloc.lower() != root_netloc:
                    continue
                try:
                    normalized_link = self._normalize_url(link)
                    # Defer DNS to _fetch: classify each URL before resolving
                    # it, and only inspect links we actually intend to follow.
                except Exception:
                    continue
                queue.append((normalized_link, depth + 1))
                discovered += 1

        return {
            "root_url": normalized_url,
            "total_pages": len(pages),
            "pages": pages,
            "errors": errors,
        }

    async def _scrape_single(
        self,
        url: str,
        *,
        include_links: bool,
        allow_private_networks: bool,
        max_content_chars: int,
        timeout_s: float,
        max_bytes: int,
        headers: Dict[str, str],
    ) -> Dict[str, Any]:
        final_url, response = await self._fetch(
            url,
            timeout_s=timeout_s,
            max_bytes=max_bytes,
            headers=headers,
            allow_private_networks=allow_private_networks,
        )

        content_type = (response.headers.get("content-type") or "").lower()
        if (
            "text/html" in content_type
            or "application/xhtml+xml" in content_type
            or content_type == ""
        ):
            soup = BeautifulSoup(response.content, "html.parser")
            title = self._extract_title(soup)
            main = self._select_main_content(soup)
            text = self._extract_text(main, title=title)
            links = (
                self._extract_links(main, base_url=final_url) if include_links else []
            )
        elif "text/plain" in content_type:
            title = ""
            text = response.text
            links = []
        else:
            raise ValueError(f"Unsupported content-type: {content_type}")

        text = self._truncate_text(text, max_content_chars)

        return {
            "url": final_url,
            "title": title,
            "content": text,
            "content_type": response.headers.get("content-type", ""),
            "status_code": response.status_code,
            "links": links,
        }

    @staticmethod
    async def _prepare_url(url: str, headers: Dict[str, str]) -> str:
        payload: Dict[str, Any] = {"url": url}
        if headers:
            payload["headers"] = headers
        request = await prepare_public_request("fetch_url", payload)
        return request["url"]

    async def _fetch(
        self,
        url: str,
        *,
        timeout_s: float,
        max_bytes: int,
        headers: Dict[str, str],
        allow_private_networks: bool,
    ) -> Tuple[str, httpx.Response]:
        # Read by the connection's address check (_address_allowed).
        self._fetch_allows_private = bool(allow_private_networks)
        # Only defaults belong to a reused client. User headers are scoped to
        # the request that was classified, including every redirect target.
        client = await self._get_client(
            timeout_s=timeout_s,
            headers={
                "User-Agent": self.DEFAULT_USER_AGENT,
                "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.8",
            },
        )
        # Redirects are followed here, one hop at a time, so each address is
        # checked *before* it is requested. Letting the client follow them
        # and checking the final URL afterwards withheld the content of a
        # redirect to a private address but still sent the request -- which,
        # for a metadata endpoint or an internal service, is the harm.
        current = url
        for _hop in range(self.MAX_REDIRECTS + 1):
            current = await self._prepare_url(current, headers)
            if self._enforce_network_safety:
                self._validate_safe_url(
                    current, allow_private_networks=allow_private_networks
                )
            async with client.stream(
                "GET", current, headers=headers, follow_redirects=False
            ) as response:
                location = response.headers.get("location")
                if response.status_code in (301, 302, 303, 307, 308) and location:
                    current = self._normalize_url(urljoin(current, location))
                    continue
                response.raise_for_status()
                total = 0
                chunks: List[bytes] = []
                async for chunk in response.aiter_bytes():
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValueError(f"Response too large (>{max_bytes} bytes)")
                    chunks.append(chunk)
                content = b"".join(chunks)
            break
        else:
            raise ValueError(f"Too many redirects (>{self.MAX_REDIRECTS})")

        final_url = current
        hydrated = httpx.Response(
            status_code=response.status_code,
            headers=response.headers,
            content=content,
            request=response.request,
            extensions=response.extensions,
        )
        return final_url, hydrated

    def _normalize_url(self, url: str) -> str:
        parsed = urlparse(url.strip())
        if parsed.scheme.lower() not in {"http", "https"}:
            raise ValueError("Only http and https URLs are supported")
        if not parsed.netloc:
            raise ValueError("URL must include a hostname")
        if parsed.username or parsed.password:
            raise ValueError("Userinfo in URL is not supported")
        normalized = urlunparse(
            (
                parsed.scheme,
                parsed.netloc,
                parsed.path or "/",
                parsed.params,
                parsed.query,
                "",
            )
        )
        return normalized

    def _is_allowed_ip(
        self,
        ip: ipaddress.IPv4Address | ipaddress.IPv6Address,
        *,
        allow_private_networks: bool,
    ) -> bool:
        if ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_unspecified:
            return False
        if ip.is_global:
            return True
        if allow_private_networks and ip.is_private:
            return True
        return False

    def _validate_safe_url(self, url: str, *, allow_private_networks: bool) -> None:
        parsed = urlparse(url)
        hostname = parsed.hostname
        if not hostname:
            raise ValueError("URL must include a hostname")

        host_lower = hostname.lower()
        # Private addresses are allowed for this host when the caller allowed
        # them everywhere, or named this host.
        private_ok = bool(allow_private_networks) or host_is_allowlisted(
            host_lower, getattr(self, "_private_hosts", None) or []
        )
        if (
            host_lower in {"localhost"}
            or host_lower.endswith(".localhost")
            or host_lower.endswith(".local")
        ):
            raise ValueError("Localhost domains are not allowed")

        # If it's a literal IP, check it directly. The refusal is raised
        # outside the try: inside it, the `except ValueError` meant for
        # "not an IP at all" swallowed the refusal too.
        try:
            literal = ipaddress.ip_address(host_lower)
        except ValueError:
            literal = None
        if literal is not None:
            if not self._is_allowed_ip(literal, allow_private_networks=private_ok):
                raise ValueError("Disallowed IP address")
            return

        try:
            infos = socket.getaddrinfo(hostname, None)
        except OSError as e:
            raise ValueError(f"Failed to resolve hostname: {e}") from e

        for info in infos:
            addr = info[4][0]
            try:
                ip = ipaddress.ip_address(addr)
            except ValueError:
                continue
            if not self._is_allowed_ip(ip, allow_private_networks=private_ok):
                raise ValueError("Disallowed IP address")

    def _select_main_content(self, soup: BeautifulSoup):
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()

        for selector in [
            "#mw-content-text",
            "#bodyContent",
            "main",
            "article",
            '[role="main"]',
            ".wiki-content",
            ".documentation",
            ".article-content",
            ".entry-content",
            ".post-content",
            "#content",
            "#main-content",
            ".content",
        ]:
            node = soup.select_one(selector)
            if node:
                return node

        return soup.find("body") or soup

    def _extract_title(self, soup: BeautifulSoup) -> str:
        title_tag = soup.find("title")
        if not title_tag:
            return ""
        return title_tag.get_text(strip=True)

    def _extract_text(self, root, *, title: str) -> str:
        # Remove common non-content containers within the selected root.
        for tag in root.find_all(["nav", "header", "footer", "aside", "form"]):
            tag.decompose()

        for selector in [
            "#toc",
            ".toc",
            ".mw-editsection",
            ".navbox",
            ".catlinks",
            "#catlinks",
            ".mw-footer",
            ".vector-header",
            ".vector-sidebar",
            ".vector-toc",
        ]:
            for node in root.select(selector):
                node.decompose()

        for node in root.select(
            "sup.reference, span.mw-cite-backlink, span.mw-cite-backlink *"
        ):
            node.decompose()

        text = root.get_text(separator="\n", strip=True)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()

        if title and title.lower() not in text[:200].lower():
            return f"{title}\n\n{text}"
        return text

    def _extract_links(self, root, *, base_url: str) -> List[str]:
        links: List[str] = []
        seen: Set[str] = set()
        for a in root.find_all("a", href=True):
            href = (a.get("href") or "").strip()
            if not href:
                continue
            if href.startswith("#"):
                continue
            if href.startswith("mailto:") or href.startswith("javascript:"):
                continue
            absolute = urljoin(base_url, href)
            try:
                normalized = self._normalize_url(absolute)
            except Exception:
                continue
            if normalized in seen:
                continue
            seen.add(normalized)
            links.append(normalized)
            if len(links) >= 500:
                break
        return links

    def _truncate_text(self, text: str, max_chars: int) -> str:
        if len(text) <= max_chars:
            return text
        return text[: max_chars - 200].rstrip() + "\n\n[truncated]"


class OutboundGuard:
    """The scraper's network rule, for another caller that fetches a URL.

    A URL a person or a model wrote may only reach a public address, plus the
    private hosts named in `private_hosts`. Loopback and link-local (the
    cloud metadata address among them) are never reachable. `check` refuses a
    URL before anything is sent, and `client` returns an HTTP client that
    connects only to an address it has checked, so a name that resolves
    differently the second time gains nothing.

    Redirects are not followed: the caller asked for one URL.
    """

    def __init__(self, private_hosts: Optional[List[str]] = None):
        self._rule = WebScraperService()
        self._rule._private_hosts = [
            h.strip().lower() for h in (private_hosts or []) if h and h.strip()
        ]
        self._rule._fetch_allows_private = False

    def check(self, url: str) -> str:
        """The normalised URL, or ValueError. Resolves the name: blocking."""
        normalized = self._rule._normalize_url(str(url or ""))
        self._rule._validate_safe_url(normalized, allow_private_networks=False)
        return normalized

    def client(self, *, timeout: float) -> httpx.AsyncClient:
        transport = None
        if not urllib.request.getproxies():
            # Same reasoning as WebScraperService._get_client: behind a proxy
            # the proxy resolves, and a transport would route around it.
            transport = httpx.AsyncHTTPTransport()
            transport._pool._network_backend = PinnedNetworkBackend(
                self._rule._address_allowed
            )
        return httpx.AsyncClient(
            timeout=timeout, follow_redirects=False, transport=transport
        )
