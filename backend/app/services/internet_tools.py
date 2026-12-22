"""Apply the catalog's network classification to proposed tool calls."""

from __future__ import annotations

from typing import Any

from app.services.arxiv_search_service import ARXIV_API_URL, arxiv_search_params
from app.services.confidential_data import Classification, EgressBlocked, require_public
from app.services.config_values import bounded_int
from app.services.internet_rewrite import prepare_public_request
from app.services.tool_registry import get_tool_metadata


async def check_repository_source(provider: str, config: dict[str, Any]) -> None:
    """Check a user or agent's repository selection, excluding connector auth."""
    if provider == "github":
        url = (
            config.get("github_api_base")
            or config.get("api_base")
            or "https://api.github.com"
        )
        repos = [
            {"owner": repo.get("owner"), "repo": repo.get("repo")}
            if isinstance(repo, dict)
            else repo
            for repo in config.get("repos", [])
        ]
    else:
        url = config.get("gitlab_url")
        repos = [
            project.get("id") or project.get("name")
            for project in config.get("projects", [])
        ]
    await require_public(
        "git_repo_ingest", {"provider": provider, "url": url, "repositories": repos}
    )


async def check_container_request(
    config: dict[str, Any], inputs: dict[str, Any]
) -> None:
    if not config.get("network_enabled"):
        # Even an isolated container can cause the daemon to pull its image.
        await require_public("docker_image", {"image": config.get("image")})
        return
    if inputs.get("document_ids"):
        # An identifier cannot establish that the mounted file is public.
        raise EgressBlocked(Classification.UNKNOWN)
    await require_public("docker_execute", {"config": config, "input": inputs})


async def prepare_internet_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Return the effective arguments for dispatch, preserving local-only options."""
    # Program specs can import their providers while the catalog is loading.
    from app.agent_core.tool_specs import spec_for

    # Dynamic tools are checked at their resolved executor, after rendering.
    spec = get_tool_metadata(name) if name.startswith("mcp:") else spec_for(name)
    if spec is None or spec.network == "none":
        return args
    name = name.removeprefix("mcp:")
    if name == "analyze_image":
        # The deployment's vision model stays inside the perimeter.
        return args
    if name == "render_diagram":
        # Graphviz runs locally. Check a remote Mermaid primary up front.
        # Any fallback is checked by the renderer when it is actually needed.
        if str(args.get("diagram_type") or "mermaid").strip().lower() == "mermaid":
            from app.services.mermaid_renderer import get_mermaid_renderer

            await get_mermaid_renderer().check_render_request(
                str(args.get("diagram_code") or "").strip()
            )
        return args
    if name == "enrich_arxiv_metadata_for_source" or (
        name == "find_related_papers" and args.get("document_id")
    ):
        # The local source/document ID never leaves. The actual search
        # terms or metadata URLs are checked when derived from the document.
        return args
    if name in {
        "ingest_arxiv_papers",
        "batch_ingest_papers",
        "literature_review_arxiv",
        "monitor_arxiv_topic",
        "enqueue_external_agent_call",
    }:
        # Never let a rewrite change a local title, display label or job ID.
        if name == "enqueue_external_agent_call":
            keys = {"capability", "payload"}
        elif name in {"ingest_arxiv_papers", "batch_ingest_papers"}:
            keys = {
                "search_queries",
                "paper_ids",
                "arxiv_ids",
                "categories",
                "sort_by",
                "sort_order",
                "max_results",
                "start",
            }
        else:
            term = "query" if str(args.get("query") or "").strip() else "topic"
            keys = {term, "categories", "sort_by", "sort_order"}
        outbound = {k: v for k, v in args.items() if k in keys}
        safe = await prepare_public_request(name, outbound)
        return args if safe is outbound else {**args, **safe}
    if name == "search_web":
        # The result limit is applied locally.
        query = str(args.get("query", "")).strip()
        safe = await prepare_public_request(name, {"query": query})
        if safe["query"] != query:
            return {**args, "query": safe["query"]}
    elif name == "search_arxiv":
        params = arxiv_search_params(
            query=str(args.get("query") or ""),
            start=bounded_int(args.get("start"), 0, 0, 100000),
            max_results=bounded_int(args.get("max_results"), 10, 0, 100),
            sort_by=args.get("sort_by") or "relevance",
            sort_order=args.get("sort_order") or "descending",
        )
        safe = await prepare_public_request(
            name, {"url": ARXIV_API_URL, "params": params}
        )
        if safe["params"] != params:
            return {**args, "query": safe["params"]["search_query"]}
    elif name in {"web_scrape", "fetch_url_content", "summarize_url", "ingest_url"}:
        # Titles, tags and a summarization focus stay inside the deployment.
        safe = await prepare_public_request("fetch_url", {"url": args.get("url")})
        if safe["url"] != args.get("url"):
            return {**args, "url": safe["url"]}
    elif name == "clone_and_index_repo":
        repo_url = str(args.get("repo_url") or "").strip()
        if repo_url:
            branch = str(args.get("branch") or "").strip() or None
            await require_public(name, {"repo_url": repo_url, "branch": branch})
    elif name == "generate_gitlab_architecture":
        await require_public(
            name, {"project_id": args.get("project_id"), "branch": args.get("branch")}
        )
    elif name == "create_repo_report":
        await require_public(name, {"repo_url": args.get("repo_url")})
    elif name == "docker_execute" and not args.get("network_enabled"):
        # A network-isolated invocation can only disclose the image name.
        await require_public("docker_image", {"image": args.get("image")})
    else:
        return await prepare_public_request(name, args)
    return args
