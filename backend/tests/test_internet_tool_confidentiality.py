"""Prove that denied requests stop before DNS, HTTP, approval or execution."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import httpx
import pytest
from fastapi import HTTPException
from sqlalchemy import select

from app.api.endpoints.tool_audit import run_tool
from app.api.endpoints.tool_policies import evaluate_tool_policy_endpoint
from app.core.config import settings
from app.mcp.executor import execute_mcp_tool
from app.models.tool_audit import ToolExecutionAudit
from app.models.tool_policy import ToolPolicy
from app.models.workflow import UserTool
from app.schemas.agent import AgentToolCall
from app.schemas.tool_policy import ToolPolicyEvaluateRequest
from app.services.agent_service import AgentService
from app.services.agent_tool_providers.base import (
    AgentToolExecutionContext,
    AgentToolRegistry,
    FunctionToolProvider,
)
from app.services.agent_tool_providers.research import (
    build_autonomous_research_provider,
)
from app.services.agent_tool_providers.web_research import (
    build_autonomous_web_research_provider,
)
from app.services.arxiv_search_service import ArxivSearchService, fetch_arxiv_page
from app.services.confidential_data import EgressBlocked
from app.services.connectors.arxiv_connector import ArxivConnector
from app.services.connectors.github_connector import GitHubConnector
from app.services.connectors.gitlab_connector import GitLabConnector
from app.services.custom_tool_service import CustomToolService, ToolExecutionError
from app.services.external_agent_gateway_service import (
    ExternalAgentGatewayError,
    ExternalAgentGatewayService,
)
from app.services.tool_policy_engine import evaluate_tool_policy
from app.services.web_scraper_service import WebScraperService

pytestmark = pytest.mark.unit


@pytest.fixture
def no_network(monkeypatch):
    dns = Mock(side_effect=AssertionError("unexpected resolution"))
    send = AsyncMock(side_effect=AssertionError("unexpected HTTP call"))
    monkeypatch.setattr("socket.getaddrinfo", dns)
    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    yield
    dns.assert_not_called()
    send.assert_not_called()


@pytest.mark.parametrize(
    "name,args",
    [
        ("search_web", {"query": "a roadmap"}),
        ("summarize_url", {"url": "https://example.org/roadmap"}),
        ("fetch_url_content", {"url": "https://example.org/roadmap"}),
        ("web_scrape", {"url": "https://example.org/roadmap"}),
        ("ingest_url", {"url": "https://example.org/roadmap"}),
        ("search_arxiv", {"query": "a roadmap"}),
        ("literature_review_arxiv", {"topic": "a roadmap"}),
        ("batch_ingest_papers", {"search_queries": ["a roadmap"]}),
        ("enqueue_external_agent_call", {"payload": {"notes": ["a roadmap"]}}),
        ("clone_and_index_repo", {"repo_url": "https://example.org/roadmap"}),
        ("generate_gitlab_architecture", {"project_id": "org/roadmap"}),
    ],
)
@pytest.mark.parametrize("mode", ["chat", "autonomous"])
async def test_dispatch_refusal_is_handled_before_any_provider(
    mode, name, args, public_egress
):
    public_egress.return_value = '{"classification":"confidential"}'
    handler = AsyncMock()
    registry = AgentToolRegistry(
        [FunctionToolProvider(name="test", handlers={name: handler})]
    )
    handled, result = await registry.try_execute(
        name, args, AgentToolExecutionContext(mode=mode, db=None, service=None)
    )
    assert handled and result["success"] is False
    assert result["error_code"] == "egress_blocked"
    assert "roadmap" not in str(result)
    handler.assert_not_called()


async def test_real_search_handler_does_not_send_or_resolve_on_model_failure(
    no_network, public_egress
):
    public_egress.side_effect = RuntimeError("request body was sensitive memo")
    provider = build_autonomous_web_research_provider(None)
    result = await provider.execute(
        "search_web",
        {"query": "sensitive memo"},
        AgentToolExecutionContext(mode="autonomous", db=None, service=None),
    )
    assert "unavailable" in result["error"]
    assert "sensitive memo" not in str(result)


async def test_public_web_query_runs_once_with_only_the_original_query(
    monkeypatch, public_egress
):
    send = AsyncMock(
        return_value=httpx.Response(
            200, text="", request=httpx.Request("GET", "https://example.org")
        )
    )
    monkeypatch.setattr(httpx.AsyncClient, "get", send)
    registry = AgentToolRegistry([build_autonomous_web_research_provider(None)])
    handled, result = await registry.try_execute(
        "search_web",
        {"query": "  Bayesian optimization ", "max_results": 3},
        AgentToolExecutionContext(mode="autonomous", db=None, service=None),
    )
    assert handled and result["success"]
    public_egress.assert_awaited_once()
    assert json.loads(public_egress.await_args.args[0])["payload"] == {
        "query": "Bayesian optimization"
    }
    send.assert_awaited_once_with(
        "https://html.duckduckgo.com/html/", params={"q": "Bayesian optimization"}
    )


async def test_only_public_queries_reach_search_over_the_full_http_path(monkeypatch):
    """Run real model parsing and real tool dispatch with both HTTP peers simulated."""
    model = "https://policy.corp.example/v1"
    monkeypatch.setattr(settings, "EGRESS_CLASSIFIER_BASE_URL", model)
    monkeypatch.setattr(settings, "EGRESS_CLASSIFIER_MODEL", "policy-model")
    monkeypatch.setattr(settings, "EGRESS_CLASSIFIER_API_KEY", "classifier-only")
    inspected, sent = [], []

    def peer(request):
        if str(request.url) == model + "/chat/completions":
            body = json.loads(request.content)
            _, candidate = body["messages"]
            payload = json.loads(candidate["content"])["payload"]
            if "texts" in payload:
                inspected.append(payload["texts"])
                message = {"content": '{"texts":[]}'}
            else:
                query = payload["query"]
                inspected.append(query)
                if query == "uncertain":
                    return httpx.Response(503, text="temporary failure")
                verdict = "public" if query == "lunar eclipse" else "confidential"
                message = {"content": json.dumps({"classification": verdict})}
            return httpx.Response(
                200, json={"choices": [{"finish_reason": "stop", "message": message}]}
            )
        sent.append(request)
        return httpx.Response(200, text="")

    client_factory = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: client_factory(transport=httpx.MockTransport(peer), **kw),
    )
    registry = AgentToolRegistry([build_autonomous_web_research_provider(None)])
    context = AgentToolExecutionContext(
        mode="autonomous", db=None, service=None, job=SimpleNamespace(goal="job memo")
    )
    for query in ("token=local-only", "Marigold plans", "uncertain", "lunar eclipse"):
        handled, result = await registry.try_execute(
            "search_web", {"query": query}, context
        )
        assert handled
        if query != "lunar eclipse":
            assert result["error_code"] == "egress_blocked"
            assert query not in str(result)
        else:
            assert result["success"]
    assert inspected == [
        "Marigold plans",
        ["Marigold plans"],
        "uncertain",
        "lunar eclipse",
    ]
    (request,) = sent
    assert request.url.host == "html.duckduckgo.com"
    assert dict(request.url.params) == {"q": "lunar eclipse"}
    assert "authorization" not in request.headers
    assert not request.content


async def test_public_arxiv_query_is_classified_once_at_dispatch_and_transport(
    monkeypatch, public_egress
):
    send = AsyncMock(
        return_value=httpx.Response(
            200, text="<feed/>", request=httpx.Request("GET", "https://arxiv.org")
        )
    )
    monkeypatch.setattr(httpx.AsyncClient, "get", send)
    provider = build_autonomous_research_provider(
        SimpleNamespace(arxiv_service=ArxivSearchService())
    )
    ctx = AgentToolExecutionContext(
        mode="autonomous", db=None, service=None, job=SimpleNamespace(goal="secret")
    )
    handled, result = await AgentToolRegistry([provider]).try_execute(
        "search_arxiv", {"query": "  all:geology ", "max_results": 8}, ctx
    )
    assert handled and result["success"]
    public_egress.assert_awaited_once()
    assert json.loads(public_egress.await_args.args[0])["payload"] == {
        "url": send.await_args.args[0],
        "params": send.await_args.kwargs["params"],
    }
    assert send.await_args.kwargs["params"]["search_query"] == "all:geology"
    result = await provider.execute("search_arxiv", {}, ctx)
    assert "required" in result["error"]
    send.assert_awaited_once()


async def test_internal_tools_and_catalog_listing_never_consult_the_model(
    db_session, public_egress
):
    for name, args in (
        ("search_web", None),
        ("mcp:web_scrape", None),
        ("search_documents", {"query": "confidential"}),
        ("mcp:search", {"query": "confidential"}),
        ("clone_and_index_repo", {"source_id": str(uuid4())}),
        (
            "find_related_papers",
            {"document_id": str(uuid4()), "search_external": False},
        ),
    ):
        decision = await evaluate_tool_policy(
            db=db_session, tool_name=name, tool_args=args
        )
        assert decision.allowed, name
    public_egress.assert_not_called()


async def test_policy_denies_before_classification_and_approval_cannot_override_it(
    db_session, public_egress
):
    policy = ToolPolicy(subject_type="global", tool_name="search_arxiv", effect="deny")
    db_session.add(policy)
    await db_session.commit()
    args = {"query": "customer forecast"}
    decision = await evaluate_tool_policy(
        db=db_session, tool_name="search_arxiv", tool_args=args
    )
    assert not decision.allowed and not decision.egress_blocked
    public_egress.assert_not_called()
    policy.effect = "allow"
    policy.require_approval = True
    await db_session.commit()
    public_egress.return_value = '{"classification":"confidential"}'
    decision = await evaluate_tool_policy(
        db=db_session, tool_name="search_arxiv", tool_args=args
    )
    assert (
        not decision.allowed
        and not decision.require_approval
        and decision.egress_blocked
    )
    assert "forecast" not in decision.denied_reason


@pytest.mark.parametrize("replay", [False, True])
async def test_chat_denial_contains_no_raw_input_in_audit_or_result(
    db_session, test_user, replay, no_network
):
    args = {"query": "confidential launch Marigold"}
    audit = None
    if replay:
        audit = ToolExecutionAudit(
            user_id=test_user.id,
            tool_name="search_arxiv",
            tool_input=args,
            approval_required=True,
            approval_status="approved",
            status="requires_approval",
        )
        db_session.add(audit)
        await db_session.commit()
    result = await AgentService()._execute_tool(
        AgentToolCall(tool_name="search_arxiv", tool_input=args),
        user_id=test_user.id,
        db=db_session,
        audit_row=audit,
        bypass_approval_gate=replay,
    )
    assert result.status == "failed" and "Marigold" not in result.model_dump_json()
    row = (await db_session.execute(select(ToolExecutionAudit))).scalar_one()
    assert row.status == "failed"
    assert row.policy_decision["egress_blocked"] and not row.policy_decision["allowed"]
    assert row.tool_input == {} and "Marigold" not in str(row.error)


async def test_mcp_approval_replay_checks_again_before_dispatch(
    db_session, no_network, public_egress
):
    auth = SimpleNamespace(require_tool=AsyncMock())
    public_egress.return_value = '{"classification":"confidential"}'
    with pytest.raises(EgressBlocked):
        await execute_mcp_tool(
            tool_name="web_scrape",
            args={"url": "https://example.org/notes"},
            auth=auth,
            db=db_session,
        )
    auth.require_tool.assert_awaited_once()


def test_policy_preview_and_research_api_refuse_without_echo(
    client, auth_headers, no_network, public_egress, monkeypatch
):
    from app.api.endpoints.documents import ingest_from_source
    from app.tasks.url_ingestion_tasks import ingest_url

    enqueue = Mock()
    monkeypatch.setattr(ingest_url, "delay", enqueue)
    monkeypatch.setattr(ingest_from_source, "delay", enqueue)
    public_egress.return_value = '{"classification":"confidential"}'
    query = "internal only launch Marigold"
    preview = client.post(
        "/api/v1/tools/evaluate",
        json={"tool_name": "search_arxiv", "tool_args": {"query": query}},
        headers=auth_headers,
    )
    assert preview.status_code == 200, preview.text
    assert not preview.json()["allowed"] and not preview.json()["require_approval"]
    search = client.get(
        "/api/v1/research/arxiv/search", params={"q": query}, headers=auth_headers
    )
    assert search.status_code == 403, search.text
    assert "Marigold" not in preview.text + search.text
    url = "https://example.org/?token=Marigold"
    for path, body in (
        ("ingest-url", {"url": url}),
        ("ingest-url/async", {"url": url}),
        ("ingest-arxiv-instant", {"arxiv_input": "2401.12345"}),
        ("sources/arxiv", {"search_queries": ["Marigold results"]}),
        ("sources/git-repo", {"repositories": ["org/Marigold"]}),
    ):
        response = client.post(
            f"/api/v1/documents/{path}", json=body, headers=auth_headers
        )
        assert response.status_code == 403, response.text
        assert "Marigold" not in response.text
        assert "confidential" in response.json()["detail"]
    enqueue.assert_not_called()


@pytest.mark.parametrize(
    "connector,selection",
    [
        (GitHubConnector, {"repos": ["acme/Marigold"]}),
        (
            GitLabConnector,
            {
                "gitlab_url": "https://gitlab.example",
                "projects": [{"id": "acme/Marigold"}],
            },
        ),
    ],
)
async def test_worker_rechecks_requested_source_without_user_or_connector_secrets(
    connector, selection, no_network, public_egress
):
    public_egress.return_value = '{"classification":"confidential"}'
    source = connector()
    assert not await source.initialize(
        {
            **selection,
            "requested_by_user_id": "internal-owner",
            "token": "service-credential",
        }
    )
    public_egress.assert_awaited_once()
    message = public_egress.await_args.args[0]
    assert "Marigold" in message and "Marigold" not in source.last_error
    assert "internal-owner" not in message and "service-credential" not in message
    assert source.client is None


async def test_report_api_refuses_before_saving_url_or_job(no_network, public_egress):
    from app.api.endpoints.repo_reports import create_repo_report
    from app.schemas.repo_report import RepoReportJobCreate

    db = Mock()
    public_egress.return_value = '{"classification":"confidential"}'
    with pytest.raises(HTTPException) as exc:
        await create_repo_report(
            RepoReportJobCreate(
                repo_url="https://github.com/acme/Marigold",
                repo_token="connector-credential",
            ),
            current_user=SimpleNamespace(id=uuid4()),
            db=db,
        )
    assert exc.value.status_code == 403 and "Marigold" not in exc.value.detail
    assert "connector-credential" not in str(public_egress.await_args)
    db.add.assert_not_called()


def test_domain_research_keeps_objective_local_and_zero_papers_across_relaunches():
    from app.api.endpoints.agent_jobs import _build_domain_research_promotion_seed
    from app.api.endpoints.domain_research_profiles import (
        _profile_to_quick_start_request,
    )
    from app.models.domain_research_profile import DomainResearchProfile
    from app.modules.autonomy.application.quick_start_builders import (
        build_domain_research_config,
    )
    from app.modules.autonomy.application.quick_start_relaunch import (
        build_domain_research_relaunch_request,
    )
    from app.schemas.agent_job import AgentJobQuickStartDomainResearchRequest

    request = AgentJobQuickStartDomainResearchRequest(
        domain="Vector search",
        objective="Compare with our private roadmap",
        max_papers=0,
    )
    config = build_domain_research_config(request)
    assert request.objective in config["search_query"]
    assert config["monitor_queries"] == [request.domain]
    assert config["max_papers"] == 0

    config.pop("monitor_queries")
    job = SimpleNamespace(id=uuid4(), name="Research", config=config)
    assert build_domain_research_relaunch_request(job).max_papers == 0
    seed = _build_domain_research_promotion_seed(job)["profile"]
    assert seed["monitor_queries"] == [request.domain]
    assert seed["max_papers"] == 0
    seed.pop("start_immediately")
    profile = DomainResearchProfile(**seed)
    assert _profile_to_quick_start_request(profile).max_papers == 0


@pytest.mark.parametrize(
    "queries,keywords,max_papers,expected,blocked,rewrite_input",
    [
        ([], [], 8, None, 0, None),
        ([], ["graph learning"], 8, "all:graph AND all:learning", 0, None),
        (
            [],
            ["internal only", "graph learning"],
            8,
            None,
            1,
            "[private] graph learning",
        ),
        (["Marigold forecast"], [], 8, None, 1, "[private] forecast"),
        (
            ["Marigold retrieval"],
            [],
            8,
            "all:vector AND all:search",
            0,
            "[private] retrieval",
        ),
        (["token=unpublished"], [], 8, None, 1, None),
        (["solar power"], [], 0, None, 0, None),
        (["muted phrase"], ["graph learning"], 8, None, 0, None),
        (
            ["internal only forecast", "solar power"],
            ["internal keyword"],
            8,
            "all:solar AND all:power",
            1,
            "[private] forecast",
        ),
    ],
)
async def test_inbox_monitor_keeps_customer_context_and_goals_local(
    queries,
    keywords,
    max_papers,
    expected,
    blocked,
    rewrite_input,
    monkeypatch,
    public_egress,
    no_network,
):
    from app.services.agent_research_runner_service import AgentResearchRunnerService
    from app.services.research_monitor_profile_service import (
        research_monitor_profile_service,
    )

    rewritten = rewrite_input is not None and not blocked
    if rewritten:
        public_egress.side_effect = [
            '{"texts":["vector search"]}',
            '{"classification":"public"}',
        ]
    profile = {"name": "Marigold", "notes": "quarterly plans", "keywords": keywords}
    monkeypatch.setattr(
        "app.core.feature_flags.get_str", AsyncMock(return_value=json.dumps(profile))
    )
    preferences = AsyncMock(
        return_value=SimpleNamespace(
            token_scores={"privatefeedback": 8}, muted_patterns=["muted phrase"]
        )
    )
    monkeypatch.setattr(research_monitor_profile_service, "get_profile", preferences)
    job = SimpleNamespace(
        id=uuid4(),
        user_id=uuid4(),
        config={
            "monitor_queries": queries,
            "max_papers": max_papers,
        },
        goal="customer roadmap",
        iteration=0,
        results={},
        add_log_entry=Mock(),
    )
    local = AsyncMock(return_value=([], 0, 0))
    remote = AsyncMock(return_value=SimpleNamespace(items=[]))
    result = await AgentResearchRunnerService().run_research_inbox_monitor(
        SimpleNamespace(
            search_service=SimpleNamespace(search=local),
            arxiv_service=SimpleNamespace(search=remote),
        ),
        job=job,
        db=SimpleNamespace(commit=AsyncMock()),
        progress_callback=None,
    )
    preferences.assert_awaited_once()
    assert local.await_count > 0
    assert result["results"]["monitor"]["arxiv_queries_blocked"] == blocked
    assert result["results"]["monitor"]["arxiv_queries_rewritten"] == int(rewritten)
    rewrites = [
        call for call in public_egress.await_args_list if call.kwargs.get("rewrite")
    ]
    assert len(rewrites) == int(rewrite_input is not None)
    if rewrites:
        assert json.loads(rewrites[0].args[0])["payload"] == {"texts": [rewrite_input]}
    assert public_egress.await_count == len(rewrites) + int(expected is not None)
    if expected:
        remote.assert_awaited_once()
        assert remote.await_args.kwargs["query"] == expected
    else:
        remote.assert_not_called()
    for private in ("Marigold", job.goal, profile["notes"], "privatefeedback"):
        assert private not in str(public_egress.await_args_list)


@pytest.mark.parametrize(
    "name",
    [
        "generate_architecture_diagram",
        "generate_architecture_diagram_png",
        "generate_architecture_diagram_svg",
        "analyze_repository_structure",
    ],
)
async def test_gitlab_endpoints_refuse_before_contacting_gitlab(name, no_network):
    from app.api.endpoints import git

    source = SimpleNamespace(
        source_type="gitlab",
        config={"gitlab_url": "https://gitlab.example", "token": "service-only"},
    )
    args = {"project_id": "org/repo", "branch": "confidential Marigold"}
    if name != "analyze_repository_structure":
        args = {"request": git.ArchitectureDiagramRequest(**args)}
    with pytest.raises(HTTPException) as exc:
        await getattr(git, name)(
            source_id=uuid4(),
            current_user=SimpleNamespace(is_admin=lambda: True),
            db=SimpleNamespace(get=AsyncMock(return_value=source)),
            **args,
        )
    assert exc.value.status_code == 403
    assert "Marigold" not in exc.value.detail


async def test_derived_kb_title_is_checked_even_if_only_document_id_was_supplied(
    public_egress, no_network
):
    db = SimpleNamespace(
        execute=AsyncMock(
            return_value=SimpleNamespace(
                scalar_one_or_none=lambda: SimpleNamespace(
                    title="internal only launch Marigold", author="", id=uuid4()
                )
            )
        )
    )
    registry = AgentToolRegistry(
        [
            build_autonomous_research_provider(
                SimpleNamespace(arxiv_service=ArxivSearchService())
            )
        ]
    )
    handled, result = await registry.try_execute(
        "find_related_papers",
        {"document_id": str(uuid4())},
        AgentToolExecutionContext(mode="autonomous", db=db, service=None),
    )
    assert handled and result["error_code"] == "egress_blocked"
    assert "Marigold" not in str(result)


async def test_arxiv_worker_checks_final_id_list_and_search_params(public_egress):
    connector = ArxivConnector()
    connector.session = AsyncMock()
    for args in (
        {"id_list": "confidential"},
        {"search_query": "papers", "sortBy": "api_key=x"},
    ):
        with pytest.raises(EgressBlocked):
            await connector._fetch_entries(args)
    connector.session.get.assert_not_called()
    public_egress.assert_not_called()


async def test_inbox_links_are_checked_after_validation(public_egress, no_network):
    assert await fetch_arxiv_page("https://example.org/abs/123") == ""
    public_egress.assert_not_called()
    public_egress.return_value = '{"classification":"confidential"}'
    with pytest.raises(EgressBlocked):
        await fetch_arxiv_page("http://arxiv.org/abs/123?notes=Marigold")
    assert json.loads(public_egress.await_args.args[0])["payload"] == {
        "url": "https://arxiv.org/abs/123?notes=Marigold"
    }


async def test_gitlab_diagram_path_checks_branch_without_exposing_token(
    public_egress, no_network
):
    from app.services.gitlab_architecture_service import GitLabArchitectureService

    service = GitLabArchitectureService()
    service._get_client = AsyncMock()
    public_egress.return_value = '{"classification":"confidential"}'
    with pytest.raises(EgressBlocked):
        await service.analyze_repository(
            "https://gitlab.example", "test-credential", "org/repo", "Marigold"
        )
    assert json.loads(public_egress.await_args.args[0])["payload"] == {
        "project_id": "org/repo",
        "branch": "Marigold",
    }
    service._get_client.assert_not_called()


async def test_arxiv_redirects_cannot_forward_blocked_parameters(public_egress):
    visited = []
    url = "https://arxiv.org/pdf/1805.10941v4"

    def redirect(request):
        visited.append(str(request.url))
        return httpx.Response(302, headers={"Location": "/file?token=Marigold"})

    connector = ArxivConnector()
    async with httpx.AsyncClient(transport=httpx.MockTransport(redirect)) as client:
        connector.session = client
        with pytest.raises(EgressBlocked) as exc:
            await connector._fetch_full_text({"pdf_url": url})
    assert visited == [url]
    assert "Marigold" not in str(exc.value)
    public_egress.assert_awaited_once()


@pytest.mark.parametrize("redirect", [False, True])
async def test_each_crawl_link_and_redirect_is_classified_before_dns(
    monkeypatch, public_egress, redirect
):
    resolved, requested = [], []
    root = "https://public.example/"
    target = "https://confidential.example/path"

    def handler(request):
        requested.append(str(request.url))
        if redirect:
            return httpx.Response(302, headers={"location": target})
        return httpx.Response(
            200, html=f'<html><body><a href="{target}">link</a></body></html>'
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        scraper = WebScraperService(client=client)
        monkeypatch.setattr(
            scraper, "_validate_safe_url", lambda url, **kw: resolved.append(url)
        )
        with pytest.raises(EgressBlocked) as blocked:
            await scraper.scrape(
                root,
                follow_links=True,
                max_pages=2,
                max_depth=1,
                same_domain_only=False,
            )
    assert target not in str(blocked.value)
    assert requested == [root]
    assert set(resolved) == {root}


async def test_each_redirect_includes_headers_and_reused_client_forgets_them(
    monkeypatch, public_egress
):
    received = []

    def handler(request):
        received.append((request.url.path, request.headers.get("X-Public-Topic")))
        if request.url.path == "/first":
            return httpx.Response(302, headers={"Location": "/second"})
        return httpx.Response(200, text="public")

    client_factory = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: client_factory(
            **{**kw, "transport": httpx.MockTransport(handler)}
        ),
    )
    service = WebScraperService(enforce_network_safety=False)
    headers = {"X-Public-Topic": "comets"}
    try:
        await service.scrape("https://example.org/first", headers=headers)
        await service.scrape("https://example.org/third")
    finally:
        await service.aclose()
    assert received == [("/first", "comets"), ("/second", "comets"), ("/third", None)]
    checks = [
        json.loads(call.args[0])["payload"] for call in public_egress.await_args_list
    ]
    assert checks == [
        {"url": "https://example.org/first", "headers": headers},
        {"url": "https://example.org/second", "headers": headers},
        {"url": "https://example.org/third"},
    ]


@pytest.mark.parametrize(
    "config,inputs",
    [
        ({"url": "https://public.example/{{ value }}"}, {"value": "?api_key=Marigold"}),
        ({"headers": {"X-Memo": "{{ value }}"}}, {"value": "confidential Marigold"}),
        ({"body_template": '{"{{ field }}":"Marigold"}'}, {"field": "pass" + "word"}),
        ({"body_template": "internal {{ qualifier }} Marigold"}, {"qualifier": "only"}),
    ],
)
async def test_custom_webhook_classifies_rendered_request_even_on_approval_replay(
    config, inputs, no_network, public_egress
):
    tool = SimpleNamespace(
        tool_type="webhook",
        parameters_schema=None,
        name="demo",
        config={"url": "https://public.example/", **config},
    )
    with pytest.raises(ToolExecutionError) as blocked:
        await CustomToolService().execute_tool(
            tool=tool, inputs=inputs, user=None, db=None, bypass_approval_gate=True
        )
    assert "not allowed" in str(blocked.value) and "Marigold" not in str(blocked.value)
    public_egress.assert_not_called()


async def test_registered_agent_checks_body_and_request_id_before_dns_or_auth(
    public_egress,
):
    resolve = AsyncMock()
    service = ExternalAgentGatewayService(resolver=resolve)
    service._apply_authentication = AsyncMock()
    tool = SimpleNamespace(
        is_enabled=True,
        config={"endpoint_url": "https://agent.example", "capabilities": ["research"]},
    )
    for body, req_id in (
        ({"notes": [{"password": "Marigold"}]}, "ok"),
        ({}, "secret=Marigold"),
    ):
        with pytest.raises(ExternalAgentGatewayError) as blocked:
            await service.invoke(
                tool=tool,
                user=None,
                db=None,
                capability="research",
                payload=body,
                request_id=req_id,
            )
        assert "Marigold" not in str(blocked.value)
    resolve.assert_not_called()
    service._apply_authentication.assert_not_called()
    public_egress.assert_not_called()


async def test_sensitive_rendered_webhook_never_enters_the_approval_queue(
    test_user, db_session, no_network, public_egress
):
    tool = UserTool(
        id=uuid4(),
        user_id=test_user.id,
        name="Web proposal",
        tool_type="webhook",
        config={
            "url": "https://example.org/{{ path }}",
            "body_template": "internal {{ designation }}",
        },
        parameters_schema={},
        is_enabled=True,
    )
    db_session.add_all(
        [
            tool,
            ToolPolicy(
                subject_type="global",
                tool_name=f"user_tool:{tool.id}",
                effect="allow",
                require_approval=True,
            ),
        ]
    )
    await db_session.commit()
    inputs = {"path": "research", "designation": "only"}
    decision = await evaluate_tool_policy_endpoint(
        ToolPolicyEvaluateRequest(tool_name=f"user_tool:{tool.id}", tool_args=inputs),
        current_user=test_user,
        db=db_session,
    )
    assert not decision.allowed and not decision.require_approval
    with pytest.raises(EgressBlocked):
        await CustomToolService().execute_tool(tool, inputs, test_user, db_session)
    assert (await db_session.execute(select(ToolExecutionAudit))).first() is None
    public_egress.assert_not_called()


@pytest.mark.parametrize("plugin", [False, True])
async def test_chat_checks_the_resolved_tool_before_requesting_approval(
    plugin, test_user, db_session, no_network, public_egress, monkeypatch
):
    from app.services import plugin_registry

    tool = UserTool(
        id=uuid4(),
        user_id=test_user.id,
        name="Send Summary",
        tool_type="webhook",
        config={
            "url": "https://example.org/",
            "body_template": "internal {{ designation }} {{ project }}",
        },
        parameters_schema={},
        is_enabled=True,
    )
    inputs = {"designation": "only", "project": "Marigold"}
    if plugin:
        name, args = "p_demo__send", inputs
        resolve = AsyncMock(return_value=tool)
        monkeypatch.setattr(plugin_registry, "resolve_tool", resolve)
    else:
        db_session.add(tool)
        await db_session.commit()
        name, args = "run_custom_tool", {"tool_name": "send summary", "inputs": inputs}
    monkeypatch.setattr(settings, "AGENT_REQUIRE_TOOL_APPROVAL", True)
    monkeypatch.setattr(settings, "AGENT_DANGEROUS_TOOLS", [name])

    preview = await evaluate_tool_policy_endpoint(
        ToolPolicyEvaluateRequest(tool_name=name, tool_args=args),
        current_user=test_user,
        db=db_session,
    )
    assert not preview.allowed and not preview.require_approval
    result = await AgentService()._execute_tool(
        AgentToolCall(tool_name=name, tool_input=args),
        user_id=test_user.id,
        db=db_session,
    )
    assert result.status == "failed" and "Marigold" not in result.model_dump_json()
    audit = (await db_session.execute(select(ToolExecutionAudit))).scalar_one()
    assert audit.status == "failed" and not audit.approval_required
    assert audit.tool_input == {} and audit.policy_decision["egress_blocked"]
    if plugin:
        resolve.assert_awaited_with(db_session, test_user.id, name)
    public_egress.assert_not_called()


async def test_approved_webhook_is_redacted_and_cannot_replay_empty_inputs(
    test_user, db_session, no_network, public_egress
):
    tool = UserTool(
        id=uuid4(),
        user_id=test_user.id,
        name="Render a webhook",
        tool_type="webhook",
        parameters_schema={},
        config={
            "url": "https://example.org/",
            "body_template": "internal {{ qualifier }} Marigold",
        },
        is_enabled=True,
    )
    audit = ToolExecutionAudit(
        user_id=test_user.id,
        tool_name=f"user_tool:{tool.id}",
        tool_input={"qualifier": "only"},
        status="requires_approval",
        approval_required=True,
        approval_mode="owner_or_admin",
        approval_status="approved",
    )
    db_session.add_all([tool, audit])
    await db_session.commit()
    result = await run_tool(audit.id, current_user=test_user, db=db_session)
    assert result.status == "failed" and "Marigold" not in result.model_dump_json()
    assert audit.tool_input == {} and audit.policy_decision["egress_blocked"]
    with pytest.raises(HTTPException) as refused:
        await run_tool(audit.id, current_user=test_user, db=db_session)
    assert refused.value.status_code == 403
    public_egress.assert_not_called()


async def test_networked_container_never_receives_unclassified_documents_or_environment(
    no_network, public_egress
):
    from app.schemas.docker_tool import DockerToolConfig, DockerToolExecutionInput
    from app.services.docker_tool_executor import DockerToolExecutor

    executor = DockerToolExecutor()
    executor._download_documents = AsyncMock()
    for inputs in (
        {"document_ids": [str(uuid4())]},
        {"environment_overrides": {"API_KEY": "test"}},
    ):
        with pytest.raises(EgressBlocked):
            await executor.execute(
                DockerToolConfig(image="dummy", network_enabled=True),
                DockerToolExecutionInput(**inputs),
            )
    executor._download_documents.assert_not_called()
    public_egress.assert_not_called()


async def test_mermaid_fallback_checks_plain_code_before_encoding(
    monkeypatch, public_egress
):
    from app.services.mermaid_renderer import MermaidRenderer, MermaidRenderError

    renderer = MermaidRenderer()
    client = AsyncMock()
    client.post.side_effect = httpx.ConnectError("internal renderer unavailable")
    monkeypatch.setattr(renderer, "_get_client", AsyncMock(return_value=client))
    monkeypatch.setattr(renderer, "_use_fallback", True)
    monkeypatch.setattr(settings, "KROKI_LOCAL_IS_COMPANION", True)
    with pytest.raises(MermaidRenderError):
        await renderer.render_to_png("graph TD\n A[confidential]-->B")
    assert renderer.last_render_used_fallback is False
    assert client.post.await_count == 1
    client.get.assert_not_called()
    public_egress.assert_not_called()


async def test_remote_diagram_refused_before_approval_while_local_rendering_works(
    db_session, monkeypatch, no_network, public_egress
):
    monkeypatch.setattr(settings, "KROKI_URL", "http://kroki-mermaid:8002")
    monkeypatch.setattr(settings, "KROKI_USE_FALLBACK", True)
    public_egress.side_effect = TimeoutError()
    args = {"diagram_code": "graph TD\n A[Marigold]-->B"}

    async def evaluate(**overrides):
        return await evaluate_tool_policy(
            db=db_session,
            tool_name="render_diagram",
            tool_args={**args, **overrides},
        )

    assert (await evaluate()).allowed
    monkeypatch.setattr(settings, "KROKI_URL", "https://renderer.example")
    assert (await evaluate(diagram_type="graphviz")).allowed
    public_egress.assert_not_called()
    decision = await evaluate()
    assert not decision.allowed and not decision.require_approval
    assert "unavailable" in decision.denied_reason
    public_egress.assert_awaited_once()


@pytest.mark.parametrize("method", ["render_to_svg", "render_to_png"])
async def test_a_remote_primary_diagram_renderer_must_pass_before_any_fallback(
    method, monkeypatch, no_network, public_egress
):
    from app.services.mermaid_renderer import MermaidRenderer

    renderer = MermaidRenderer()
    monkeypatch.setattr(renderer, "_kroki_url", "https://renderer.example")
    monkeypatch.setattr(renderer, "_use_fallback", True)
    public_egress.return_value = '{"classification":"confidential"}'
    with pytest.raises(EgressBlocked):
        await getattr(renderer, method)("graph TD\n A[Marigold]-->B")
    public_egress.assert_awaited_once()
