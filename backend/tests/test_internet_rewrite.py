"""Prove that the approved replacement, and only the replacement, leaves the app."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from urllib.parse import parse_qsl, urlsplit
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import select

from app.api.endpoints.tool_audit import run_tool
from app.api.endpoints.tool_policies import evaluate_tool_policy_endpoint
from app.core.config import settings
from app.models.tool_audit import ToolExecutionAudit
from app.models.tool_policy import ToolPolicy
from app.schemas.agent import AgentToolCall
from app.schemas.tool_policy import ToolPolicyEvaluateRequest
from app.services.agent_service import AgentService
from app.services.agent_tool_providers.base import (
    AgentToolExecutionContext,
    AgentToolRegistry,
)
from app.services.agent_tool_providers.research import (
    build_autonomous_research_provider,
)
from app.services.agent_tool_providers.web_research import (
    build_autonomous_web_research_provider,
)
from app.services.arxiv_search_service import ArxivSearchService
from app.services.confidential_data import (
    Classification,
    EgressBlocked,
    classify_for_internet,
    internet_call_scope,
)
from app.services.connectors.arxiv_connector import ArxivConnector
from app.services.custom_tool_service import CustomToolService
from app.services.external_agent_gateway_service import ExternalAgentGatewayService
from app.services.internet_rewrite import (
    prepare_public_request,
    preserve_approved_request,
)
from app.services.web_scraper_service import OutboundGuard, WebScraperService

pytestmark = pytest.mark.unit

PUBLIC = '{"classification":"public"}'
PRIVATE = '{"classification":"confidential"}'
ORIGINAL = "Marigold launch latency targets"
SAFE = "latency benchmarking methods"
PROPOSAL = json.dumps({"texts": [SAFE]})


@pytest.mark.parametrize("native", [False, True])
async def test_only_a_separately_verified_query_reaches_the_internet(
    native, monkeypatch
):
    base = "https://policy.corp.example"
    monkeypatch.setattr(settings, "LLM_PROVIDER", "ollama" if native else "openai")
    monkeypatch.setattr(
        settings, "EGRESS_CLASSIFIER_BASE_URL", "" if native else base + "/v1"
    )
    monkeypatch.setattr(settings, "OLLAMA_BASE_URL", base)
    monkeypatch.setattr(settings, "EGRESS_CLASSIFIER_API_KEY", "policy-only")
    model_calls, sent = [], []

    def peer(request):
        if request.url.host != "policy.corp.example":
            sent.append(request)
            return httpx.Response(200, text="")
        model_calls.append(request)
        reply = [PRIVATE, PROPOSAL, PUBLIC][len(model_calls) - 1]
        message = {"role": "assistant", "content": reply}
        response = (
            {"done": True, "message": message}
            if native
            else {"choices": [{"finish_reason": "stop", "message": message}]}
        )
        return httpx.Response(200, json=response)

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: client(transport=httpx.MockTransport(peer), **kw),
    )
    registry = AgentToolRegistry([build_autonomous_web_research_provider(None)])
    params = {"query": ORIGINAL, "max_results": 3}
    _, result = await registry.try_execute(
        "search_web",
        params,
        AgentToolExecutionContext(mode="autonomous", db=None, service=None),
    )
    assert result["success"] and result["egress_rewritten"]
    assert params["query"] == ORIGINAL
    assert "Marigold" not in str(result)
    assert len(model_calls) == 3
    for call in model_calls:
        assert call.url.path == ("/api/chat" if native else "/v1/chat/completions")
        assert call.headers.get("authorization") == (
            None if native else "Bearer policy-only"
        )
        assert "tools" not in json.loads(call.content)
    messages = [json.loads(call.content)["messages"] for call in model_calls]
    assert all(len(pair) == 2 for pair in messages)
    assert messages[0][0] == messages[2][0] != messages[1][0]
    assert [json.loads(pair[1]["content"])["payload"] for pair in messages] == [
        {"query": ORIGINAL},
        {"texts": [ORIGINAL]},
        {"query": SAFE},
    ]
    (request,) = sent
    assert request.url.host == "html.duckduckgo.com"
    assert dict(request.url.params) == {"q": SAFE}
    assert "authorization" not in request.headers
    assert not request.content


async def test_local_private_text_is_masked_before_rewriting(
    public_egress, monkeypatch
):
    monkeypatch.setattr(settings, "EGRESS_CONFIDENTIAL_TERMS", "Marigold")
    public_egress.side_effect = [PROPOSAL, PUBLIC]
    original = (
        "Internal only Marigold latency for Acme via person@example.org on wiki.corp"
    )
    request = await prepare_public_request(
        "search_web", {"query": original}, private_terms=("Acme",)
    )
    assert request == {"query": SAFE}
    first, second = public_egress.await_args_list
    assert first.kwargs == {"rewrite": True}
    assert "latency" in first.args[0]
    for marker in ("marigold", "internal only", "acme", "person@", "wiki.corp"):
        assert marker not in first.args[0].casefold()
    assert json.loads(second.args[0])["payload"] == request


@pytest.mark.parametrize(
    "reply",
    [
        None,
        "",
        PUBLIC,
        "not json",
        '{"texts":[]}',
        '{"texts":[12]}',
        '{"texts":["first","unexpected"]}',
        '{"texts":["one"],"texts":["two"]}',
        '{"texts":["safe"],"url":"https://elsewhere.example/"}',
        '{"texts":["[private]"]}',
        '{"texts":["https://elsewhere.example/"]}',
        '{"texts":["word\\nHeader: injected"]}',
        '{"texts":["internal only plans"]}',
        json.dumps({"texts": [ORIGINAL]}),
        json.dumps({"texts": [ORIGINAL.upper()]}),
        json.dumps({"texts": [ORIGINAL + "?!"]}),
        json.dumps({"texts": ["public version of " + ORIGINAL]}),
        json.dumps({"texts": ["hidden\u200bterm"]}),
        json.dumps({"texts": ["x" * 17_000]}),
        TimeoutError("Marigold"),
    ],
)
async def test_invalid_rewrite_never_falls_back_to_original(
    public_egress, monkeypatch, reply
):
    public_egress.side_effect = [PRIVATE, reply, PUBLIC]
    send = AsyncMock()
    monkeypatch.setattr(httpx.AsyncClient, "get", send)
    provider = build_autonomous_web_research_provider(None)
    result = await provider.execute(
        "search_web",
        {"query": ORIGINAL},
        AgentToolExecutionContext(mode="autonomous", db=None, service=None),
    )
    assert result["error_code"] == "egress_blocked"
    assert "Marigold" not in str(result)
    assert public_egress.await_count == 2
    send.assert_not_called()


async def test_explicit_unknown_allows_a_proposal_but_still_needs_public_verification(
    public_egress,
):
    public_egress.side_effect = ['{"classification":"unknown"}', PROPOSAL, PUBLIC]
    assert await prepare_public_request("search_web", {"query": ORIGINAL}) == {
        "query": SAFE
    }
    assert public_egress.await_count == 3


@pytest.mark.parametrize(
    "reply", ["malformed", '{"classification":"maybe"}', TimeoutError()]
)
async def test_broken_initial_check_never_invokes_rewriter(public_egress, reply):
    public_egress.side_effect = [reply, PROPOSAL, PUBLIC]
    with pytest.raises(EgressBlocked):
        await prepare_public_request("search_web", {"query": ORIGINAL})
    public_egress.assert_awaited_once()


@pytest.mark.parametrize(
    "status", [{"done": False}, {"done_reason": "length"}, {"error": "failed"}]
)
async def test_ollama_requires_a_complete_successful_rewrite(monkeypatch, status):
    monkeypatch.setattr(settings, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(settings, "EGRESS_CONFIDENTIAL_TERMS", "Marigold")
    response = {"done": True, "message": {"content": PROPOSAL}, **status}
    post = AsyncMock(
        return_value=httpx.Response(
            200, json=response, request=httpx.Request("POST", "https://policy.example")
        )
    )
    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    with pytest.raises(EgressBlocked):
        await prepare_public_request("search_web", {"query": ORIGINAL})
    post.assert_awaited_once()


@pytest.mark.parametrize(
    "verification", [PRIVATE, '{"classification":"unknown"}', "bad", TimeoutError()]
)
async def test_second_verdict_is_binding_and_does_not_loop(public_egress, verification):
    public_egress.side_effect = [PRIVATE, PROPOSAL, verification]
    with pytest.raises(EgressBlocked):
        await prepare_public_request("search_web", {"query": ORIGINAL})
    assert public_egress.await_count == 3


@pytest.mark.parametrize(
    "operation,payload",
    [
        ("search_web", {"query": "api_key=Marigold libraries"}),
        ("search_web", {"query": "confidential incident api%5Fkey%3DMarigold"}),
        ("fetch_url", {"url": "https://example.org/?q=solar&token=Marigold"}),
        ("fetch_url", {"url": "https://example.org/confidential?q=solar"}),
        ("fetch_url", {"url": "https://example.org/?q=confidential%FF"}),
        ("fetch_url", {"url": "ftp://example.org/?q=confidential"}),
        ("ingest_arxiv_papers", {"search_queries": ["confidential term", None]}),
        ("external_agent", {"body": {"action": "confidential"}}),
        (
            "search_arxiv",
            {"params": {"search_query": "solar", "id_list": "internal only"}},
        ),
        (
            "external_agent",
            {"request_id": "confidential", "payload": {"text": "solar"}},
        ),
        ("webhook", {"headers": {"Authorization": "token"}, "json": {"text": "solar"}}),
        ("docker_execute", {"command": "echo confidential"}),
        ("clone_and_index_repo", {"branch": "confidential"}),
    ],
)
async def test_immutable_values_and_credentials_are_never_rewritten(
    operation, payload, public_egress
):
    with pytest.raises(EgressBlocked):
        await prepare_public_request(operation, payload)
    public_egress.assert_not_called()


@pytest.mark.parametrize(
    "capability", ["compops.actions.approve", " MLflow.runs.search "]
)
async def test_queued_typed_calls_cannot_be_rewritten(public_egress, capability):
    public_egress.side_effect = [PRIVATE, PROPOSAL, PUBLIC]
    with pytest.raises(EgressBlocked):
        await prepare_public_request(
            "enqueue_external_agent_call",
            {"capability": capability, "payload": {"message": ORIGINAL}},
        )
    public_egress.assert_awaited_once()


async def test_cached_approval_covers_only_the_approved_text(public_egress):
    public_egress.side_effect = [PRIVATE, PROPOSAL, PUBLIC, PRIVATE, PRIVATE]
    original = {"query": ORIGINAL}
    async with internet_call_scope():
        safe = await prepare_public_request("search_web", original)
        assert await classify_for_internet("search_web", safe) is Classification.PUBLIC
        assert (
            await classify_for_internet("search_web", original)
            is Classification.CONFIDENTIAL
        )
    async with preserve_approved_request():
        with pytest.raises(EgressBlocked):
            await prepare_public_request("search_web", safe)
    assert public_egress.await_count == 5


async def test_url_rewrite_preserves_host_path_other_parameters_and_encoding(
    public_egress,
):
    original = (
        "https://example.org/find?lang=en&q=Marigold+status&q=solar%20power"
        "&tag=A%2fB&tag=two#results"
    )
    replacement = "milestones & schedules"
    proposal = json.dumps({"texts": [replacement, "solar power"]})
    public_egress.side_effect = [PRIVATE, proposal, PUBLIC]
    result = await prepare_public_request("fetch_url", {"url": original})
    assert result["url"] == original.replace(
        "Marigold+status", "milestones+%26+schedules"
    )
    assert parse_qsl(urlsplit(result["url"]).query)[1] == ("q", replacement)
    assert json.loads(public_egress.await_args_list[1].args[0])["payload"] == {
        "texts": ["Marigold status", "solar power"]
    }
    assert json.loads(public_egress.await_args.args[0])["payload"] == result


async def test_redirect_uses_the_verified_search_value_before_resolving(
    monkeypatch, public_egress
):
    public_egress.side_effect = [PUBLIC, PRIVATE, PROPOSAL, PUBLIC]
    visited, resolved = [], []
    root = "https://example.org/"
    safe = root + "find?q=latency+benchmarking+methods"

    def handler(request):
        visited.append(str(request.url))
        if len(visited) == 1:
            return httpx.Response(302, headers={"Location": "/find?q=Marigold"})
        return httpx.Response(200, html="<html><body>results</body></html>")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        scraper = WebScraperService(client=client)
        monkeypatch.setattr(
            scraper, "_validate_safe_url", lambda url, **kwargs: resolved.append(url)
        )
        result = await scraper.scrape(root)
    assert visited == [root, safe] and set(resolved) == {root, safe}
    assert "Marigold" not in str(result)


async def test_queued_requests_pass_only_checked_queries_to_workers(
    public_egress, monkeypatch
):
    from app.api.endpoints import documents
    from app.schemas.document import ArxivSourceRequest, IngestUrlRequest
    from app.tasks.url_ingestion_tasks import ingest_url

    user = SimpleNamespace(username="local-user", id=uuid4())
    queue_url = Mock(return_value=SimpleNamespace(id="job-id"))
    monkeypatch.setattr(ingest_url, "delay", queue_url)
    monkeypatch.setattr(
        "app.core.cache.get_redis_client", AsyncMock(return_value=AsyncMock())
    )
    public_egress.side_effect = [PRIVATE, PROPOSAL, PUBLIC]
    await documents.ingest_url_async(
        IngestUrlRequest(url="https://example.org/?q=Marigold", title="Local title"),
        current_user=user,
    )
    queued = queue_url.call_args.args[0]
    assert queued["url"] == "https://example.org/?q=latency+benchmarking+methods"
    assert queued["title"] == "Local title"
    assert "Local title" not in str(public_egress.await_args_list)

    create = AsyncMock(return_value=SimpleNamespace(id=uuid4()))
    monkeypatch.setattr(documents.document_service, "create_document_source", create)
    monkeypatch.setattr(documents, "_source_response", lambda source, owner: source)
    queue_source = Mock()
    monkeypatch.setattr(documents.ingest_from_source, "delay", queue_source)
    public_egress.side_effect = [
        PRIVATE,
        json.dumps({"texts": [SAFE, "all:geology"]}),
        PUBLIC,
    ]
    await documents.submit_arxiv_request(
        ArxivSourceRequest(search_queries=[ORIGINAL, "all:geology"], auto_sync=True),
        current_user=user,
        db=AsyncMock(),
    )
    config = create.await_args.kwargs["config"]
    assert config["queries"] == config["display"]["queries"] == [SAFE, "all:geology"]
    assert "Marigold" not in str(config)
    queue_source.assert_called_once()


@pytest.mark.parametrize(
    "old,new",
    [
        ("all:Marigold AND cat:cs.AI", "all:cache AND cat:cs.DB"),
        ("all:Marigold AND id:2201.12345", "all:cache"),
        ("all:Marigold", "all:cache AND doi:10.1234/example"),
        ("all:Marigold", "all:"),
    ],
)
async def test_arxiv_rejects_changed_selectors(public_egress, old, new):
    public_egress.side_effect = [PRIVATE, json.dumps({"texts": [new]}), PUBLIC]
    with pytest.raises(EgressBlocked):
        await prepare_public_request("search_arxiv", {"params": {"search_query": old}})
    assert public_egress.await_count == 2


async def test_masking_preserves_case_sensitive_arxiv_category(
    public_egress, monkeypatch
):
    monkeypatch.setattr(settings, "EGRESS_CONFIDENTIAL_TERMS", "Marigold")
    public_egress.side_effect = ['{"texts":["all:cache AND cat:cs.AI"]}', PUBLIC]
    updated = await prepare_public_request(
        "search_arxiv", {"params": {"search_query": "all:MARIGOLD AND cat:cs.AI"}}
    )
    assert updated["params"]["search_query"] == "all:cache AND cat:cs.AI"
    proposal = json.loads(public_egress.await_args_list[0].args[0])
    assert proposal["payload"]["texts"] == ["all:[private] AND cat:cs.AI"]


async def test_batch_worker_uses_the_checked_query(public_egress, monkeypatch):
    public_egress.side_effect = [PRIVATE, PROPOSAL, PUBLIC, PUBLIC]
    create = AsyncMock(return_value=SimpleNamespace(id=uuid4(), name="Papers"))
    executor = SimpleNamespace(
        document_service=SimpleNamespace(create_document_source=create)
    )
    job = SimpleNamespace(id=uuid4(), user_id=uuid4())
    queue = Mock()
    monkeypatch.setattr("app.services.job_dispatch.enqueue", queue)
    registry = AgentToolRegistry([build_autonomous_research_provider(executor)])
    params = {"search_queries": [ORIGINAL], "display": "confidential local description"}
    _, result = await registry.try_execute(
        "batch_ingest_papers",
        params,
        AgentToolExecutionContext(
            mode="autonomous", db=AsyncMock(), service=executor, job=job
        ),
    )
    assert result["success"] and result["egress_rewritten"]
    config = create.await_args.kwargs["config"]
    assert config["queries"] == [SAFE] and config["display"] == params["display"]
    queue.assert_called_once()
    connector = ArxivConnector()
    assert await connector.initialize(config)
    try:
        send = AsyncMock(
            return_value=httpx.Response(
                200, text="<feed/>", request=httpx.Request("GET", "https://arxiv.org")
            )
        )
        monkeypatch.setattr(connector.session, "get", send)
        await connector.list_documents()
        send.assert_awaited_once()
        assert send.await_args.kwargs["params"]["search_query"] == SAFE
    finally:
        await connector.cleanup()
    assert params["display"] not in str(public_egress.await_args_list)


@pytest.mark.parametrize("worker", [True, False])
async def test_arxiv_rechecks_and_sends_only_public_search_params(
    public_egress, monkeypatch, worker
):
    public_egress.side_effect = [PRIVATE, PROPOSAL, PUBLIC]
    sent = AsyncMock(
        return_value=httpx.Response(
            200, text="<feed/>", request=httpx.Request("GET", "https://arxiv.org")
        )
    )
    if worker:
        connector = ArxivConnector()
        connector.session = SimpleNamespace(get=sent)
        await connector._fetch_entries({"search_query": ORIGINAL, "max_results": 4})
    else:
        monkeypatch.setattr(httpx.AsyncClient, "get", sent)
        await ArxivSearchService().search(query=ORIGINAL, max_results=4)
    sent.assert_awaited_once()
    actual = sent.await_args.kwargs["params"]
    assert actual["search_query"] == SAFE and actual["max_results"] == 4
    assert json.loads(public_egress.await_args.args[0])["payload"]["params"] == actual


async def test_policy_preview_shows_only_modified_arguments(
    test_user, db_session, public_egress
):
    public_egress.side_effect = [PRIVATE, PROPOSAL, PUBLIC]
    args = {"url": "https://example.org/search?q=Marigold", "focus": "local memo"}
    preview = await evaluate_tool_policy_endpoint(
        ToolPolicyEvaluateRequest(tool_name="summarize_url", tool_args=args),
        current_user=test_user,
        db=db_session,
    )
    assert preview.allowed
    assert preview.rewritten_args == {
        "url": "https://example.org/search?q=latency+benchmarking+methods"
    }
    assert "Marigold" not in preview.model_dump_json()
    assert "local memo" not in str(public_egress.await_args_list)


async def test_chat_approval_records_the_checked_version_only(
    test_user, db_session, public_egress, monkeypatch
):
    public_egress.side_effect = [PRIVATE, PROPOSAL, PUBLIC]
    monkeypatch.setattr(settings, "AGENT_REQUIRE_TOOL_APPROVAL", True)
    db_session.add(
        ToolPolicy(
            subject_type="global",
            tool_name="search_arxiv",
            effect="allow",
            require_approval=True,
        )
    )
    await db_session.commit()
    result = await AgentService()._execute_tool(
        AgentToolCall(
            tool_name="search_arxiv", tool_input={"query": ORIGINAL, "max_results": 3}
        ),
        user_id=test_user.id,
        db=db_session,
    )
    audit = (await db_session.execute(select(ToolExecutionAudit))).scalar_one()
    assert audit.status == result.status == "requires_approval"
    assert audit.policy_decision["egress_rewritten"]
    assert audit.tool_input == result.tool_input == {"query": SAFE, "max_results": 3}
    assert "Marigold" not in result.model_dump_json()


async def test_mcp_approval_uses_the_effective_url(
    test_user, db_session, public_egress
):
    from app.mcp.server import MCPToolCallRequest, call_tool

    db_session.add(
        ToolPolicy(
            subject_type="global",
            tool_name="mcp:web_scrape",
            effect="allow",
            require_approval=True,
        )
    )
    await db_session.commit()
    auth = SimpleNamespace(
        user=test_user,
        user_id=test_user.id,
        require_tool=AsyncMock(),
        api_key=SimpleNamespace(id=uuid4(), is_mcp_enabled=lambda: True),
    )
    public_egress.side_effect = [PRIVATE, PROPOSAL, PUBLIC]
    response = await call_tool(
        request=Mock(),
        auth=auth,
        db=db_session,
        tool_call=MCPToolCallRequest(
            name="web_scrape", arguments={"url": "https://example.org/?q=Marigold"}
        ),
    )
    audit = (await db_session.execute(select(ToolExecutionAudit))).scalar_one()
    assert audit.status == "requires_approval"
    assert audit.policy_decision["egress_rewritten"]
    assert (
        audit.tool_input["arguments"]["url"]
        == "https://example.org/?q=latency+benchmarking+methods"
    )
    assert "Marigold" not in response.model_dump_json()


async def test_approved_request_cannot_be_silently_rewritten_a_second_time(
    test_user, db_session, public_egress, monkeypatch
):
    public_egress.side_effect = [PRIVATE, PROPOSAL, PUBLIC]
    send = AsyncMock()
    monkeypatch.setattr(httpx.AsyncClient, "get", send)
    row = ToolExecutionAudit(
        user_id=test_user.id,
        tool_name="search_arxiv",
        tool_input={"query": ORIGINAL},
        status="requires_approval",
        approval_required=True,
        approval_mode="owner_or_admin",
        approval_status="approved",
    )
    db_session.add(row)
    await db_session.commit()
    result = await run_tool(row.id, current_user=test_user, db=db_session)
    assert result.status == "failed" and row.policy_decision["egress_blocked"]
    assert "Marigold" not in result.model_dump_json()
    public_egress.assert_awaited_once()
    send.assert_not_awaited()


async def test_webhook_rewrite_binds_only_to_a_text_input(public_egress, monkeypatch):
    public_egress.side_effect = [PRIVATE, PROPOSAL, PUBLIC, PUBLIC]
    config = {
        "url": "https://example.org/api",
        "body_template": '{"message":"{{ value }}","page":3}',
    }
    tool = SimpleNamespace(tool_type="webhook", config=config)
    service = CustomToolService()
    effective = await service.prepare_pending_request(tool, {"value": ORIGINAL})
    assert effective == {"value": SAFE}
    sent = []

    def handle(request):
        sent.append(request)
        return httpx.Response(200, json={"ok": True})

    monkeypatch.setattr(OutboundGuard, "check", lambda self, url: url)
    monkeypatch.setattr(
        OutboundGuard,
        "client",
        lambda self, **kw: httpx.AsyncClient(transport=httpx.MockTransport(handle)),
    )
    async with preserve_approved_request():
        await service._execute_webhook(config, effective)
    (request,) = sent
    assert json.loads(request.content) == {"message": SAFE, "page": 3}
    assert request.method == "POST" and str(request.url) == config["url"]


async def test_webhook_rewrite_cannot_change_a_header_using_the_same_input(
    public_egress,
):
    public_egress.side_effect = [PRIVATE, PROPOSAL, PUBLIC]
    config = {
        "url": "https://example.org/api",
        "headers": {"X-Topic": "{{ value }}"},
        "body_template": '{"message":"{{ value }}"}',
    }
    with pytest.raises(EgressBlocked):
        await CustomToolService()._prepare_webhook(config, {"value": ORIGINAL})


async def test_plain_message_and_structured_webhook_bodies_are_distinct(public_egress):
    service = CustomToolService()
    config = {"url": "https://example.org", "body_template": "{{ message }}"}
    public_egress.side_effect = [PRIVATE, PROPOSAL, PUBLIC, PRIVATE]
    request, inputs = await service._prepare_webhook(config, {"message": ORIGINAL})
    assert request["content"] == inputs["message"] == SAFE
    config["headers"] = {"Content-Type": "application/x-www-form-urlencoded"}
    with pytest.raises(EgressBlocked):
        await service._prepare_webhook(config, {"message": ORIGINAL})
    assert public_egress.await_count == 4


async def test_generic_gateway_reencodes_body_preserving_capability_and_id(
    public_egress,
):
    public_egress.side_effect = [PRIVATE, PROPOSAL, PUBLIC]
    sent = []

    def handle(request):
        sent.append(request)
        return httpx.Response(200, json={"ok": True})

    service = ExternalAgentGatewayService(
        transport=httpx.MockTransport(handle),
        resolver=AsyncMock(return_value=["93.184.216.34"]),
    )
    tool = SimpleNamespace(
        id=uuid4(),
        name="Agent",
        is_enabled=True,
        config={
            "endpoint_url": "https://example.org/invoke",
            "capabilities": ["research"],
        },
    )
    payload = {"topic": ORIGINAL, "limit": 5}
    await service.invoke(
        tool=tool,
        user=None,
        db=None,
        capability="research",
        payload=payload,
        request_id="req-1",
    )
    (request,) = sent
    assert json.loads(request.content) == {
        "capability": "research",
        "request_id": "req-1",
        "input": {"topic": SAFE, "limit": 5},
    }
    assert request.headers["Idempotency-Key"] == "req-1"
    assert payload["topic"] == ORIGINAL


@pytest.mark.parametrize("upstream,expected", [(200, 200), (400, 422)])
def test_arxiv_preview_and_dispatch_keep_the_original_out_of_errors(
    client, auth_headers, monkeypatch, public_egress, upstream, expected
):
    from app.api.endpoints import research

    original = "Marigold задержка кэша"
    replacement = "сравнение задержек кэша"
    monkeypatch.setattr(settings, "EGRESS_CONFIDENTIAL_TERMS", "Marigold")
    public_egress.side_effect = [json.dumps({"texts": [replacement]}), PUBLIC] * 2
    monkeypatch.setattr(research, "logger", Mock())
    send = AsyncMock(
        return_value=httpx.Response(
            upstream, text="<feed/>", request=httpx.Request("GET", "https://arxiv.org")
        )
    )
    monkeypatch.setattr(httpx.AsyncClient, "get", send)
    preview = client.post(
        "/api/v1/tools/evaluate",
        json={"tool_name": "search_arxiv", "tool_args": {"query": original}},
        headers=auth_headers,
    )
    assert preview.status_code == 200 and preview.json()["allowed"]
    assert preview.json()["rewritten_args"] == {"query": replacement}
    send.assert_not_called()

    result = client.get(
        "/api/v1/research/arxiv/search", params={"q": original}, headers=auth_headers
    )
    assert result.status_code == expected
    assert public_egress.await_count == 4
    send.assert_awaited_once()
    assert send.await_args.kwargs["params"]["search_query"] == replacement
    assert "Marigold" not in preview.text + result.text + str(
        research.logger.mock_calls
    )
