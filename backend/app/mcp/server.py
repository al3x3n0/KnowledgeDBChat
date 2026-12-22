"""
MCP Server implementation using FastAPI.

This module provides MCP-compatible endpoints that external AI agents
can use to interact with the KnowledgeDB platform.
"""

import json
import time
from functools import partial
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, Response
from loguru import logger
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.database import get_db
from app.mcp.auth import (
    MCPAuthContext,
    enforce_rate_limits,
    extract_api_key,
    log_api_usage,
    validate_api_key,
)
from app.mcp.executor import research_program_context
from app.mcp.prompts import get_profile_prompt, list_profile_prompts
from app.mcp.resources import list_profile_resources, read_profile_resource
from app.mcp.tools.chat import ChatTool
from app.mcp.tools.docker_execute import DockerExecuteTool
from app.mcp.tools.documents import MAX_LIST_LIMIT, MAX_LIST_OFFSET, DocumentsTool
from app.mcp.tools.generation import GenerationTool
from app.mcp.tools.research_notes import RESEARCH_NOTES_SCHEMA, read_research_notes
from app.mcp.tools.sandbox_skills import SandboxSkillTool
from app.mcp.tools.search import SearchTool
from app.mcp.tools.web_scrape import WebScrapeTool
from app.models.mcp_config import MCP_TOOLS, RESEARCH_NOTES_TOOL, RESEARCH_PROGRAM_TOOL
from app.services.agent_harness_backbone import PROTOCOL_VERSIONS, handle_rpc
from app.services.confidential_data import EgressBlocked, internet_call_scope

# Initialize tools
search_tool = SearchTool()
documents_tool = DocumentsTool()
chat_tool = ChatTool()
generation_tool = GenerationTool()
web_scrape_tool = WebScrapeTool()
docker_execute_tool = DockerExecuteTool()
sandbox_skill_tool = SandboxSkillTool()

# Create router
mcp_router = APIRouter(prefix="/mcp", tags=["MCP"])


# =============================================================================
# Pydantic Models for MCP Protocol
# =============================================================================


class MCPToolDefinition(BaseModel):
    """MCP tool definition."""

    name: str
    description: str
    inputSchema: Dict[str, Any]


class MCPListToolsResponse(BaseModel):
    """Response for listing available tools."""

    tools: List[MCPToolDefinition]


class MCPToolCallRequest(BaseModel):
    """Request to call a tool."""

    name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)


class MCPToolCallResponse(BaseModel):
    """Response from a tool call."""

    content: List[Dict[str, Any]]
    isError: bool = False


class MCPServerInfo(BaseModel):
    """MCP server information."""

    name: str = "KnowledgeDB MCP Server"
    version: str = "1.0.0"
    description: str = "MCP server for KnowledgeDB platform"
    protocolVersion: str = "2024-11-05"


# =============================================================================
# Authentication Dependency
# =============================================================================


TOOL_CALL_PATH = "/tools/call"
RPC_USAGE_METHODS = frozenset(
    {
        "initialize",
        "notifications/initialized",
        "ping",
        "tools/list",
        "tools/call",
        "resources/list",
        "resources/read",
        "resources/templates/list",
        "prompts/list",
        "prompts/get",
    }
)


def rpc_activity_path(endpoint: str, message: Any) -> str:
    """Label a request using only known operations and tool names."""
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
        return f"{endpoint}/rpc/invalid"
    method = message.get("method")
    if not isinstance(method, str) or method not in RPC_USAGE_METHODS:
        return f"{endpoint}/rpc/unknown"
    params = message.get("params")
    if method == "tools/call" and isinstance(params, dict):
        name = params.get("name")
        if isinstance(name, str) and name in MCP_TOOLS:
            return f"{endpoint}/rpc/{method}/{name}"
    return f"{endpoint}/rpc/{method}"


async def get_mcp_auth(
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> MCPAuthContext:
    """
    Dependency to validate API key and get auth context.
    """
    api_key = extract_api_key(request)

    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key required. Use Authorization header, X-API-Key header, or api_key query param.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    auth = await validate_api_key(api_key, db)

    if not auth:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired API key",
            headers={"WWW-Authenticate": "Bearer"},
        )

    await enforce_rate_limits(db, auth.api_key)

    # A tool call logs itself with its outcome and duration. The other
    # routes logged nothing, so they would not have counted towards a limit.
    endpoint = request.url.path
    if not endpoint.endswith(TOOL_CALL_PATH):
        if request.method == "POST" and endpoint.endswith(mcp_router.prefix):
            # Starlette caches the request body for the transport handler.
            try:
                message = await request.json()
            except ValueError:
                message = None
            endpoint = rpc_activity_path(endpoint, message)
        await log_api_usage(
            db=db,
            api_key_id=auth.api_key.id,
            endpoint=endpoint,
            method=request.method,
            status_code=200,
            ip_address=request.client.host if request.client else None,
            user_agent=request.headers.get("User-Agent"),
        )

    return auth


# =============================================================================
# MCP Protocol Endpoints
# =============================================================================


@mcp_router.get("/info", response_model=MCPServerInfo)
async def get_server_info():
    """Get MCP server information."""
    return MCPServerInfo()


@mcp_router.get("/tools", response_model=MCPListToolsResponse)
async def list_tools(
    auth: MCPAuthContext = Depends(get_mcp_auth),
    db: AsyncSession = Depends(get_db),
):
    """
    List available MCP tools.

    Returns tool definitions with their input schemas, filtered by API key configuration.
    """
    # Check if MCP is enabled for this key
    if not auth.api_key.is_mcp_enabled():
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="MCP access is disabled for this API key",
        )

    all_tools = [
        (
            RESEARCH_NOTES_TOOL,
            "List selected research notes or read one by ID",
            RESEARCH_NOTES_SCHEMA,
        ),
        (
            RESEARCH_PROGRAM_TOOL,
            "Read selected research program descriptions and tool schemas",
            {"type": "object", "properties": {}},
        ),
        (
            "search",
            "Search documents in the knowledge base using semantic search",
            search_tool.input_schema,
        ),
        (
            "list_documents",
            "List available documents",
            documents_tool.operations["list"]["input_schema"],
        ),
        (
            "get_document",
            "Get a specific document by ID",
            documents_tool.operations["get"]["input_schema"],
        ),
        (
            "list_sources",
            "List available document sources",
            documents_tool.operations["list_sources"]["input_schema"],
        ),
        (
            "chat",
            "Ask questions and get AI-powered answers based on the knowledge base",
            chat_tool.input_schema,
        ),
        (
            "web_scrape",
            "Fetch web pages and extract readable text and links",
            web_scrape_tool.input_schema,
        ),
        (
            "create_presentation",
            "Create a PowerPoint presentation from a topic",
            generation_tool.operations["create_presentation"]["input_schema"],
        ),
        (
            "create_repo_report",
            "Create a report from a GitHub/GitLab repository",
            generation_tool.operations["create_repo_report"]["input_schema"],
        ),
        (
            "get_job_status",
            "Get status of a generation job",
            generation_tool.operations["get_job_status"]["input_schema"],
        ),
        (
            "list_jobs",
            "List generation jobs",
            generation_tool.operations["list_jobs"]["input_schema"],
        ),
        (
            "docker_execute",
            "Run a bounded command inside a Docker container",
            docker_execute_tool.input_schema,
        ),
        # Sandbox skills, described by the same specs every other surface
        # reads, so there is no second description to drift.
        *(
            (
                name,
                sandbox_skill_tool.description(name),
                sandbox_skill_tool.input_schema(name),
            )
            for name in sandbox_skill_tool.names
        ),
    ]

    # Filter tools based on API key configuration
    tools = []
    allowed = await auth.allowed_tools(db)
    for name, description, schema in all_tools:
        if name in allowed:
            # Apply platform policies too (deny-by-policy removes from list)
            try:
                from app.services.tool_policy_engine import evaluate_tool_policy

                decision = await evaluate_tool_policy(
                    db=db,
                    tool_name=f"mcp:{name}",
                    tool_args=None,
                    user=auth.user,
                    api_key_id=auth.api_key.id,
                )
                if not decision.allowed:
                    continue
            except Exception:
                continue

            tools.append(
                MCPToolDefinition(
                    name=name,
                    description=description,
                    inputSchema=schema,
                )
            )

    return MCPListToolsResponse(tools=tools)


@mcp_router.post(TOOL_CALL_PATH, response_model=MCPToolCallResponse)
@internet_call_scope()
async def call_tool(
    request: Request,
    tool_call: MCPToolCallRequest,
    auth: MCPAuthContext = Depends(get_mcp_auth),
    db: AsyncSession = Depends(get_db),
):
    """
    Call an MCP tool.

    Execute a tool with the provided arguments and return the result.
    """
    start_time = time.time()
    tool_name = tool_call.name
    args = tool_call.arguments

    logger.info(f"MCP tool call: {tool_name}, user={auth.user.username}")

    # Check if MCP is enabled for this key
    if not auth.api_key.is_mcp_enabled():
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="MCP access is disabled for this API key",
        )

    # Check if tool is allowed for this API key
    await auth.require_tool(tool_name, db)

    # Platform tool policies (deny-by-policy, approval gate)
    try:
        from app.models.tool_audit import ToolExecutionAudit
        from app.services.tool_policy_engine import evaluate_tool_policy

        decision = await evaluate_tool_policy(
            db=db,
            tool_name=f"mcp:{tool_name}",
            tool_args=args,
            user=auth.user,
            api_key_id=auth.api_key.id,
        )
        if not decision.allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=decision.denied_reason or "Tool denied by policy",
            )

        rewritten = getattr(decision, "rewritten_args", None)
        if rewritten is not None:
            args = rewritten
        require_approval = (
            bool(decision.require_approval) or tool_name == "docker_execute"
        )
        if require_approval:
            audit = ToolExecutionAudit(
                user_id=auth.user_id,
                agent_definition_id=None,
                conversation_id=None,
                tool_name=f"mcp:{tool_name}",
                tool_input={"arguments": args, "api_key_id": str(auth.api_key.id)},
                policy_decision={
                    "allowed": bool(decision.allowed),
                    "require_approval": bool(require_approval),
                    "egress_rewritten": rewritten is not None,
                    "denied_reason": decision.denied_reason,
                    "matched_policies": decision.matched_policies,
                },
                status="requires_approval",
                approval_required=True,
                approval_mode="owner_and_admin",
                approval_status="pending_owner",
            )
            db.add(audit)
            await db.commit()
            await db.refresh(audit)
            return MCPToolCallResponse(
                content=[
                    {
                        "type": "text",
                        "text": f"approval_required: tool '{tool_name}' requires approval; approval_id={audit.id}",
                        "approval_id": str(audit.id),
                    }
                ],
                isError=True,
            )
    except HTTPException:
        raise
    except Exception as e:
        logger.warning(f"MCP policy evaluation failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Tool policy evaluation failed",
        )

    try:
        result: Dict[str, Any] = {}

        # Route to appropriate tool
        if tool_name == RESEARCH_PROGRAM_TOOL:
            result = research_program_context(auth.api_key.mcp_programs)

        elif tool_name == RESEARCH_NOTES_TOOL:
            result = await read_research_notes(
                db, auth.api_key.id, auth.user_id, args.get("note_id")
            )

        elif tool_name == "search":
            result = await search_tool.execute(
                auth=auth,
                db=db,
                query=args.get("query", ""),
                limit=args.get("limit", 10),
                source_ids=args.get("source_ids"),
                file_types=args.get("file_types"),
            )

        elif tool_name == "list_documents":
            result = await documents_tool.list_documents(
                auth=auth,
                db=db,
                limit=args.get("limit", 20),
                offset=args.get("offset", 0),
                source_id=args.get("source_id"),
                file_type=args.get("file_type"),
                search=args.get("search"),
            )

        elif tool_name == "get_document":
            result = await documents_tool.get_document(
                auth=auth,
                db=db,
                document_id=args.get("document_id", ""),
                include_content=args.get("include_content", True),
            )

        elif tool_name == "list_sources":
            result = await documents_tool.list_sources(
                auth=auth,
                db=db,
                limit=args.get("limit", 50),
            )

        elif tool_name == "chat":
            result = await chat_tool.execute(
                auth=auth,
                db=db,
                question=args.get("question", ""),
                source_ids=args.get("source_ids"),
                document_ids=args.get("document_ids"),
                max_context_chunks=args.get("max_context_chunks", 5),
                include_sources=args.get("include_sources", True),
            )

        elif tool_name == "web_scrape":
            result = await web_scrape_tool.execute(
                auth=auth,
                db=db,
                url=args.get("url", ""),
                follow_links=args.get("follow_links", False),
                max_pages=args.get("max_pages", 1),
                max_depth=args.get("max_depth", 0),
                same_domain_only=args.get("same_domain_only", True),
                include_links=args.get("include_links", True),
                allow_private_networks=args.get("allow_private_networks", False),
                max_content_chars=args.get("max_content_chars", 50_000),
            )

        elif tool_name == "create_presentation":
            result = await generation_tool.create_presentation(
                auth=auth,
                db=db,
                topic=args.get("topic", ""),
                slide_count=args.get("slide_count", 10),
                style=args.get("style", "professional"),
                source_ids=args.get("source_ids"),
                include_diagrams=args.get("include_diagrams", True),
            )

        elif tool_name == "create_repo_report":
            result = await generation_tool.create_repo_report(
                auth=auth,
                db=db,
                repo_url=args.get("repo_url", ""),
                output_format=args.get("output_format", "docx"),
                title=args.get("title"),
                sections=args.get("sections"),
                style=args.get("style", "professional"),
            )

        elif tool_name == "get_job_status":
            result = await generation_tool.get_job_status(
                auth=auth,
                db=db,
                job_id=args.get("job_id", ""),
                job_type=args.get("job_type", ""),
            )

        elif tool_name == "list_jobs":
            result = await generation_tool.list_jobs(
                auth=auth,
                db=db,
                job_type=args.get("job_type", "all"),
                limit=args.get("limit", 20),
            )

        elif tool_name == "docker_execute":
            result = await docker_execute_tool.execute(
                auth=auth,
                db=db,
                image=args.get("image", ""),
                command=args.get("command", []),
                stdin_data=args.get("stdin_data"),
                input_content=args.get("input_content"),
                timeout_seconds=args.get("timeout_seconds", 120),
                memory_limit=args.get("memory_limit", "512m"),
                cpu_limit=args.get("cpu_limit", 1.0),
                network_enabled=args.get("network_enabled", False),
                environment=args.get("environment"),
                working_dir=args.get("working_dir", "/workspace"),
            )

        elif tool_name in sandbox_skill_tool.names:
            result = await sandbox_skill_tool.execute(
                tool_name, auth=auth, db=db, arguments=args
            )

        else:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown tool: {tool_name}",
            )

        # Log usage
        response_time_ms = int((time.time() - start_time) * 1000)
        if request.url.path.endswith(TOOL_CALL_PATH):
            await log_api_usage(
                db=db,
                api_key_id=auth.api_key.id,
                endpoint=f"/mcp/tools/call/{tool_name}",
                method="POST",
                status_code=200,
                ip_address=request.client.host if request.client else None,
                user_agent=request.headers.get("User-Agent"),
                response_time_ms=response_time_ms,
            )

        # Check for errors in result
        is_error = bool(result.get("error"))

        return MCPToolCallResponse(
            content=[{"type": "text", "text": result}],
            isError=is_error,
        )

    except HTTPException:
        raise
    except EgressBlocked as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)
        ) from exc
    except Exception as e:
        logger.error(f"MCP tool call error: {tool_name}, error={e}")

        # Log error
        response_time_ms = int((time.time() - start_time) * 1000)
        if request.url.path.endswith(TOOL_CALL_PATH):
            await log_api_usage(
                db=db,
                api_key_id=auth.api_key.id,
                endpoint=f"/mcp/tools/call/{tool_name}",
                method="POST",
                status_code=500,
                ip_address=request.client.host if request.client else None,
                user_agent=request.headers.get("User-Agent"),
                response_time_ms=response_time_ms,
            )

        return MCPToolCallResponse(
            content=[{"type": "text", "text": {"error": str(e)}}],
            isError=True,
        )


# =============================================================================
# Convenience Endpoints (Direct tool access)
# =============================================================================


@mcp_router.post("")
async def streamable_mcp(
    request: Request,
    auth: MCPAuthContext = Depends(get_mcp_auth),
    db: AsyncSession = Depends(get_db),
):
    origin = request.headers.get("origin")
    if origin is not None and origin not in settings.cors_allowed_origins:
        raise HTTPException(403, "MCP origin is not allowed")
    if not auth.api_key.is_mcp_enabled():
        raise HTTPException(403, "MCP access is disabled for this API key")
    protocol = request.headers.get("mcp-protocol-version")
    if protocol is not None and protocol not in PROTOCOL_VERSIONS:
        raise HTTPException(400, "Unsupported MCP protocol version")
    try:
        message = await request.json()
    except ValueError:
        return JSONResponse(
            {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": "Parse error"},
            },
            status_code=400,
        )

    tools = []
    if isinstance(message, dict) and message.get("method") in (
        "tools/list",
        "tools/call",
    ):
        available = await list_tools(auth, db)
        tools = [tool.model_dump() for tool in available.tools]

    async def invoke(name: str, arguments: dict) -> dict:
        try:
            response = await call_tool(
                request, MCPToolCallRequest(name=name, arguments=arguments), auth, db
            )
        except HTTPException as exc:
            return {"text": str(exc.detail), "is_error": True}
        return {
            "text": "\n".join(
                item["text"]
                if isinstance(item["text"], str)
                else json.dumps(jsonable_encoder(item["text"]))
                for item in response.content
            ),
            "is_error": response.isError,
        }

    is_profile = auth.api_key.mcp_programs is not None
    answer = await handle_rpc(
        message,
        tools=tools,
        call=invoke,
        list_resources=partial(list_profile_resources, auth, db)
        if is_profile
        else None,
        read_resource=partial(read_profile_resource, auth, db) if is_profile else None,
        list_prompts=partial(list_profile_prompts, auth, db) if is_profile else None,
        get_prompt=partial(get_profile_prompt, auth, db) if is_profile else None,
    )
    return JSONResponse(answer) if answer is not None else Response(status_code=202)


async def call_compatibility_tool(
    request: Request,
    auth: MCPAuthContext,
    db: AsyncSession,
    name: str,
    arguments: dict,
):
    if auth.api_key.mcp_programs is not None:
        raise HTTPException(403, "Use the MCP tool call endpoint with this key")

    response = await call_tool(
        request, MCPToolCallRequest(name=name, arguments=arguments), auth, db
    )
    item = response.content[0]
    if response.isError and item.get("approval_id"):
        raise HTTPException(
            409,
            detail={
                "status": "approval_required",
                "approval_id": item["approval_id"],
            },
        )
    return item["text"]


@mcp_router.post("/search")
async def search_endpoint(
    request: Request,
    auth: MCPAuthContext = Depends(get_mcp_auth),
    db: AsyncSession = Depends(get_db),
):
    """Direct search endpoint."""
    body = await request.json()
    return await call_compatibility_tool(
        request,
        auth,
        db,
        "search",
        {
            "query": body.get("query", ""),
            "limit": body.get("limit", 10),
            "source_ids": body.get("source_ids"),
            "file_types": body.get("file_types"),
        },
    )


@mcp_router.post("/chat")
async def chat_endpoint(
    request: Request,
    auth: MCPAuthContext = Depends(get_mcp_auth),
    db: AsyncSession = Depends(get_db),
):
    """Direct chat endpoint."""
    body = await request.json()
    return await call_compatibility_tool(
        request,
        auth,
        db,
        "chat",
        {
            "question": body.get("question", ""),
            "source_ids": body.get("source_ids"),
            "document_ids": body.get("document_ids"),
            "max_context_chunks": body.get("max_context_chunks", 5),
            "include_sources": body.get("include_sources", True),
        },
    )


@mcp_router.get("/documents")
async def list_documents_endpoint(
    request: Request,
    limit: int = Query(20, ge=1, le=MAX_LIST_LIMIT),
    offset: int = Query(0, ge=0, le=MAX_LIST_OFFSET),
    source_id: Optional[str] = None,
    file_type: Optional[str] = None,
    search: Optional[str] = None,
    auth: MCPAuthContext = Depends(get_mcp_auth),
    db: AsyncSession = Depends(get_db),
):
    """Direct list documents endpoint."""
    return await call_compatibility_tool(
        request,
        auth,
        db,
        "list_documents",
        {
            "limit": limit,
            "offset": offset,
            "source_id": source_id,
            "file_type": file_type,
            "search": search,
        },
    )


@mcp_router.get("/documents/{document_id}")
async def get_document_endpoint(
    request: Request,
    document_id: str,
    include_content: bool = True,
    auth: MCPAuthContext = Depends(get_mcp_auth),
    db: AsyncSession = Depends(get_db),
):
    """Direct get document endpoint."""
    return await call_compatibility_tool(
        request,
        auth,
        db,
        "get_document",
        {"document_id": document_id, "include_content": include_content},
    )


@mcp_router.get("/sources")
async def list_sources_endpoint(
    request: Request,
    limit: int = Query(50, ge=1, le=MAX_LIST_LIMIT),
    auth: MCPAuthContext = Depends(get_mcp_auth),
    db: AsyncSession = Depends(get_db),
):
    """Direct list sources endpoint."""
    return await call_compatibility_tool(
        request, auth, db, "list_sources", {"limit": limit}
    )
