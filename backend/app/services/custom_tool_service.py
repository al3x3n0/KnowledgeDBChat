"""
Custom Tool Service for executing user-defined tools.

Supports:
- Webhook: HTTP requests to external APIs
- Transform: Data transformation using Jinja2/JSONPath
- Python: Sandboxed Python code execution
- LLM Prompt: LLM calls with templated prompts
"""

import asyncio
import json
import re
import time
from typing import Any, Dict, List, Optional
from uuid import UUID

import httpx
from jinja2 import BaseLoader, TemplateSyntaxError, sandbox
from jsonpath_ng import parse as jsonpath_parse
from loguru import logger
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent_core.plugin_specs import NAME_PREFIX
from app.core.config import settings
from app.models.user import User
from app.models.workflow import UserTool, Workflow
from app.services.confidential_data import Classification, EgressBlocked, require_public
from app.services.config_values import parse_uuid
from app.services.internet_rewrite import prepare_public_request
from app.services.internet_tools import check_container_request
from app.services.llm_service import LLMService, load_user_llm_settings


class ToolExecutionError(Exception):
    """Raised when tool execution fails."""


class ToolEgressBlocked(EgressBlocked, ToolExecutionError):
    """An internet request refused by the confidentiality check."""


class CustomToolService:
    """Service for executing user-defined custom tools."""

    def __init__(self):
        self.jinja_env = sandbox.SandboxedEnvironment(loader=BaseLoader())
        # Add safe filters
        self.jinja_env.filters["tojson"] = json.dumps

    async def execute_tool(
        self,
        tool: UserTool,
        inputs: Dict[str, Any],
        user: User,
        db: AsyncSession,
        bypass_approval_gate: bool = False,
        workdir: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Execute a user-defined tool.

        Args:
            tool: The UserTool to execute
            inputs: Input parameters for the tool
            user: The user executing the tool
            db: Database session
            workdir: The caller's sandbox working directory, for a tool that
                runs in the sandbox. A job or a conversation has one; without
                it the tool owner's is used.

        Returns:
            Dict containing the tool output

        Raises:
            ToolExecutionError: If execution fails
        """
        start_time = time.time()

        try:
            # Tool policies for user-defined tools (namespaced).
            # allow-by-default; explicit denies; optional "require approval".
            if not bypass_approval_gate:
                from app.models.tool_audit import ToolExecutionAudit
                from app.services.tool_policy_engine import evaluate_tool_policy

                tool_policy_name = f"user_tool:{tool.id}"
                decision = await evaluate_tool_policy(
                    db=db, tool_name=tool_policy_name, tool_args=inputs, user=user
                )
                if not decision.allowed:
                    raise ToolExecutionError(
                        decision.denied_reason or "Tool denied by policy"
                    )

                if decision.require_approval:
                    effective = await self.prepare_pending_request(tool, inputs)
                    audit = ToolExecutionAudit(
                        user_id=user.id,
                        agent_definition_id=None,
                        conversation_id=None,
                        tool_name=tool_policy_name,
                        tool_input=effective,
                        policy_decision={
                            "allowed": bool(decision.allowed),
                            "require_approval": bool(decision.require_approval),
                            "denied_reason": decision.denied_reason,
                            "matched_policies": decision.matched_policies,
                            "egress_rewritten": effective is not inputs,
                        },
                        status="requires_approval",
                        approval_required=True,
                        approval_mode="owner_and_admin",
                        approval_status="pending_owner",
                    )
                    db.add(audit)
                    await db.commit()
                    await db.refresh(audit)
                    raise ToolExecutionError(
                        f"approval_required: tool '{tool.name}' requires approval; approval_id={audit.id}"
                    )

            # Validate inputs against schema if provided
            if tool.parameters_schema:
                self._validate_inputs(inputs, tool.parameters_schema)

            # Route to appropriate handler
            if tool.tool_type == "webhook":
                result = await self._execute_webhook(tool.config, inputs, db=db)
            elif tool.tool_type == "external_agent":
                from app.services.external_agent_gateway_service import (
                    external_agent_gateway_service,
                )

                result = await external_agent_gateway_service.invoke(
                    tool=tool,
                    user=user,
                    db=db,
                    capability=str(inputs.get("capability") or ""),
                    payload=(
                        inputs.get("payload")
                        if isinstance(inputs.get("payload"), dict)
                        else {}
                    ),
                    request_id=str(inputs.get("request_id") or "") or None,
                )
            elif tool.tool_type == "transform":
                result = await self._execute_transform(tool.config, inputs)
            elif tool.tool_type == "python":
                result = await self._execute_python(
                    tool.config, inputs, user, workdir=workdir
                )
            elif tool.tool_type == "llm_prompt":
                result = await self._execute_llm_prompt(tool.config, inputs, user, db)
            elif tool.tool_type == "docker_container":
                if not bool(getattr(settings, "CUSTOM_TOOL_DOCKER_ENABLED", False)):
                    raise ToolExecutionError(
                        "Docker container tools are disabled on this deployment "
                        "(CUSTOM_TOOL_DOCKER_ENABLED=false)."
                    )
                result = await self._execute_docker(tool.config, inputs, user)
            elif tool.tool_type == "workflow_runner":
                result = await self._execute_workflow_runner(
                    tool.config, inputs, user, db
                )
            else:
                raise ToolExecutionError(f"Unknown tool type: {tool.tool_type}")

            execution_time_ms = int((time.time() - start_time) * 1000)
            logger.info(
                f"Tool '{tool.name}' executed successfully in {execution_time_ms}ms"
            )

            return {
                "success": True,
                "output": result,
                "execution_time_ms": execution_time_ms,
            }

        except ToolExecutionError:
            raise
        except EgressBlocked as exc:
            raise ToolEgressBlocked(exc.verdict) from exc
        except Exception as e:
            execution_time_ms = int((time.time() - start_time) * 1000)
            logger.error(f"Tool '{tool.name}' execution failed: {e}")
            raise ToolExecutionError(f"Tool execution failed: {str(e)}")

    def _validate_inputs(self, inputs: Dict[str, Any], schema: Dict[str, Any]) -> None:
        """Validate inputs against JSON Schema (basic validation)."""
        required = schema.get("required", [])
        properties = schema.get("properties", {})

        for field in required:
            if field not in inputs:
                raise ToolExecutionError(f"Missing required input: {field}")

        for field, value in inputs.items():
            if field in properties:
                prop_type = properties[field].get("type")
                if prop_type == "string" and not isinstance(value, str):
                    raise ToolExecutionError(f"Input '{field}' must be a string")
                elif prop_type == "integer" and not isinstance(value, int):
                    raise ToolExecutionError(f"Input '{field}' must be an integer")
                elif prop_type == "number" and not isinstance(value, (int, float)):
                    raise ToolExecutionError(f"Input '{field}' must be a number")
                elif prop_type == "boolean" and not isinstance(value, bool):
                    raise ToolExecutionError(f"Input '{field}' must be a boolean")
                elif prop_type == "array" and not isinstance(value, list):
                    raise ToolExecutionError(f"Input '{field}' must be an array")
                elif prop_type == "object" and not isinstance(value, dict):
                    raise ToolExecutionError(f"Input '{field}' must be an object")

    _SINGLE_BRACE = re.compile(r"\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}")

    def _render_template(self, template: str, context: Dict[str, Any]) -> str:
        """Render a Jinja2 template with the given context.

        Single-brace placeholders are filled in afterwards when they name a
        provided input. Jinja needs {{ name }}, and an agent authoring a tool
        wrote {name}: the prompt rendered with its placeholders intact and the
        model answered about literal "{baseline}". Only known input names are
        substituted, so other braces are left alone.
        """
        try:
            tpl = self.jinja_env.from_string(template)
            rendered = tpl.render(input=context, **context)
        except TemplateSyntaxError as e:
            raise ToolExecutionError(f"Template syntax error: {e}")
        except Exception as e:
            raise ToolExecutionError(f"Template rendering failed: {e}")

        def _fill(match: "re.Match[str]") -> str:
            key = match.group(1)
            return str(context[key]) if key in context else match.group(0)

        return self._SINGLE_BRACE.sub(_fill, rendered)

    @staticmethod
    async def find_by_name(
        db: AsyncSession, user_id: UUID, name: str
    ) -> Optional[UserTool]:
        result = await db.execute(
            select(UserTool).where(
                UserTool.user_id == user_id,
                func.lower(UserTool.name) == func.lower(name),
            )
        )
        return result.scalar_one_or_none()

    @classmethod
    async def prepare_proposal(
        cls, db: AsyncSession, user_id: UUID, name: str, args: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """Resolve dynamic calls before preview or approval, scoped to their owner.

        Return None for an unavailable tool. Static calls already passed the
        catalog check. A refusal raises the same exception as execution.
        """
        inputs = args
        if name.startswith("user_tool:"):
            tool_id = parse_uuid(name.removeprefix("user_tool:"))
            tool = await db.get(UserTool, tool_id) if tool_id else None
            if not tool or tool.user_id != user_id:
                return None
        elif name == "run_custom_tool":
            tool = await cls.find_by_name(db, user_id, str(args.get("tool_name") or ""))
            inputs = args.get("inputs", {})
        elif name.startswith(NAME_PREFIX):
            from app.services import plugin_registry

            tool = await plugin_registry.resolve_tool(db, user_id, name)
        else:
            return args
        if not tool or not tool.is_enabled:
            return None
        if not isinstance(inputs, dict):
            raise ToolExecutionError("Invalid custom tool inputs")
        effective = await cls().prepare_pending_request(tool, inputs)
        if effective is inputs:
            return args
        if name == "run_custom_tool":
            return {**args, "inputs": effective}
        return effective

    async def prepare_pending_request(
        self, tool: UserTool, inputs: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Keep the checked arguments in the approval queue.

        Actual executors always check again, including after an approval.
        """
        if tool.tool_type == "webhook":
            _, effective = await self._prepare_webhook(tool.config, inputs)
            return effective
        elif tool.tool_type == "external_agent":
            proposal = {
                key: inputs.get(key) for key in ("capability", "request_id", "payload")
            }
            if (tool.config or {}).get(
                "provider_type", "generic_agent"
            ) == "generic_agent":
                safe = await prepare_public_request("external_agent", proposal)
                if safe is not proposal:
                    return {**inputs, "payload": safe["payload"]}
            else:
                await require_public("external_agent", proposal)
        elif tool.tool_type == "docker_container":
            await check_container_request(tool.config, inputs)
        return inputs

    def _render_webhook(
        self,
        config: Dict[str, Any],
        inputs: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Render the exact HTTP request, including JSON escapes."""
        method = config.get("method", "POST")
        url_template = config.get("url", "")
        headers = config.get("headers", {})
        body_template = config.get("body_template")

        # Render URL
        url = self._render_template(url_template, inputs)

        # Render headers
        rendered_headers = {}
        for key, value in headers.items():
            rendered_headers[key] = self._render_template(value, inputs)

        request = {"method": method, "url": url, "headers": rendered_headers}
        if method not in ("GET", "DELETE") and body_template:
            body = self._render_template(body_template, inputs)
            try:
                request["json"] = json.loads(body)
            except json.JSONDecodeError:
                request["content"] = body
        return request

    async def _prepare_webhook(
        self, config: Dict[str, Any], inputs: Dict[str, Any]
    ) -> tuple[Dict[str, Any], Dict[str, Any]]:
        request = self._render_webhook(config, inputs)
        try:
            if "content" in request:
                # Arbitrary request bodies may be code or a structured
                # protocol. Only a direct plain-text message can be edited.
                media_type = next(
                    (
                        value
                        for key, value in request["headers"].items()
                        if key.lower() == "content-type"
                    ),
                    "text/plain",
                )
                if media_type.partition(";")[
                    0
                ].strip().lower() != "text/plain" or request["content"] not in (
                    inputs.get("text"),
                    inputs.get("message"),
                ):
                    await require_public("webhook", request)
                    return request, inputs
            safe = await prepare_public_request("webhook", request)
        except EgressBlocked as exc:
            raise ToolEgressBlocked(exc.verdict) from exc
        if safe is request:
            return request, inputs

        # The approval must reproduce the exact checked body. Only accept a
        # change that binds to an individual input, without also changing a
        # URL, a header, another field or the meaning of the template.
        effective = inputs.copy()
        before = request.get("json", request)
        after = safe.get("json", safe)
        for key, new in after.items():
            old = before[key]
            if new == old:
                continue
            names = [name for name, value in inputs.items() if value == old]
            if len(names) != 1:
                raise ToolEgressBlocked(Classification.UNKNOWN)
            effective[names[0]] = new
        if self._render_webhook(config, effective) != safe:
            raise ToolEgressBlocked(Classification.UNKNOWN)
        return safe, effective

    async def _execute_webhook(
        self,
        config: Dict[str, Any],
        inputs: Dict[str, Any],
        db: Optional[AsyncSession] = None,
    ) -> Dict[str, Any]:
        """Execute a webhook after checking the rendered request and destination."""
        request, _ = await self._prepare_webhook(config, inputs)
        response_path = config.get("response_path")
        timeout = config.get("timeout_seconds", 30)

        # The URL is written by whoever authored the tool -- an agent may --
        # and may be templated from the call's inputs. It went to the HTTP
        # client as it was, so a tool could read the cloud metadata address
        # or any service on the deployment's own network (the vector store
        # and object storage answer without credentials there).
        from app.services.web_scraper_service import OutboundGuard

        guard = OutboundGuard(await self._webhook_private_hosts(db))
        try:
            request["url"] = await asyncio.to_thread(guard.check, request["url"])
        except ValueError as refused:
            raise ToolExecutionError(
                f"This webhook's URL is not allowed: {refused}. A webhook tool "
                "may call public addresses, and private hosts an admin has "
                "listed in CUSTOM_TOOL_WEBHOOK_PRIVATE_HOSTS."
            )

        # Make request
        async with guard.client(timeout=timeout) as client:
            try:
                response = await client.request(**request)
                response.raise_for_status()

            except httpx.TimeoutException:
                raise ToolExecutionError(f"Request timed out after {timeout}s")
            except httpx.HTTPStatusError as e:
                raise ToolExecutionError(
                    f"HTTP {e.response.status_code}: {e.response.text[:500]}"
                )
            except Exception as e:
                raise ToolExecutionError(f"Request failed: {str(e)}")

        # Parse response
        try:
            result = response.json()
        except json.JSONDecodeError:
            result = {"text": response.text}

        # Extract using JSONPath if specified
        if response_path and isinstance(result, dict):
            try:
                jsonpath_expr = jsonpath_parse(response_path)
                matches = [match.value for match in jsonpath_expr.find(result)]
                if len(matches) == 1:
                    result = matches[0]
                elif matches:
                    result = matches
            except Exception as e:
                logger.warning(f"JSONPath extraction failed: {e}")

        return result

    async def _execute_transform(
        self, config: Dict[str, Any], inputs: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Execute a transform tool - transform data using templates.

        Config:
            transform_type: "jinja2", "jsonpath", or "javascript"
            template: The transformation template/expression
        """
        transform_type = config.get("transform_type", "jinja2")
        template = config.get("template", "")

        if transform_type == "jinja2":
            rendered = self._render_template(template, inputs)
            # Try to parse as JSON, fall back to string
            try:
                return json.loads(rendered)
            except json.JSONDecodeError:
                return {"result": rendered}

        elif transform_type == "jsonpath":
            try:
                jsonpath_expr = jsonpath_parse(template)
                matches = [match.value for match in jsonpath_expr.find(inputs)]
                if len(matches) == 1:
                    return {"result": matches[0]}
                return {"result": matches}
            except Exception as e:
                raise ToolExecutionError(f"JSONPath error: {e}")

        elif transform_type == "javascript":
            # JavaScript execution would require a separate runtime
            # For now, we'll just raise an error
            raise ToolExecutionError("JavaScript transforms are not yet supported")

        else:
            raise ToolExecutionError(f"Unknown transform type: {transform_type}")

    async def _webhook_private_hosts(self, db: Optional[AsyncSession]) -> List[str]:
        """Private hosts a webhook may call: the setting, and web sources."""
        from app.core.config import settings
        from app.services.web_scraper_service import internal_scrape_allowed_hosts

        hosts = [
            h.strip().lower()
            for h in str(
                getattr(settings, "CUSTOM_TOOL_WEBHOOK_PRIVATE_HOSTS", "") or ""
            ).split(",")
            if h.strip()
        ]
        if db is not None:
            try:
                hosts.extend(await internal_scrape_allowed_hosts(db))
            except Exception as exc:  # noqa: BLE001 - the setting still applies
                logger.warning(f"Could not read the internal host allowlist: {exc}")
        return hosts

    async def _execute_python(
        self,
        config: Dict[str, Any],
        inputs: Dict[str, Any],
        user: User,
        workdir: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Execute a Python tool: run its code in the confined sandbox container.

        Config:
            code: Python code to execute
            timeout_seconds: Execution timeout

        The code is given `input` and answers by assigning `output` or
        `result`. It runs in `python_tool_container`, with `/work` as its
        working directory: the caller's (`workdir`) when there is one, else
        the tool owner's, which is the one sandbox skills use for that user.

        `allowed_imports` is no longer read. It was the in-process sandbox's
        list of names; a container needs none.
        """
        from app.services import python_tool_container, sandbox_skill_runtime

        if workdir is None and getattr(user, "id", None) is not None:
            workdir = await asyncio.to_thread(
                sandbox_skill_runtime.run_dir, f"user-{user.id}"
            )
        try:
            result = await python_tool_container.run(
                config.get("code", ""),
                inputs,
                workdir=workdir,
                timeout_seconds=config.get("timeout_seconds"),
            )
        except python_tool_container.PythonToolFailed as failed:
            raise ToolExecutionError(str(failed))
        return result if isinstance(result, dict) else {"result": result}

    async def _execute_llm_prompt(
        self,
        config: Dict[str, Any],
        inputs: Dict[str, Any],
        user: User,
        db: AsyncSession,
    ) -> Dict[str, Any]:
        """
        Execute an LLM prompt tool - call LLM with templated prompt.

        Config:
            system_prompt: Optional system prompt
            user_prompt: User prompt template
            output_format: "text" or "json"
            model_override: Optional model override
            temperature: Optional temperature override
            max_tokens: Optional max tokens override
        """
        system_prompt = config.get("system_prompt")
        # "prompt" is the obvious name and what callers reach for first;
        # accepting it costs nothing and rejecting it renders an empty prompt.
        user_prompt = config.get("user_prompt") or config.get("prompt") or ""
        output_format = config.get("output_format", "text")
        model_override = config.get("model_override")

        # Render the user prompt
        rendered_prompt = self._render_template(user_prompt, inputs)

        # Load user's LLM settings
        user_settings = await load_user_llm_settings(db, user.id)

        # Apply overrides
        if user_settings and model_override:
            user_settings.model = model_override

        # Build messages
        messages = []
        if system_prompt:
            rendered_system = self._render_template(system_prompt, inputs)
            messages.append({"role": "system", "content": rendered_system})
        messages.append({"role": "user", "content": rendered_prompt})

        # Call LLM
        llm_service = LLMService()
        try:
            # generate_response takes system_prompt/user_message and returns a
            # string. It was called with messages=, which it does not accept,
            # so llm_prompt tools failed on every invocation; the .get below
            # would then have failed on the string it returns.
            response = await llm_service.generate_response(
                system_prompt=(messages[0]["content"] if system_prompt else None),
                user_message=rendered_prompt,
                user_settings=user_settings,
                task_type="chat",  # Use chat model by default
                db=db,
            )

            content = response if isinstance(response, str) else str(response or "")

            # Parse JSON if requested
            if output_format == "json":
                try:
                    # Try to extract JSON from the response
                    import re

                    json_match = re.search(r"```json\s*([\s\S]*?)\s*```", content)
                    if json_match:
                        content = json_match.group(1)
                    return json.loads(content)
                except json.JSONDecodeError:
                    return {"text": content, "parse_error": "Could not parse as JSON"}

            return {"text": content}

        except Exception as e:
            raise ToolExecutionError(f"LLM call failed: {str(e)}")

    async def _execute_docker(
        self, config: Dict[str, Any], inputs: Dict[str, Any], user: User
    ) -> Dict[str, Any]:
        """
        Execute a Docker container tool.

        Config:
            image: Docker image name
            command: Command to run
            entrypoint: Override entrypoint
            input_mode: "stdin", "file", or "both"
            output_mode: "stdout", "file", or "both"
            input_file_path: Path inside container for input
            output_file_path: Path inside container for output
            timeout_seconds: Execution timeout
            memory_limit: Memory limit (e.g., "512m")
            cpu_limit: CPU limit
            environment: Environment variables
            working_dir: Working directory
            network_enabled: Enable network access
            user: User to run as
        """
        from app.schemas.docker_tool import DockerToolConfig, DockerToolExecutionInput
        from app.services.docker_tool_executor import docker_executor

        # Build config object
        docker_config = DockerToolConfig(
            image=config.get("image", ""),
            command=config.get("command"),
            entrypoint=config.get("entrypoint"),
            input_mode=config.get("input_mode", "stdin"),
            output_mode=config.get("output_mode", "stdout"),
            input_file_path=config.get("input_file_path", "/workspace/input.txt"),
            output_file_path=config.get("output_file_path", "/workspace/output.txt"),
            timeout_seconds=config.get("timeout_seconds", 300),
            memory_limit=config.get("memory_limit", "512m"),
            cpu_limit=config.get("cpu_limit", 1.0),
            environment=config.get("environment", {}),
            working_dir=config.get("working_dir", "/workspace"),
            network_enabled=config.get("network_enabled", False),
            user=config.get("user"),
        )

        # Build execution input from tool inputs
        execution_input = DockerToolExecutionInput(
            stdin_data=inputs.get("stdin") or inputs.get("input") or json.dumps(inputs),
            input_content=inputs.get("input_file_content") or inputs.get("content"),
            document_ids=inputs.get("document_ids"),
            environment_overrides=inputs.get("environment"),
        )

        # Check if Docker is available
        if not await docker_executor.docker_available():
            raise ToolExecutionError("Docker is not available on this system")

        # Execute the container
        result = await docker_executor.execute(
            config=docker_config, execution_input=execution_input, user_id=user.id
        )

        if not result.success:
            raise ToolExecutionError(
                result.error or f"Container exited with code {result.exit_code}"
            )

        # Build output based on output_mode
        output = {
            "exit_code": result.exit_code,
            "duration_seconds": result.duration_seconds,
        }

        if docker_config.output_mode in ("stdout", "both"):
            output["stdout"] = result.stdout
            output["stderr"] = result.stderr

        if docker_config.output_mode in ("file", "both") and result.output_content:
            output["output_content"] = result.output_content
            # Try to parse as JSON
            try:
                output["output_json"] = json.loads(result.output_content)
            except json.JSONDecodeError:
                pass

        return output

    async def _execute_workflow_runner(
        self,
        config: Dict[str, Any],
        inputs: Dict[str, Any],
        user: User,
        db: AsyncSession,
    ) -> Dict[str, Any]:
        """
        Execute another workflow as a tool.

        Config:
            workflow_id: UUID of the workflow to execute
        """
        workflow_id = str(config.get("workflow_id") or "").strip()
        if not workflow_id:
            raise ToolExecutionError("workflow_runner missing config.workflow_id")

        try:
            workflow_uuid = UUID(workflow_id)
        except Exception as e:
            raise ToolExecutionError(f"Invalid workflow_id: {workflow_id}") from e

        result = await db.execute(
            select(Workflow).where(
                Workflow.id == workflow_uuid,
                Workflow.user_id == user.id,
            )
        )
        workflow = result.scalar_one_or_none()
        if not workflow:
            raise ToolExecutionError("Referenced workflow not found")
        if not workflow.is_active:
            raise ToolExecutionError("Referenced workflow is inactive")

        # Avoid module-level cycle (workflow_engine imports CustomToolService).
        from app.services.workflow_engine import WorkflowEngine

        engine = WorkflowEngine(db, user)
        execution = await engine.execute_workflow(
            workflow_id=workflow.id,
            trigger_type="tool",
            trigger_data={"source": "custom_tool"},
            initial_context={"trigger_data": inputs or {}, "tool_inputs": inputs or {}},
        )
        await db.refresh(execution)

        return {
            "workflow_id": str(workflow.id),
            "workflow_name": workflow.name,
            "execution_id": str(execution.id),
            "status": execution.status,
            "progress": execution.progress,
            "error": execution.error,
            "context": execution.context,
        }


# Create singleton instance
custom_tool_service = CustomToolService()
