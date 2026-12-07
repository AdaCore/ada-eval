"""Claude Agent tool using the Anthropic Agent SDK."""

import asyncio
import contextlib
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, Literal, Self

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    HookContext,
    HookMatcher,
    ResultMessage,
    SystemMessage,
    TextBlock,
)
from pydantic import BaseModel, Field, field_validator, model_validator

from ada_eval.datasets import (
    GENERATED_SAMPLE_TYPES,
    GeneratedProofSample,
    GeneratedSparkSample,
    ProofSample,
    SparkSample,
    get_contents,
)
from ada_eval.datasets.types import ExitStatus, GenerationStats
from ada_eval.datasets.types.execution_log import (
    AnyLogEntry,
    ReasoningLogEntry,
    ToolCallLogEntry,
)
from ada_eval.utils import gpr_project_path, type_checked

from .generic_tool import BaseConfig, GenericTool, resolve_config_dirs
from .tool_type import ToolType

logger = logging.getLogger(__name__)

# Environment variables that make Claude Code use a provider other than the one
# named by ANTHROPIC_BASE_URL.
CLAUDE_CODE_PROVIDER_SELECTORS = (
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
    "CLAUDE_CODE_USE_MANTLE",
    "CLAUDE_CODE_USE_ANTHROPIC_AWS",
    "CLAUDE_CODE_USE_ANTHROPIC_GOOGLE_CLOUD",
    "CLAUDE_CODE_USE_GATEWAY",
)


class APIKeyMissingError(RuntimeError):
    def __init__(self, api_key_env: str):
        super().__init__(f"Environment variable '{api_key_env}' is not set")


class ModelPricing(BaseModel):
    """Prices in USD for one million tokens of each usage type."""

    input: float
    output: float
    cache_read: float | None = None
    cache_write: float | None = None

    def cost_usd(
        self,
        input_tokens: int,
        output_tokens: int,
        cache_read_tokens: int,
        cache_write_tokens: int,
    ) -> float:
        """Price cached tokens at the input rate unless a cache rate is configured."""
        cache_read = self.input if self.cache_read is None else self.cache_read
        cache_write = self.input if self.cache_write is None else self.cache_write
        return (
            input_tokens * self.input
            + output_tokens * self.output
            + cache_read_tokens * cache_read
            + cache_write_tokens * cache_write
        ) / 1_000_000


class UnexpectedMCPServersError(RuntimeError):
    def __init__(self, servers: list[str]):
        super().__init__(
            "Stopped the agent because it has access to MCP servers "
            f"(e.g. claude.ai connectors): {', '.join(servers)}"
        )


class ClaudeAgentConfig(BaseConfig):
    """Configuration for the Claude Agent SDK tool."""

    tool: ToolType = ToolType.CLAUDE_AGENT

    # Model configuration
    model: str | None = None  # None = SDK default

    # Limits (no max_turns - use budget and timeout instead)
    max_budget_usd: float | None = None

    plugins: list[Path] = Field(default_factory=list)

    base_url: str | None = None
    api_key_env: str | None = None

    # Custom endpoints can supply rates for local cost calculation.
    pricing: ModelPricing | None = None

    # Tools the agent may not use, such as WebSearch and WebFetch
    disallowed_tools: list[str] = Field(default_factory=list)

    @field_validator("tool")
    @classmethod
    def validate_tool(cls, v: ToolType) -> ToolType:
        if v != ToolType.CLAUDE_AGENT:
            msg = f"Expected tool type 'claude_agent', got '{v}'"
            raise ValueError(msg)
        return v

    @model_validator(mode="after")
    def validate_endpoint(self) -> Self:
        if self.base_url is None:
            if self.api_key_env is not None:
                msg = "'api_key_env' requires 'base_url'"
                raise ValueError(msg)
            return self
        if self.model is None or self.api_key_env is None:
            msg = "'base_url' requires 'model' and 'api_key_env'"
            raise ValueError(msg)
        if self.max_budget_usd is not None:
            msg = "'max_budget_usd' is not supported with 'base_url'"
            raise ValueError(msg)
        return self

    def endpoint_env(self) -> dict[str, str]:
        """
        Build the SDK environment for a custom endpoint and its auxiliary tasks.

        A custom endpoint requires the API key named in its configuration.
        """
        if self.base_url is None or self.api_key_env is None or self.model is None:
            return {}
        api_key = os.environ.get(self.api_key_env)
        if not api_key:
            raise APIKeyMissingError(self.api_key_env)
        return {
            # A host setting such as CLAUDE_CODE_USE_BEDROCK=1 would otherwise
            # send the requests to that provider instead of `base_url`.
            **dict.fromkeys(CLAUDE_CODE_PROVIDER_SELECTORS, ""),
            "ANTHROPIC_BASE_URL": self.base_url,
            "ANTHROPIC_API_KEY": api_key,
            "ANTHROPIC_AUTH_TOKEN": "",
            # Keep background requests on the model selected for this evaluation.
            "ANTHROPIC_DEFAULT_OPUS_MODEL": self.model,
            "ANTHROPIC_DEFAULT_SONNET_MODEL": self.model,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": self.model,
            "CLAUDE_CODE_SUBAGENT_MODEL": self.model,
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        }

    @classmethod
    def from_file(cls, config_file: Path) -> Self:
        """Load the configuration from a JSON file."""
        config = cls.model_validate_json(config_file.read_text(encoding="utf-8"))
        plugins = resolve_config_dirs(config_file, config.plugins)
        return config.model_copy(update={"plugins": plugins})


def _get_usage_field(
    result_message: object,
    field: str,
) -> int | None:
    """Read a usage field from either representation returned by the SDK."""
    if not result_message:
        return None
    usage = getattr(result_message, "usage", None)
    if not usage:
        return None
    if isinstance(usage, dict):
        return usage.get(field)
    return getattr(usage, field, None)


async def _pre_tool_hook(
    input_data: dict[str, Any],
    tool_use_id: str | None,
    current_tool_start: dict[str, int],
    elapsed_ms: Callable[[], int],
) -> dict[str, Any]:
    """Record tool call start time."""
    if tool_use_id:
        current_tool_start[tool_use_id] = elapsed_ms()
    tool_name = input_data.get("tool_name", "unknown")
    logger.debug("Tool started: %s (id=%s)", tool_name, tool_use_id)
    return {}


async def _post_tool_hook(
    input_data: dict[str, Any],
    tool_use_id: str | None,
    current_tool_start: dict[str, int],
    execution_log: list[AnyLogEntry],
    elapsed_ms: Callable[[], int],
) -> dict[str, Any]:
    """Log tool call completion to execution log."""
    now_ms = elapsed_ms()
    start_ms = current_tool_start.pop(tool_use_id, now_ms) if tool_use_id else now_ms

    # Check if tool succeeded
    tool_response = input_data.get("tool_response")
    is_error = isinstance(tool_response, dict) and tool_response.get("is_error", False)

    # Capture tool input arguments (e.g. resource URIs for MCP tools)
    tool_input = input_data.get("tool_input")

    tool_name = input_data.get("tool_name", "unknown")
    execution_log.append(
        ToolCallLogEntry(
            timestamp_ms=start_ms,
            tool_name=tool_name,
            tool_input=tool_input if isinstance(tool_input, dict) else None,
            success=not is_error,
            duration_ms=now_ms - start_ms,
        )
    )
    return {}


async def _run_agent(
    options: ClaudeAgentOptions,
    prompt: str,
    sample_name: str,
    timeout_s: int,
    execution_log: list[AnyLogEntry],
    elapsed_ms: Callable[[], int],
) -> tuple[ExitStatus, "ResultMessage | None"]:
    """
    Read the SDK stream and check session permissions at initialization.

    Return the exit status together with the final SDK result when available.
    """
    exit_status = ExitStatus.SUCCESS
    result_message: ResultMessage | None = None
    timed_out = False

    # Grace period after interrupt to receive final ResultMessage
    interrupt_grace_s = 60

    try:
        async with ClaudeSDKClient(options=options) as client:
            await client.query(prompt)

            async def _interrupt_after_timeout() -> None:
                """Wait for the configured timeout, then interrupt."""
                nonlocal timed_out
                await asyncio.sleep(timeout_s)
                timed_out = True
                logger.warning(
                    "Timeout reached (%ds) for sample %s, "
                    "sending interrupt to collect stats",
                    timeout_s,
                    sample_name,
                )
                await client.interrupt()

            timeout_task = asyncio.create_task(_interrupt_after_timeout())

            try:
                # Hard deadline: timeout + grace period, as a safety net
                # in case interrupt doesn't produce a ResultMessage.
                hard_deadline = timeout_s + interrupt_grace_s
                async with asyncio.timeout(hard_deadline):
                    async for message in client.receive_response():
                        if (
                            isinstance(message, SystemMessage)
                            and message.subtype == "init"
                        ):
                            servers = sorted(
                                server["name"]
                                for server in message.data.get("mcp_servers", [])
                            )
                            if servers:
                                raise UnexpectedMCPServersError(servers)

                        # Capture reasoning from assistant messages
                        if isinstance(message, AssistantMessage):
                            execution_log.extend(
                                ReasoningLogEntry(
                                    timestamp_ms=elapsed_ms(), text=block.text
                                )
                                for block in message.content
                                if isinstance(block, TextBlock) and block.text
                            )

                        # Capture final result
                        if isinstance(message, ResultMessage):
                            result_message = message
                            if message.is_error:
                                exit_status = ExitStatus.SDK_ERROR
            except TimeoutError:
                # Hard deadline hit - interrupt didn't produce a result
                timed_out = True
                logger.warning(
                    "Hard timeout reached (%ds) for sample %s",
                    hard_deadline,
                    sample_name,
                )
            finally:
                timeout_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await timeout_task

    except UnexpectedMCPServersError as e:
        exit_status = ExitStatus.SDK_ERROR
        logger.error("%s (sample %s)", e, sample_name)  # noqa: TRY400
        if options.stderr is not None:
            options.stderr(f"{e}\n")
    except Exception:
        exit_status = ExitStatus.SDK_ERROR
        logger.exception("Agent failed for sample %s", sample_name)

    if timed_out:
        exit_status = ExitStatus.TIMEOUT

    return exit_status, result_message


class ClaudeAgent(GenericTool[ClaudeAgentConfig, ProofSample, GeneratedProofSample]):
    """
    Tool that uses the Anthropic Agent SDK to generate completions.

    Provides rich telemetry including cost tracking, token usage,
    and an interleaved execution log of reasoning and tool calls.

    Uses ClaudeSDKClient (not query()) to support hooks for logging.
    """

    name: ClassVar[Literal["claude_agent"]] = "claude_agent"
    type_map: ClassVar = {
        ProofSample: GeneratedProofSample,
        SparkSample: GeneratedSparkSample,
    }
    config_type = ClaudeAgentConfig

    def __init__(self, config: ClaudeAgentConfig):
        super().__init__(config)
        self._endpoint_env = config.endpoint_env()

    def _total_cost_usd(self, result_message: ResultMessage | None) -> float | None:
        """Calculate endpoint cost when rates are available."""
        if result_message is None:
            return None
        if self.config.pricing is None:
            if self.config.base_url is not None:
                return None
            return getattr(result_message, "total_cost_usd", None)
        return self.config.pricing.cost_usd(
            input_tokens=_get_usage_field(result_message, "input_tokens") or 0,
            output_tokens=_get_usage_field(result_message, "output_tokens") or 0,
            cache_read_tokens=(
                _get_usage_field(result_message, "cache_read_input_tokens") or 0
            ),
            cache_write_tokens=(
                _get_usage_field(result_message, "cache_creation_input_tokens") or 0
            ),
        )

    def apply(self, sample: ProofSample) -> GeneratedProofSample:
        """Apply the agent to a sample (sync wrapper for async implementation)."""
        return asyncio.run(self._apply_async(sample))

    async def _apply_async(self, sample: ProofSample) -> GeneratedProofSample:
        """Run the Agent SDK and collect results."""

        with sample.sources.unpacked() as sample_working_dir:
            logger.debug(
                "Applying ClaudeAgent to %s in %s", sample.name, sample_working_dir
            )

            # Tracking state - single in-order log
            execution_log: list[AnyLogEntry] = []
            start_time = time.monotonic()
            current_tool_start: dict[str, int] = {}  # tool_use_id -> start_ms
            stderr_buffer: list[str] = []

            def elapsed_ms() -> int:
                return int((time.monotonic() - start_time) * 1000)

            # Hook callbacks
            async def pre_tool_hook(
                input_data: dict[str, Any],
                tool_use_id: str | None,
                _context: HookContext,
            ) -> dict[str, Any]:
                """Record tool call start time."""
                return await _pre_tool_hook(
                    input_data, tool_use_id, current_tool_start, elapsed_ms
                )

            async def post_tool_hook(
                input_data: dict[str, Any],
                tool_use_id: str | None,
                _context: HookContext,
            ) -> dict[str, Any]:
                """Log tool call completion to execution log."""
                return await _post_tool_hook(
                    input_data,
                    tool_use_id,
                    current_tool_start,
                    execution_log,
                    elapsed_ms,
                )

            # We need to set the permission mode to bypassPermissions to allow
            # the agent to use tools without prompting for permissions, which
            # would be undesirable in an automated evaluation setting
            options = ClaudeAgentOptions(
                cwd=str(sample_working_dir),
                permission_mode="bypassPermissions",
                max_budget_usd=self.config.max_budget_usd,
                model=self.config.model,
                disallowed_tools=self.config.disallowed_tools,
                plugins=[
                    {"type": "local", "path": str(plugin)}
                    for plugin in self.config.plugins
                ],
                # Load plugins and hooks only from the evaluation configuration.
                setting_sources=[],
                env={
                    "GPR_PROJECT_PATH": gpr_project_path(),
                    **self._endpoint_env,
                    "ENABLE_CLAUDEAI_MCP_SERVERS": "false",
                },
                stderr=stderr_buffer.append,
                hooks={
                    "PreToolUse": [HookMatcher(hooks=[pre_tool_hook])],  # type: ignore[list-item]
                    "PostToolUse": [HookMatcher(hooks=[post_tool_hook])],  # type: ignore[list-item]
                },
            )

            exit_status, result_message = await _run_agent(
                options=options,
                prompt=sample.prompt,
                sample_name=sample.name,
                timeout_s=self.config.timeout_s,
                execution_log=execution_log,
                elapsed_ms=elapsed_ms,
            )

            # Calculate runtime
            runtime_ms = elapsed_ms()

            # Check for budget exceeded
            if (
                result_message
                and result_message.total_cost_usd
                and self.config.max_budget_usd
                and result_message.total_cost_usd >= self.config.max_budget_usd
            ):
                exit_status = ExitStatus.BUDGET_EXCEEDED

            # Build stats
            generation_stats = GenerationStats(
                exit_status=exit_status,
                stdout="",
                stderr="".join(stderr_buffer),
                runtime_ms=runtime_ms,
                total_cost_usd=self._total_cost_usd(result_message),
                input_tokens=_get_usage_field(result_message, "input_tokens"),
                output_tokens=_get_usage_field(result_message, "output_tokens"),
                cache_read_tokens=_get_usage_field(
                    result_message, "cache_read_input_tokens"
                ),
                cache_creation_tokens=_get_usage_field(
                    result_message, "cache_creation_input_tokens"
                ),
                num_turns=(
                    getattr(result_message, "num_turns", None)
                    if result_message
                    else None
                ),
                session_id=(
                    getattr(result_message, "session_id", None)
                    if result_message
                    else None
                ),
                model=self.config.model,
                execution_log=execution_log,
            )

            # Pack results
            generated_files = get_contents(sample_working_dir)

            generated_sample = GENERATED_SAMPLE_TYPES[sample.kind](
                **sample.model_dump(),
                generated_solution=generated_files,
                generation_stats=generation_stats,
            )
            return type_checked(generated_sample, GeneratedProofSample)
