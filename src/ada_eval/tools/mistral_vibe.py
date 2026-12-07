"""Generate solutions for SPARK and proof samples with Mistral Vibe."""

import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Literal, Self

from pydantic import Field, field_validator

from ada_eval.datasets import (
    GENERATED_SAMPLE_TYPES,
    GeneratedProofSample,
    GeneratedSparkSample,
    ProofSample,
    SparkSample,
    get_contents,
)
from ada_eval.datasets.types import ExitStatus, GenerationStats
from ada_eval.datasets.types.directory_contents import DirectoryContents
from ada_eval.datasets.types.execution_log import (
    AnyLogEntry,
    ReasoningLogEntry,
    ToolCallLogEntry,
)
from ada_eval.utils import gpr_tools_env, run_cmd_with_timeout, type_checked

from .claude_agent import APIKeyMissingError, ModelPricing
from .generic_tool import (
    BaseConfig,
    GenericTool,
    check_no_host_skills,
    resolve_config_dirs,
)
from .tool_type import ToolType

logger = logging.getLogger(__name__)

# Stable aliases used within the generated Vibe configuration.
VIBE_PROVIDER = "eval"
VIBE_MODEL_ALIAS = "eval"

# Generation runs unattended.
VIBE_DISABLED_TOOLS = ["ask_user_question"]


class UnexpectedVibeToolsError(Exception):
    """The session made connector tools or MCP servers available."""

    def __init__(self, sources: list[str]):
        super().__init__(
            "Mistral Vibe offered connector tools or MCP servers that are not "
            f"in its config: {', '.join(sources)}"
        )


class VibeWorkdirError(Exception):
    """The session recorded a working directory outside the sample."""

    def __init__(self, workdir: str, sample_dir: Path):
        super().__init__(
            f"Mistral Vibe worked in '{workdir}' instead of the sample's "
            f"directory '{sample_dir}'"
        )


class MistralVibeConfig(BaseConfig):
    """Model, endpoint and skill settings for a Vibe run."""

    tool: ToolType = ToolType.MISTRAL_VIBE

    # Model identifier accepted by the provider.
    model: str

    # The endpoint reads its API key from the named environment variable.
    api_base: str
    api_key_env: str

    # Vibe uses these per-million-token rates in its session cost report.
    pricing: ModelPricing

    skills: list[Path] = Field(default_factory=list)

    @field_validator("tool")
    @classmethod
    def validate_tool(cls, v: ToolType) -> ToolType:
        if v != ToolType.MISTRAL_VIBE:
            msg = f"Expected tool type 'mistral_vibe', got '{v}'"
            raise ValueError(msg)
        return v

    @classmethod
    def from_file(cls, config_file: Path) -> Self:
        """Read Vibe settings and resolve skill directories next to the JSON file."""
        config = cls.model_validate_json(config_file.read_text(encoding="utf-8"))
        skills = resolve_config_dirs(config_file, config.skills)
        return config.model_copy(update={"skills": skills})

    def vibe_config_toml(self, skill_paths: list[Path]) -> str:
        """Render a Vibe configuration restricted to the selected model."""
        model: dict[str, object] = {
            "name": self.model,
            "provider": VIBE_PROVIDER,
            "alias": VIBE_MODEL_ALIAS,
            "input_price": self.pricing.input,
            "output_price": self.pricing.output,
        }
        if self.pricing.cache_read is not None:
            model["cached_input_price"] = self.pricing.cache_read
        settings: dict[str, object] = {
            "active_model": VIBE_MODEL_ALIAS,
            # Restrict fallback selection to the configured model.
            "allowed_models": [self.model],
            "enable_telemetry": False,
            "enable_update_checks": False,
            "enable_notifications": False,
            "enable_connectors": False,
            "skill_paths": [str(skill) for skill in skill_paths],
            "disabled_tools": VIBE_DISABLED_TOOLS,
        }
        provider = {
            "name": VIBE_PROVIDER,
            "api_base": self.api_base,
            "api_key_env_var": self.api_key_env,
            "backend": "generic",
            # Bedrock occasionally omits the finish reason on a completed stream.
            "emits_finish_reason": False,
        }
        return "\n".join(
            [
                *(f"{key} = {_toml_value(value)}" for key, value in settings.items()),
                "",
                "[[providers]]",
                *(f"{key} = {_toml_value(value)}" for key, value in provider.items()),
                "",
                "[[models]]",
                *(f"{key} = {_toml_value(value)}" for key, value in model.items()),
                "",
            ]
        )


def _toml_value(value: object) -> str:
    """Serialize a scalar or list for the Vibe TOML configuration."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    # TOML accepts JSON's string quoting and numeric literals here.
    return json.dumps(value)


@dataclass
class VibeExecutionResult:
    execution_log: list[AnyLogEntry] = field(default_factory=list)
    total_cost_usd: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    num_turns: int | None = None
    session_id: str | None = None
    # Connector tools and MCP servers offered in any session.
    unexpected_tools: list[str] = field(default_factory=list)
    workdir: str | None = None


def _parse_output(stdout: str, start_time_ms: int) -> list[AnyLogEntry]:
    """Translate Vibe's JSON messages into timestamped log entries."""
    try:
        entries = json.loads(stdout)
    except json.JSONDecodeError:
        logger.warning("Could not decode Mistral Vibe stdout as JSON")
        return []
    if not isinstance(entries, list):
        return []

    log: list[AnyLogEntry] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        timestamp = _int_or_zero(entry.get("createdAt")) - start_time_ms
        match entry.get("type"):
            case "message" if entry.get("role") == "assistant":
                content = entry.get("content") or []
                text = "\n".join(
                    part.get("text", "")
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                )
                if text:
                    log.append(ReasoningLogEntry(timestamp_ms=timestamp, text=text))
            case "effect":
                detail = entry.get("detail") or {}
                state = entry.get("state") or {}
                tool_input = detail.get("input")
                log.append(
                    ToolCallLogEntry(
                        timestamp_ms=timestamp,
                        tool_name=detail.get("toolName") or entry.get("title", ""),
                        tool_input=tool_input if isinstance(tool_input, dict) else None,
                        success=state.get("status") == "completed",
                        duration_ms=_int_or_zero(state.get("durationMs")),
                    )
                )
    return log


def _read_sessions(vibe_home: Path) -> list[dict[str, Any]]:
    """
    Read the metadata of every session logged in this run's Vibe home.

    A task delegated to a subagent runs as a child session, logged inside its
    parent's directory at the relative path the parent records.
    """
    sessions = []
    pending = sorted((vibe_home / "logs" / "session").glob("*/meta.json"))
    seen: set[Path] = set()
    while pending:
        meta_file = pending.pop(0)
        if meta_file.resolve() in seen:
            continue
        seen.add(meta_file.resolve())
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(meta, dict):
            continue
        sessions.append(meta)
        for child in meta.get("child_sessions") or []:
            relative_path = (
                child.get("relative_path") if isinstance(child, dict) else None
            )
            if isinstance(relative_path, str) and relative_path:
                pending.append(meta_file.parent / relative_path / "meta.json")
    return sessions


def _tool_name(tool: Any) -> str:
    """Name a tool listed in Vibe's metadata, as a function spec or a string."""
    if isinstance(tool, dict):
        function = tool.get("function")
        if isinstance(function, dict):
            return str(function.get("name") or "")
        return str(tool.get("name") or "")
    return str(tool or "")


def _unexpected_tools(meta: dict[str, Any]) -> list[str]:
    """
    List the connector tools and MCP servers a session was offered.

    Vibe names an MCP tool after its server, with no fixed prefix, so MCP
    servers are found in the configuration the session records.
    """
    config = meta.get("config")
    servers = config.get("mcp_servers") if isinstance(config, dict) else None
    found = [
        f"MCP server '{server.get('name') if isinstance(server, dict) else server}'"
        for server in servers or []
    ]
    found.extend(
        name
        for tool in meta.get("tools_available") or []
        if (name := _tool_name(tool)).startswith("connector_")
    )
    return found


def _session_result(sessions: list[dict[str, Any]]) -> VibeExecutionResult:
    """
    Total token counts and cost over a run's sessions.

    The main agent and each subagent a task is delegated to log one session
    each, whose statistics cover that agent's whole conversation, including
    any compaction. The run's totals are their sums.
    """
    results = VibeExecutionResult()
    if not sessions:
        return results
    root = min(
        sessions,
        key=lambda meta: (
            meta.get("parent_session_id") is not None,
            meta.get("start_time") or "",
        ),
    )
    results.session_id = root.get("session_id")
    results.workdir = root.get("origin_directory")
    results.unexpected_tools = sorted(
        {source for meta in sessions for source in _unexpected_tools(meta)}
    )
    agents = [meta["stats"] for meta in sessions if isinstance(meta.get("stats"), dict)]
    if not agents:
        return results

    def total(key: str) -> int:
        return sum(_int_or_zero(stats.get(key)) for stats in agents)

    # The prompt total already counts cache hits.
    results.input_tokens = total("session_prompt_tokens") - total(
        "session_cached_tokens"
    )
    results.cache_read_tokens = total("session_cached_tokens")
    results.output_tokens = total("session_completion_tokens")
    # Vibe also counts the prompt that starts each agent as a step.
    results.num_turns = sum(
        max(_int_or_zero(stats.get("steps")) - 1, 0) for stats in agents
    )
    costs = [stats.get("session_cost") for stats in agents]
    if all(isinstance(cost, int | float) for cost in costs):
        results.total_cost_usd = float(sum(cost for cost in costs if cost is not None))
    return results


def _check_tools(stats: VibeExecutionResult) -> None:
    """Reject a run that was offered connector tools or MCP servers."""
    if stats.unexpected_tools:
        raise UnexpectedVibeToolsError(stats.unexpected_tools)


def _int_or_zero(value: Any) -> int:
    """Read an integer count or timestamp, with zero as the fallback."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


class MistralVibe(GenericTool[MistralVibeConfig, ProofSample, GeneratedProofSample]):
    """Manage a Vibe session for each input sample."""

    name: ClassVar[Literal["mistral_vibe"]] = "mistral_vibe"
    type_map: ClassVar = {
        ProofSample: GeneratedProofSample,
        SparkSample: GeneratedSparkSample,
    }
    config_type = MistralVibeConfig

    def __init__(self, config: MistralVibeConfig):
        super().__init__(config)
        check_no_host_skills()

    def apply(self, sample: ProofSample) -> GeneratedProofSample:
        """Capture the files and session statistics from a Vibe run."""
        if not os.environ.get(self.config.api_key_env):
            raise APIKeyMissingError(self.config.api_key_env)

        with (
            sample.sources.unpacked() as sample_working_dir,
            # Start every sample with its own settings, trust database and logs.
            tempfile.TemporaryDirectory(prefix="ada-eval-vibe-") as vibe_home_dir,
        ):
            vibe_home = Path(vibe_home_dir)
            # Vibe exposes skill paths to the model. Copy skills into the run
            # directory so those paths reveal only this evaluation.
            skill_paths = [
                Path(shutil.copytree(skill, vibe_home / "skills" / str(index)))
                for index, skill in enumerate(self.config.skills)
            ]
            (vibe_home / "config.toml").write_text(
                self.config.vibe_config_toml(skill_paths), encoding="utf-8"
            )
            logger.debug(
                "Applying Mistral Vibe to %s in %s", sample.name, sample_working_dir
            )

            cmd = [
                "vibe",
                "--prompt",
                sample.prompt,
                "--auto-approve",
                "--trust",
                "--output",
                "json",
                "--workdir",
                str(sample_working_dir),
            ]
            env = {
                # Give the agent the evaluator's SPARKlib search path. Vibe reads
                # any VIBE_* variable as a setting, such as VIBE_SKILL_PATHS, so
                # drop inherited ones.
                **{
                    key: value
                    for key, value in gpr_tools_env().items()
                    if not key.upper().startswith("VIBE_")
                },
                "VIBE_HOME": str(vibe_home),
                # Vibe uses PWD when describing the working directory to the model.
                "PWD": str(sample_working_dir),
            }

            start_time = time.monotonic_ns()
            start_timestamp_ms = int(time.time() * 1000)
            try:
                result, runtime_ms = run_cmd_with_timeout(
                    cmd=cmd,
                    working_dir=sample_working_dir,
                    timeout=self.config.timeout_s,
                    env=env,
                )
            except subprocess.TimeoutExpired:
                stats = _session_result(_read_sessions(vibe_home))
                _check_tools(stats)
                generation_stats = GenerationStats(
                    exit_status=ExitStatus.TIMEOUT,
                    stdout="",
                    stderr=f"Process timed out after {self.config.timeout_s} seconds",
                    runtime_ms=(time.monotonic_ns() - start_time) // 1_000_000,
                    total_cost_usd=stats.total_cost_usd,
                    input_tokens=stats.input_tokens,
                    output_tokens=stats.output_tokens,
                    cache_read_tokens=stats.cache_read_tokens,
                    num_turns=stats.num_turns,
                    session_id=stats.session_id,
                    model=self.config.model,
                )
                return self._generated_sample(
                    sample, get_contents(sample_working_dir), generation_stats
                )

            stats = _session_result(_read_sessions(vibe_home))
            if stats.workdir is not None and (
                Path(stats.workdir).resolve() != Path(sample_working_dir).resolve()
            ):
                raise VibeWorkdirError(stats.workdir, sample_working_dir)
            _check_tools(stats)

            generation_stats = GenerationStats(
                exit_status=ExitStatus.from_exit_code(result.returncode),
                stdout=result.stdout,
                stderr=result.stderr,
                runtime_ms=runtime_ms,
                total_cost_usd=stats.total_cost_usd,
                input_tokens=stats.input_tokens,
                output_tokens=stats.output_tokens,
                cache_read_tokens=stats.cache_read_tokens,
                num_turns=stats.num_turns,
                session_id=stats.session_id,
                model=self.config.model,
                execution_log=_parse_output(result.stdout, start_timestamp_ms),
            )
            return self._generated_sample(
                sample, get_contents(sample_working_dir), generation_stats
            )

    @staticmethod
    def _generated_sample(
        sample: ProofSample,
        generated_files: DirectoryContents,
        generation_stats: GenerationStats,
    ) -> GeneratedProofSample:
        generated_sample = GENERATED_SAMPLE_TYPES[sample.kind](
            **sample.model_dump(),
            generated_solution=generated_files,
            generation_stats=generation_stats,
        )
        return type_checked(generated_sample, GeneratedProofSample)
