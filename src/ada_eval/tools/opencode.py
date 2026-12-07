"""Run OpenCode on a sample and record its generated files, events and usage."""

import json
import logging
import os
import shutil
import sqlite3
import subprocess
import tempfile
import time
from contextlib import closing
from dataclasses import dataclass, field
from functools import cached_property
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

from .generic_tool import (
    BaseConfig,
    GenericTool,
    check_no_host_skills,
    resolve_config_dirs,
)
from .tool_type import ToolType

logger = logging.getLogger(__name__)


class OpenCodeConfig(BaseConfig):
    tool: ToolType = ToolType.OPENCODE

    model: str

    skills: list[Path] = Field(default_factory=list)

    # Permissions to deny, such as websearch and webfetch. OpenCode then omits
    # the tool instead of cancelling the run when the agent requests it.
    denied_permissions: list[str] = Field(default_factory=list)

    @field_validator("tool")
    @classmethod
    def validate_tool(cls, v: ToolType) -> ToolType:
        if v != ToolType.OPENCODE:
            msg = f"Expected tool type 'opencode', got '{v}'"
            raise ValueError(msg)
        return v

    @classmethod
    def from_file(cls, config_file: Path) -> Self:
        """Read the JSON configuration and locate the skills it names."""
        config = cls.model_validate_json(config_file.read_text(encoding="utf-8"))
        skills = resolve_config_dirs(config_file, config.skills)
        return config.model_copy(update={"skills": skills})


@dataclass
class OpenCodeExecutionResult:
    execution_log: list[AnyLogEntry] = field(default_factory=list)
    total_cost_usd: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    num_turns: int | None = None
    session_id: str | None = None


def _parse_json_events(  # noqa: PLR0912, PLR0915
    stdout: str,
    start_time_ms: int = 0,
) -> OpenCodeExecutionResult:
    """Read supported OpenCode events and accumulate logs, usage and costs."""
    has_stats = False
    results = OpenCodeExecutionResult()
    total_cost_usd = 0.0
    input_tokens = 0
    output_tokens = 0
    cache_read_tokens = 0
    cache_write_tokens = 0
    num_turns = 0

    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            event: dict[str, Any] = json.loads(line)
        except json.JSONDecodeError:
            logger.debug("Skipping non-JSON line: %s", line)
            continue

        timestamp = event.get("timestamp", 0)
        part = event.get("part", {})
        if results.session_id is None:
            results.session_id = event.get("sessionID")

        match event.get("type"):
            case None:
                logger.warning("Skipping JSON line with no 'type' field: %s", line)
                continue

            case "text":
                text = part.get("text", "")
                if text:
                    results.execution_log.append(
                        ReasoningLogEntry(
                            timestamp_ms=timestamp - start_time_ms,
                            text=text,
                        )
                    )

            case "tool_use":
                tool_name = part.get("tool", "unknown")
                state = part.get("state", {})
                status = state.get("status", "")
                tool_input = state.get("input")
                time_info = state.get("time", {})
                tool_start = time_info.get("start", timestamp)
                tool_end = time_info.get("end", timestamp)
                results.execution_log.append(
                    ToolCallLogEntry(
                        timestamp_ms=tool_start - start_time_ms,
                        tool_name=tool_name,
                        tool_input=tool_input if isinstance(tool_input, dict) else None,
                        success=status == "completed",
                        duration_ms=tool_end - tool_start,
                    )
                )

            case "step_start":
                num_turns += 1

            case "step_finish":
                has_stats = True
                cost = part.get("cost", 0.0)
                total_cost_usd += cost if isinstance(cost, float | int) else 0.0

                tokens = part.get("tokens", {})
                input_tokens += _int_or_zero(tokens.get("input", 0))
                # OpenCode charges reasoning at the output rate.
                output_tokens += _int_or_zero(tokens.get("output", 0))
                output_tokens += _int_or_zero(tokens.get("reasoning", 0))
                cache = tokens.get("cache", {})
                cache_read_tokens += _int_or_zero(cache.get("read", 0))
                cache_write_tokens += _int_or_zero(cache.get("write", 0))

            case "background_wait":
                # The main session is waiting for a delegated task to finish.
                pass

            case "error":
                error = event.get("error", {})
                # OpenCode has emitted both layouts for error messages.
                message = (
                    error.get("message")
                    or error.get("data", {}).get("message")
                    or error.get("name")
                )
                logger.warning("OpenCode reported an error: %s", message)

            case other:
                logger.warning(
                    "Skipping JSON line with unrecognized type '%s': %s", other, line
                )

    if has_stats:
        results.total_cost_usd = total_cost_usd
        results.input_tokens = input_tokens
        results.output_tokens = output_tokens
        results.cache_read_tokens = cache_read_tokens
        results.cache_write_tokens = cache_write_tokens
        results.num_turns = num_turns
    return results


def _int_or_zero(value: Any) -> int:
    """Convert a token count to an integer, falling back to zero."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


# Every other OPENCODE_* variable is a setting that could change what the agent
# is offered, such as OPENCODE_CONFIG naming a user configuration file.
OPENCODE_CREDENTIAL_VARS = {"OPENCODE_API_KEY"}


def _without_opencode_settings(env: dict[str, str]) -> dict[str, str]:
    """Drop inherited OpenCode settings, keeping credentials."""
    return {
        key: value
        for key, value in env.items()
        if not key.startswith("OPENCODE_") or key in OPENCODE_CREDENTIAL_VARS
    }


def _opencode_db_path() -> Path | None:
    """Ask OpenCode where it keeps its session database."""
    try:
        result = subprocess.run(
            ["opencode", "debug", "paths"],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
            # Resolve the database the runs will use.
            env=_without_opencode_settings(dict(os.environ)),
        )
    except (OSError, subprocess.SubprocessError) as e:
        logger.warning("Could not locate the OpenCode session database: %s", e)
        return None
    for line in result.stdout.splitlines():
        key, _, value = line.partition(" ")
        if key == "db" and value.strip():
            return Path(value.strip())
    logger.warning("'opencode debug paths' did not name a session database")
    return None


def _session_usage(db_path: Path, directory: Path) -> OpenCodeExecutionResult | None:
    """
    Total the usage of every session OpenCode ran in `directory`.

    The JSON event stream reports only the main session, so this is the only
    record of tasks delegated to subagents, which run as child sessions in the
    same directory. Each sample runs in a fresh directory, so the directory
    identifies the run. The query uses OpenCode's internal schema; if that
    changes, the caller falls back to the event stream.
    """
    try:
        with closing(sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)) as db:
            totals = db.execute(
                "SELECT count(*), sum(cost), sum(tokens_input), "
                "sum(tokens_output) + sum(tokens_reasoning), "
                "sum(tokens_cache_read), sum(tokens_cache_write) "
                "FROM session_v2 WHERE directory = ?",
                (str(directory),),
            ).fetchone()
            # A request that failed, for example on authentication, or was
            # aborted is recorded with an error and is not a completed turn.
            turns = db.execute(
                "SELECT count(*) FROM session_message WHERE type = 'assistant' "
                "AND json_extract(data, '$.error') IS NULL "
                "AND session_id IN (SELECT id FROM session_v2 WHERE directory = ?)",
                (str(directory),),
            ).fetchone()[0]
            root = db.execute(
                "SELECT id FROM session_v2 WHERE directory = ? AND parent_id IS NULL",
                (str(directory),),
            ).fetchone()
    except sqlite3.Error as e:
        logger.warning("Could not read OpenCode session usage: %s", e)
        return None
    if totals is None or totals[0] == 0:
        return None
    _, cost, input_tokens, output_tokens, cache_read, cache_write = totals
    return OpenCodeExecutionResult(
        total_cost_usd=float(cost or 0),
        input_tokens=_int_or_zero(input_tokens),
        output_tokens=_int_or_zero(output_tokens),
        cache_read_tokens=_int_or_zero(cache_read),
        cache_write_tokens=_int_or_zero(cache_write),
        num_turns=_int_or_zero(turns),
        session_id=root[0] if root else None,
    )


class OpenCode(GenericTool[OpenCodeConfig, ProofSample, GeneratedProofSample]):
    name: ClassVar[Literal["opencode"]] = "opencode"
    type_map: ClassVar = {
        ProofSample: GeneratedProofSample,
        SparkSample: GeneratedSparkSample,
    }
    config_type = OpenCodeConfig

    def __init__(self, config: OpenCodeConfig):
        super().__init__(config)
        check_no_host_skills()

    @cached_property
    def _db_path(self) -> Path | None:
        return _opencode_db_path()

    def _usage(
        self, sample_working_dir: Path, stream: OpenCodeExecutionResult
    ) -> OpenCodeExecutionResult:
        """Prefer the session database, which includes delegated tasks."""
        usage = None
        if self._db_path is not None:
            usage = _session_usage(self._db_path, sample_working_dir)
        if usage is None:
            logger.warning(
                "Recording the main session's usage only; any delegated tasks "
                "are not counted"
            )
            return stream
        usage.execution_log = stream.execution_log
        usage.session_id = usage.session_id or stream.session_id
        return usage

    def apply(self, sample: ProofSample) -> GeneratedProofSample:
        with (
            sample.sources.unpacked() as sample_working_dir,
            # Each run gets its own configuration directory and skill copies.
            tempfile.TemporaryDirectory(prefix="ada-eval-opencode-") as run_dir,
        ):
            logger.debug(
                "Applying OpenCode to %s in %s", sample.name, sample_working_dir
            )
            # OpenCode tells the model where a loaded skill lives. Copy skills
            # into the run directory so those paths reveal only this run.
            skill_paths = [
                Path(shutil.copytree(skill, Path(run_dir) / "skills" / str(index)))
                for index, skill in enumerate(self.config.skills)
            ]

            cmd = [
                "opencode",
                "run",
                # Start a private OpenCode session for this sample.
                "--standalone",
                "--auto",
                "--model",
                self.config.model,
                "--format",
                "json",
                sample.prompt,
            ]

            # OpenCode reads PWD before consulting its process working directory.
            env = {
                # Give the agent the evaluator's SPARKlib search path.
                **_without_opencode_settings(gpr_tools_env()),
                "PWD": str(sample_working_dir),
                # Ignore the user's global configuration and skills, any
                # .opencode directories or skills above the sample, and Claude
                # Code's skills and instructions.
                "OPENCODE_CONFIG_DIR": str(Path(run_dir) / "config"),
                "OPENCODE_DISABLE_PROJECT_CONFIG": "1",
                "OPENCODE_DISABLE_CLAUDE_CODE": "1",
                "OPENCODE_CONFIG_CONTENT": json.dumps(
                    {
                        "skills": [str(skill) for skill in skill_paths],
                        # Deny questions, which no user can answer, and any
                        # configured permissions.
                        "permissions": [
                            {"action": action, "resource": "*", "effect": "deny"}
                            for action in ["question", *self.config.denied_permissions]
                        ],
                    }
                ),
            }

            start_time = time.monotonic_ns()
            # OpenCode's event timestamps are Unix times in milliseconds.
            start_timestamp_ms = int(time.time() * 1000)

            try:
                result, runtime_ms = run_cmd_with_timeout(
                    cmd=cmd,
                    working_dir=sample_working_dir,
                    timeout=self.config.timeout_s,
                    env=env,
                )
            except subprocess.TimeoutExpired:
                stats = self._usage(sample_working_dir, OpenCodeExecutionResult())
                generation_stats = GenerationStats(
                    exit_status=ExitStatus.TIMEOUT,
                    stdout="",
                    stderr=f"Process timed out after {self.config.timeout_s} seconds",
                    runtime_ms=(time.monotonic_ns() - start_time) // 1_000_000,
                    total_cost_usd=stats.total_cost_usd,
                    input_tokens=stats.input_tokens,
                    output_tokens=stats.output_tokens,
                    cache_read_tokens=stats.cache_read_tokens,
                    cache_creation_tokens=stats.cache_write_tokens,
                    num_turns=stats.num_turns,
                    session_id=stats.session_id,
                    model=self.config.model,
                )
                generated_files = get_contents(sample_working_dir)
                return self._generated_sample(sample, generated_files, generation_stats)

            exit_status = ExitStatus.from_exit_code(result.returncode)

            stats = self._usage(
                sample_working_dir,
                _parse_json_events(result.stdout, start_timestamp_ms),
            )

            generation_stats = GenerationStats(
                exit_status=exit_status,
                stdout=result.stdout,
                stderr=result.stderr,
                runtime_ms=runtime_ms,
                total_cost_usd=stats.total_cost_usd,
                input_tokens=stats.input_tokens,
                output_tokens=stats.output_tokens,
                cache_read_tokens=stats.cache_read_tokens,
                cache_creation_tokens=stats.cache_write_tokens,
                num_turns=stats.num_turns,
                session_id=stats.session_id,
                model=self.config.model,
                execution_log=stats.execution_log,
            )

            generated_files = get_contents(sample_working_dir)
            return self._generated_sample(sample, generated_files, generation_stats)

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
