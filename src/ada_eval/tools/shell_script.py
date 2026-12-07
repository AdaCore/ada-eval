import json
import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal, Self

from pydantic import field_validator

from ada_eval.datasets import (
    GENERATED_SAMPLE_TYPES,
    GeneratedProofSample,
    GeneratedSparkSample,
    ProofSample,
    SparkSample,
    get_contents,
)
from ada_eval.datasets.types import ExitStatus, GenerationStats
from ada_eval.utils import gpr_tools_env, run_cmd_with_timeout, type_checked

from .generic_tool import BaseConfig, GenericTool
from .tool_type import ToolType

logger = logging.getLogger(__name__)


class PreflightFailedError(Exception):
    """The configuration's preflight script found a problem with the host."""

    def __init__(self, script: Path, stderr: str):
        super().__init__(f"'{script}' failed before any sample ran: {stderr.strip()}")


class ShellScriptConfig(BaseConfig):
    tool: ToolType = ToolType.SHELL_SCRIPT
    shell_script: Path  # Should be relative to the config file

    # Script run once before any sample, relative to the config file. A
    # non-zero exit stops the run, so a host problem fails once rather than
    # being recorded against every sample.
    preflight_script: Path | None = None

    # Model the script runs, recorded with the results and passed to the
    # script as ADA_EVAL_MODEL.
    model: str | None = None

    # Format of the script's standard output. With "codex_json", token usage is
    # read from the JSON events of `codex exec --json`.
    output_format: Literal["text", "codex_json"] = "text"

    @field_validator("tool")
    @classmethod
    def validate_tool(cls, v: ToolType) -> ToolType:
        if v != ToolType.SHELL_SCRIPT:
            msg = f"Expected tool type 'shell_script', got '{v}'"
            raise ValueError(msg)
        return v

    @classmethod
    def from_file(cls, config_file: Path) -> Self:
        config = super().from_file(config_file)
        # Resolve script paths relative to the config file's directory
        update: dict[str, Path] = {
            "shell_script": (config_file.parent / config.shell_script).resolve()
        }
        if config.preflight_script is not None:
            update["preflight_script"] = (
                config_file.parent / config.preflight_script
            ).resolve()
        return config.model_copy(update=update)


@dataclass
class CodexUsage:
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    thread_id: str | None = None


def _codex_usage(stdout: str) -> CodexUsage | None:
    """Total the usage reported by `codex exec --json` turn-completion events."""
    usage = CodexUsage()
    found = False
    for line in stdout.splitlines():
        try:
            event: Any = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "thread.started":
            usage.thread_id = event.get("thread_id")
        elif event.get("type") == "turn.completed":
            counts = event.get("usage") or {}
            found = True
            usage.input_tokens += _int_or_zero(counts.get("input_tokens"))
            usage.cached_input_tokens += _int_or_zero(counts.get("cached_input_tokens"))
            usage.output_tokens += _int_or_zero(counts.get("output_tokens"))
    return usage if found else None


def _int_or_zero(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


class ShellScript(GenericTool[ShellScriptConfig, ProofSample, GeneratedProofSample]):
    name: ClassVar[Literal["shell_script"]] = "shell_script"
    type_map: ClassVar = {
        ProofSample: GeneratedProofSample,
        SparkSample: GeneratedSparkSample,
    }
    config_type = ShellScriptConfig

    def __init__(self, config: ShellScriptConfig):
        super().__init__(config)
        if config.preflight_script is not None:
            result = subprocess.run(
                [str(config.preflight_script)],
                capture_output=True,
                text=True,
                env=self._env(),
                timeout=60,
                check=False,
            )
            if result.returncode != 0:
                raise PreflightFailedError(config.preflight_script, result.stderr)

    def _env(self) -> dict[str, str]:
        env = gpr_tools_env()
        if self.config.model is not None:
            env["ADA_EVAL_MODEL"] = self.config.model
        return env

    def apply(self, sample: ProofSample) -> GeneratedProofSample:
        with sample.sources.unpacked() as sample_working_dir:
            logger.debug(
                "Applying ShellScript to %s in %s", sample.name, sample_working_dir
            )
            env = self._env()
            # Run the shell script with the prompt as its argument
            try:
                result, time_ms = run_cmd_with_timeout(
                    [str(self.config.shell_script), sample.prompt],
                    sample_working_dir,
                    self.config.timeout_s,
                    env=env,
                )
            except subprocess.TimeoutExpired:
                generation_stats = GenerationStats(
                    exit_status=ExitStatus.TIMEOUT,
                    stdout="",
                    stderr=f"Process timed out after {self.config.timeout_s} seconds",
                    runtime_ms=self.config.timeout_s * 1000,
                    model=self.config.model,
                )
            else:
                usage = (
                    _codex_usage(result.stdout)
                    if self.config.output_format == "codex_json"
                    else None
                )
                generation_stats = GenerationStats(
                    exit_status=ExitStatus.from_exit_code(result.returncode),
                    stdout=result.stdout,
                    stderr=result.stderr,
                    runtime_ms=time_ms,
                    model=self.config.model,
                    # Codex counts cached input within its input total.
                    input_tokens=(
                        usage.input_tokens - usage.cached_input_tokens
                        if usage
                        else None
                    ),
                    cache_read_tokens=usage.cached_input_tokens if usage else None,
                    output_tokens=usage.output_tokens if usage else None,
                    session_id=usage.thread_id if usage else None,
                )
            # Capture the files left in the sample directory.
            generated_files = get_contents(sample_working_dir)
            generated_sample = GENERATED_SAMPLE_TYPES[sample.kind](
                **sample.model_dump(),  # Copy all fields from the original sample
                generated_solution=generated_files,
                generation_stats=generation_stats,
            )
            return type_checked(generated_sample, GeneratedProofSample)
