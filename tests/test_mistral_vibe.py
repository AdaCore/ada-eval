from __future__ import annotations

import json
import subprocess
import tomllib
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from ada_eval.datasets.types import ExitStatus, SampleKind
from ada_eval.datasets.types.execution_log import ReasoningLogEntry, ToolCallLogEntry
from ada_eval.tools import MistralVibe, MistralVibeConfig, create_tool_from_config
from ada_eval.tools.claude_agent import APIKeyMissingError, ModelPricing
from ada_eval.tools.generic_tool import ConfigDirMissingError, HostSkillsError
from ada_eval.tools.mistral_vibe import (
    UnexpectedVibeToolsError,
    VibeWorkdirError,
    _parse_output,
    _read_sessions,
    _session_result,
)
from ada_eval.utils import gpr_project_path

_PATCH_RUN_CMD = "ada_eval.tools.mistral_vibe.run_cmd_with_timeout"

BASE_CONFIG: dict[str, Any] = {
    "tool": "mistral_vibe",
    "timeout_s": 60,
    "model": "mistral.devstral-2-123b",
    "api_base": "https://bedrock-mantle.us-east-1.api.aws/v1",
    "api_key_env": "TEST_VIBE_KEY",
    "pricing": {"input": 0.4, "output": 2.0},
}


def _tools(*names: str) -> list[dict[str, Any]]:
    """List tools as Vibe 2.25 writes them to its session metadata."""
    return [
        {
            "type": "function",
            "function": {"name": name, "description": "", "parameters": {}},
        }
        for name in names
    ]


META: dict[str, Any] = {
    "session_id": "ses_test",
    "start_time": "2026-11-26T10:00:00",
    "agent_profile": {"name": "auto-approve", "overrides": {}},
    "tools_available": _tools("bash", "read_file", "edit"),
    "stats": {
        "steps": 5,
        "session_prompt_tokens": 1000,
        "session_cached_tokens": 600,
        "session_completion_tokens": 50,
        "session_cost": 0.0005,
    },
}

OUTPUT: list[dict[str, Any]] = [
    {
        "type": "message",
        "role": "user",
        "createdAt": 1000,
        "content": [{"type": "text", "text": "Prove it"}],
    },
    {
        "type": "effect",
        "title": "bash",
        "createdAt": 1500,
        "detail": {"toolName": "bash", "input": {"command": "ls"}},
        "state": {"status": "completed", "durationMs": 7.9},
    },
    {
        "type": "effect",
        "title": "read_file",
        "createdAt": 1600,
        "detail": {"toolName": "read_file", "input": {"path": "missing.adb"}},
        "state": {"status": "failed"},
    },
    {
        "type": "message",
        "role": "assistant",
        "createdAt": 2000,
        "content": [{"type": "text", "text": "Done"}],
    },
]


@pytest.fixture(autouse=True)
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep the user's skills out of the tests."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    return home


@pytest.fixture
def vibe_config(monkeypatch: pytest.MonkeyPatch) -> MistralVibeConfig:
    monkeypatch.setenv("TEST_VIBE_KEY", "test-key")
    return MistralVibeConfig.model_validate(BASE_CONFIG)


@pytest.fixture
def mock_spark_sample(tmp_path: Path) -> MagicMock:
    sample_dir = tmp_path / "test_sample"
    (sample_dir / "src").mkdir(parents=True)
    (sample_dir / "src" / "test.adb").write_text("-- Ada code")

    sample = MagicMock()
    sample.name = "test_sample"
    sample.kind = SampleKind.SPARK
    sample.prompt = "Add a postcondition to ensure the result is positive"

    @contextmanager
    def mock_unpacked():
        yield sample_dir

    sample.sources.unpacked = mock_unpacked
    sample.model_dump.return_value = {
        "name": "test_sample",
        "prompt": sample.prompt,
        "location": {"path": "src/test.adb", "subprogram_name": "Test"},
        "comments": "",
        "sources": {},
        "canonical_solution": {},
        "canonical_evaluation_results": [],
        "required_checks": [],
        "unit_tests": {},
    }
    return sample


def _write_session(
    session_dir: Path, meta: dict[str, Any], children: list[dict[str, Any]]
) -> None:
    """Write a session and its subagents' sessions as Vibe 2.25 lays them out."""
    links = []
    for index, child in enumerate(children):
        relative_path = f"agents/child_{index}"
        _write_session(session_dir / relative_path, child, [])
        links.append(
            {
                "session_id": child.get("session_id", f"child_{index}"),
                "tool_call_id": f"call_{index}",
                "agent": "explore",
                "relative_path": relative_path,
            }
        )
    session_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / "meta.json").write_text(
        json.dumps({**meta, "child_sessions": links})
    )


@contextmanager
def _patch_vibe(
    meta: dict[str, Any] | None = None,
    *,
    children: list[dict[str, Any]] | None = None,
    stdout: str = json.dumps(OUTPUT),
    returncode: int = 0,
    timeout: bool = False,
) -> Generator[dict[str, Any], None, None]:
    """Write fixture metadata in Vibe's session log layout."""
    calls: dict[str, Any] = {}

    def run(*_args: Any, **kwargs: Any) -> tuple[subprocess.CompletedProcess[str], int]:
        calls.update(kwargs)
        vibe_home = Path(kwargs["env"]["VIBE_HOME"])
        calls["config"] = tomllib.loads((vibe_home / "config.toml").read_text())
        if meta is not None:
            session = vibe_home / "logs" / "session" / "session_0"
            _write_session(session, meta, children or [])
        if timeout:
            raise subprocess.TimeoutExpired(kwargs["cmd"], 60)
        result = subprocess.CompletedProcess(kwargs["cmd"], returncode, stdout, "")
        return result, 100

    with patch(_PATCH_RUN_CMD, side_effect=run):
        yield calls


class TestMistralVibeConfig:
    def test_from_file_resolves_skills(self, tmp_path: Path):
        (tmp_path / "skills").mkdir()
        config_file = tmp_path / "config.json"
        config_file.write_text(json.dumps({**BASE_CONFIG, "skills": ["skills"]}))

        tool = create_tool_from_config(config_file)
        assert isinstance(tool, MistralVibe)
        assert tool.config.skills == [(tmp_path / "skills").resolve()]

    def test_missing_skills_dir(self, tmp_path: Path):
        config_file = tmp_path / "config.json"
        config_file.write_text(json.dumps({**BASE_CONFIG, "skills": ["missing"]}))
        with pytest.raises(ConfigDirMissingError):
            MistralVibeConfig.from_file(config_file)

    def test_rejects_other_tool(self):
        with pytest.raises(ValueError, match="mistral_vibe"):
            MistralVibeConfig.model_validate({**BASE_CONFIG, "tool": "opencode"})

    def test_vibe_config_toml(self, vibe_config: MistralVibeConfig):
        config = vibe_config.model_copy(
            update={"pricing": ModelPricing(input=0.4, output=2.0, cache_read=0.04)}
        )
        toml = tomllib.loads(config.vibe_config_toml([Path("/skills")]))

        # Restrict requests to the configured endpoint and model.
        assert toml["active_model"] == "eval"
        assert toml["allowed_models"] == ["mistral.devstral-2-123b"]
        assert toml["enable_telemetry"] is False
        assert toml["enable_update_checks"] is False
        assert toml["enable_connectors"] is False
        assert toml["disabled_tools"] == ["ask_user_question"]
        assert toml["skill_paths"] == ["/skills"]
        assert toml["providers"] == [
            {
                "name": "eval",
                "api_base": "https://bedrock-mantle.us-east-1.api.aws/v1",
                "api_key_env_var": "TEST_VIBE_KEY",
                "backend": "generic",
                "emits_finish_reason": False,
            }
        ]
        assert toml["models"] == [
            {
                "name": "mistral.devstral-2-123b",
                "provider": "eval",
                "alias": "eval",
                "input_price": 0.4,
                "output_price": 2.0,
                "cached_input_price": 0.04,
            }
        ]


class TestParsing:
    def test_parse_output(self):
        log = _parse_output(json.dumps(OUTPUT), start_time_ms=1000)
        assert log == [
            ToolCallLogEntry(
                timestamp_ms=500,
                tool_name="bash",
                tool_input={"command": "ls"},
                success=True,
                duration_ms=7,
            ),
            ToolCallLogEntry(
                timestamp_ms=600,
                tool_name="read_file",
                tool_input={"path": "missing.adb"},
                success=False,
                duration_ms=0,
            ),
            ReasoningLogEntry(timestamp_ms=1000, text="Done"),
        ]

    @pytest.mark.parametrize("stdout", ["", "not json", '{"a": 1}'])
    def test_parse_output_unexpected(self, stdout: str):
        assert _parse_output(stdout, start_time_ms=0) == []

    def test_session_result(self):
        result = _session_result([META])
        assert result.session_id == "ses_test"
        # The cached input is already included in Vibe's prompt total.
        assert result.input_tokens == 400
        assert result.cache_read_tokens == 600
        assert result.output_tokens == 50
        # Vibe counts the prompt as a step; only model turns are reported.
        assert result.num_turns == 4
        assert result.total_cost_usd == 0.0005
        assert result.unexpected_tools == []

    def test_session_result_without_stats(self):
        result = _session_result([{}])
        assert result.input_tokens is None
        assert result.total_cost_usd is None
        assert _session_result([]).session_id is None

    def test_session_result_counts_delegation(self):
        # A delegated task runs as a subagent with statistics of its own.
        subagent = {
            "session_id": "ses_explore",
            "parent_session_id": "ses_test",
            "start_time": "2026-11-26T10:02:00",
            "agent_profile": {"name": "explore", "overrides": {}},
            "tools_available": _tools("grep"),
            "stats": {
                "steps": 3,
                "session_prompt_tokens": 200,
                "session_cached_tokens": 0,
                "session_completion_tokens": 20,
                "session_cost": 0.0001,
            },
        }

        result = _session_result([subagent, META])

        assert result.session_id == "ses_test"
        assert result.input_tokens == 400 + 200
        assert result.cache_read_tokens == 600
        assert result.output_tokens == 70
        assert result.num_turns == 4 + 2
        assert result.total_cost_usd == pytest.approx(0.0006)

    def test_read_sessions_follows_child_sessions(self, tmp_path: Path):
        child = {**META, "session_id": "ses_child", "parent_session_id": "ses_test"}
        _write_session(tmp_path / "logs" / "session" / "root", META, [child])

        sessions = _read_sessions(tmp_path)

        assert sorted(meta["session_id"] for meta in sessions) == [
            "ses_child",
            "ses_test",
        ]


class TestMistralVibe:
    def test_apply_success(
        self, vibe_config: MistralVibeConfig, mock_spark_sample: MagicMock
    ):
        with _patch_vibe(meta=META) as calls:
            result = MistralVibe(vibe_config).apply(mock_spark_sample)

        stats = result.generation_stats
        assert stats.exit_status == ExitStatus.SUCCESS
        assert stats.total_cost_usd == 0.0005
        assert stats.input_tokens == 400
        assert stats.cache_read_tokens == 600
        assert stats.num_turns == 4
        assert stats.session_id == "ses_test"
        assert stats.model == "mistral.devstral-2-123b"
        tools = [e for e in stats.execution_log if isinstance(e, ToolCallLogEntry)]
        assert [e.tool_name for e in tools] == ["bash", "read_file"]

        cmd = calls["cmd"]
        assert cmd[:3] == ["vibe", "--prompt", mock_spark_sample.prompt]
        assert {"--auto-approve", "--trust"} <= set(cmd)
        assert cmd[cmd.index("--output") + 1] == "json"
        assert cmd[cmd.index("--workdir") + 1] == str(calls["working_dir"])
        # Give the agent the evaluator's SPARKlib search path
        assert calls["env"]["GPR_PROJECT_PATH"] == gpr_project_path()
        # Vibe describes the model's working directory using PWD.
        assert calls["env"]["PWD"] == str(calls["working_dir"])
        assert calls["config"]["allowed_models"] == ["mistral.devstral-2-123b"]

    def test_apply_copies_skills(
        self,
        vibe_config: MistralVibeConfig,
        mock_spark_sample: MagicMock,
        tmp_path: Path,
    ):
        skills = tmp_path / "checkout" / "skills"
        (skills / "gnatprove").mkdir(parents=True)
        (skills / "gnatprove" / "SKILL.md").write_text("# GNATprove")
        config = vibe_config.model_copy(update={"skills": [skills]})

        copies: list[Path] = []

        def check_copies(*_args: Any, **kwargs: Any) -> None:
            vibe_home = Path(kwargs["env"]["VIBE_HOME"])
            for path in tomllib.loads((vibe_home / "config.toml").read_text())[
                "skill_paths"
            ]:
                copies.append(Path(path))
                assert Path(path).is_relative_to(vibe_home)
                assert (Path(path) / "gnatprove" / "SKILL.md").is_file()
            raise subprocess.TimeoutExpired(kwargs["cmd"], 60)

        # Skills exposed to the model reside in the temporary run directory.
        with patch(_PATCH_RUN_CMD, side_effect=check_copies):
            MistralVibe(config).apply(mock_spark_sample)
        assert len(copies) == 1

    def test_apply_timeout_keeps_usage(
        self, vibe_config: MistralVibeConfig, mock_spark_sample: MagicMock
    ):
        with _patch_vibe(meta=META, timeout=True):
            result = MistralVibe(vibe_config).apply(mock_spark_sample)
        assert result.generation_stats.exit_status == ExitStatus.TIMEOUT
        assert result.generation_stats.total_cost_usd == 0.0005

    def test_apply_process_error(
        self, vibe_config: MistralVibeConfig, mock_spark_sample: MagicMock
    ):
        with _patch_vibe(meta=None, stdout="", returncode=1):
            result = MistralVibe(vibe_config).apply(mock_spark_sample)
        assert result.generation_stats.exit_status == ExitStatus.PROCESS_ERROR
        assert result.generation_stats.total_cost_usd is None

    def test_apply_rejects_connector_tools(
        self, vibe_config: MistralVibeConfig, mock_spark_sample: MagicMock
    ):
        meta = {**META, "tools_available": _tools("bash", "connector_Drive_search")}
        with (
            _patch_vibe(meta=meta),
            pytest.raises(UnexpectedVibeToolsError, match="connector_Drive_search"),
        ):
            MistralVibe(vibe_config).apply(mock_spark_sample)

    def test_apply_rejects_mcp_servers_after_timeout(
        self, vibe_config: MistralVibeConfig, mock_spark_sample: MagicMock
    ):
        # Vibe names MCP tools after their server, so only the recorded
        # configuration shows where they came from. A subagent's counts too.
        child = {
            **META,
            "session_id": "ses_child",
            "config": {"mcp_servers": [{"name": "notebook", "transport": "stdio"}]},
            "tools_available": _tools("bash", "notebook_list_notes"),
        }
        with (
            _patch_vibe(meta=META, children=[child], timeout=True),
            pytest.raises(UnexpectedVibeToolsError, match="notebook"),
        ):
            MistralVibe(vibe_config).apply(mock_spark_sample)

    def test_apply_counts_child_sessions(
        self, vibe_config: MistralVibeConfig, mock_spark_sample: MagicMock
    ):
        child = {
            **META,
            "session_id": "ses_child",
            "parent_session_id": "ses_test",
            "stats": {
                "steps": 2,
                "session_prompt_tokens": 31,
                "session_cached_tokens": 0,
                "session_completion_tokens": 7,
                "session_cost": 0.0001,
            },
        }
        with _patch_vibe(meta=META, children=[child]):
            result = MistralVibe(vibe_config).apply(mock_spark_sample)

        stats = result.generation_stats
        assert stats.input_tokens == 400 + 31
        assert stats.output_tokens == 50 + 7
        assert stats.num_turns == 4 + 1
        assert stats.total_cost_usd == pytest.approx(0.0006)

    def test_apply_ignores_inherited_settings(
        self,
        vibe_config: MistralVibeConfig,
        mock_spark_sample: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ):
        # Vibe reads any VIBE_* variable as a setting.
        monkeypatch.setenv("VIBE_SKILL_PATHS", '["/home/user/skills"]')
        monkeypatch.setenv("vibe_mcp_servers", "[]")
        with _patch_vibe(meta=META) as calls:
            MistralVibe(vibe_config).apply(mock_spark_sample)

        assert "VIBE_SKILL_PATHS" not in calls["env"]
        assert "vibe_mcp_servers" not in calls["env"]
        assert calls["env"]["VIBE_HOME"]

    def test_rejects_user_skills(
        self, vibe_config: MistralVibeConfig, isolated_home: Path
    ):
        (isolated_home / ".agents" / "skills" / "zebra").mkdir(parents=True)
        with pytest.raises(HostSkillsError, match=r"\.agents/skills"):
            MistralVibe(vibe_config)

    def test_apply_rejects_other_workdir(
        self, vibe_config: MistralVibeConfig, mock_spark_sample: MagicMock
    ):
        meta = {**META, "origin_directory": "/somewhere/else"}
        with (
            _patch_vibe(meta=meta),
            pytest.raises(VibeWorkdirError, match="/somewhere/else"),
        ):
            MistralVibe(vibe_config).apply(mock_spark_sample)

    def test_apply_requires_api_key(
        self,
        vibe_config: MistralVibeConfig,
        mock_spark_sample: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.delenv("TEST_VIBE_KEY")
        with pytest.raises(APIKeyMissingError, match="TEST_VIBE_KEY"):
            MistralVibe(vibe_config).apply(mock_spark_sample)
