from __future__ import annotations

import json
import sqlite3
import subprocess
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from ada_eval.datasets.types import ExitStatus, SampleKind
from ada_eval.datasets.types.execution_log import ReasoningLogEntry, ToolCallLogEntry
from ada_eval.tools import OpenCode, OpenCodeConfig
from ada_eval.tools.generic_tool import ConfigDirMissingError, HostSkillsError
from ada_eval.tools.opencode import _int_or_zero, _parse_json_events, _session_usage
from ada_eval.utils import gpr_project_path

_PATCH_RUN_CMD = "ada_eval.tools.opencode.run_cmd_with_timeout"
_PATCH_DB_PATH = "ada_eval.tools.opencode._opencode_db_path"

BASE_CONFIG: dict[str, Any] = {
    "tool": "opencode",
    "model": "anthropic/claude-haiku-4-5",
    "timeout_s": 60,
}


def _make_process(
    stdout: str = "", returncode: int = 0, stderr: str = ""
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(
        args=["opencode", "run"], returncode=returncode, stdout=stdout, stderr=stderr
    )


def _make_jsonl(*events: dict[str, Any]) -> str:
    return "\n".join(json.dumps(e) for e in events)


def _minimal_step_finish(timestamp: int = 2000) -> dict[str, Any]:
    return {
        "type": "step_finish",
        "timestamp": timestamp,
        "sessionID": "ses_test",
        "part": {
            "cost": 0.01,
            "tokens": {"input": 1, "output": 1, "cache": {"read": 0, "write": 0}},
        },
    }


@contextmanager
def _patch_run_cmd(
    mock_result: subprocess.CompletedProcess[str] | None = None,
    runtime_ms: int = 100,
) -> Generator[dict[str, Any], None, None]:
    result = mock_result if mock_result is not None else _make_process()
    kwargs: dict[str, Any] = {}

    def capture(*_args: Any, **kw: Any) -> tuple[subprocess.CompletedProcess[str], int]:
        kwargs.update(kw)
        return result, runtime_ms

    with patch(_PATCH_RUN_CMD, side_effect=capture):
        yield kwargs


@pytest.fixture(autouse=True)
def isolated_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[Path, None, None]:
    """Keep the user's skills and OpenCode's real session database out of tests."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    with patch(_PATCH_DB_PATH, return_value=None):
        yield home


def _make_session_db(path: Path, sessions: list[dict[str, Any]]) -> Path:
    """Write the session_v2 and session_message columns the adapter reads."""
    with sqlite3.connect(path) as db:
        db.execute(
            "CREATE TABLE session_v2 (id TEXT, parent_id TEXT, directory TEXT, "
            "cost REAL, tokens_input INTEGER, tokens_output INTEGER, "
            "tokens_reasoning INTEGER, tokens_cache_read INTEGER, "
            "tokens_cache_write INTEGER)"
        )
        db.execute(
            "CREATE TABLE session_message (session_id TEXT, type TEXT, data TEXT)"
        )
        for s in sessions:
            db.execute(
                "INSERT INTO session_v2 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    s["id"],
                    s.get("parent_id"),
                    s["directory"],
                    s["cost"],
                    s["input"],
                    s["output"],
                    s["reasoning"],
                    s["cache_read"],
                    s["cache_write"],
                ),
            )
            failed = json.dumps({"error": {"type": "provider.auth"}})
            db.executemany(
                "INSERT INTO session_message VALUES (?, ?, ?)",
                [(s["id"], "user", "{}")]
                + [(s["id"], "assistant", '{"finish": "stop"}')] * s["turns"]
                + [(s["id"], "assistant", failed)] * s.get("failed", 0),
            )
    return path


def _sessions(directory: Path) -> list[dict[str, Any]]:
    """Describe a main session, one delegated child and an unrelated session."""
    usage = {"cache_read": 10, "cache_write": 1, "reasoning": 2}
    return [
        {
            "id": "ses_main",
            "directory": str(directory),
            "cost": 0.5,
            "input": 100,
            "output": 20,
            "turns": 3,
            # Requests that failed before any output are not turns.
            "failed": 2,
            **usage,
        },
        {
            "id": "ses_child",
            "parent_id": "ses_main",
            "directory": str(directory),
            "cost": 0.25,
            "input": 50,
            "output": 10,
            "turns": 4,
            **usage,
        },
        {
            "id": "ses_other",
            "directory": "/elsewhere",
            "cost": 9.0,
            "input": 999,
            "output": 999,
            "turns": 9,
            **usage,
        },
    ]


@pytest.fixture
def opencode_config() -> OpenCodeConfig:
    return OpenCodeConfig(model="anthropic/claude-haiku-4-5", timeout_s=60)


@pytest.fixture
def mock_spark_sample(tmp_path: Path) -> MagicMock:
    sample_dir = tmp_path / "test_sample"
    sample_dir.mkdir()
    (sample_dir / "src").mkdir()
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
        "prompt": "Add a postcondition to ensure the result is positive",
        "location": {"path": "src/test.adb", "subprogram_name": "Test"},
        "comments": "",
        "sources": {},
        "canonical_solution": {},
        "canonical_evaluation_results": [],
        "required_checks": [],
        "unit_tests": {},
    }
    return sample


class TestOpenCodeConfig:
    def test_from_file(self, tmp_path: Path):
        config_file = tmp_path / "config.json"
        config_file.write_text(json.dumps(BASE_CONFIG))

        config = OpenCodeConfig.from_file(config_file)

        assert config.model == BASE_CONFIG["model"]
        assert config.timeout_s == BASE_CONFIG["timeout_s"]
        assert config.skills == []

    def test_from_file_with_skills(self, tmp_path: Path):
        skills_dir = tmp_path / "skills"
        skills_dir.mkdir()

        config_file = tmp_path / "configs" / "config.json"
        config_file.parent.mkdir()
        config_file.write_text(json.dumps({**BASE_CONFIG, "skills": ["../skills"]}))

        config = OpenCodeConfig.from_file(config_file)

        assert config.skills == [skills_dir.resolve()]

    def test_from_file_missing_skills_raises(self, tmp_path: Path):
        config_file = tmp_path / "config.json"
        config_file.write_text(json.dumps({**BASE_CONFIG, "skills": ["missing"]}))

        with pytest.raises(ConfigDirMissingError, match="fetch-adacore-skills"):
            OpenCodeConfig.from_file(config_file)

    def test_invalid_tool_type(self, tmp_path: Path):
        config_file = tmp_path / "config.json"
        config_file.write_text(json.dumps({**BASE_CONFIG, "tool": "claude_agent"}))

        with pytest.raises(ValueError, match="Expected tool type 'opencode'"):
            OpenCodeConfig.from_file(config_file)


class TestIntOrZero:
    def test_int_value(self):
        assert _int_or_zero(42) == 42

    def test_float_truncates(self):
        assert _int_or_zero(3.9) == 3

    def test_string_int(self):
        assert _int_or_zero("10") == 10

    def test_none_returns_zero(self):
        assert _int_or_zero(None) == 0

    def test_invalid_string_returns_zero(self):
        assert _int_or_zero("not-a-number") == 0


class TestParseJsonEvents:
    def test_empty_stdout_produces_none_stats(self):
        result = _parse_json_events("")

        assert result.execution_log == []
        assert result.total_cost_usd is None
        assert result.input_tokens is None
        assert result.output_tokens is None
        assert result.cache_read_tokens is None
        assert result.cache_write_tokens is None
        assert result.num_turns is None
        assert result.session_id is None

    def test_non_json_lines_are_skipped(self):
        stdout = "not json at all\n\n" + _make_jsonl(_minimal_step_finish())

        result = _parse_json_events(stdout)

        assert result.input_tokens == 1

    def test_json_without_type_field_is_skipped(self):
        stdout = json.dumps({"timestamp": 1000, "sessionID": "s1", "part": {}})

        result = _parse_json_events(stdout)

        assert result.execution_log == []
        assert result.total_cost_usd is None

    def test_step_start_increments_num_turns(self):
        stdout = _make_jsonl(
            {"type": "step_start", "timestamp": 500, "sessionID": "s1", "part": {}},
            {"type": "step_start", "timestamp": 1000, "sessionID": "s1", "part": {}},
            _minimal_step_finish(),
        )

        result = _parse_json_events(stdout)

        assert result.num_turns == 2

    def test_step_finish_accumulates_cost_and_tokens(self):
        stdout = _make_jsonl(
            {
                "type": "step_finish",
                "timestamp": 1000,
                "sessionID": "s1",
                "part": {
                    "cost": 0.05,
                    "tokens": {
                        "input": 100,
                        "output": 50,
                        "cache": {"read": 0, "write": 200},
                    },
                },
            },
            {
                "type": "step_finish",
                "timestamp": 2000,
                "sessionID": "s1",
                "part": {
                    "cost": 0.03,
                    "tokens": {
                        "input": 50,
                        "output": 25,
                        "cache": {"read": 200, "write": 100},
                    },
                },
            },
        )

        result = _parse_json_events(stdout)

        assert result.total_cost_usd == pytest.approx(0.08)
        assert result.input_tokens == 150
        assert result.output_tokens == 75
        assert result.cache_read_tokens == 200
        assert result.cache_write_tokens == 300

    def test_reasoning_tokens_count_as_output(self):
        stdout = _make_jsonl(
            {
                "type": "step_finish",
                "timestamp": 1000,
                "sessionID": "s1",
                "part": {"cost": 0.01, "tokens": {"output": 50, "reasoning": 30}},
            },
        )

        result = _parse_json_events(stdout)

        assert result.output_tokens == 80

    def test_no_step_finish_sets_stats_to_none(self):
        stdout = _make_jsonl(
            {"type": "step_start", "timestamp": 1000, "sessionID": "s1", "part": {}}
        )

        result = _parse_json_events(stdout)

        assert result.total_cost_usd is None
        assert result.input_tokens is None
        assert result.output_tokens is None
        assert result.num_turns is None

    def test_text_event_produces_reasoning_log_entry(self):
        stdout = _make_jsonl(
            {
                "type": "text",
                "timestamp": 5000,
                "sessionID": "s1",
                "part": {"text": "I'll analyze the code now."},
            },
            _minimal_step_finish(6000),
        )

        result = _parse_json_events(stdout, start_time_ms=1000)

        assert len(result.execution_log) == 1
        entry = result.execution_log[0]
        assert isinstance(entry, ReasoningLogEntry)
        assert entry.text == "I'll analyze the code now."
        assert entry.timestamp_ms == 4000

    def test_empty_text_event_is_skipped(self):
        stdout = _make_jsonl(
            {
                "type": "text",
                "timestamp": 1000,
                "sessionID": "s1",
                "part": {"text": ""},
            },
            _minimal_step_finish(),
        )

        result = _parse_json_events(stdout)
        assert result.execution_log == []

    def test_completed_tool_use_event_produces_tool_call_log_entry(self):
        stdout = _make_jsonl(
            {
                "type": "tool_use",
                "timestamp": 2000,
                "sessionID": "s1",
                "part": {
                    "tool": "read",
                    "state": {
                        "status": "completed",
                        "input": {"filePath": "/workspace/test.adb"},
                        "time": {"start": 1900, "end": 2100},
                    },
                },
            },
            _minimal_step_finish(3000),
        )

        result = _parse_json_events(stdout, start_time_ms=1000)

        assert len(result.execution_log) == 1
        entry = result.execution_log[0]
        assert isinstance(entry, ToolCallLogEntry)
        assert entry.tool_name == "read"
        assert entry.tool_input == {"filePath": "/workspace/test.adb"}
        assert entry.success is True
        assert entry.duration_ms == 200
        assert entry.timestamp_ms == 900

    def test_failed_tool_use_marks_success_false(self):
        stdout = _make_jsonl(
            {
                "type": "tool_use",
                "timestamp": 2000,
                "sessionID": "s1",
                "part": {
                    "tool": "bash",
                    "state": {
                        "status": "error",
                        "input": {"command": "gnatprove ."},
                        "time": {"start": 1900, "end": 2000},
                    },
                },
            },
            _minimal_step_finish(3000),
        )

        result = _parse_json_events(stdout)

        entry = result.execution_log[0]
        assert isinstance(entry, ToolCallLogEntry)
        assert entry.success is False

    def test_session_id_taken_from_first_event(self):
        stdout = _make_jsonl(
            {
                "type": "step_start",
                "timestamp": 1000,
                "sessionID": "custom_session_id",
                "part": {},
            },
            _minimal_step_finish(),
        )

        result = _parse_json_events(stdout)

        assert result.session_id == "custom_session_id"

    def test_unrecognized_event_type_is_skipped(self):
        stdout = _make_jsonl(
            {
                "type": "unknown_event",
                "timestamp": 1000,
                "sessionID": "s1",
                "part": {"some_field": "some_value"},
            },
            _minimal_step_finish(),
        )

        result = _parse_json_events(stdout)

        assert result.execution_log == []

    @pytest.mark.parametrize(
        "error",
        [
            {
                "type": "provider.auth",
                "message": "The API key you provided is invalid.",
                "status": 401,
            },
            {
                "name": "APIError",
                "data": {"message": "The API key you provided is invalid."},
            },
        ],
    )
    def test_error_event_is_logged(
        self, caplog: pytest.LogCaptureFixture, error: dict[str, Any]
    ):
        stdout = _make_jsonl(
            {"type": "error", "timestamp": 1000, "sessionID": "s1", "error": error},
        )

        result = _parse_json_events(stdout)

        assert result.execution_log == []
        assert "The API key you provided is invalid." in caplog.text
        assert "unrecognized" not in caplog.text

    def test_full_realistic_output(self):
        stdout = _make_jsonl(
            {
                "type": "step_start",
                "timestamp": 1771590376102,
                "sessionID": "ses_384fc2c60ffeBvkct8Eg46cujJ",
                "part": {},
            },
            {
                "type": "tool_use",
                "timestamp": 1771590376343,
                "sessionID": "ses_384fc2c60ffeBvkct8Eg46cujJ",
                "part": {
                    "tool": "glob",
                    "state": {
                        "status": "completed",
                        "input": {"pattern": "*.adb"},
                        "time": {"start": 1771590376329, "end": 1771590376342},
                    },
                },
            },
            {
                "type": "step_finish",
                "timestamp": 1771590376487,
                "sessionID": "ses_384fc2c60ffeBvkct8Eg46cujJ",
                "part": {
                    "cost": 0.057834,
                    "tokens": {
                        "input": 3,
                        "output": 55,
                        "cache": {"read": 0, "write": 15200},
                    },
                },
            },
            {
                "type": "step_start",
                "timestamp": 1771590377413,
                "sessionID": "ses_384fc2c60ffeBvkct8Eg46cujJ",
                "part": {},
            },
            {
                "type": "tool_use",
                "timestamp": 1771590377975,
                "sessionID": "ses_384fc2c60ffeBvkct8Eg46cujJ",
                "part": {
                    "tool": "read",
                    "state": {
                        "status": "completed",
                        "input": {"filePath": "/workspace/test.adb"},
                        "time": {"start": 1771590377962, "end": 1771590377973},
                    },
                },
            },
            {
                "type": "step_finish",
                "timestamp": 1771590377996,
                "sessionID": "ses_384fc2c60ffeBvkct8Eg46cujJ",
                "part": {
                    "cost": 0.006693,
                    "tokens": {
                        "input": 1,
                        "output": 84,
                        "cache": {"read": 15200, "write": 232},
                    },
                },
            },
            {
                "type": "step_start",
                "timestamp": 1771590379055,
                "sessionID": "ses_384fc2c60ffeBvkct8Eg46cujJ",
                "part": {},
            },
            {
                "type": "text",
                "timestamp": 1771590380344,
                "sessionID": "ses_384fc2c60ffeBvkct8Eg46cujJ",
                "part": {"text": "I will now add the postcondition."},
            },
            {
                "type": "step_finish",
                "timestamp": 1771590380383,
                "sessionID": "ses_384fc2c60ffeBvkct8Eg46cujJ",
                "part": {
                    "cost": 0.0180201,
                    "tokens": {
                        "input": 1,
                        "output": 39,
                        "cache": {"read": 15432, "write": 3414},
                    },
                },
            },
        )

        result = _parse_json_events(stdout, start_time_ms=1771590376000)

        assert result.session_id == "ses_384fc2c60ffeBvkct8Eg46cujJ"
        assert result.num_turns == 3
        assert result.total_cost_usd == pytest.approx(0.057834 + 0.006693 + 0.0180201)
        assert result.input_tokens == 5
        assert result.output_tokens == 178
        assert result.cache_read_tokens == 30632
        assert result.cache_write_tokens == 18846

        assert len(result.execution_log) == 3
        assert isinstance(result.execution_log[0], ToolCallLogEntry)
        assert result.execution_log[0].tool_name == "glob"
        assert isinstance(result.execution_log[1], ToolCallLogEntry)
        assert result.execution_log[1].tool_name == "read"
        assert isinstance(result.execution_log[2], ReasoningLogEntry)
        assert result.execution_log[2].text == "I will now add the postcondition."


class TestOpenCode:
    def test_create_from_config_file(self, tmp_path: Path):
        config_file = tmp_path / "config.json"
        config_file.write_text(json.dumps(BASE_CONFIG))

        tool = OpenCode.from_config_file(config_file)

        assert tool.config.model == "anthropic/claude-haiku-4-5"
        assert tool.config.timeout_s == 60

    def test_apply_success(
        self,
        opencode_config: OpenCodeConfig,
        mock_spark_sample: MagicMock,
    ):
        stdout = _make_jsonl(
            {
                "type": "step_start",
                "timestamp": 1000,
                "sessionID": "ses_test",
                "part": {},
            },
            {
                "type": "step_finish",
                "timestamp": 2000,
                "sessionID": "ses_test",
                "part": {
                    "cost": 0.05,
                    "tokens": {
                        "input": 100,
                        "output": 50,
                        "cache": {"read": 0, "write": 200},
                    },
                },
            },
        )

        with _patch_run_cmd(_make_process(stdout=stdout), runtime_ms=1234):
            tool = OpenCode(opencode_config)
            result = tool.apply(mock_spark_sample)

        assert result.generation_stats.exit_status == ExitStatus.SUCCESS
        assert result.generation_stats.runtime_ms == 1234
        assert result.generation_stats.total_cost_usd == pytest.approx(0.05)
        assert result.generation_stats.num_turns == 1
        assert result.generation_stats.session_id == "ses_test"
        assert result.generation_stats.model == "anthropic/claude-haiku-4-5"

    def test_apply_process_error(
        self,
        opencode_config: OpenCodeConfig,
        mock_spark_sample: MagicMock,
    ):
        with _patch_run_cmd(
            _make_process(returncode=1, stderr="something went wrong"), runtime_ms=500
        ):
            tool = OpenCode(opencode_config)
            result = tool.apply(mock_spark_sample)

        assert result.generation_stats.exit_status == ExitStatus.PROCESS_ERROR
        assert result.generation_stats.stderr == "something went wrong"

    def test_apply_timeout(
        self,
        opencode_config: OpenCodeConfig,
        mock_spark_sample: MagicMock,
    ):
        with patch(
            _PATCH_RUN_CMD,
            side_effect=subprocess.TimeoutExpired(cmd="opencode", timeout=60),
        ):
            tool = OpenCode(opencode_config)
            result = tool.apply(mock_spark_sample)

        assert result.generation_stats.exit_status == ExitStatus.TIMEOUT
        assert "timed out" in result.generation_stats.stderr

    def test_apply_copies_skills_outside_the_checkout(
        self,
        tmp_path: Path,
        mock_spark_sample: MagicMock,
    ):
        skills = tmp_path / "checkout" / "skills"
        (skills / "gnatprove").mkdir(parents=True)
        (skills / "gnatprove" / "SKILL.md").write_text("# GNATprove")
        config = OpenCodeConfig.model_validate({**BASE_CONFIG, "skills": [skills]})
        copies: list[Path] = []

        def check_copies(*_args: Any, **kwargs: Any) -> Any:
            env = kwargs["env"]
            config_dir = Path(env["OPENCODE_CONFIG_DIR"])
            for path in json.loads(env["OPENCODE_CONFIG_CONTENT"])["skills"]:
                copies.append(Path(path))
                # Loading a skill shows its path, which must not lead to the
                # checkout holding the reference solutions.
                assert Path(path).is_relative_to(config_dir.parent)
                assert (Path(path) / "gnatprove" / "SKILL.md").is_file()
            return _make_process(), 100

        with patch(_PATCH_RUN_CMD, side_effect=check_copies):
            OpenCode(config).apply(mock_spark_sample)
        assert len(copies) == 1

    def test_apply_ignores_user_configuration(
        self,
        opencode_config: OpenCodeConfig,
        mock_spark_sample: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ):
        # Inherited settings could add a user configuration file or change how
        # OpenCode starts; credentials are still passed on.
        monkeypatch.setenv("OPENCODE_CONFIG", "/home/user/opencode.json")
        monkeypatch.setenv("OPENCODE_MODELS_URL", "https://example.invalid")
        monkeypatch.setenv("OPENCODE_API_KEY", "key")
        with _patch_run_cmd() as kwargs:
            OpenCode(opencode_config).apply(mock_spark_sample)

        env = kwargs["env"]
        assert env["OPENCODE_DISABLE_CLAUDE_CODE"] == "1"
        assert env["OPENCODE_DISABLE_PROJECT_CONFIG"] == "1"
        assert Path(env["OPENCODE_CONFIG_DIR"]).name == "config"
        assert not Path(env["OPENCODE_CONFIG_DIR"]).is_relative_to(Path.home())
        assert "OPENCODE_CONFIG" not in env
        assert "OPENCODE_MODELS_URL" not in env
        assert env["OPENCODE_API_KEY"] == "key"

    def test_rejects_user_skills(
        self, opencode_config: OpenCodeConfig, isolated_home: Path
    ):
        (isolated_home / ".agents" / "skills" / "zebra").mkdir(parents=True)
        with pytest.raises(HostSkillsError, match=r"\.agents/skills"):
            OpenCode(opencode_config)

    def test_session_usage_counts_delegated_sessions(self, tmp_path: Path):
        work = tmp_path / "work"
        db = _make_session_db(tmp_path / "opencode.db", _sessions(work))

        usage = _session_usage(db, work)

        assert usage is not None
        assert usage.total_cost_usd == pytest.approx(0.75)
        assert usage.input_tokens == 150
        # Reasoning is charged at the output rate.
        assert usage.output_tokens == 34
        assert usage.cache_read_tokens == 20
        assert usage.cache_write_tokens == 2
        assert usage.num_turns == 7
        assert usage.session_id == "ses_main"

    def test_session_usage_without_database(self, tmp_path: Path):
        assert _session_usage(tmp_path / "missing.db", tmp_path) is None
        db = _make_session_db(tmp_path / "opencode.db", [])
        assert _session_usage(db, tmp_path) is None

    def test_apply_prefers_session_database(
        self,
        opencode_config: OpenCodeConfig,
        mock_spark_sample: MagicMock,
        tmp_path: Path,
    ):
        work = tmp_path / "test_sample"
        db = _make_session_db(tmp_path / "opencode.db", _sessions(work))
        stdout = _make_jsonl(
            {"type": "step_start", "timestamp": 1000, "sessionID": "ses_main"},
            _minimal_step_finish(),
        )
        with (
            patch(_PATCH_DB_PATH, return_value=db),
            _patch_run_cmd(_make_process(stdout=stdout)),
        ):
            stats = OpenCode(opencode_config).apply(mock_spark_sample).generation_stats

        assert stats.total_cost_usd == pytest.approx(0.75)
        assert stats.input_tokens == 150
        assert stats.num_turns == 7
        assert stats.session_id == "ses_main"

    def test_apply_timeout_reads_session_database(
        self,
        opencode_config: OpenCodeConfig,
        mock_spark_sample: MagicMock,
        tmp_path: Path,
    ):
        db = _make_session_db(
            tmp_path / "opencode.db", _sessions(tmp_path / "test_sample")
        )
        with (
            patch(_PATCH_DB_PATH, return_value=db),
            patch(
                _PATCH_RUN_CMD,
                side_effect=subprocess.TimeoutExpired(cmd="opencode", timeout=60),
            ),
        ):
            stats = OpenCode(opencode_config).apply(mock_spark_sample).generation_stats

        assert stats.exit_status == ExitStatus.TIMEOUT
        assert stats.total_cost_usd == pytest.approx(0.75)

    def test_apply_event_offsets_use_wall_clock(
        self, opencode_config: OpenCodeConfig, mock_spark_sample: MagicMock
    ):
        stdout = _make_jsonl(
            {
                "type": "text",
                "timestamp": 1_795_691_323_050,
                "sessionID": "ses_test",
                "part": {"text": "Reading the spec"},
            }
        )
        with (
            patch("ada_eval.tools.opencode.time.time", return_value=1_795_691_323.0),
            _patch_run_cmd(_make_process(stdout=stdout)),
        ):
            stats = OpenCode(opencode_config).apply(mock_spark_sample).generation_stats

        assert stats.execution_log == [
            ReasoningLogEntry(timestamp_ms=50, text="Reading the spec")
        ]

    def test_apply_denies_configured_permissions(self, mock_spark_sample: MagicMock):
        config = OpenCodeConfig.model_validate(
            {**BASE_CONFIG, "denied_permissions": ["websearch"]}
        )

        with _patch_run_cmd() as kwargs:
            OpenCode(config).apply(mock_spark_sample)

        oc_config = json.loads(kwargs["env"]["OPENCODE_CONFIG_CONTENT"])
        assert oc_config["permissions"] == [
            {"action": action, "resource": "*", "effect": "deny"}
            for action in ["question", "websearch"]
        ]

    def test_apply_sets_pwd_and_denies_questions(
        self,
        opencode_config: OpenCodeConfig,
        mock_spark_sample: MagicMock,
    ):
        with _patch_run_cmd() as kwargs:
            tool = OpenCode(opencode_config)
            tool.apply(mock_spark_sample)

        env = kwargs["env"]
        assert env["PWD"] == str(kwargs["working_dir"])
        # Give the agent the evaluator's SPARKlib search path
        assert env["GPR_PROJECT_PATH"] == gpr_project_path()
        oc_config = json.loads(env["OPENCODE_CONFIG_CONTENT"])
        assert oc_config["skills"] == []
        assert {"action": "question", "resource": "*", "effect": "deny"} in (
            oc_config["permissions"]
        )

    def test_apply_passes_correct_cli_args(
        self,
        opencode_config: OpenCodeConfig,
        mock_spark_sample: MagicMock,
    ):
        with _patch_run_cmd() as kwargs:
            tool = OpenCode(opencode_config)
            tool.apply(mock_spark_sample)

        cmd = kwargs["cmd"]
        assert cmd[0] == "opencode"
        assert cmd[1] == "run"
        assert "--standalone" in cmd
        assert "--auto" in cmd
        assert "--dir" not in cmd
        assert kwargs["working_dir"].name == "test_sample"
        assert "--model" in cmd
        assert "anthropic/claude-haiku-4-5" in cmd
        assert "--format" in cmd
        assert "json" in cmd
        assert mock_spark_sample.prompt in cmd
