"""Tests for the ClaudeAgent tool."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self
from unittest.mock import MagicMock, patch

import pytest

from ada_eval.datasets.types import ExitStatus, SampleKind
from ada_eval.tools import ClaudeAgent
from ada_eval.tools.claude_agent import (
    APIKeyMissingError,
    ClaudeAgentConfig,
    ModelPricing,
)
from ada_eval.tools.generic_tool import ConfigDirMissingError
from ada_eval.utils import gpr_project_path


@pytest.fixture
def claude_agent_config() -> ClaudeAgentConfig:
    """Create a basic ClaudeAgentConfig for testing."""
    return ClaudeAgentConfig(timeout_s=60, max_budget_usd=1.0)


@pytest.fixture
def mock_spark_sample(tmp_path: Path) -> MagicMock:
    """Create a mock SparkSample for testing."""
    # Create a minimal directory structure
    sample_dir = tmp_path / "test_sample"
    sample_dir.mkdir()
    (sample_dir / "src").mkdir()
    (sample_dir / "src" / "test.adb").write_text("-- Ada code")

    sample = MagicMock()
    sample.kind = SampleKind.SPARK
    sample.name = "test_sample"
    sample.prompt = "Add a postcondition to ensure the result is positive"

    # Use a context manager that returns the sample_dir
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


@dataclass
class MockResultMessage:
    """Mock ResultMessage from the SDK."""

    is_error: bool = False
    total_cost_usd: float | None = 0.05
    usage: dict[str, Any] | None = None
    num_turns: int = 3
    session_id: str = "test_session"

    def __post_init__(self):
        if self.usage is None:
            object.__setattr__(
                self, "usage", {"input_tokens": 100, "output_tokens": 50}
            )


@dataclass
class MockSystemMessage:
    """Represent the SDK initialization event in tests."""

    subtype: str
    data: dict[str, Any]


def init_message(*mcp_servers: str) -> MockSystemMessage:
    return MockSystemMessage(
        subtype="init",
        data={"mcp_servers": [{"name": n, "status": "connected"} for n in mcp_servers]},
    )


@dataclass
class MockTextBlock:
    """Mock TextBlock from the SDK."""

    text: str
    type: str = "text"


@dataclass
class MockToolUseBlock:
    """Mock ToolUseBlock from the SDK."""

    name: str
    input: dict[str, Any] = field(default_factory=dict)
    type: str = "tool_use"


@dataclass
class MockAssistantMessage:
    """Mock AssistantMessage from the SDK."""

    content: list[Any]


class MockClaudeSDKClient:
    """Mock ClaudeSDKClient that's a proper async context manager."""

    def __init__(
        self, response_messages: list[Any], should_raise: Exception | None = None
    ):
        self.response_messages = response_messages
        self.should_raise = should_raise
        self.query_called = False
        self.prompt_received: str | None = None

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_args: object) -> None:
        pass

    async def query(self, prompt: str) -> None:
        self.query_called = True
        self.prompt_received = prompt

    async def interrupt(self) -> None:
        pass

    async def receive_response(self) -> AsyncIterator[Any]:
        if self.should_raise:
            raise self.should_raise
        for msg in self.response_messages:
            yield msg


class TestClaudeAgentConfig:
    """Tests for ClaudeAgentConfig."""

    def test_from_file(self, tmp_path: Path):
        """Test loading config from file."""
        config_file = tmp_path / "config.json"
        config_file.write_text(
            '{"tool": "claude_agent", "timeout_s": 120, "max_budget_usd": 2.0}'
        )

        config = ClaudeAgentConfig.from_file(config_file)

        assert config.timeout_s == 120
        assert config.max_budget_usd == 2.0
        assert config.model is None

    def test_from_file_with_model(self, tmp_path: Path):
        """Test loading config with model override."""
        config_file = tmp_path / "config.json"
        config_file.write_text(
            '{"tool": "claude_agent", "timeout_s": 60, '
            '"model": "claude-sonnet-4-20250514"}'
        )

        config = ClaudeAgentConfig.from_file(config_file)

        assert config.model == "claude-sonnet-4-20250514"

    def test_from_file_with_plugins(self, tmp_path: Path):
        plugin_dir = tmp_path / "plugin"
        plugin_dir.mkdir()

        config_file = tmp_path / "configs" / "config.json"
        config_file.parent.mkdir()
        config_file.write_text(
            '{"tool": "claude_agent", "timeout_s": 60, "plugins": ["../plugin"]}'
        )

        config = ClaudeAgentConfig.from_file(config_file)

        assert config.plugins == [plugin_dir.resolve()]

    def test_from_file_missing_plugin_raises(self, tmp_path: Path):
        config_file = tmp_path / "config.json"
        config_file.write_text(
            '{"tool": "claude_agent", "timeout_s": 60, "plugins": ["missing"]}'
        )

        with pytest.raises(ConfigDirMissingError, match="fetch-adacore-skills"):
            ClaudeAgentConfig.from_file(config_file)

    def test_from_file_without_plugins(self, tmp_path: Path):
        config_file = tmp_path / "config.json"
        config_file.write_text('{"tool": "claude_agent", "timeout_s": 60}')

        config = ClaudeAgentConfig.from_file(config_file)

        assert config.plugins == []

    def test_invalid_tool_type(self, tmp_path: Path):
        """Test that wrong tool type raises error."""
        config_file = tmp_path / "config.json"
        config_file.write_text('{"tool": "shell_script", "timeout_s": 60}')

        with pytest.raises(ValueError, match="Expected tool type 'claude_agent'"):
            ClaudeAgentConfig.from_file(config_file)


class TestClaudeAgent:
    """Tests for ClaudeAgent."""

    def test_create_from_config_file(self, tmp_path: Path):
        """Test creating agent from config file."""
        config_file = tmp_path / "config.json"
        config_file.write_text(
            '{"tool": "claude_agent", "timeout_s": 120, "max_budget_usd": 1.5}'
        )

        agent = ClaudeAgent.from_config_file(config_file)

        assert agent.config.timeout_s == 120
        assert agent.config.max_budget_usd == 1.5

    @contextmanager
    def _patch_sdk(self, mock_client: MockClaudeSDKClient):
        """Patch SDK names in the claude_agent module so isinstance checks work."""
        mod = "ada_eval.tools.claude_agent"
        client_class = MagicMock(return_value=mock_client)
        with (
            patch(f"{mod}.ClaudeSDKClient", client_class),
            patch(f"{mod}.AssistantMessage", MockAssistantMessage),
            patch(f"{mod}.ResultMessage", MockResultMessage),
            patch(f"{mod}.SystemMessage", MockSystemMessage),
            patch(f"{mod}.TextBlock", MockTextBlock),
        ):
            yield client_class

    def test_apply_success(
        self,
        claude_agent_config: ClaudeAgentConfig,
        mock_spark_sample: MagicMock,
    ):
        """Test successful agent run."""
        assistant_msg = MockAssistantMessage(
            content=[MockTextBlock(text="I'll analyze the code...")]
        )
        result_msg = MockResultMessage()

        mock_client = MockClaudeSDKClient([assistant_msg, result_msg])

        with self._patch_sdk(mock_client) as client_class:
            agent = ClaudeAgent(claude_agent_config)
            result = agent.apply(mock_spark_sample)

            assert result.generation_stats.exit_status == ExitStatus.SUCCESS
            assert result.generation_stats.total_cost_usd == 0.05
            assert result.generation_stats.num_turns == 3

        # Use the evaluator's project path for subprocesses launched by the agent.
        options = client_class.call_args.kwargs["options"]
        assert options.env == {
            "GPR_PROJECT_PATH": gpr_project_path(),
            "ENABLE_CLAUDEAI_MCP_SERVERS": "false",
        }

    def test_apply_timeout(
        self,
        mock_spark_sample: MagicMock,
    ):
        """Test timeout handling."""

        class SlowMockClient(MockClaudeSDKClient):
            """Mock client that sleeps during receive_response."""

            async def receive_response(self) -> AsyncIterator[Any]:
                await asyncio.sleep(5)
                yield MagicMock()

        mock_client = SlowMockClient([])

        with self._patch_sdk(mock_client):
            config = ClaudeAgentConfig(timeout_s=1)
            agent = ClaudeAgent(config)
            result = agent.apply(mock_spark_sample)

            assert result.generation_stats.exit_status == ExitStatus.TIMEOUT

    def test_apply_sdk_error(
        self,
        claude_agent_config: ClaudeAgentConfig,
        mock_spark_sample: MagicMock,
    ):
        """Test SDK error handling."""
        mock_client = MockClaudeSDKClient([], should_raise=RuntimeError("SDK error"))

        with self._patch_sdk(mock_client):
            agent = ClaudeAgent(claude_agent_config)
            result = agent.apply(mock_spark_sample)

            assert result.generation_stats.exit_status == ExitStatus.SDK_ERROR

    def test_apply_budget_exceeded(
        self,
        mock_spark_sample: MagicMock,
    ):
        """Test budget exceeded detection."""
        result_msg = MockResultMessage(total_cost_usd=1.5)
        mock_client = MockClaudeSDKClient([result_msg])

        with self._patch_sdk(mock_client):
            config = ClaudeAgentConfig(timeout_s=60, max_budget_usd=1.0)
            agent = ClaudeAgent(config)
            result = agent.apply(mock_spark_sample)

            assert result.generation_stats.exit_status == ExitStatus.BUDGET_EXCEEDED

    def test_apply_passes_plugins(self, tmp_path: Path, mock_spark_sample: MagicMock):
        mock_client = MockClaudeSDKClient([MockResultMessage()])
        client_cls = MagicMock(return_value=mock_client)
        config = ClaudeAgentConfig(timeout_s=60, plugins=[tmp_path])
        with (
            self._patch_sdk(mock_client),
            patch("ada_eval.tools.claude_agent.ClaudeSDKClient", client_cls),
        ):
            ClaudeAgent(config).apply(mock_spark_sample)

        options = client_cls.call_args.kwargs["options"]
        assert options.plugins == [{"type": "local", "path": str(tmp_path)}]
        assert options.setting_sources == []

    def test_apply_passes_disallowed_tools(self, mock_spark_sample: MagicMock):
        mock_client = MockClaudeSDKClient([MockResultMessage()])
        client_cls = MagicMock(return_value=mock_client)
        config = ClaudeAgentConfig(timeout_s=60, disallowed_tools=["WebSearch"])
        with (
            self._patch_sdk(mock_client),
            patch("ada_eval.tools.claude_agent.ClaudeSDKClient", client_cls),
        ):
            ClaudeAgent(config).apply(mock_spark_sample)

        assert client_cls.call_args.kwargs["options"].disallowed_tools == ["WebSearch"]

    def test_claudeai_connectors_disabled(
        self,
        claude_agent_config: ClaudeAgentConfig,
        mock_spark_sample: MagicMock,
    ):
        mock_client = MockClaudeSDKClient([MockResultMessage()])
        client_cls = MagicMock(return_value=mock_client)
        with (
            self._patch_sdk(mock_client),
            patch("ada_eval.tools.claude_agent.ClaudeSDKClient", client_cls),
        ):
            ClaudeAgent(claude_agent_config).apply(mock_spark_sample)

        options = client_cls.call_args.kwargs["options"]
        assert options.env["ENABLE_CLAUDEAI_MCP_SERVERS"] == "false"

    def test_apply_stops_on_mcp_servers(
        self,
        claude_agent_config: ClaudeAgentConfig,
        mock_spark_sample: MagicMock,
    ):
        assistant_msg = MockAssistantMessage(
            content=[MockTextBlock(text="Using a connector...")]
        )
        mock_client = MockClaudeSDKClient(
            [init_message("claude.ai Notion"), assistant_msg, MockResultMessage()]
        )

        with self._patch_sdk(mock_client):
            result = ClaudeAgent(claude_agent_config).apply(mock_spark_sample)

        stats = result.generation_stats
        assert stats.exit_status == ExitStatus.SDK_ERROR
        assert "has access to MCP servers" in stats.stderr
        assert "claude.ai Notion" in stats.stderr
        assert stats.execution_log == []
        assert stats.total_cost_usd is None

    def test_apply_allows_no_mcp_servers(
        self,
        claude_agent_config: ClaudeAgentConfig,
        mock_spark_sample: MagicMock,
    ):
        mock_client = MockClaudeSDKClient([init_message(), MockResultMessage()])

        with self._patch_sdk(mock_client):
            result = ClaudeAgent(claude_agent_config).apply(mock_spark_sample)

        assert result.generation_stats.exit_status == ExitStatus.SUCCESS


FIREWORKS_MODEL = "accounts/fireworks/models/glm-5p3"


def fireworks_config(**kwargs: Any) -> ClaudeAgentConfig:
    return ClaudeAgentConfig(
        timeout_s=60,
        model=FIREWORKS_MODEL,
        base_url="https://api.fireworks.ai/inference",
        api_key_env="TEST_FIREWORKS_API_KEY",
        **kwargs,
    )


class TestClaudeAgentEndpoint:
    def test_base_url_requires_model_and_api_key_env(self):
        with pytest.raises(ValueError, match="requires 'model' and 'api_key_env'"):
            ClaudeAgentConfig(timeout_s=60, base_url="https://example.com")
        with pytest.raises(ValueError, match="requires 'model' and 'api_key_env'"):
            ClaudeAgentConfig(timeout_s=60, base_url="https://example.com", model="m")

    def test_api_key_env_requires_base_url(self):
        with pytest.raises(ValueError, match="'api_key_env' requires 'base_url'"):
            ClaudeAgentConfig(timeout_s=60, api_key_env="KEY")

    def test_base_url_rejects_budget(self):
        with pytest.raises(ValueError, match="'max_budget_usd' is not supported"):
            fireworks_config(max_budget_usd=1.0)

    def test_missing_api_key(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.delenv("TEST_FIREWORKS_API_KEY", raising=False)
        with pytest.raises(APIKeyMissingError, match="TEST_FIREWORKS_API_KEY"):
            ClaudeAgent(fireworks_config())

    def test_no_endpoint_env_by_default(self):
        assert ClaudeAgentConfig(timeout_s=60).endpoint_env() == {}

    def test_endpoint_env(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("TEST_FIREWORKS_API_KEY", "fw_test")
        env = fireworks_config().endpoint_env()
        assert env["ANTHROPIC_BASE_URL"] == "https://api.fireworks.ai/inference"
        assert env["ANTHROPIC_API_KEY"] == "fw_test"
        assert env["ANTHROPIC_AUTH_TOKEN"] == ""
        for var in (
            "ANTHROPIC_DEFAULT_OPUS_MODEL",
            "ANTHROPIC_DEFAULT_SONNET_MODEL",
            "ANTHROPIC_DEFAULT_HAIKU_MODEL",
            "CLAUDE_CODE_SUBAGENT_MODEL",
        ):
            assert env[var] == FIREWORKS_MODEL

    def test_endpoint_env_overrides_host_provider(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("TEST_FIREWORKS_API_KEY", "fw_test")
        monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
        env = fireworks_config().endpoint_env()
        # The SDK passes the host environment through, then these overrides.
        assert env["CLAUDE_CODE_USE_BEDROCK"] == ""
        assert env["CLAUDE_CODE_USE_VERTEX"] == ""

    def _run(
        self, config: ClaudeAgentConfig, sample: MagicMock, result_msg: Any
    ) -> tuple[Any, MagicMock]:
        mock_client = MockClaudeSDKClient([result_msg])
        client_cls = MagicMock(return_value=mock_client)
        mod = "ada_eval.tools.claude_agent"
        with (
            patch(f"{mod}.ClaudeSDKClient", client_cls),
            patch(f"{mod}.ResultMessage", MockResultMessage),
        ):
            result = ClaudeAgent(config).apply(sample)
        return result, client_cls

    def test_apply_passes_env_and_computes_cost(
        self, monkeypatch: pytest.MonkeyPatch, mock_spark_sample: MagicMock
    ):
        monkeypatch.setenv("TEST_FIREWORKS_API_KEY", "fw_test")
        config = fireworks_config(
            pricing=ModelPricing(input=1.0, output=4.0, cache_read=0.5)
        )
        result_msg = MockResultMessage(
            total_cost_usd=99.0,  # The configured rates take precedence.
            usage={
                "input_tokens": 1_000_000,
                "output_tokens": 500_000,
                "cache_read_input_tokens": 2_000_000,
                "cache_creation_input_tokens": 1_000_000,
            },
        )

        result, client_cls = self._run(config, mock_spark_sample, result_msg)

        options = client_cls.call_args.kwargs["options"]
        assert options.env["ANTHROPIC_API_KEY"] == "fw_test"
        assert options.model == FIREWORKS_MODEL
        assert result.generation_stats.total_cost_usd == pytest.approx(5.0)
        assert result.generation_stats.exit_status == ExitStatus.SUCCESS

    def test_apply_without_pricing_reports_no_cost(
        self, monkeypatch: pytest.MonkeyPatch, mock_spark_sample: MagicMock
    ):
        monkeypatch.setenv("TEST_FIREWORKS_API_KEY", "fw_test")
        result, _ = self._run(
            fireworks_config(), mock_spark_sample, MockResultMessage()
        )
        assert result.generation_stats.total_cost_usd is None

    def test_pricing_with_anthropic_endpoint(self, mock_spark_sample: MagicMock):
        config = ClaudeAgentConfig(
            timeout_s=60, pricing=ModelPricing(input=2.0, output=10.0)
        )
        result, client_cls = self._run(config, mock_spark_sample, MockResultMessage())
        options = client_cls.call_args.kwargs["options"]
        assert options.env == {
            "GPR_PROJECT_PATH": gpr_project_path(),
            "ENABLE_CLAUDEAI_MCP_SERVERS": "false",
        }
        assert result.generation_stats.total_cost_usd == pytest.approx(0.0007)


class TestModelPricing:
    def test_cache_prices_default_to_input(self):
        pricing = ModelPricing(input=1.0, output=2.0)
        assert pricing.cost_usd(0, 0, 1_000_000, 1_000_000) == pytest.approx(2.0)
