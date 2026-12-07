import json
from pathlib import Path

from .claude_agent import ClaudeAgent
from .mistral_vibe import MistralVibe
from .opencode import OpenCode
from .shell_script import ShellScript
from .tool_type import ToolType


class UnsupportedToolError(Exception):
    def __init__(self, tool: str):
        super().__init__(f"Unsupported tool: {tool}")


def create_tool_from_config(
    config_file: Path,
) -> ShellScript | ClaudeAgent | OpenCode | MistralVibe:
    """
    Read the tool identifier from JSON and construct the matching adapter.

    An unimplemented identifier raises UnsupportedToolError.
    """
    # Peek at the config to determine tool type
    config_data = json.loads(config_file.read_text(encoding="utf-8"))
    tool_type = ToolType(config_data.get("tool", "shell_script"))

    match tool_type:
        case ToolType.SHELL_SCRIPT:
            return ShellScript.from_config_file(config_file)
        case ToolType.CLAUDE_AGENT:
            return ClaudeAgent.from_config_file(config_file)
        case ToolType.OPENCODE:
            return OpenCode.from_config_file(config_file)
        case ToolType.MISTRAL_VIBE:
            return MistralVibe.from_config_file(config_file)
        case _:
            raise UnsupportedToolError(tool_type)
