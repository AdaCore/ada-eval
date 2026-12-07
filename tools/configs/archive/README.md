# Archived tool configurations

These configurations name models that their route no longer offers, so a run
with them fails before it reaches a model. They are kept so that results
generated with them can still be traced to the exact configuration.

- `opencode/`: models that OpenCode's catalog (models.dev) no longer lists or
  marks as deprecated. OpenCode refuses both.
- `claude_agent/`: Anthropic models that have been retired.

The Make targets read only `tools/configs/<tool>/`, so these configurations
must be passed to `ada-eval` by path. `make check-presets` lists any active
configuration that should move here.
