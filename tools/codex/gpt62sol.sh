#!/bin/sh
exec "$(dirname "$0")/run_codex.sh" "${ADA_EVAL_MODEL:?set model in the tool config}" medium "" "$1"
