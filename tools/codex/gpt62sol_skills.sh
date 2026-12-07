#!/bin/sh
here=$(dirname "$0")
exec "$here/run_codex.sh" "${ADA_EVAL_MODEL:?set model in the tool config}" medium \
    "$here/../adacore-skills/plugins/adacore/skills" "$1"
