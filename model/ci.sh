#!/usr/bin/env bash
# CPU-only NemoChonk checks beyond scripts/check-offline.sh: the evaluation tools that need
# model/requirements/eval.txt, and the recipe patches regenerated from the pinned recipes commit.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
export PYTHONDONTWRITEBYTECODE=1

work=$(mktemp -d "${RUNNER_TEMP:-/tmp}/nemochonk-ci.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
python3 -m venv "$work/venv"
"$work/venv/bin/python" -m pip install --quiet --only-binary=:all: --index-url https://pypi.org/simple \
  -r model/requirements/eval.txt
PYTHONPATH=tools:model/tools:model/scripts "$work/venv/bin/python" -B -m unittest -v \
  model/tests/test_mmlu_splits.py model/tests/test_vision_cases.py

recipe_pin=$(PYTHONPATH=tools python3 -B -c 'import stack; s = stack.get(); print(s["sources"]["recipes"], s["releases"][s["latest"]]["recipes"])')
read -r recipe_source recipe_rev <<< "$recipe_pin"
recipes="$work/recipes"
git init -q "$recipes"
git -C "$recipes" fetch -q --no-tags --depth 1 "https://github.com/$recipe_source.git" "$recipe_rev"
git -C "$recipes" checkout -q --detach FETCH_HEAD
python3 -B model/scripts/build_recipe_patches.py --check "$recipes"
