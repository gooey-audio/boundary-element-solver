#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
profile=$(mktemp -d)
trap 'rm -rf "$profile"' EXIT
# Load the test and its sibling ES module from an isolated local file origin.
"${CHROME:-google-chrome}" --headless --no-first-run --disable-background-networking \
  --user-data-dir="$profile" --allow-file-access-from-files \
  --virtual-time-budget=10000 --dump-dom "file://$PWD/tests/browser.html" |
  grep -F '<body>PASS</body>'
