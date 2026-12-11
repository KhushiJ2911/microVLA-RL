#!/usr/bin/env bash
set -euo pipefail

: "${CAP:?set CAP to the approved Stage 2 cumulative Modal cap}"
: "${PY:?set PY to the project Python interpreter}"
: "${V1:?set V1 to the preregistered v1 checkpoint}"
: "${DEMOS:?set DEMOS to the matching 96 px demo cache}"
export CAP PY V1 DEMOS

exec "$PY" -m scripts.stage2_runner "$@"
