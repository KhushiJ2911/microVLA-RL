#!/usr/bin/env bash
set -euo pipefail

: "${CAP:?set CAP to the approved Stage 1 cumulative cap}"
: "${PY:?set PY to the project Python interpreter}"
: "${V1:?set V1 to the preregistered checkpoint}"
: "${DEMOS:?set DEMOS to the v1 demo cache}"
export CAP PY V1 DEMOS RAW_SPATIAL_DEMOS

exec "$PY" -m scripts.stage1_runner "$@"
