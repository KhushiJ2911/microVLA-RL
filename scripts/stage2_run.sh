#!/usr/bin/env bash
set -euo pipefail

: "${CAP:?set CAP to the approved Stage 2 cumulative Modal cap}"
: "${PY:?set PY to the project Python interpreter}"
: "${V1:?set V1 to the preregistered v1 checkpoint}"
: "${DEMOS:?set DEMOS to the matching 96 px demo cache}"
export CAP PY V1 DEMOS
# Match infra.modal_app.STAGE2_CPU_ENV before the host imports NumPy or Torch.
export ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=COMPATIBLE MKL_NUM_THREADS=2 ONEDNN_MAX_CPU_ISA=AVX2
export DNNL_MAX_CPU_ISA=AVX2 OMP_NUM_THREADS=2 OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE
export OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=HASWELL
NPY_DISABLE_CPU_FEATURES=$("$PY" -c 'from core.common import installed_numpy_limit; print(installed_numpy_limit())')
export NPY_DISABLE_CPU_FEATURES

exec "$PY" -m scripts.stage2_runner "$@"
