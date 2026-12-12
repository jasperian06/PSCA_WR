#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
BACKBONE="${1:-mamba1}"
case "${BACKBONE}" in
    mamba1|jamba) DEFAULT_ENV=.venv ;;
    mamba2) DEFAULT_ENV=.venv-mamba2 ;;
    *) echo "Usage: $0 [mamba1|mamba2|jamba]" >&2; exit 2 ;;
esac
ENV_DIR="${ENV_DIR:-${DEFAULT_ENV}}"

"${PYTHON_BIN}" -c 'import sys; assert sys.version_info[:2] == (3, 10), "Python 3.10 is required"'
"${PYTHON_BIN}" -m venv "${ENV_DIR}"
source "${ENV_DIR}/bin/activate"

python -m pip install --upgrade pip==24.0 setuptools==69.5.1 wheel==0.43.0
python -m pip install torch==2.1.2 packaging==24.0 ninja==1.11.1.1
python -m pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt', raise_on_error=True)"
if [ "${BACKBONE}" = mamba2 ]; then
    python -m pip install causal-conv1d==1.4.0 --no-build-isolation
    python -m pip install mamba-ssm==2.2.2 --no-build-isolation
    python -c 'import mamba_ssm; from mamba_ssm.modules.mamba2 import Mamba2, selective_state_update; from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined; assert mamba_ssm.__version__ == "2.2.2" and selective_state_update is not None; print("Mamba-2 imports ready")'
else
    python -m pip install causal-conv1d==1.2.0.post2 --no-build-isolation
    python -m pip install -e src/mamba --no-build-isolation
    python -c 'import mamba_ssm; assert mamba_ssm.__version__ == "1.1.3.post1"; print("Bundled Mamba-1 imports ready")'
fi
python -m pip check
