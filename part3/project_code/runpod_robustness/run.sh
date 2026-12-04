#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_XET=1
export USE_HUB_KERNELS=NO
export HF_HOME="${HF_HOME:-/workspace/hf-cache}"
command -v uv >/dev/null || python3 -m pip install uv
PYTHON=""
for candidate in ../runpod_repeats/.venv-runpod/bin/python ../runpod_adaptation/.venv-runpod/bin/python ../runpod_scale/.venv-runpod/bin/python .venv-runpod/bin/python; do
    if [[ -x "$candidate" ]]; then PYTHON="$(realpath "$candidate")"; break; fi
done
if [[ -z "$PYTHON" ]]; then
    uv venv --python 3.12 .venv-runpod
    PYTHON="$(pwd)/.venv-runpod/bin/python"
    uv pip install --python "$PYTHON" --index-url https://download.pytorch.org/whl/cu128 torch==2.9.0
fi
uv pip install --python "$PYTHON" -r requirements-runtime.txt
"$PYTHON" run_robustness.py --validate-only
RUN_ID="$(date -u +%Y%m%d_%H%M%S)"
mkdir -p logs
OUTPUT="results/$RUN_ID"
STATUS=0
"$PYTHON" -u run_robustness.py --output "$OUTPUT" 2>&1 | tee "logs/$RUN_ID.log" || STATUS=$?
"$PYTHON" - "$OUTPUT" "$RUN_ID" "$STATUS" <<'PY'
import json,sys,zipfile
from pathlib import Path
output,run_id,status=Path(sys.argv[1]),sys.argv[2],int(sys.argv[3])
state=Path('logs')/f'{run_id}_status.json'
state.write_text(json.dumps({'exit_code':status,'completed':status==0},indent=2))
suffix='' if status==0 else '_failed'
archive=Path(f'runpod_robustness_results_{run_id}{suffix}.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for path in output.rglob('*'):
        if path.is_file():z.write(path,path.as_posix())
    for path in [Path('logs')/f'{run_id}.log',state,Path('run_robustness.py'),Path('training_core.py'),Path('protocol.json'),Path('file_hashes.json'),Path('run.sh'),Path('requirements-runtime.txt')]:
        z.write(path,path.as_posix())
print('Download:',archive,flush=True)
PY
exit "$STATUS"
