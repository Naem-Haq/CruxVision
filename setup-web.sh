#!/usr/bin/env bash
# Linux counterpart of setup-web.ps1: create .venv, install the backend and
# build the React client. Pass --cpu on machines without an NVIDIA GPU.
set -euo pipefail
cd "$(dirname "$0")"

torch=cu128
if [[ "${1:-}" == "--cpu" ]]; then torch=cpu; fi

[[ -x .venv/bin/python ]] || python3.12 -m venv .venv
python=.venv/bin/python
"$python" -m pip install torch torchvision --index-url "https://download.pytorch.org/whl/$torch"
"$python" -m pip install -r requirements-web.txt
"$python" -m pip check
npm --prefix frontend ci
npm --prefix frontend run build
"$python" -c "from webapp.main import app, health; print(app.title, health())"
[[ -f runs/holds/weights/best.pt ]] ||
  echo "Warning: copy the trained checkpoint to runs/holds/weights/best.pt for hold detection." >&2
echo "Launch with ./start-web.sh"
