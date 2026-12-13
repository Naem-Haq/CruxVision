#!/usr/bin/env bash
# Linux counterpart of start-web.ps1: serve the built client and API from one
# origin with a single worker (calibrated walls live in memory).
#
#   ./start-web.sh                                   http://127.0.0.1:8000
#   ./start-web.sh --address 192.168.1.25 --port 8001
#   ./start-web.sh --address gym-pc.local --port 8443 --cert cert.pem --key key.pem
#   ./start-web.sh --hosts crux.example.com          behind an HTTPS tunnel or proxy
#
# --hosts adds comma-separated public hostnames to the trusted Host list. The
# WebSocket also requires the browser Origin to match the Host header.
set -euo pipefail
cd "$(dirname "$0")"

address=127.0.0.1 port=8000 cert="" key="" hosts=""
while (($#)); do
  case "$1" in
    --address) address=$2; shift 2 ;;
    --port) port=$2; shift 2 ;;
    --cert) cert=$2; shift 2 ;;
    --key) key=$2; shift 2 ;;
    --hosts) hosts=$2; shift 2 ;;
    *) echo "Unknown option $1" >&2; exit 2 ;;
  esac
done
if { [[ -n "$cert" ]] && [[ -z "$key" ]]; } || { [[ -z "$cert" ]] && [[ -n "$key" ]]; }; then
  echo "Supply both --cert and --key for HTTPS." >&2; exit 2
fi
[[ -f frontend/dist/index.html ]] ||
  { echo "Run npm --prefix frontend ci && npm --prefix frontend run build first." >&2; exit 1; }

export CRUX_HOSTS="$address${hosts:+,$hosts}"
options=(--host "$address" --port "$port" --ws-max-size 8388616)
scheme=http
if [[ -n "$cert" ]]; then
  scheme=https
  options+=(--ssl-certfile "$cert" --ssl-keyfile "$key")
fi
echo "Open $scheme://$address:$port"
exec .venv/bin/python -m uvicorn webapp.main:app "${options[@]}"
