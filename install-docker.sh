#!/usr/bin/env bash
# previz-mcp in Docker, on the same Docker network as n8n (no host ports, no firewall changes).
# n8n then reaches it at http://previz:8790. Safe to run again: it rebuilds and replaces the container.
#
#   curl -fsSL https://raw.githubusercontent.com/Ajaykhandavalli/previz-mcp/main/install-docker.sh | sudo bash
#
set -euo pipefail
REPO="${REPO:-https://github.com/Ajaykhandavalli/previz-mcp.git}"
BRANCH="${BRANCH:-main}"
PUBLIC_BASE="${PREVIZ_PUBLIC_BASE:-https://n8n.179-236-89-111.sslip.io/webhook/e56f473f-a585-4b31-8ce2-9a5076cf29a0/previz-file}"
say() { printf '\n==> %s\n' "$*"; }
[ "$(id -u)" = "0" ] || { echo "Please run as root (sudo)."; exit 1; }
command -v docker >/dev/null || { echo "Docker is not installed."; exit 1; }

say "1/4 Find n8n's Docker network"
N8N_C=$(docker ps --format '{{.Names}}' | grep -i n8n | grep -viE 'db|postgres|redis|worker' | head -1 || true)
[ -n "$N8N_C" ] || { echo "No running n8n container found."; exit 1; }
NETS=$(docker inspect -f '{{range $k,$v := .NetworkSettings.Networks}}{{$k}} {{end}}' "$N8N_C" | tr ' ' '\n' | grep -v internal | grep . || true)
NET=$(echo "$NETS" | grep -i n8n | head -1); NET="${NET:-$(echo "$NETS" | head -1)}"
echo "n8n container: $N8N_C, network: $NET"

say "2/4 Build the image (5-10 minutes the first time)"
docker build -t previz-mcp:latest "$REPO#$BRANCH"

say "3/4 Start container 'previz' (max 1.5 CPU, 3 GB RAM)"
docker rm -f previz >/dev/null 2>&1 || true
docker run -d --name previz --restart unless-stopped --network "$NET" \
  --cpus 1.5 --memory 3g -v previz-data:/data \
  -e PREVIZ_PUBLIC_BASE="$PUBLIC_BASE" previz-mcp:latest >/dev/null
# the earlier non-Docker install (if any) is no longer needed
if systemctl list-unit-files previz.service >/dev/null 2>&1; then systemctl disable --now previz >/dev/null 2>&1 || true; fi

say "4/4 Check that n8n can reach it"
for i in $(seq 1 30); do
  if OUT=$(docker exec "$N8N_C" node -e "fetch('http://previz:8790/health').then(r=>r.text()).then(t=>{console.log(t)}).catch(e=>{console.error(e.message);process.exit(1)})" 2>&1); then
    echo "n8n -> previz: $OUT"
    echo; echo "Done. You can close this window."
    exit 0
  fi
  sleep 3
done
echo "n8n could not reach previz: $OUT"; docker logs --tail 30 previz; exit 1
