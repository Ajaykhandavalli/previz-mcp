#!/usr/bin/env bash
# previz-mcp in Docker, on the same Docker network as n8n (no host ports, no firewall changes),
# with auto-update: every 5 minutes it checks GitHub main and redeploys new commits (with rollback).
# n8n reaches it at http://previz:8790. Safe to run again.
#
#   curl -fsSL https://raw.githubusercontent.com/Ajaykhandavalli/previz-mcp/main/install-docker.sh | sudo bash
#
set -euo pipefail
REPO="${REPO:-https://github.com/Ajaykhandavalli/previz-mcp.git}"
RAW="${RAW:-https://raw.githubusercontent.com/Ajaykhandavalli/previz-mcp}"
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
cat > /etc/previz-docker.env <<CONF
REPO=$REPO
BRANCH=$BRANCH
NET=$NET
PUBLIC_BASE=$PUBLIC_BASE
N8N_C=$N8N_C
CONF

say "2/4 Install the auto-updater (checks GitHub every 5 minutes)"
SHA=$(git ls-remote "$REPO" "refs/heads/$BRANCH" | cut -f1)
curl -fsSL "$RAW/$SHA/deploy/previz-update.sh" -o /usr/local/bin/previz-update
chmod +x /usr/local/bin/previz-update
cat > /etc/systemd/system/previz-update.service <<UNIT
[Unit]
Description=previz auto-update from GitHub
After=docker.service network-online.target
[Service]
Type=oneshot
ExecStart=/usr/local/bin/previz-update
UNIT
cat > /etc/systemd/system/previz-update.timer <<UNIT
[Unit]
Description=Check GitHub for previz updates every 5 minutes
[Timer]
OnBootSec=2min
OnUnitActiveSec=5min
[Install]
WantedBy=timers.target
UNIT
systemctl daemon-reload
systemctl enable -q --now previz-update.timer
# the earlier non-Docker install (if any) is no longer needed
systemctl disable --now previz >/dev/null 2>&1 || true

say "3/4 Build and start the current version (5-10 minutes the first time)"
/usr/local/bin/previz-update --force

say "4/4 Check that n8n can reach it"
OUT=$(docker exec "$N8N_C" node -e "fetch('http://previz:8790/health').then(r=>r.text()).then(t=>console.log(t)).catch(e=>{console.error(e.message);process.exit(1)})" 2>&1) \
  && { echo "n8n -> previz: $OUT"; echo; echo "Done. Updates now deploy by themselves. You can close this window."; exit 0; }
echo "n8n could not reach previz: $OUT"; exit 1
