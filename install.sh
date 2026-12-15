#!/usr/bin/env bash
# previz-mcp installer for a plain Ubuntu 22.04/24.04 server (no Docker needed).
# Installs the render service as a systemd service "previz" that listens on port 8790,
# for the local machine and the docker bridge only (n8n is the public MCP door).
# Safe to run again: it updates the code and restarts the service.
#
#   curl -fsSL https://raw.githubusercontent.com/Ajaykhandavalli/previz-mcp/main/install.sh | sudo bash
#
set -euo pipefail

PREFIX="${PREFIX:-/opt/previz}"
REPO="${REPO:-https://github.com/Ajaykhandavalli/previz-mcp}"
BRANCH="${BRANCH:-main}"
PUBLIC_BASE="${PREVIZ_PUBLIC_BASE:-https://n8n.179-236-89-111.sslip.io/webhook/e56f473f-a585-4b31-8ce2-9a5076cf29a0/previz-file}"
NO_SYSTEMD="${NO_SYSTEMD:-0}"     # 1 = skip the service (for testing)
SUBJECTS="data/077 data/079 data/081 data/082 data/127 data/135 data/139 data/142"

say() { printf '\n==> %s\n' "$*"; }
[ "$(id -u)" = "0" ] || { echo "Please run as root (sudo)."; exit 1; }

say "1/7 System packages (ffmpeg, git, graphics libraries for Blender)"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq --no-install-recommends ffmpeg git curl ca-certificates \
  libx11-6 libxrender1 libxxf86vm1 libxfixes3 libxi6 libxkbcommon0 libsm6 libice6 \
  libgl1 libegl1 libgomp1 libxext6 >/dev/null

say "2/7 Service user and folders in $PREFIX"
id previz >/dev/null 2>&1 || useradd --system --home-dir "$PREFIX" --shell /usr/sbin/nologin previz
mkdir -p "$PREFIX"/{bin,data}

say "3/7 Code from $REPO ($BRANCH)"
G() { git -c safe.directory="$PREFIX/app" -C "$PREFIX/app" "$@"; }   # app folder is owned by previz
if [ -d "$PREFIX/app/.git" ]; then
  G fetch -q --depth 1 origin "$BRANCH"
  G reset -q --hard FETCH_HEAD
else
  rm -rf "$PREFIX/app"
  git clone -q --depth 1 -b "$BRANCH" "$REPO" "$PREFIX/app"
fi
echo "version $(G rev-parse --short HEAD)"

say "4/7 Motion capture library (CMU, about 240 MB, first run only)"
if [ ! -d "$PREFIX/cmu-mocap/data/079" ]; then
  rm -rf "$PREFIX/cmu-mocap"
  git clone -q --depth 1 --filter=blob:none --sparse https://github.com/meshula/cmu-mocap "$PREFIX/cmu-mocap"
  # shellcheck disable=SC2086
  git -C "$PREFIX/cmu-mocap" sparse-checkout set $SUBJECTS
  rm -rf "$PREFIX/cmu-mocap/.git"
fi

say "5/7 Python 3.13 + Blender module (about 400 MB, first run only)"
if [ ! -x "$PREFIX/bin/uv" ]; then
  curl -fsSL https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-unknown-linux-gnu.tar.gz \
    | tar -xz -C "$PREFIX/bin" --strip-components=1
fi
export UV_PYTHON_INSTALL_DIR="$PREFIX/python" UV_CACHE_DIR="$PREFIX/.uv-cache"
[ -x "$PREFIX/venv/bin/python" ] || "$PREFIX/bin/uv" venv -q -p 3.13 --python-preference only-managed "$PREFIX/venv"
"$PREFIX/bin/uv" pip install -q -p "$PREFIX/venv/bin/python" bpy==5.3.1 numpy pillow fastapi uvicorn
rm -rf "$PREFIX/.uv-cache"

say "6/7 Move catalog"
rm -f "$PREFIX/moves.json"
( cd "$PREFIX/app" && PREVIZ_MOCAP="$PREFIX/cmu-mocap/data" "$PREFIX/venv/bin/python" -c \
  "from previz.library import catalog; print(len(catalog('$PREFIX/moves.json')), 'moves')" )
chown -R previz:previz "$PREFIX"

# Listen on all addresses only when a docker bridge exists (n8n in Docker reaches the host at
# 172.17.0.1). The app itself refuses any caller that is not a private/loopback address.
HOST=127.0.0.1
if ip -o link show 2>/dev/null | grep -qE ': (docker0|br-[0-9a-f]+)[:@]'; then HOST=0.0.0.0; fi
# A firewall (ufw) blocks containers from reaching the host by default. Open port 8790 only to
# the docker network n8n uses (auto-detected), or to PREVIZ_ALLOW_FROM if set. Internet stays blocked.
ALLOW_FROM="${PREVIZ_ALLOW_FROM:-}"
if [ -z "$ALLOW_FROM" ] && command -v docker >/dev/null 2>&1; then
  N8N_C=$(docker ps --format '{{.Names}}' 2>/dev/null | grep -iE 'n8n' | grep -viE 'db|postgres|redis|worker' | head -1 || true)
  if [ -n "$N8N_C" ]; then
    NETS=$(docker inspect -f '{{range $k,$v := .NetworkSettings.Networks}}{{$k}} {{end}}' "$N8N_C" | tr ' ' '\n' | grep -v internal | grep . || true)
    # prefer a network named after n8n, so other containers can't reach the service
    for n in $(echo "$NETS" | grep -i n8n) $(echo "$NETS" | grep -vi n8n); do
      ALLOW_FROM=$(docker network inspect -f '{{range .IPAM.Config}}{{.Subnet}}{{end}}' "$n"); GW=$(docker network inspect -f '{{range .IPAM.Config}}{{.Gateway}}{{end}}' "$n"); break
    done
  fi
fi
ALLOW_FROM="${ALLOW_FROM:-172.17.0.0/16}"
if command -v ufw >/dev/null 2>&1 && ufw status 2>/dev/null | grep -q "Status: active"; then
  ufw allow from "$ALLOW_FROM" to any port 8790 proto tcp comment previz >/dev/null
  echo "firewall: port 8790 open to $ALLOW_FROM only"
elif command -v iptables >/dev/null 2>&1 && iptables -S INPUT 2>/dev/null | head -1 | grep -q DROP; then
  iptables -C INPUT -p tcp -s "$ALLOW_FROM" --dport 8790 -j ACCEPT 2>/dev/null \
    || iptables -I INPUT -p tcp -s "$ALLOW_FROM" --dport 8790 -j ACCEPT
  echo "firewall (iptables): port 8790 open to $ALLOW_FROM only"
fi
[ -n "${GW:-}" ] && echo "n8n should call: http://$GW:8790"

cat > /etc/previz.env <<EOF
PREVIZ_DATA=$PREFIX/data
PREVIZ_MOCAP=$PREFIX/cmu-mocap/data
PREVIZ_MOVES_CACHE=$PREFIX/moves.json
PREVIZ_PUBLIC_BASE=$PUBLIC_BASE
PYTHONUNBUFFERED=1
EOF

if [ "$NO_SYSTEMD" = "1" ]; then say "Skipping the service (NO_SYSTEMD=1)"; exit 0; fi

say "7/7 Service 'previz' (max 1.5 CPU, 3 GB RAM, low priority so n8n stays fast)"
cat > /etc/systemd/system/previz.service <<EOF
[Unit]
Description=previz render service (Blender grey-box shot builder)
After=network-online.target

[Service]
User=previz
Group=previz
WorkingDirectory=$PREFIX/app
EnvironmentFile=/etc/previz.env
ExecStart=$PREFIX/venv/bin/python -m uvicorn previz.server:app --host $HOST --port 8790
Restart=always
RestartSec=5
Nice=10
CPUQuota=150%
MemoryMax=3G
NoNewPrivileges=true
ProtectSystem=full
ReadWritePaths=$PREFIX/data

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable -q previz
systemctl restart previz

for i in $(seq 1 30); do
  if curl -fsS http://127.0.0.1:8790/health >/dev/null 2>&1; then
    echo; echo "previz is running on $HOST:8790 (version $(G rev-parse --short HEAD))."
    echo "--- details for Claude ---"
    ss -ltn 'sport = :8790' 2>/dev/null | tail -n +2 || true
    if command -v docker >/dev/null 2>&1; then
      docker ps --format '{{.Names}} {{.Networks}}' 2>/dev/null | grep -i n8n || true
      for n in $(docker ps --format '{{.Networks}}' 2>/dev/null | grep -o '[^,]*' | sort -u); do
        echo "network $n gateway $(docker network inspect -f '{{range .IPAM.Config}}{{.Gateway}} {{end}}' "$n" 2>/dev/null)"
      done
    fi
    echo "--------------------------"
    echo "Done. You can close this window."
    exit 0
  fi
  sleep 2
done
echo "previz did not answer. Last log lines:"; journalctl -u previz -n 30 --no-pager; exit 1
