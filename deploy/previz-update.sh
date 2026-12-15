#!/usr/bin/env bash
# Auto-deploy for previz: run by the systemd timer "previz-update" every 5 minutes.
# If GitHub main has a new commit: build it, swap the container, health-check, roll back on failure.
# Never interrupts a render in progress. Logs: journalctl -u previz-update
#   previz-update            normal run (does nothing when up to date)
#   previz-update --force    rebuild and redeploy now
set -euo pipefail
exec 9>/run/previz-update.lock
flock -n 9 || { echo "another update is running"; exit 0; }

CONF=/etc/previz-docker.env
[ -f "$CONF" ] && . "$CONF"
REPO="${REPO:-https://github.com/Ajaykhandavalli/previz-mcp.git}"
BRANCH="${BRANCH:-main}"
NET="${NET:?NET (n8n docker network) missing in $CONF}"
PUBLIC_BASE="${PUBLIC_BASE:-}"
STATE=/var/lib/previz; mkdir -p "$STATE"
FORCE=0; [ "${1:-}" = "--force" ] && FORCE=1

LATEST=$(git ls-remote "$REPO" "refs/heads/$BRANCH" | cut -f1)
[ -n "$LATEST" ] || { echo "could not read $REPO $BRANCH"; exit 1; }
CUR=$(cat "$STATE/deployed" 2>/dev/null || true)
if [ "$FORCE" = 0 ]; then
  [ "$LATEST" = "$CUR" ] && exit 0
  [ "$LATEST" = "$(cat "$STATE/failed" 2>/dev/null || true)" ] && exit 0     # broken version: wait for the next push
fi

health() {   # prints the /health JSON from inside the container
  docker exec previz python -c "import urllib.request;print(urllib.request.urlopen('http://127.0.0.1:8790/health',timeout=5).read().decode())" 2>/dev/null
}
if [ "$FORCE" = 0 ] && health | grep -q '"busy": *true'; then
  echo "a render is running; will update on the next check"; exit 0
fi

run() {   # $1 = image
  docker rm -f previz >/dev/null 2>&1 || true
  docker run -d --name previz --restart unless-stopped --network "$NET" \
    --cpus 1.5 --memory 3g -v previz-data:/data \
    -e PREVIZ_PUBLIC_BASE="$PUBLIC_BASE" "$1" >/dev/null
}
ok() {
  for i in $(seq 1 40); do health | grep -q '"ok": *true' && return 0; sleep 3; done
  return 1
}

echo "deploying ${LATEST:0:7} (was ${CUR:0:7})"
if ! docker build -q -t previz-mcp:new --build-arg PREVIZ_VERSION="${LATEST:0:7}" "$REPO#$BRANCH" >/dev/null; then
  echo "build of ${LATEST:0:7} failed; keeping the running version"
  echo "$LATEST" > "$STATE/failed"; exit 1
fi
if docker image inspect previz-mcp:latest >/dev/null 2>&1; then docker tag previz-mcp:latest previz-mcp:prev; fi
run previz-mcp:new
if ok; then
  docker tag previz-mcp:new previz-mcp:latest
  echo "$LATEST" > "$STATE/deployed"; rm -f "$STATE/failed"
  # keep this updater current too
  docker run --rm --entrypoint cat previz-mcp:latest /app/deploy/previz-update.sh > /usr/local/bin/previz-update.new \
    && chmod +x /usr/local/bin/previz-update.new && mv /usr/local/bin/previz-update.new /usr/local/bin/previz-update || true
  docker image prune -f >/dev/null 2>&1 || true
  echo "deployed ${LATEST:0:7}: $(health)"
else
  echo "new version ${LATEST:0:7} failed its health check; rolling back"
  docker logs --tail 30 previz || true
  echo "$LATEST" > "$STATE/failed"
  if docker image inspect previz-mcp:prev >/dev/null 2>&1; then run previz-mcp:prev; ok && echo "rolled back"; fi
  exit 1
fi
