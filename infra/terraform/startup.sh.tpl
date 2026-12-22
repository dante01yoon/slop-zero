#!/usr/bin/env bash
set -euo pipefail

# The idle watchdog lives inside the worker container, so a failed build or crash-looping container
# would leave the GPU VM billing forever. Power off after 60 min unless /health succeeds (step 6).
shutdown -h +60

APP_DIR="/opt/slop-zero"
TRIGGER_DIR="/var/run/slop-zero"
TRIGGER_FILE="$${TRIGGER_DIR}/shutdown.trigger"

mkdir -p "$${TRIGGER_DIR}"
rm -f "$${TRIGGER_FILE}"

# 1. Install host-level systemd path watcher so container idle trigger cleanly powers off the VM
cat <<'EOF' > /etc/systemd/system/slop-zero-idle-shutdown.path
[Unit]
Description=Watch for slop-zero idle shutdown trigger

[Path]
PathExists=/var/run/slop-zero/shutdown.trigger

[Install]
WantedBy=multi-user.target
EOF

cat <<'EOF' > /etc/systemd/system/slop-zero-idle-shutdown.service
[Unit]
Description=Power off GCP Spot VM when slop-zero worker goes idle

[Service]
Type=oneshot
ExecStart=/bin/sh -c 'rm -f /var/run/slop-zero/shutdown.trigger && /sbin/shutdown -h now'
EOF

systemctl daemon-reload
systemctl enable --now slop-zero-idle-shutdown.path

# 2. Clone or update repository
if [ ! -d "$${APP_DIR}/.git" ]; then
  git clone --branch "${repo_branch}" --depth 1 "${repo_url}" "$${APP_DIR}"
else
  git -C "$${APP_DIR}" fetch --depth 1 origin "${repo_branch}" || true
  git -C "$${APP_DIR}" checkout "${repo_branch}" || true
  git -C "$${APP_DIR}" pull --ff-only || true
fi

# 3. Write worker .env
cat <<EOF > "$${APP_DIR}/.env"
SLOP_ZERO_API_KEY=${api_key}
OLLAMA_BASE_URL=http://ollama:11434/v1
OLLAMA_MODEL=${ollama_model}
ENABLED_DETECTORS=${enabled_detectors}
IDLE_SHUTDOWN_MINUTES=${idle_shutdown_minutes}
IDLE_SHUTDOWN_TRIGGER_FILE=/var/run/slop-zero/shutdown.trigger
WORKER_PORT=${worker_port}
EOF
chmod 600 "$${APP_DIR}/.env"

# 4. Start GPU Docker Compose stack (uses cached images & model volumes on subsequent boots)
cd "$${APP_DIR}/docker"
docker compose up -d --build

# 5. Ensure default Ollama model is cached on persistent disk
for i in $(seq 1 30); do
  if docker compose exec -T ollama ollama list >/dev/null 2>&1; then
    break
  fi
  sleep 2
done
docker compose exec -T ollama ollama pull "${ollama_model}" || true

# 6. Worker is healthy, so its own idle watchdog takes over: cancel the fail-safe power-off
until curl -fsS -m 5 "http://127.0.0.1:${worker_port}/health" >/dev/null 2>&1; do
  sleep 5
done
shutdown -c
