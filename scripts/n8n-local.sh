#!/usr/bin/env bash
# n8n для локального демо на Linux (make n8n): контейнер в host-сети, чтобы n8n видел API на 127.0.0.1:8000,
# а приложение — вебхук n8n на 127.0.0.1:5678. Повторный запуск безопасен: workflow импортируются только
# при первом запуске и не перезаписывают изменения, сделанные потом в интерфейсе n8n (например, почту).
# Полный стенд в Docker (n8n внутри сети compose) — docker compose up.
set -euo pipefail
cd "$(dirname "$0")/.."

NAME=car-advisor-n8n
IMAGE=n8nio/n8n:2.40.6
URL=http://127.0.0.1:5678

if ! docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
  docker run -d --name "$NAME" --restart unless-stopped --network host \
    -e N8N_SECURE_COOKIE=false -e N8N_WEBHOOK_URL="$URL/" \
    -e API_BASE_URL=http://127.0.0.1:8000 -e N8N_BLOCK_ENV_ACCESS_IN_NODE=false \
    -e GENERIC_TIMEZONE=Europe/Chisinau -e TZ=Europe/Chisinau -e N8N_DIAGNOSTICS_ENABLED=false \
    -v car-advisor-n8n:/home/node/.n8n -v "$PWD/n8n:/workflows:ro" "$IMAGE" >/dev/null
else
  # настройки docker run применяются только при создании; чтобы сменить их: docker rm -f car-advisor-n8n
  # (данные n8n — учётная запись, workflow, credentials — остаются в томе car-advisor-n8n)
  docker start "$NAME" >/dev/null
fi

wait_ready() {
  for _ in $(seq 1 90); do
    curl -sf "$URL/healthz" >/dev/null && return 0
    sleep 1
  done
  echo "n8n не ответил за 90 с: docker logs $NAME" >&2
  exit 1
}
wait_ready

workflows=$(docker exec "$NAME" n8n list:workflow 2>/dev/null || true)
for file in car_deal_approval daily_digest_and_drift; do
  id=$([ "$file" = car_deal_approval ] && echo CarAdvisorHITL01 || echo CarAdvisorDaily01)
  if ! grep -q "^$id|" <<<"$workflows"; then
    docker exec "$NAME" n8n import:workflow --input="/workflows/$file.workflow.json" >/dev/null
    echo "Импортирован workflow $id"
  fi
done

if ! docker exec "$NAME" n8n list:workflow --active=true 2>/dev/null | grep -q '^CarAdvisorHITL01|'; then
  docker exec "$NAME" n8n publish:workflow --id=CarAdvisorHITL01 >/dev/null
  docker restart "$NAME" >/dev/null   # опубликованный через CLI workflow включается после перезапуска
  wait_ready
  echo "Опубликован workflow согласования (CarAdvisorHITL01)"
fi

echo "n8n: $URL   (при первом входе n8n попросит создать локальную учётную запись владельца)"
echo "Вебхук согласования: $URL/webhook/car-deal-approval"
if [ -x .venv/bin/python ] && ! .venv/bin/python -c \
    "from car_advisor import config; raise SystemExit(0 if config.N8N_WEBHOOK_URL else 1)" 2>/dev/null; then
  echo
  echo "В .env не задан N8N_WEBHOOK_URL — заявки агента не дойдут до n8n. Добавьте строку и перезапустите API и приложение:"
  echo "  N8N_WEBHOOK_URL=$URL/webhook/car-deal-approval"
fi
