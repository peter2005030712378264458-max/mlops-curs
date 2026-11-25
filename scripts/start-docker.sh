#!/usr/bin/env bash
set -euo pipefail

# Запускать можно из любой папки: .env и compose.yaml берутся из проекта.
cd "$(dirname "$0")/.."

# Старый отдельно запущенный Qdrant не удаляется; перед переходом проверяем том.
legacy="${LEGACY_QDRANT_CONTAINER:-qdrant}"
legacy_exists=false
if docker container inspect "$legacy" > /dev/null 2>&1; then
    legacy_exists=true
    legacy_volume="$(docker inspect --format '{{range .Mounts}}{{if and (eq .Destination "/qdrant/storage") (eq .Type "volume")}}{{.Name}}{{end}}{{end}}' "$legacy")"
    if [ -z "$legacy_volume" ]; then
        echo "У $legacy нет именованного тома /qdrant/storage. Сначала настрой перенос его данных." >&2
        exit 1
    fi
fi

docker compose config --quiet

# Прямая сборка обходит проблему Compose с абсолютными путями в кириллице.
docker build --tag simple-rag-agent:local .

# Читаем итоговое имя тома с учётом .env через Python внутри уже собранного образа.
# На новом компьютере для скрипта достаточно Docker; Python на хосте не требуется.
volume_name="$(docker compose config --format json | docker run --rm -i --entrypoint python simple-rag-agent:local -c 'import json, sys; print(json.load(sys.stdin)["volumes"]["qdrant_data"]["name"])')"
if [ "$legacy_exists" = true ] && [ "$legacy_volume" != "$volume_name" ]; then
    echo "В $legacy используется том $legacy_volume. Добавь QDRANT_STORAGE_VOLUME=$legacy_volume в .env и повтори запуск." >&2
    echo "Старый контейнер оставлен без изменений." >&2
    exit 1
fi

docker compose pull qdrant

if ! docker network inspect simple-agent-network > /dev/null 2>&1; then
    docker network create simple-agent-network
fi

docker volume create "$volume_name" > /dev/null

if [ "$legacy_exists" = true ]; then
    echo "Останавливаю старый $legacy; Compose запустит Qdrant с томом $volume_name."
    docker stop "$legacy" > /dev/null
fi

docker compose up -d --no-build --wait --wait-timeout 120
