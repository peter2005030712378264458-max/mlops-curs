#!/usr/bin/env bash
set -euo pipefail

image="${1:?Укажи Docker-образ для smoke-теста}"
container_id="$(docker run --detach --network none --label simple-agent.smoke=true "$image")"
trap 'docker rm --force "$container_id" >/dev/null 2>&1 || true' EXIT

if ! docker exec -i "$container_id" python - <<'PY'
import json
import time
from urllib.error import URLError
from urllib.request import urlopen

deadline = time.monotonic() + 30
while True:
    try:
        with urlopen("http://127.0.0.1:8001/health", timeout=2) as response:
            if response.status != 200 or json.load(response) != {"status": "ok"}:
                raise SystemExit('Ожидались HTTP 200 и {"status":"ok"} от /health')
        break
    except (URLError, TimeoutError) as error:
        if time.monotonic() >= deadline:
            raise SystemExit(f"/health не ответил успешно за 30 секунд: {error}") from None
        time.sleep(1)

print('Smoke-тест пройден. GET /health вернул HTTP 200 и {"status":"ok"}.')
PY
then
    docker logs "$container_id" >&2 || true
    exit 1
fi
