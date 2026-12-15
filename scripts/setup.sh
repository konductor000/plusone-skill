#!/bin/bash
# Установка Plus One: окружение распознавания речи в <папка скилла>/.venv и модель GigaAM v3 (около 0,9 ГБ).
# Запускать один раз после git clone; повторный запуск ничего не скачивает заново.
#   scripts/setup.sh            — поставить и проверить
#   PLUSONE_PYTHON=python3.12 scripts/setup.sh   — взять конкретный Python
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV="$ROOT/.venv"
GIGA="${PLUSONE_GIGAAM:-gigaam-v3-e2e-rnnt}"

say() { printf '\n== %s\n' "$1"; }

# 1. Python 3.10–3.13: под ними есть готовые колёса onnxruntime и sherpa-onnx.
PY="${PLUSONE_PYTHON:-}"
if [ -z "$PY" ]; then
  for c in python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 13) else 1)' 2>/dev/null; then PY="$c"; break; fi
  done
fi
if [ -z "$PY" ]; then
  PY=python3
  echo "Python 3.10–3.13 не найден, беру $(python3 -V 2>&1). Если пакеты не встанут — поставь Python 3.12 и запусти снова: PLUSONE_PYTHON=python3.12 $0"
fi

say "окружение: $VENV ($("$PY" -V 2>&1))"
if [ ! -x "$VENV/bin/python" ]; then "$PY" -m venv "$VENV"; fi
echo "ставлю пакеты: onnx-asr, onnxruntime, sherpa-onnx, fastapi, uvicorn, numpy (около 0,25 ГБ)"
"$VENV/bin/python" -m pip install --quiet --upgrade pip
"$VENV/bin/python" -m pip install --quiet "onnx-asr[cpu,hub]" onnxruntime fastapi uvicorn numpy "sherpa-onnx==2.0.3"
echo "пакеты на месте"

# 2. Модель распознавания: заранее, чтобы первая встреча не ждала загрузки.
say "модель распознавания $GIGA"
if HF_HUB_OFFLINE=1 "$VENV/bin/python" -c "import onnx_asr; onnx_asr.load_model('$GIGA', providers=['CPUExecutionProvider'])" >/dev/null 2>&1; then
  echo "уже скачана"
else
  echo "качаю, около 0,9 ГБ (кэш Hugging Face: ~/.cache/huggingface)"
  "$VENV/bin/python" -c "import onnx_asr; onnx_asr.load_model('$GIGA', providers=['CPUExecutionProvider'])"
  echo "скачана"
fi

# 3. Проверка.
say "проверка"
chmod +x "$ROOT/scripts/meet"
OK=1
"$ROOT/scripts/meet" doctor || OK=0

say "чтобы команды meet не спрашивали подтверждения посреди встречи"
echo "добавь в permissions.allow своего settings.json (~/.claude/settings.json или .claude/settings.json проекта):"
echo "  \"Bash($ROOT/scripts/meet:*)\""

if [ "$OK" = 1 ]; then
  say "готово. Открой агента в папке проекта и скажи: «давай начнём встречу»"
else
  say "не готово: строки «НЕТ» выше — что именно не так и что сделать"
  exit 1
fi
