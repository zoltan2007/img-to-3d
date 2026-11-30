#!/usr/bin/env bash
# 啟動網頁介面（背景執行），印出網址和密碼。重複執行會先停掉舊的。
# 模型都是第一次用才載入，所以網頁幾秒就好。
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
WS=${IMG3D_WS:-$(dirname "$HERE")}     # 安裝位置：預設是這個資料夾的上一層（RunPod 上就是 /workspace）
APP=$WS/img-to-3d
[ "$(cd "$APP" 2>/dev/null && pwd -P)" = "$HERE" ] || { echo "腳本要放在 <安裝位置>/img-to-3d/ 裡（現在在 $HERE，安裝位置 $WS）"; exit 1; }
export IMG3D_WS=$WS
VENV=$WS/img3d-venv
PORT=7860
PWFILE=$APP/password.txt
LOG=$APP/app.log

# shellcheck disable=SC1091
. "$APP/envlib.sh"
# SSH 連進來時沒有 RunPod 的環境變數（RUNPOD_POD_ID、RUNPOD_API_KEY），從 /etc/rp_environment 補
# （只讀白名單、不執行；app.py 也會再去讀 /proc/1/environ，閒置自動停機要用）
img3d_rp_env
img3d_app_env
# settings.env：start.ps1 -IdleMinutes 有明講時才寫。開機自動啟動（boot.sh）沒有電腦也會沿用上次的設定。
# 指令前面明講的（IMG3D_IDLE_MINUTES=60 bash start.sh）優先。
img3d_load_env "$APP/settings.env"
# 閒置幾分鐘自動 Stop（0 = 不要自動停機）
export IMG3D_IDLE_MINUTES="${IMG3D_IDLE_MINUTES:-30}"
for f in runpod_key.txt telegram.json hf_token.txt; do
  if [ -f "$APP/$f" ]; then chmod 600 "$APP/$f"; fi
done

[ -f "$VENV/.installed-v1" ] || { echo "還沒安裝，先跑 setup.sh"; exit 1; }

# 網址是公開的，一定要設密碼（第一次自動產生，存在雲端主機上）
if [ ! -s "$PWFILE" ]; then
  python3 -c "import secrets; print(secrets.token_urlsafe(9))" > "$PWFILE"
  chmod 600 "$PWFILE"
fi

pkill -f "$APP/app.py" 2>/dev/null || true
pkill -f "$APP/worker_" 2>/dev/null || true
sleep 1

# FlexGEMM（TRELLIS.2）把調校結果存在 ~/.flex_gemm；放到 /workspace，停機後不用重新調校
mkdir -p "$WS/cache/flex_gemm"
if [ ! -e "$HOME/.flex_gemm" ]; then ln -s "$WS/cache/flex_gemm" "$HOME/.flex_gemm"; fi

# shellcheck disable=SC1091
source "$VENV/bin/activate"
IMG3D_WS="$WS" IMG3D_PASSWORD="$(cat "$PWFILE")" setsid nohup python "$APP/app.py" --port "$PORT" > "$LOG" 2>&1 < /dev/null &

echo "啟動網頁中…"
for _ in $(seq 1 60); do
  if curl -s -o /dev/null "http://127.0.0.1:$PORT/"; then break; fi
  if ! pgrep -f "$APP/app.py" >/dev/null; then
    echo "啟動失敗，最後的紀錄："; tail -n 40 "$LOG"; exit 1
  fi
  sleep 2
done
curl -s -o /dev/null "http://127.0.0.1:$PORT/" || { echo "等太久還沒好，看紀錄：tail -f $LOG"; exit 1; }

echo
echo "================================================"
if [ -n "${RUNPOD_POD_ID:-}" ]; then
  echo " 網址：https://${RUNPOD_POD_ID}-${PORT}.proxy.runpod.net"
elif [ "$(img3d_platform)" = runpod ]; then
  echo " 網址：RunPod 網站 → 這台 Pod → Connect → HTTP ${PORT}"
else
  echo " 網址：${IMG3D_PUBLIC_URL:-http://127.0.0.1:${PORT}（只聽本機；給區網用要設 IMG3D_HOST）}"
fi
echo " 帳號：duck"
echo " 密碼：$(cat "$PWFILE")"
grep -m1 "單張模型" "$LOG" | sed 's/^[0-9:]* / 模型：/' || true
grep -m1 "閒置自動停機" "$LOG" | sed 's/^[0-9:]* / /' || true
grep -m1 "Telegram" "$LOG" | sed 's/^[0-9:]* / /' || true
echo "================================================"
echo "模型第一次用才會載入（每個約 1–2 分鐘），之後換來換去只要幾秒。"
