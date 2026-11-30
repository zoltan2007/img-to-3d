#!/usr/bin/env bash
# 開機自動啟動網頁：RunPod 範本的 Container Start Command 會在背景跑這支（見使用手冊 docs/manual.md「開機自動啟動」），
# 同時照常執行映像本來的 /start.sh（SSH 等）。所以按 Start／從範本 Deploy 之後，不用再在電腦跑 start.ps1。
#
#   1. 等 5 秒（讓 /start.sh 先寫好 /etc/rp_environment），記下顯卡
#   2. 還沒安裝 → 用 Telegram 說「請在電腦跑 start.ps1」，結束
#   3. RTX 50 系列（compute capability 12 以上）→ torch 2.6 不支援，通知後結束
#   4. 映像跟安裝時不一樣（python／torch 版本）→ 通知後結束，不啟動半壞的網頁
#   5. 補回停機時被清掉的系統套件（libopengl0，pymeshlab 要用）
#   6. bash start.sh（網頁啟動後 app.py 會用 Telegram 傳網址）
#
# 每一步失敗都不會讓這支結束代碼非 0。輸出在 <安裝位置>/img-to-3d/boot.log。
# 測試：IMG3D_WS=<假的 /workspace> IMG3D_BOOT_DRY=1（只印出要做什麼）、IMG3D_GPU_CAP=8.9、IMG3D_TG_FAKE_DIR=...
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
WS=${IMG3D_WS:-$(dirname "$HERE")}     # 安裝位置：預設是這個資料夾的上一層（RunPod 上就是 /workspace）
APP=$WS/img-to-3d
VENV=$WS/img3d-venv
TG=$APP/telegram.json
DRY=${IMG3D_BOOT_DRY:-0}
export IMG3D_WS=$WS

log() { echo "$(date '+%F %T') [boot] $*"; }

# shellcheck disable=SC1091
if ! . "$HERE/envlib.sh"; then log "找不到 envlib.sh，照舊啟動"; fi

note() {   # 有 Telegram 設定才傳；傳不出去不影響開機
  log "通知：$1"
  if [ "$DRY" = 1 ] && [ -z "${IMG3D_TG_FAKE_DIR:-}" ]; then return 0; fi
  if [ -f "$TG" ] || [ -n "${IMG3D_TG_TOKEN:-}" ] || [ -n "${IMG3D_TG_FAKE_DIR:-}" ]; then
    python3 "$HERE/notify.py" --file "$TG" --text "$1" || log "Telegram 傳不出去"
  fi
}

main() {
  if [ "$DRY" != 1 ]; then sleep "${IMG3D_BOOT_WAIT:-5}"; fi
  log "開機：$(hostname 2>/dev/null)；工作資料夾 $WS"
  if [ ! -d "$WS" ]; then log "決定：沒有 $WS（硬碟沒掛上？）→ 不啟動"; return 0; fi
  local gpu cap
  gpu=$(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader 2>/dev/null | head -1)
  cap=$(img3d_gpu_cap 2>/dev/null)
  log "顯卡：${gpu:-（讀不到）}；compute capability ${cap:-?}"

  if [ ! -f "$VENV/.installed-v1" ]; then
    log "決定：還沒安裝 → 不啟動"
    note "這台還沒安裝圖片轉 3D，請在電腦跑 start.ps1（第一次約 30–60 分鐘）。"
    return 0
  fi

  if [ -n "$cap" ] && img3d_is_blackwell "$cap"; then
    log "決定：顯卡太新（$cap）→ 不啟動"
    note "這張顯卡（RTX 50 系列）這套環境不支援，請換 4090／A5000／L4／3090 再開。網頁沒有啟動。"
    return 0
  fi

  if [ -f "$APP/env-fingerprint.txt" ]; then
    local want have
    want=$(tr -d '\r' < "$APP/env-fingerprint.txt")
    have=$(img3d_fingerprint)
    if [ "$want" != "$have" ]; then
      log "決定：映像不一樣 → 不啟動（安裝時：$(echo "$want" | tr '\n' ' ')；現在：$(echo "$have" | tr '\n' ' ')）"
      note "映像跟安裝時不一樣，請用 img-to-3d 範本重開（安裝時：$(echo "$want" | tr '\n' ' ')；現在：$(echo "$have" | tr '\n' ' ')）。網頁沒有啟動。"
      return 0
    fi
  else
    log "沒有 env-fingerprint.txt（舊的安裝），略過映像檢查"
  fi

  if ldconfig -p 2>/dev/null | grep -q 'libOpenGL.so.0'; then
    log "libOpenGL 已經有了"
  elif [ "$DRY" = 1 ]; then
    log "決定：補裝 libopengl0（$(ls "$WS"/cache/debs/*.deb 2>/dev/null | wc -l) 個快取 .deb）"
  else
    local debs=("$WS"/cache/debs/*.deb)
    if [ -e "${debs[0]}" ]; then
      dpkg -i "${debs[@]}" >/dev/null 2>&1 || log "用快取的 .deb 補裝失敗"
    fi
    if ! ldconfig -p | grep -q 'libOpenGL.so.0'; then
      { apt-get update -qq && apt-get install -y -qq libopengl0; } >/dev/null 2>&1 \
        || log "libopengl0 裝不起來：面數簡化可能失敗"
    fi
  fi

  if [ "$DRY" = 1 ]; then
    log "決定：啟動 start.sh"
    return 0
  fi
  log "啟動網頁"
  if ! bash "$APP/start.sh"; then
    log "start.sh 失敗（看上面的訊息和 app.log）"
    note "網頁啟動失敗。用 SSH 連進去看 $APP/app.log，或在電腦重跑 start.ps1。"
  fi
}

main "$@" || true
exit 0
