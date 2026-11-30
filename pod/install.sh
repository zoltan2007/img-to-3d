#!/usr/bin/env bash
# 安裝＋自我測試＋啟動（start.ps1 呼叫這支）。輸出都寫進 setup.log；SSH 斷線不會中斷安裝；
# 重跑會接回正在跑的那一次（接著看輸出，結束代碼一樣）。
#   install.sh            開始或接上，跟著輸出到結束；結束代碼 = 安裝的結束代碼
#   install.sh --inner    真正做事的那一個（背景、脫離終端機；不要自己跑）
# 第一次安裝成功後會跑一次 doctor.sh all（真的用顯卡把每個模型載入、生成一次，約 10 分鐘），
# 有問題照樣往下啟動網頁。IMG3D_SKIP_SELFTEST=1 跳過；做過一次（.selftest-done）之後就不再自動跑。
# 這支壞掉的話，舊的做法照樣能用：bash <安裝位置>/img-to-3d/setup.sh && bash <安裝位置>/img-to-3d/start.sh
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
WS=${IMG3D_WS:-$(dirname "$HERE")}
APP=$WS/img-to-3d
[ "$(cd "$APP" 2>/dev/null && pwd -P)" = "$HERE" ] || { echo "腳本要放在 <安裝位置>/img-to-3d/ 裡（現在在 $HERE，安裝位置 $WS）"; exit 1; }
export IMG3D_WS=$WS
LOG=$HERE/setup.log
LOCK=$HERE/.install.lock
PIDF=$HERE/.install.pid
RCF=$HERE/.install.rc

if [ "${1:-}" = "--inner" ]; then
  # 外面那一個拿到鎖之後把 fd 8 傳給我（同一把鎖）；直接執行的話自己拿
  if ! { true >&8; } 2>/dev/null; then exec 8>"$LOCK"; fi
  flock -n 8 || exit 0
  echo $$ > "$PIDF"
  rm -f "$RCF"
  echo
  echo "===== $(date '+%F %T') 安裝開始 ====="
  rc=0
  # 8>&-：子程式（特別是背景跑的網頁）不能留著這把鎖，不然之後的安裝都以為「還在跑」
  bash "$HERE/setup.sh" 8>&- || rc=$?
  if [ $rc -eq 0 ] && [ ! -f "$HERE/.selftest-done" ] && [ "${IMG3D_SKIP_SELFTEST:-0}" != 1 ]; then
    echo
    echo "===== 第一次安裝：用顯卡把每個模型真的跑一次（約 10 分鐘；結果在作品庫，標題「自我測試」） ====="
    # 舊的網頁還開著的話先停掉（它佔著顯卡；等一下 start.sh 會重新啟動）
    pkill -f "$HERE/app.py" 2>/dev/null || true
    pkill -f "$HERE/worker_" 2>/dev/null || true
    sleep 1
    bash "$HERE/doctor.sh" all 8>&- || true
  fi
  if [ $rc -eq 0 ]; then bash "$HERE/start.sh" 8>&- || rc=$?; fi
  echo "===== $(date '+%F %T') 結束（代碼 $rc）====="
  echo $rc > "$RCF"
  exit $rc
fi

exec 8>"$LOCK"
if flock -n 8; then
  off=$(stat -c %s "$LOG" 2>/dev/null || echo 0)
  rm -f "$RCF" "$PIDF"
  # setsid＋nohup：SSH 斷線（SIGHUP）不會打斷；fd 8（鎖）交給它，這邊關掉自己那一份
  setsid nohup bash "$HERE/install.sh" --inner >> "$LOG" 2>&1 < /dev/null &
  exec 8>&-
  for _ in $(seq 1 50); do [ -s "$PIDF" ] && break; sleep 0.1; done
else
  exec 8>&-
  echo "已經有一個安裝在跑，接上它的輸出…"
  off=$(( $(stat -c %s "$LOG" 2>/dev/null || echo 0) - 4000 ))
  [ "$off" -lt 0 ] && off=0
fi
pid=$(cat "$PIDF" 2>/dev/null || echo "")
if [ -n "$pid" ]; then
  tail -c +$((off + 1)) -f "$LOG" --pid="$pid"
else
  tail -c +$((off + 1)) "$LOG"
fi
[ -f "$RCF" ] && exit "$(cat "$RCF")"
exit 1
