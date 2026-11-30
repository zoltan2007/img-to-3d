#!/usr/bin/env bash
# 自我檢查（doctor）。用法見 doctor.py 最上面；常用：
#   bash doctor.sh pre      還沒安裝也能跑：這台缺什麼
#   bash doctor.sh          安裝好了沒（不到 1 分鐘）
#   bash doctor.sh gen      每個模型真的生成一次（要顯卡空著；網頁開著要加 --force）
#   bash doctor.sh bundle   打包紀錄（去掉權杖、金鑰、密碼）
#   bash doctor.sh gen --takeover   先停網頁、測完再啟動（start.ps1 -Doctor gen 用這個）
# 結果也寫進 <安裝位置>/img-to-3d/doctor.log。結束代碼 0，除非加 --strict。
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
WS=${IMG3D_WS:-$(dirname "$HERE")}
APP=$WS/img-to-3d
[ "$(cd "$APP" 2>/dev/null && pwd -P)" = "$HERE" ] || { echo "腳本要放在 <安裝位置>/img-to-3d/ 裡（現在在 $HERE，安裝位置 $WS）"; exit 1; }
export IMG3D_WS=$WS
# shellcheck disable=SC1091
. "$APP/envlib.sh"
img3d_rp_env
img3d_cuda_path || true      # 找不到 nvcc 由 E09 說明
img3d_app_env
# 網頁那套 venv 的 python 不要用（start.sh 會 activate）：系統的 python 才看得到映像本來的 torch
if [ -n "${VIRTUAL_ENV:-}" ]; then
  PATH=${PATH//"$VIRTUAL_ENV/bin:"/}
  unset VIRTUAL_ENV
fi
img3d_sys_py || true         # 有 torch 的那個 python（RunPod 映像的 python3 沒有）；都沒有由 E11 說明
PY=$IMG3D_SYS_PY
# --takeover（start.ps1 -Doctor load／gen／all 用）：先停網頁（佔著顯卡），檢查完再用 start.sh 啟動回來
takeover=0
args=()
for a in "$@"; do
  if [ "$a" = "--takeover" ]; then takeover=1; else args+=("$a"); fi
done
if [ "$takeover" = 1 ]; then
  pkill -f "$APP/app.py" 2>/dev/null || true
  pkill -f "$APP/worker_" 2>/dev/null || true
  sleep 1
  rc=0
  "$PY" "$APP/doctor.py" "${args[@]}" || rc=$?
  echo
  echo "（檢查完，重新啟動網頁）"
  bash "$APP/start.sh" || true
  exit $rc
fi
exec "$PY" "$APP/doctor.py" "${args[@]}"
