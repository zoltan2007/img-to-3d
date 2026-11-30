# shellcheck shell=bash
# boot.sh、start.sh、setup.sh 共用的小函式（用 source 載入，不要直接執行）。

# 讀 KEY=VALUE 檔（settings.env），只設定「環境裡還沒有」的變數：
# 有人在指令前面明講（IMG3D_IDLE_MINUTES=60 bash start.sh）就以那個為準。
# 只吃 KEY=VALUE 這種行，不會執行檔案內容。
img3d_load_env() {
  local f=$1 line k v
  [ -f "$f" ] || return 0
  while IFS= read -r line || [ -n "$line" ]; do
    line=${line%$'\r'}
    case "$line" in ''|'#'*) continue ;; esac
    k=${line%%=*}
    v=${line#*=}
    [[ "$k" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
    v=${v#\"}; v=${v%\"}; v=${v#\'}; v=${v%\'}
    if [ -z "${!k+x}" ]; then export "$k=$v"; fi
  done < "$f"
}

# 映像裡「有 torch 的那個 python」，結果放在 IMG3D_SYS_PY（已經設了就不動）。
# RunPod 的 pytorch 映像（1.6.0-cu1281-torch260-ubuntu2204，2026-11-30 實機看到的）：python3 是 3.10、沒有 torch；
# torch 裝在 3.12，要用 python 或 python3.12 才看得到。所以不能寫死 python3。
# 要在 activate 任何 venv 之前呼叫（不然會挑到 venv 裡的 python）。都沒有 torch 就用 python3，回傳 1。
img3d_sys_py() {
  [ -z "${IMG3D_SYS_PY:-}" ] || return 0
  local c p
  for c in python python3 python3.12 python3.11 python3.10 python3.13; do
    p=$(command -v "$c" 2>/dev/null) || continue
    if "$p" -c 'import torch' >/dev/null 2>&1; then export IMG3D_SYS_PY=$p; return 0; fi
  done
  export IMG3D_SYS_PY=python3
  return 1
}

# 這套安裝靠的是映像裡的 python 和 torch：換了映像，兩套 venv 都不能用。
# setup.sh 把結果存進 env-fingerprint.txt，boot.sh 開機時再算一次比對。
img3d_fingerprint() {
  img3d_sys_py || true
  local py=$IMG3D_SYS_PY
  echo "python $("$py" -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])' 2>/dev/null || echo none)"
  echo "torch $("$py" -c 'import torch; print(torch.__version__)' 2>/dev/null || echo none)"
}

# 這張顯卡的 compute capability（例如 8.9）。測試用 IMG3D_GPU_CAP 指定。
img3d_gpu_cap() {
  if [ -n "${IMG3D_GPU_CAP:-}" ]; then echo "$IMG3D_GPU_CAP"; return 0; fi
  nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' '
}

# img3d_arch_ok <.build-arch 檔> <cap>：檔案裡的清單（8.6;8.9）有沒有這張卡。
img3d_arch_ok() {
  local f=$1 cap=$2 list
  [ -n "$cap" ] || return 0          # 不知道是哪張卡就不擋
  [ -f "$f" ] || return 1
  list=$(tr -d ' \r\n' < "$f")
  case ";$list;" in *";$cap;"*) return 0 ;; esac
  return 1
}

# img3d_is_blackwell <cap>：RTX 50 系列（12.x）以上，torch 2.6 用不了
img3d_is_blackwell() {
  local major=${1%%.*}
  [[ "$major" =~ ^[0-9]+$ ]] && [ "$major" -ge 12 ]
}

# ───────────────────────── 第四輪：環境變數、CUDA、平台 ─────────────────────────

# RunPod 把容器的環境變數寫在 /etc/rp_environment（一行一個 export KEY="VALUE"），只有互動式 shell 會自動讀；
# start.ps1 用 SSH 下指令（非互動）時沒有，所以 nvcc、RUNPOD_POD_ID 都找不到。
# 這裡只「讀」不「執行」（值裡有 $(...) 也不會跑），只拿白名單裡的變數；
# PATH 是把缺的目錄接在後面（不蓋掉 venv）；其他變數環境裡已經有就不動。
img3d_rp_env() {
  local f=${1:-/etc/rp_environment} line k v d
  local -a dirs
  [ -f "$f" ] || return 0
  while IFS= read -r line || [ -n "$line" ]; do
    line=${line%$'\r'}
    case "$line" in 'export '*) line=${line#export } ;; *) continue ;; esac
    k=${line%%=*}
    v=${line#*=}
    [[ "$k" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
    v=${v#\"}; v=${v%\"}
    case "$k" in
      PATH)
        IFS=: read -r -a dirs <<< "$v"
        for d in "${dirs[@]}"; do
          [ -n "$d" ] || continue
          case ":$PATH:" in *":$d:"*) ;; *) PATH="$PATH:$d" ;; esac
        done
        export PATH ;;
      RUNPOD_*|IMG3D_*|CUDA_*|NVIDIA_*|LD_LIBRARY_PATH)
        if [ -z "${!k+x}" ]; then export "$k=$v"; fi ;;
    esac
  done < "$f"
}

# nvcc 不在 PATH 就試常見位置（CUDA_HOME、/usr/local/cuda、/usr/local/cuda-12.*）。找到回傳 0。
img3d_cuda_path() {
  command -v nvcc >/dev/null 2>&1 && return 0
  local d
  for d in "${CUDA_HOME:-}" /usr/local/cuda /usr/local/cuda-12.*; do
    if [ -n "$d" ] && [ -x "$d/bin/nvcc" ]; then
      export PATH="$PATH:$d/bin"
      export CUDA_HOME="${CUDA_HOME:-$d}"
      return 0
    fi
  done
  return 1
}

# 安裝、啟動、自我檢查都用同一套環境（不管是 SSH 進來還是範本開機啟動）。要先設好 WS。
img3d_app_env() {
  export HF_HOME="$WS/hf-cache"                 # 權重放在 /workspace，停機不會消失
  export HF_HUB_ENABLE_HF_TRANSFER=0            # 安裝和執行都用內建的下載方式（慢一點但少一個變數）
  export TRITON_CACHE_DIR="$WS/cache/triton"
  export PYTHONUNBUFFERED=1
  unset PIP_CACHE_DIR                           # 不要把 pip 快取堆在雲端硬碟上
  if [ -s "$WS/img-to-3d/hf_token.txt" ]; then
    HF_TOKEN="$(tr -d '\r\n ' < "$WS/img-to-3d/hf_token.txt")"
    export HF_TOKEN
  fi
}

# 這台是 RunPod 還是一般 Linux 主機（先跑 img3d_rp_env）。IMG3D_PLATFORM 可以強制指定。
# Python 那邊是 platform_info.detect()，規則一樣。
img3d_platform() {
  if [ -n "${IMG3D_PLATFORM:-}" ]; then echo "$IMG3D_PLATFORM"; return 0; fi
  if [ -n "${RUNPOD_POD_ID:-}" ]; then echo runpod; return 0; fi
  # 容器 1 號程序的環境變數（root 讀得到；讀不到就算了）
  if { tr '\0' '\n' < "${IMG3D_PROC1_ENVIRON:-/proc/1/environ}"; } 2>/dev/null | grep -q '^RUNPOD_POD_ID=.'; then
    echo runpod
  else
    echo generic
  fi
}
