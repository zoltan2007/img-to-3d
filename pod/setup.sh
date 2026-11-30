#!/usr/bin/env bash
# 在 RunPod 上安裝圖片轉 3D。可以重複執行：裝過的會跳過。
# 全部裝在 /workspace（停機不會消失，Terminate 才會刪掉），第二次開機只要幾秒。
#
# 必裝（失敗就停）：TripoSG、Hunyuan3D-2mv（主環境 /workspace/img3d-venv）
# 選裝（失敗只提醒，其他照常）：
#   Hunyuan3D-2.1   主環境，多 timm／accelerate
#   第二套環境      /workspace/img3d-venv2（transformers 4.57、diffusers 0.36）
#   文字轉 3D       Z-Image-Turbo 權重（約 33GB）
#   TRELLIS.2       要 Hugging Face 權杖＋DINOv3 授權；沒有就跳過。要編譯 4 個 CUDA 擴充＋flash-attn
#   列印前修補      pymeshfix、manifold3d（主環境；沒有就少幾個修補步驟）
#   BiRefNet        比較好的去背（MIT）；沒有就用 RMBG-1.4
#   Real-ESRGAN     主體太小時放大（BSD-3，用 spandrel 載入）；沒有就不放大
#   libigl          最後手段修補的「繞數」重建（MPL-2.0）；沒有就用舊的體素做法
#   二次精修        「超細」：UltraShape 1.0（Tencent Hunyuan 3D 2.1 Community License）＋cubvh（MIT，要編譯）＋約 9GB 權重；
#                   第二套環境，要 24GB 顯示記憶體的卡
#
# 編譯的部分（diso、TRELLIS.2 的擴充）同時編給 8.6（A5000／3090／A6000）和 8.9（4090／L4／L40S），
# 用網路硬碟換到另一種顯卡也能用；清單存在 <venv>/.build-arch，app.py 開機時會比對。
# 網頁只會顯示裝好的模型（看下面的完成標記檔）。
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
WS=${IMG3D_WS:-$(dirname "$HERE")}     # 安裝位置：預設是這個資料夾的上一層（RunPod 上就是 /workspace）
APP=$WS/img-to-3d
[ "$(cd "$APP" 2>/dev/null && pwd -P)" = "$HERE" ] || { echo "腳本要放在 <安裝位置>/img-to-3d/ 裡（現在在 $HERE，安裝位置 $WS）"; exit 1; }
export IMG3D_WS=$WS
TRIPOSG=$WS/TripoSG
TRIPOSG_COMMIT=fc5c40990181e2a756c4e0b1c2f4d6b5202faf8c     # 2025-04-18 版，換版本前先測過
HUNYUAN=$WS/Hunyuan3D-2
HUNYUAN_COMMIT=f8db63096c8282cb27354314d896feba5ba6ff8a     # 2025-10-28 版（多張圖片模式用）
HUNYUAN21=$WS/Hunyuan3D-2.1
HUNYUAN21_COMMIT=82920d643c0dc2f7bfd7255f45f62d386edfe60c   # 2025-10-17 版
TRELLIS2=$WS/TRELLIS.2
TRELLIS2_COMMIT=75fbf0183001ed9876c8dbb35de6b68552ee08bd    # 2026-06-05 版
EXT=$WS/ext
CUMESH_COMMIT=12289e1062f0603f2f0d0771b02e1395d247f26f      # TRELLIS.2 官方裝最新版；這裡固定
FLEXGEMM_COMMIT=6dd94a859c26ee8246888502eada3dd8ad85532e
NVDIFFRAST_TAG=v0.4.0
ULTRASHAPE=$WS/UltraShape-1.0
ULTRASHAPE_COMMIT=5e8dcef05df101ab00ab6cd5fdd0ed0c74fbca66   # 2026-01-06 版（實驗 R1 用的就是這版）
CUBVH_COMMIT=de1badf89b54975d407c42a02a47d41fa149e486       # 2026-08-27 版（UltraShape 解碼用的稀疏 marching cubes）
ULTRASHAPE_CKPT_BYTES=7366231254                            # ultrashape_v1.pt 的大小（實驗 R1 下載到的）
ESRGAN_X4_URL=https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
ESRGAN_X4_SHA=4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1
ESRGAN_X2_URL=https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth
ESRGAN_X2_SHA=49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb
FLASH_ATTN_VER=2.7.4.post1
VENV=$WS/img3d-venv
VENV2=$WS/img3d-venv2
WEIGHTS=$WS/weights
STAMP=$VENV/.installed-v1
DINOV3_DEFAULT=facebook/dinov3-vitl16-pretrain-lvd1689m
IGL_VER=2.6.3
# shellcheck disable=SC1091
. "$APP/envlib.sh"
# SSH 下指令（非互動）時沒有映像的 PATH（nvcc 在 /usr/local/cuda/bin）和 RunPod 變數：從 /etc/rp_environment 補
img3d_rp_env
img3d_app_env      # HF_HOME、HF_TOKEN、下載方式：跟 start.sh 一樣
if [ "$(img3d_platform)" != runpod ] && [ "${IMG3D_ALLOW_GENERIC:-0}" != 1 ]; then
  echo "這台不是 RunPod：安裝腳本還沒支援一般主機（見 docs/spec-round4.md §9）。可以先跑 doctor.sh pre 看這台缺什麼"
  exit 1
fi

say() { echo; echo "=== $* ==="; }
warn() { echo; echo "!!! $*"; }
gb_free() { df -BG --output=avail "$WS" | tail -1 | tr -dc '0-9'; }
need_gb() {   # need_gb <GB> <說明>：硬碟不夠就失敗（只影響這個選裝項目）
  local f
  f=$(gb_free)
  if [ "$f" -lt "$1" ]; then
    warn "雲端硬碟只剩 ${f}GB，$2 需要約 $1GB。到 RunPod 把 Volume 加大（建議 120GB）後重跑 start.ps1。"
    return 1
  fi
}

# diso 真的在顯卡上算出一個球（只 import 成功不夠：沒有 CUDA 的版本也 import 得到）。跟 doctor 的 I03 是同一段
diso_check() {
  python "$APP/doctor.py" probe diso
}

# 主環境裡「我們自己的程式」用到的套件：固定在 tests/test_fake.py 通過時的版本（這份清單就是從那個環境抄的）。
# 映像是 Python 3.12、測試是 3.13：某個版本沒有 3.12 的 wheel 時，不固定再裝一次（只提醒，不中斷）
write_pins() {
  cat > "$APP/pins-a.txt" <<'PINS'
numpy==1.26.4
trimesh==5.2.1
scipy==1.17.1
scikit-image==0.26.0
pymeshlab==2025.7.post1
pillow==11.3.0
opencv-python-headless==4.11.0.86
gradio_client==1.14.0
pydantic==2.12.3
fastapi==0.163.1
starlette==0.52.1
uvicorn==0.54.0
huggingface_hub==0.36.2
einops==0.8.2
omegaconf==2.4.0
jaxtyping==0.3.11
typeguard==4.6.0
PINS
  grep -E '^(trimesh|pillow|opencv-python-headless|numpy|scipy|scikit-image|pymeshlab|einops|omegaconf)==' \
    "$APP/pins-a.txt" > "$APP/pins-b.txt"
  # 二次精修（第二套環境）多裝的：實驗 R1 裝起來能跑的版本。pytorch-lightning 只是 UltraShape 的 import 要它
  cat >> "$APP/pins-b.txt" <<'PINSB'
timm==1.0.15
pytorch-lightning==1.9.5
torchmetrics==1.9.0
lightning-utilities==0.15.3
imageio==2.38.2
tifffile==2026.3.3
networkx==3.7
lazy-loader==0.6
PINSB
}
# pip_a <pip 參數…>：主環境（已 activate）。先用固定版本，不行再不固定
pip_a() {
  if pip install -q -c "$APP/constraints.txt" -c "$APP/pins-a.txt" "$@"; then return 0; fi
  warn "固定版本裝不起來，改裝最新版；把這段訊息存起來回報（$*）"
  pip install -q -c "$APP/constraints.txt" "$@"
}
# pip_b <pip 參數…>：第二套環境
pip_b() {
  if "$PIP2" install -q -c "$APP/constraints2.txt" -c "$APP/pins-b.txt" "$@"; then return 0; fi
  warn "固定版本裝不起來，改裝最新版；把這段訊息存起來回報（$*）"
  "$PIP2" install -q -c "$APP/constraints2.txt" "$@"
}

# 選裝項目：在子 shell 裡跑，失敗只記錄。回傳 10 = 刻意跳過（例如沒有權杖）。
RESULTS=()
optional() {
  local name=$1 fn=$2 rc
  say "$name"
  set +e
  ( set -e; "$fn" )
  rc=$?
  set -e
  case $rc in
    0) RESULTS+=("  ✔ $name") ;;
    10) RESULTS+=("  – $name：跳過") ;;
    *) RESULTS+=("  ✘ $name：沒裝好（代碼 $rc），其他功能照常")
       warn "$name 沒有完成（代碼 $rc）。其他模型不受影響；把上面的訊息貼給 Claude。" ;;
  esac
}

img3d_cuda_path || true      # 找不到的話下面的 doctor（E09）會說明
img3d_sys_py || true         # 有 torch 的那個 python（映像的 python3 不一定是）；都沒有的話 doctor（E11）會說明
SYS_PY=$IMG3D_SYS_PY
# 先檢查這台機器（還沒下載任何東西）：會擋住安裝的問題（沒顯卡、顯卡太新、沒有 nvcc、torch 不對、缺編譯器）就停在這裡，
# 印出來的每一行就是原因和下一步
say "檢查這台機器"
"$SYS_PY" "$APP/doctor.py" pre --strict --only-blocking || { echo "上面有 ✘ 的項目要先解決（整段貼回來）"; exit 1; }
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader
nvcc --version | tail -1
"$SYS_PY" --version
"$SYS_PY" -c "import torch, torchvision; print('torch', torch.__version__, 'torchvision', torchvision.__version__, 'CUDA', torch.version.cuda)"
free -g | head -2
df -h "$WS" | tail -1

# pymeshlab 的網格濾鏡（簡化、重建）要 libOpenGL.so.0；有些映像沒有。裝不起來只提醒（假模式以外會影響簡化）
# 系統套件裝在容器硬碟，停機就沒了：把 .deb 存一份在 /workspace/cache/debs，開機時 boot.sh 從這裡補裝
DEBS=$WS/cache/debs
mkdir -p "$DEBS"
if ! ldconfig -p | grep -q 'libOpenGL.so.0'; then
  echo "補裝 libopengl0（pymeshlab 要用）"
  { apt-get update -qq && apt-get install -y -qq libopengl0; } || warn "libopengl0 裝不起來：面數簡化可能失敗，把這段訊息存起來回報"
fi
if ! ls "$DEBS"/libopengl0_*.deb >/dev/null 2>&1; then
  (cd "$DEBS" && { apt-get download -qq libopengl0 2>/dev/null || { apt-get update -qq && apt-get download -qq libopengl0; }; }) \
    || warn "libopengl0 的 .deb 存不下來：開機自動啟動時改用 apt-get 安裝"
fi

# HF_HOME、HF_TOKEN 由 img3d_app_env 設好（自動下載的權重也放 /workspace，停機不會消失）
if [ -s "$APP/hf_token.txt" ]; then
  chmod 600 "$APP/hf_token.txt"
  echo "Hugging Face 權杖：有（$APP/hf_token.txt）"
else
  echo "Hugging Face 權杖：沒有（TRELLIS.2 會跳過）"
fi
CC_CAP=$(img3d_gpu_cap || true)
# 顯卡太新（RTX 50 系列）已經由上面的 doctor（E07）擋下來了
# 同時編給兩種常見的 24GB 顯卡（網路硬碟換卡也能用）；這台不是這兩種就再加上它（torch 2.6 不認得的 12.x 不加）
ARCH_LIST="8.6;8.9"
case ";$ARCH_LIST;" in *";$CC_CAP;"*) ;; *) if [ -n "$CC_CAP" ] && ! img3d_is_blackwell "$CC_CAP"; then ARCH_LIST="$ARCH_LIST;$CC_CAP"; fi ;; esac
export TORCH_CUDA_ARCH_LIST="$ARCH_LIST"
echo "編譯目標（TORCH_CUDA_ARCH_LIST）：$TORCH_CUDA_ARCH_LIST"

# ───────────────────────── 必裝：TripoSG ＋ Hunyuan3D-2mv ─────────────────────────

write_pins

# 1) 原始碼（固定版本）
if [ ! -d "$TRIPOSG/.git" ]; then
  say "下載 TripoSG 原始碼"
  git clone -q https://github.com/VAST-AI-Research/TripoSG.git "$TRIPOSG"
fi
git -C "$TRIPOSG" checkout -q "$TRIPOSG_COMMIT"
if [ ! -d "$HUNYUAN/.git" ]; then
  say "下載 Hunyuan3D-2 原始碼（多張圖片模式）"
  git clone -q https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git "$HUNYUAN"
fi
git -C "$HUNYUAN" checkout -q "$HUNYUAN_COMMIT"

# 2) Python 套件（venv 放 /workspace；沿用映像內建的 torch，不重裝）
if [ ! -f "$STAMP" ]; then
  say "安裝 Python 套件（第一次約 5–10 分鐘，大部分時間在編譯 diso）"
  "$SYS_PY" -m venv --system-site-packages "$VENV"
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
  # 只升級 pip：setuptools／wheel 用映像附的版本（82 版拿掉了 pkg_resources，底下要編譯 6 個擴充）
  python -m pip install -q --upgrade pip
  # 鎖住映像內建的 torch，避免被其他套件升級成不相容的版本；setuptools、wheel 也鎖在映像的版本
  python - > "$APP/constraints.txt" <<'PY'
import torch, torchvision
print(f"torch=={torch.__version__}")
print(f"torchvision=={torchvision.__version__}")
try:
    import setuptools
    v = setuptools.__version__
    print(f"setuptools=={v}" if int(v.split(".")[0]) < 82 else "setuptools<82")
except ImportError:
    print("setuptools<82")
try:
    import wheel
    print(f"wheel=={wheel.__version__}")
except ImportError:
    pass
PY
  cat "$APP/constraints.txt"
  # ninja：torch 編譯擴充用它才會平行編譯（沒有就退回很慢的單執行緒）
  pip_a setuptools wheel ninja
  # 版本鎖在 TripoSG 發布同時期（2025-04），新版 diffusers 可能改掉它用到的內部模組
  pip_a \
    "numpy<2" "diffusers==0.33.1" "transformers==4.51.3" "peft==0.15.2" \
    "huggingface_hub<1.0" einops opencv-python-headless trimesh omegaconf \
    scikit-image scipy jaxtyping typeguard pymeshlab "gradio==5.50.0"
  # diso 只有原始碼，要用這台的顯卡架構編譯
  # FORCE_CUDA=1：偵測不到 CUDA 時 diso 會默默編成「只有 CPU」的版本，TripoSG 一用就壞
  FORCE_CUDA=1 pip_a --no-build-isolation "diso==0.1.4"
  python -c "import diffusers, gradio, pymeshlab; print('套件 OK')"
  diso_check
  echo "$TORCH_CUDA_ARCH_LIST" > "$VENV/.build-arch"
  touch "$STAMP"
else
  echo "Python 套件已安裝（$VENV）"
fi
# diso 是替某幾種顯卡編譯的：這張卡不在清單裡（例如網路硬碟換到另一種卡）就重新編譯一次
if ! img3d_arch_ok "$VENV/.build-arch" "$CC_CAP"; then
  say "diso 重新編譯（這張卡 $CC_CAP 不在 $(cat "$VENV/.build-arch" 2>/dev/null || echo 舊的安裝) 裡）"
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
  FORCE_CUDA=1 pip_a --no-build-isolation --force-reinstall --no-deps "diso==0.1.4"
  diso_check
  echo "$TORCH_CUDA_ARCH_LIST" > "$VENV/.build-arch"
fi
# 多張圖片模式多用到的套件（舊安裝也會補上）
# shellcheck disable=SC1091
source "$VENV/bin/activate"
if [ ! -f "$VENV/.installed-hy" ]; then
  pip_a pyyaml safetensors
  touch "$VENV/.installed-hy"
fi

# 3) 模型權重（TripoSG 約 6GB ＋ 去背模型 ＋ Hunyuan3D-2mv 約 5GB）
if [ ! -f "$WEIGHTS/.done" ]; then
  say "下載模型權重"
  python - <<PY
from huggingface_hub import snapshot_download
snapshot_download(repo_id="VAST-AI/TripoSG", local_dir="$WEIGHTS/TripoSG")
snapshot_download(repo_id="briaai/RMBG-1.4", local_dir="$WEIGHTS/RMBG-1.4")
print("權重 OK")
PY
  touch "$WEIGHTS/.done"
else
  echo "模型權重已下載（$WEIGHTS）"
fi
if [ ! -f "$WEIGHTS/.done-hy" ]; then
  say "下載 Hunyuan3D-2mv 權重（多張圖片模式）"
  python - <<PY
from huggingface_hub import snapshot_download
snapshot_download(repo_id="tencent/Hunyuan3D-2mv", allow_patterns=["hunyuan3d-dit-v2-mv/*"],
                  local_dir="$WEIGHTS/hy3dgen/tencent/Hunyuan3D-2mv")
print("Hunyuan 權重 OK")
PY
  touch "$WEIGHTS/.done-hy"
fi
RESULTS+=("  ✔ TripoSG、Hunyuan3D-2mv（必裝）")

# ───────────────────────── 選裝：Hunyuan3D-2.1 ─────────────────────────

step_hy21() {
  if [ ! -d "$HUNYUAN21/.git" ]; then
    git clone -q https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git "$HUNYUAN21"
  fi
  git -C "$HUNYUAN21" checkout -q "$HUNYUAN21_COMMIT"
  # 不要 pip install -r requirements.txt：它會把 transformers／diffusers／numpy／gradio 降版，弄壞 TripoSG
  if [ ! -f "$VENV/.installed-hy21" ]; then
    pip_a "timm==1.0.15" "accelerate==1.6.0"
    python -c "import timm, accelerate, omegaconf, yaml, skimage, cv2; print('Hunyuan3D-2.1 套件 OK')"
    touch "$VENV/.installed-hy21"
  fi
  if [ ! -f "$WEIGHTS/.done-hy21" ]; then
    need_gb 12 "Hunyuan3D-2.1 權重（約 8GB）"
    # 只要形狀模型那個資料夾；貼圖模型（paintpbr）很大又用不到
    python - <<PY
import os
from huggingface_hub import snapshot_download
p = snapshot_download(repo_id="tencent/Hunyuan3D-2.1", allow_patterns=["hunyuan3d-dit-v2-1/*"],
                      local_dir="$WEIGHTS/hy3dgen/tencent/Hunyuan3D-2.1")
names = sorted(os.listdir(os.path.join(p, "hunyuan3d-dit-v2-1")))
print("下載到：", names)
assert "config.yaml" in names and "model.fp16.ckpt" in names, "少了 config.yaml 或 model.fp16.ckpt"
print("Hunyuan3D-2.1 權重 OK")
PY
    touch "$WEIGHTS/.done-hy21"
  fi
}
optional "Hunyuan3D-2.1（單張圖片的第二個模型）" step_hy21

# ───────────────────────── 選裝：列印前修補、BiRefNet、Real-ESRGAN（主環境） ─────────────────────────

step_printprep() {
  if [ -f "$VENV/.installed-printprep" ]; then echo "已安裝"; return 0; fi
  # numpy<2 一起寫，免得被升級（TripoSG 那一套是 numpy 1.x）
  pip_a "numpy<2" "pymeshfix==0.18.1" "manifold3d==3.5.4"
  python "$APP/doctor.py" probe printprep      # 跟 doctor 的 I05 是同一段
  touch "$VENV/.installed-printprep"
}
optional "列印前修補（pymeshfix、manifold3d）" step_printprep

step_birefnet() {
  if [ -f "$WEIGHTS/.done-birefnet" ]; then echo "已安裝"; return 0; fi
  need_gb 3 "BiRefNet 權重（約 1GB）"
  pip_a "numpy<2" "kornia==0.8.1" "kornia-rs==0.1.9" "timm==1.0.15" einops
  # 官方 README 的載法：transformers trust_remote_code。程式和權重下載到 /workspace/weights/BiRefNet，
  # 之後都從這個資料夾載入（不會每次重抓），下載時的版本記在 REVISION.txt
  python - <<PY
import os
from huggingface_hub import HfApi, snapshot_download
repo, root = "ZhengPeng7/BiRefNet", "$WEIGHTS/BiRefNet"
try:
    sha = HfApi().model_info(repo).sha
except Exception as e:
    sha = "?（%r）" % e
snapshot_download(repo, local_dir=root, allow_patterns=["*.py", "*.json", "*.safetensors", "*.txt"])
open(os.path.join(root, "REVISION.txt"), "w").write(str(sha) + "\n")
names = sorted(os.listdir(root))
print("BiRefNet 版本", sha, "檔案：", names)
assert any(n.endswith(".safetensors") for n in names), "沒有 .safetensors 權重"
PY
  # 在 CPU 上真的載一次（跟 app 一樣的兩種載法）；載不起來就不寫完成標記，網頁照用 RMBG-1.4
  python - <<PY
from transformers import AutoModelForImageSegmentation
p = "$WEIGHTS/BiRefNet"
try:
    m = AutoModelForImageSegmentation.from_pretrained(p, trust_remote_code=True)
except Exception as e:
    print("第一次載入失敗，改 low_cpu_mem_usage=False：", repr(e)[:300])
    m = AutoModelForImageSegmentation.from_pretrained(p, trust_remote_code=True, low_cpu_mem_usage=False)
print("BiRefNet 載入 OK：", type(m).__name__, sum(x.numel() for x in m.parameters()) // 10**6, "M 參數")
PY
  touch "$WEIGHTS/.done-birefnet"
}
optional "BiRefNet 去背（沒有就用 RMBG-1.4）" step_birefnet

fetch_sha() {   # fetch_sha <網址> <檔案> <sha256>
  if [ -f "$2" ] && echo "$3  $2" | sha256sum -c --quiet - 2>/dev/null; then return 0; fi
  curl -fsSL --retry 3 -o "$2.part" "$1"
  echo "$3  $2.part" | sha256sum -c --quiet - || { rm -f "$2.part"; echo "檔案內容不對：$1"; return 1; }
  mv "$2.part" "$2"
}

step_esrgan() {
  if [ -f "$WEIGHTS/.done-esrgan" ]; then echo "已安裝"; return 0; fi
  pip_a "numpy<2" "spandrel==0.4.1"
  mkdir -p "$WEIGHTS/Real-ESRGAN"
  fetch_sha "$ESRGAN_X4_URL" "$WEIGHTS/Real-ESRGAN/RealESRGAN_x4plus.pth" "$ESRGAN_X4_SHA"
  fetch_sha "$ESRGAN_X2_URL" "$WEIGHTS/Real-ESRGAN/RealESRGAN_x2plus.pth" "$ESRGAN_X2_SHA"
  python - <<PY
from spandrel import ModelLoader
for f in ("x4plus", "x2plus"):
    m = ModelLoader().load_from_file("$WEIGHTS/Real-ESRGAN/RealESRGAN_%s.pth" % f)
    print("Real-ESRGAN", f, "OK：", m.architecture.name, "放大", m.scale, "倍，半精度", m.supports_half)
PY
  touch "$WEIGHTS/.done-esrgan"
}
optional "Real-ESRGAN 小圖放大（沒有就不放大）" step_esrgan

step_igl() {
  # 最後手段修補：用「繞數」判斷哪裡算物體裡面，大開口也補得起來。沒有就用舊的體素做法
  if [ -f "$VENV/.installed-igl" ]; then echo "已安裝"; return 0; fi
  pip_a "numpy<2" "libigl==$IGL_VER"
  if ! python "$APP/doctor.py" probe igl; then      # 跟 doctor 的 I05 是同一段
    pip uninstall -y -q libigl || true
    echo "libigl 自我測試沒過，已移除（修補改用舊的體素做法）"
    return 1
  fi
  touch "$VENV/.installed-igl"
}
optional "libigl（最後手段修補用，選裝）" step_igl

# ───────────────────────── 選裝：第二套環境 ─────────────────────────

PY2=$VENV2/bin/python
PIP2=$VENV2/bin/pip

step_venv2() {
  if [ -f "$VENV2/.installed-v1" ]; then echo "已安裝（$VENV2）"; return 0; fi
  need_gb 8 "第二套 Python 環境"
  # 用映像的 python（不是主環境的）建立，共用映像內建的 torch
  deactivate 2>/dev/null || true
  "$SYS_PY" -m venv --system-site-packages "$VENV2"
  "$PY2" -m pip install -q --upgrade pip
  "$PY2" - > "$APP/constraints2.txt" <<'PY'
import torch, torchvision
print(f"torch=={torch.__version__}")
print(f"torchvision=={torchvision.__version__}")
try:
    import setuptools
    v = setuptools.__version__
    print(f"setuptools=={v}" if int(v.split(".")[0]) < 82 else "setuptools<82")
except ImportError:
    print("setuptools<82")
try:
    import wheel
    print(f"wheel=={wheel.__version__}")
except ImportError:
    pass
PY
  cat "$APP/constraints2.txt"
  pip_b setuptools wheel ninja packaging psutil
  # 版本都固定：TRELLIS.2 官方沒鎖 transformers，現在會裝到 5.x，跟它的程式不合
  pip_b \
    "numpy<2" "transformers==4.57.6" "diffusers==0.36.0" "accelerate>=1.6,<2" "huggingface_hub>=0.34,<1.0" \
    safetensors sentencepiece protobuf einops easydict plyfile zstandard tqdm trimesh opencv-python-headless pillow
  "$PY2" -c "import transformers, diffusers; from diffusers import ZImagePipeline; from transformers import DINOv3ViTModel; print('第二套環境 OK：transformers', transformers.__version__, 'diffusers', diffusers.__version__)"
  touch "$VENV2/.installed-v1"
}
optional "第二套 Python 環境（文字轉 3D、TRELLIS.2 共用）" step_venv2

# ───────────────────────── 選裝：文字轉 3D（Z-Image-Turbo） ─────────────────────────

step_t2i() {
  [ -f "$VENV2/.installed-v1" ] || { echo "第二套環境沒裝好"; return 1; }
  if [ -f "$WEIGHTS/.done-t2i" ]; then echo "已下載"; return 0; fi
  need_gb 40 "Z-Image-Turbo 權重（約 33GB）"
  # 先讀 model_index.json，只下載它列出的子資料夾（避免同一個 repo 裡其他單檔格式的重複權重）
  "$PY2" - <<PY
import json, os
from huggingface_hub import hf_hub_download, snapshot_download
repo, root = "Tongyi-MAI/Z-Image-Turbo", "$WEIGHTS/Z-Image-Turbo"
idx = json.load(open(hf_hub_download(repo, "model_index.json", local_dir=root), encoding="utf-8"))
subs = sorted(k for k, v in idx.items() if isinstance(v, list) and not k.startswith("_"))
print("元件：", subs)
snapshot_download(repo, local_dir=root, allow_patterns=["model_index.json"] + ["%s/*" % s for s in subs])
for s in subs:
    assert os.path.isdir(os.path.join(root, s)), "少了 " + s
print("Z-Image-Turbo 權重 OK")
PY
  touch "$WEIGHTS/.done-t2i"
}
optional "文字轉 3D（Z-Image-Turbo）" step_t2i

# ───────────────────────── 選裝：TRELLIS.2 ─────────────────────────

dinov3_help() {
  cat <<'TXT'
  TRELLIS.2 需要 Meta 的 DINOv3（要先同意授權才能下載）：
    1. 登入 huggingface.co，打開 facebook/dinov3-vitl16-pretrain-lvd1689m，填資料、同意授權，等核准（可能要一陣子）
    2. 右上頭像 → Settings → Access Tokens → 建一個 Read 權杖（hf_ 開頭）
    3. 在電腦上：.\start.ps1 -Ssh "..." -HfToken hf_xxx（只要一次，之後會記住）
  其他模型不受影響，照常可用。
TXT
}

clone_pin() {   # clone_pin <網址> <資料夾> <commit>
  [ -d "$2/.git" ] || git clone -q --recursive "$1" "$2"
  git -C "$2" checkout -q "$3"
  git -C "$2" submodule update -q --init --recursive
}

install_attn() {
  # flash-attn：先找現成的 wheel（快），不行就編譯（慢、吃記憶體），再不行就用 xformers
  if "$PY2" -c "import flash_attn" 2>/dev/null; then echo flash_attn > "$VENV2/attn_backend"; return 0; fi
  local pytag abi tv whl
  pytag=$("$PY2" -c 'import sys; print("cp%d%d" % sys.version_info[:2])')
  abi=$("$PY2" -c 'import torch; print("TRUE" if torch._C._GLIBCXX_USE_CXX11_ABI else "FALSE")')
  tv=$("$PY2" -c 'import torch; print(".".join(torch.__version__.split("+")[0].split(".")[:2]))')
  whl="https://github.com/Dao-AILab/flash-attention/releases/download/v${FLASH_ATTN_VER}/flash_attn-${FLASH_ATTN_VER}+cu12torch${tv}cxx11abi${abi}-${pytag}-${pytag}-linux_x86_64.whl"
  echo "試 flash-attn 現成 wheel：$whl"
  if "$PIP2" install -q --no-deps "$whl" && "$PY2" -c "import flash_attn"; then
    echo flash_attn > "$VENV2/attn_backend"; return 0
  fi
  "$PIP2" uninstall -y -q flash-attn 2>/dev/null || true
  echo "沒有現成的，編譯 flash-attn（30–60 分鐘）…"
  if MAX_JOBS=4 "$PIP2" install -q --no-build-isolation -c "$APP/constraints2.txt" "flash-attn==${FLASH_ATTN_VER}" \
      && "$PY2" -c "import flash_attn"; then
    echo flash_attn > "$VENV2/attn_backend"; return 0
  fi
  "$PIP2" uninstall -y -q flash-attn 2>/dev/null || true
  echo "flash-attn 不行，改用 xformers"
  "$PIP2" install -q -c "$APP/constraints2.txt" "xformers==0.0.29.post3"
  "$PY2" -c "import xformers.ops"
  echo xformers > "$VENV2/attn_backend"
}

install_nvdiffrast() {
  # o_voxel 一 import 就要 nvdiffrast（只有貼圖用到，我們不會執行到）。編不起來就放一個空殼
  if "$PIP2" install -q --no-build-isolation -c "$APP/constraints2.txt" "$EXT/nvdiffrast"; then return 0; fi
  echo "nvdiffrast 編譯失敗，改放空殼模組"
  local site
  site=$("$PY2" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
  mkdir -p "$site/nvdiffrast"
  echo '"""空殼：只為了讓 o_voxel 能 import。TRELLIS.2 只算形狀，用不到。"""' > "$site/nvdiffrast/__init__.py"
  cat > "$site/nvdiffrast/torch.py" <<'PY'
"""空殼：只為了讓 o_voxel 能 import。TRELLIS.2 只算形狀，用不到。"""


def __getattr__(name):
    if name.startswith("__"):          # hasattr／copy／pickle 之類的探測：照一般模組的規矩回 AttributeError
        raise AttributeError(name)
    raise ImportError("nvdiffrast 沒有安裝（只有貼圖會用到）")
PY
}

step_trellis() {
  [ -f "$VENV2/.installed-v1" ] || { echo "第二套環境沒裝好"; return 1; }
  # 第二套環境的 ninja 要在 PATH 上，torch 才會平行編譯（這個函式在子 shell 裡跑，不影響外面）
  export PATH="$VENV2/bin:$PATH"
  # 擴充是替某幾種顯卡編譯的：這張卡不在清單裡就整組重編
  if [ -f "$VENV2/.installed-trellis" ] && ! img3d_arch_ok "$VENV2/.build-arch" "$CC_CAP"; then
    echo "TRELLIS.2 的擴充不是替這張卡（$CC_CAP）編譯的，重新編譯"
    rm -f "$VENV2/.installed-trellis"
    REBUILD=1
  fi
  if [ -f "$VENV2/.installed-trellis" ] && [ -f "$WEIGHTS/.done-trellis2" ]; then echo "已安裝"; return 0; fi
  if [ -z "${HF_TOKEN:-}" ]; then
    echo "沒有 Hugging Face 權杖，跳過 TRELLIS.2。"
    dinov3_help
    return 10
  fi
  # 先確認權杖能下載 DINOv3（便宜），再花半小時以上編譯
  local rc=0
  "$PY2" - <<PY || rc=$?
import json, sys
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import GatedRepoError, HfHubHTTPError
root = "$WEIGHTS/TRELLIS.2-4B"
try:
    cfg = json.load(open(hf_hub_download("microsoft/TRELLIS.2-4B", "pipeline.json", local_dir=root), encoding="utf-8"))
except Exception as e:
    print("下載 TRELLIS.2 的 pipeline.json 失敗：", e); sys.exit(12)
name = cfg["args"].get("image_cond_model", {}).get("args", {}).get("model_name") or "$DINOV3_DEFAULT"
print("pipeline.json 的子模型：", json.dumps(cfg["args"].get("models"), ensure_ascii=False))
print("圖片編碼器：", name)
open(root + "/dinov3_name.txt", "w").write(name)
try:
    hf_hub_download(name, "config.json")
except GatedRepoError:
    print("權杖沒有 %s 的使用權（還沒同意授權，或還沒核准）" % name); sys.exit(11)
except HfHubHTTPError as e:
    code = getattr(getattr(e, "response", None), "status_code", None)
    print("DINOv3 下載失敗（HTTP %s）：%s" % (code, e))
    sys.exit(11 if code in (401, 403) else 12)
print("DINOv3 權限 OK")
PY
  if [ "$rc" -eq 11 ]; then dinov3_help; return 10; fi
  [ "$rc" -eq 0 ] || return "$rc"

  if [ ! -f "$VENV2/.installed-trellis" ]; then
    need_gb 15 "TRELLIS.2 原始碼與編譯"
    clone_pin https://github.com/microsoft/TRELLIS.2.git "$TRELLIS2" "$TRELLIS2_COMMIT"   # 含 Eigen（gitlab.com）
    mkdir -p "$EXT"
    clone_pin https://github.com/JeffreyXiang/CuMesh.git "$EXT/CuMesh" "$CUMESH_COMMIT"
    clone_pin https://github.com/JeffreyXiang/FlexGEMM.git "$EXT/FlexGEMM" "$FLEXGEMM_COMMIT"
    [ -d "$EXT/nvdiffrast/.git" ] || git clone -q -b "$NVDIFFRAST_TAG" https://github.com/NVlabs/nvdiffrast.git "$EXT/nvdiffrast"
    echo "編譯 CUDA 擴充（TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-?}）…"
    install_attn
    echo "注意力後端：$(cat "$VENV2/attn_backend")"
    local again=()
    if [ "${REBUILD:-0}" = 1 ]; then again=(--force-reinstall --no-deps); fi
    "$PIP2" install -q --no-build-isolation "${again[@]}" -c "$APP/constraints2.txt" "$EXT/CuMesh"
    "$PIP2" install -q --no-build-isolation "${again[@]}" -c "$APP/constraints2.txt" "$EXT/FlexGEMM"
    if [ "${REBUILD:-0}" = 1 ]; then "$PIP2" uninstall -y -q nvdiffrast 2>/dev/null || true; fi
    install_nvdiffrast
    # o-voxel 的 pyproject 會去抓最新版 CuMesh／FlexGEMM，所以 --no-deps（上面已裝好固定版）
    "$PIP2" install -q --no-build-isolation --no-deps "${again[@]}" "$TRELLIS2/o-voxel"
    "$PY2" -c "import cumesh, flex_gemm, o_voxel; from transformers import DINOv3ViTModel; print('TRELLIS.2 擴充 OK')"
    echo "$TORCH_CUDA_ARCH_LIST" > "$VENV2/.build-arch"
    touch "$VENV2/.installed-trellis"
  fi

  if [ ! -f "$WEIGHTS/.done-trellis2" ]; then
    need_gb 25 "TRELLIS.2 權重（只抓形狀用的 5 個子模型）"
    "$PY2" - <<PY
import json, os
from huggingface_hub import hf_hub_download, snapshot_download
root = "$WEIGHTS/TRELLIS.2-4B"
models = json.load(open(os.path.join(root, "pipeline.json"), encoding="utf-8"))["args"]["models"]
need = ["sparse_structure_flow_model", "sparse_structure_decoder",
        "shape_slat_flow_model_512", "shape_slat_flow_model_1024", "shape_slat_decoder"]
pats = []
for k in need:
    pats += [models[k] + ".json", models[k] + ".safetensors"]
snapshot_download("microsoft/TRELLIS.2-4B", local_dir=root, allow_patterns=["pipeline.json"] + pats)
for k in need:
    v = models[k]
    if os.path.exists(os.path.join(root, v + ".json")) and os.path.exists(os.path.join(root, v + ".safetensors")):
        print("  %-30s %s（本 repo）" % (k, v))
        continue
    # 別的 repo（例如 org/repo/ckpts/xxx）：跟 TRELLIS.2 程式一樣，下載到 HF 快取
    parts = v.split("/")
    assert len(parts) >= 3, "找不到 %s 的權重：%s" % (k, v)
    repo, name = "/".join(parts[:2]), "/".join(parts[2:])
    hf_hub_download(repo, name + ".json")
    hf_hub_download(repo, name + ".safetensors")
    print("  %-30s %s（另一個 repo，放在 HF 快取）" % (k, v))
name = open(os.path.join(root, "dinov3_name.txt")).read().strip()
from transformers import DINOv3ViTModel
DINOv3ViTModel.from_pretrained(name)
print("DINOv3 OK：", name)
print("TRELLIS.2 權重 OK")
PY
    touch "$WEIGHTS/.done-trellis2"
  fi
}
optional "TRELLIS.2（單張圖片的第三個模型，選裝）" step_trellis

# ───────────────────────── 選裝：二次精修（超細，UltraShape） ─────────────────────────

# 第二套環境裡不能被二次精修的套件動到的（TRELLIS.2、文字轉圖片要用）。numpy／scipy 不在這裡：它們照 pins-b 固定
REFINE_PROTECT="torch torchvision transformers diffusers accelerate huggingface-hub safetensors tokenizers xformers flash-attn cumesh flex-gemm o-voxel"
refine_versions() {   # 印出 名稱==版本（只印有裝的）
  "$PY2" - $REFINE_PROTECT numpy scipy <<'PY'
import sys
from importlib import metadata
for n in sys.argv[1:]:
    try:
        print("%s==%s" % (n, metadata.version(n)))
    except metadata.PackageNotFoundError:
        pass
PY
}
# pip_r <pip 參數…>：二次精修專用。一定要照第二套環境的固定版本，**沒有**「固定版本裝不起來就裝最新版」的退路
# （實驗 R1 不固定地裝，把 numpy 1.26.4 升到 2.5.5、scipy 升到 1.18.1）
pip_r() {
  "$PIP2" install -q -c "$APP/constraints2.txt" -c "$APP/pins-b.txt" -c "$APP/constraints-refine.txt" "$@"
}

step_ultrashape() {
  [ -f "$VENV2/.installed-v1" ] || { echo "第二套環境沒裝好"; return 1; }
  export PATH="$VENV2/bin:$PATH"     # ninja（平行編譯 cubvh）
  if [ -f "$VENV2/.installed-refine" ] && ! img3d_arch_ok "$VENV2/.build-arch-refine" "$CC_CAP"; then
    echo "cubvh 不是替這張卡（$CC_CAP）編譯的，重新編譯"
    rm -f "$VENV2/.installed-refine"
  fi
  if [ -f "$VENV2/.installed-refine" ] && [ -f "$WEIGHTS/.done-ultrashape" ]; then echo "已安裝"; return 0; fi
  if [ ! -f "$WEIGHTS/.done-ultrashape" ]; then
    need_gb 12 "二次精修的權重（約 7.4GB＋DINOv2 1.2GB）"
  fi
  clone_pin https://github.com/PKU-YuanGroup/UltraShape-1.0.git "$ULTRASHAPE" "$ULTRASHAPE_COMMIT"
  if [ ! -f "$VENV2/.installed-refine" ]; then
    mkdir -p "$EXT"
    clone_pin https://github.com/ashawkey/cubvh.git "$EXT/cubvh" "$CUBVH_COMMIT"     # 含 Eigen（gitlab.com）
    # 裝之前記下第二套環境的版本：之後一個都不能變（numpy、scipy 例外：照 pins-b 拉回固定的版本）
    refine_versions | grep -v -E '^(numpy|scipy)==' > "$APP/constraints-refine.txt"
    { echo "== 裝之前"; refine_versions; } > "$APP/refine-check.txt"
    cat "$APP/constraints-refine.txt"
    # 純 Python 的套件（numpy、scipy 寫出來：實驗 R1 之後的機器會被拉回 pins-b 的版本）
    pip_r "numpy<2" scipy omegaconf einops timm scikit-image trimesh pymeshlab
    # pytorch-lightning 1.9.5 只是 import 要它；--no-deps：不讓它拉別的版本進來
    pip_r --no-deps "pytorch-lightning==1.9.5" torchmetrics lightning-utilities
    # cubvh（CUDA 擴充，約 3 分鐘）：--no-deps，它列的 kiui 等等推理用不到，會把 numpy 拉到 2.x
    echo "編譯 cubvh（TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-?}，約 3 分鐘）…"
    FORCE_CUDA=1 pip_r --no-build-isolation --no-deps --force-reinstall "$EXT/cubvh"
    { echo "== 裝之後"; refine_versions; } >> "$APP/refine-check.txt"
    # 檢查：保護的套件一個都沒變、numpy 是 1.x
    local now moved
    now=$(refine_versions)
    moved=$(grep -v -x -F -f <(echo "$now") "$APP/constraints-refine.txt" || true)
    if [ -n "$moved" ]; then
      echo "這些套件被動到了（應該是 $(echo "$moved" | tr '\n' ' ')）："
      echo "$now"
      return 1
    fi
    "$PY2" -c "import numpy, sys; v = numpy.__version__; print('numpy', v); sys.exit(0 if v.startswith('1.') else 1)" \
      || { echo "第二套環境的 numpy 不是 1.x（見上一行）"; return 1; }
    "$PIP2" check || warn "pip check 有警告（上面）：二次精修沒用到的套件，先不處理；把這段訊息存起來回報"
    "$PY2" "$APP/doctor.py" probe refine       # 跟 doctor 的 I15 是同一段：要用的套件都 import 得到
    "$PY2" "$APP/doctor.py" probe cubvh        # 跟 doctor 的 I16 是同一段：cubvh 真的在顯卡上算出網格
    echo "$TORCH_CUDA_ARCH_LIST" > "$VENV2/.build-arch-refine"
    touch "$VENV2/.installed-refine"
  fi
  if [ ! -f "$WEIGHTS/.done-ultrashape" ]; then
    # 權重是 PyTorch 的 .pt：app 用 torch.load(weights_only=True) 載入（不執行檔案裡的程式）
    "$PY2" - <<PY
import os
from huggingface_hub import snapshot_download
root = "$WEIGHTS/UltraShape"
snapshot_download("infinith/UltraShape", local_dir=root, allow_patterns=["ultrashape_v1.pt"])
p = os.path.join(root, "ultrashape_v1.pt")
n = os.path.getsize(p)
print("ultrashape_v1.pt：%d bytes" % n)
assert n == $ULTRASHAPE_CKPT_BYTES, "大小不對（應該是 $ULTRASHAPE_CKPT_BYTES）：刪掉 %s 再跑一次" % p
# UltraShape 的圖片編碼器（載入時用名字去 Hugging Face 抓）：先放進 HF 快取，第一次精修不用等下載
snapshot_download("facebook/dinov2-large", allow_patterns=["*.json", "*.safetensors", "*.txt"])
print("二次精修權重 OK")
PY
    touch "$WEIGHTS/.done-ultrashape"
  fi
}
optional "二次精修（超細，UltraShape；選裝）" step_ultrashape

# ───────────────────────── 結果 ─────────────────────────

# 映像指紋：開機自動啟動時 boot.sh 比對，換了映像就不啟動（兩套 venv 都靠映像的 python／torch）
deactivate 2>/dev/null || true
img3d_fingerprint > "$APP/env-fingerprint.txt"
echo "映像指紋：$(tr '\n' ' ' < "$APP/env-fingerprint.txt")"
# 實際裝了哪些版本（紀錄包會帶；第一次全部通過後，這兩份就是真正的版本鎖）
"$VENV/bin/pip" freeze > "$APP/freeze-a.txt" 2>/dev/null || true
if [ -x "$VENV2/bin/pip" ]; then "$VENV2/bin/pip" freeze > "$APP/freeze-b.txt" 2>/dev/null || true; fi

say "安裝結果"
printf '%s\n' "${RESULTS[@]}"
df -h "$WS" | tail -1
printf '%s\n' "${RESULTS[@]}" > "$APP/setup-result.txt"
say "安裝後自我檢查（不到 1 分鐘）"
bash "$APP/doctor.sh" quick || true
say "安裝完成"
