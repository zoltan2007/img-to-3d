# -*- coding: utf-8 -*-
"""圖片轉 3D（自架）網頁介面。

分頁：
  單張圖片：TripoSG（預設）／Hunyuan3D-2.1／TRELLIS.2 三選一，或三個都跑來比較；
           可以一次產生幾個（不同種子）再挑；草稿／精細兩種品質
  多張圖片：Hunyuan3D-2mv，正面＋左側／背面／右側，背面不用猜
  文字轉 3D：Z-Image-Turbo 先畫幾張圖 → 挑一張 → 3D
  作品庫：每次生成一個資料夾（outputs/<id>/meta.json），可以預覽、下載、改尺寸、評分、刪除

每次生成後都會做「列印前整理」（printprep.py）：修補網格、（底部削平）、列印報告。
上傳圖片時先去背＋檢查（preprocess.py）：BiRefNet → RMBG-1.4，主體太小用 Real-ESRGAN 放大。
閒置 30 分鐘自動 Stop 這台 Pod（idle_guard.py；生成中不會停，絕對不會 Terminate）。
第三版：手機導引流程（照片 → 去背 → 尺寸 → 一顆大按鈕；模型「自動」依評分挑）、設定存在雲端（prefs.py）、
Telegram 通知（notify.py）、作品庫「切成兩半」和「列印分析」、顯卡不合時自動藏掉 TRELLIS.2。

顯卡同一時間只放一個模型（gpu_arbiter.py）。TRELLIS.2 和文字轉圖片跑在第二套 Python 環境的
背景程式（worker_*.py）。沒裝成功的模型不會出現在選單，其他照常可用。

在 RunPod 上由 start.sh 啟動；手機或電腦用瀏覽器打開
https://<pod id>-7860.proxy.runpod.net 就能用。

  python app.py           正式模式（要 NVIDIA 顯卡）
  python app.py --fake    假模式（不載模型，產生假形狀；背景程式也用假模式跑，只用來測介面）
  python app.py --fake --fake-seed-gallery 80   先在作品庫放 80 筆假資料（測分頁、篩選）

假模式的測試開關（第三版）：IMG3D_PREFS（設定檔位置）、IMG3D_TG_FAKE_DIR／IMG3D_TG_API（Telegram 假的收件處）、
IMG3D_FAKE_GPU="RTX 4090,24"、IMG3D_FAKE_UPTIME（秒）、IMG3D_GPU_CAP（compute capability）。
"""
import argparse
import atexit
import contextlib
import functools
import hashlib
import html
import inspect
import json
import os
import re
import shutil
import sys
import time

import numpy as np
import trimesh
import gradio as gr
from PIL import Image, ImageDraw, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import autoopt                  # noqa: E402
import engrave                  # noqa: E402
import tiles                    # noqa: E402
import facefix                  # noqa: E402
import facepick
import headswap
import gallery_store as store   # noqa: E402
import gpu_arbiter as gpu       # noqa: E402
import hy21                     # noqa: E402
import idle_guard               # noqa: E402
import jobs as jobq             # noqa: E402
import notify                   # noqa: E402
import platform_info            # noqa: E402
import prefs                    # noqa: E402
import polish                   # noqa: E402
import preprocess as prep       # noqa: E402
import printprep as pp          # noqa: E402
import render                   # noqa: E402
import score as scoring         # noqa: E402

WS = os.environ.get("IMG3D_WS", "/workspace")
TRIPOSG_DIR = os.environ.get("TRIPOSG_DIR", os.path.join(WS, "TripoSG"))
HUNYUAN_DIR = os.environ.get("HUNYUAN_DIR", os.path.join(WS, "Hunyuan3D-2"))
HUNYUAN21_DIR = os.environ.get("HUNYUAN21_DIR", os.path.join(WS, "Hunyuan3D-2.1"))
TRELLIS2_DIR = os.environ.get("TRELLIS2_DIR", os.path.join(WS, "TRELLIS.2"))
ULTRASHAPE_DIR = os.environ.get("ULTRASHAPE_DIR", os.path.join(WS, "UltraShape-1.0"))
WEIGHTS_DIR = os.environ.get("WEIGHTS_DIR", os.path.join(WS, "weights"))
OUT_DIR = os.environ.get("OUT_DIR", os.path.join(WS, "img-to-3d", "outputs"))
LOG_DIR = os.environ.get("IMG3D_LOG_DIR", os.path.dirname(os.path.abspath(OUT_DIR)))
VENV_DIR = os.environ.get("IMG3D_VENV", os.path.join(WS, "img3d-venv"))
VENV2_DIR = os.environ.get("IMG3D_VENV2", os.path.join(WS, "img3d-venv2"))
VENV2_PY = os.path.join(VENV2_DIR, "bin", "python")
WORKER_IDLE = int(os.environ.get("IMG3D_WORKER_IDLE", "600"))   # 背景程式閒置幾秒自動關掉
# 閒置自動停機：分鐘（0 = 關掉）、按一次「延長」加幾分鐘、網頁倒數幾秒更新一次
IDLE_MIN = float(os.environ.get("IMG3D_IDLE_MINUTES", "30"))
IDLE_EXTEND_MIN = float(os.environ.get("IMG3D_IDLE_EXTEND_MINUTES", "30"))
IDLE_TICK = float(os.environ.get("IMG3D_IDLE_TICK", "10"))
RUNPOD_KEY_FILE = os.environ.get("IMG3D_RUNPOD_KEY_FILE", os.path.join(LOG_DIR, "runpod_key.txt"))
PREFS_PATH = os.environ.get("IMG3D_PREFS", os.path.join(LOG_DIR, "prefs.json"))
TG_FILE = os.environ.get("IMG3D_TG_FILE", os.path.join(LOG_DIR, "telegram.json"))
FAKE_SECS = float(os.environ.get("IMG3D_FAKE_SECS", "1"))      # 假模式每個模型假裝跑幾秒
# hy3dgen／hy3dshape 都到 $HY3DGEN_MODELS/tencent/<repo>/<subfolder> 找權重（setup.sh 已先下載）
os.environ.setdefault("HY3DGEN_MODELS", os.path.join(WEIGHTS_DIR, "hy3dgen"))
HY_REPO, HY_SUBFOLDER = "tencent/Hunyuan3D-2mv", "hunyuan3d-dit-v2-mv"
HY21_REPO, HY21_SUBFOLDER = "tencent/Hunyuan3D-2.1", "hunyuan3d-dit-v2-1"
T2I_MODEL = "Z-Image-Turbo"

# 視角：hy3dgen 的名稱 → 網頁上的說明
VIEWS = [
    ("front", "正面（必填）"),
    ("left", "左側（物體的左手邊）"),
    ("back", "背面"),
    ("right", "右側（物體的右手邊）"),
]

# 單張圖片可選的模型（順序 = 比較時的順序）。steps／guidance = 精細模式的值
MODEL_INFO = {
    "triposg": {"label": "TripoSG", "choice": "TripoSG（快）", "steps": 50, "guidance": 7.0,
                "hint": "最快，草稿先用它；光滑的表面偶爾有小坑。"},
    "hunyuan21": {"label": "Hunyuan3D-2.1", "choice": "Hunyuan3D-2.1（較新、較細）", "steps": 50, "guidance": 5.0,
                  "hint": "細節比較多。第一次用要多等約 1 分鐘載入。"},
    "trellis2": {"label": "TRELLIS.2", "choice": "TRELLIS.2（最大；薄片、鏤空較好，較慢）", "steps": 12,
                 "guidance": 7.5,
                 "hint": "最大的模型，薄片、鏤空的東西比較好。第一次用要多等 1–2 分鐘載入；"
                         "顯示記憶體不足就把解析度改成 512。"},
}
TRELLIS_RES = [("512（快、最省記憶體）", "512"), ("1024（預設）", "1024_cascade"), ("1536（最細，可能記憶體不足）", "1536_cascade")]
# 品質：草稿 = 先快速試幾個種子；精細 = 原本的預設值（Hunyuan 網格 512）。只改步數／解析度，其他照用
PRESETS = {
    "triposg": {"draft": {"steps": 25}, "fine": {"steps": 50}},
    # 第五輪：decoder（dense／hier／flash，見 hy21.py）；舊資料只有 flashvdm
    "hunyuan21": {"draft": {"steps": 30, "octree": 384, "decoder": "flash"},
                  "fine": {"steps": 50, "octree": 512, "decoder": hy21.FINE_DECODER},
                  "finer": {"steps": 50, "octree": hy21.FINER_OCTREE, "decoder": hy21.FINER_DECODER}},
    "trellis2": {"draft": {"steps": 12, "tres": "512"}, "fine": {"steps": 12, "tres": "1024_cascade"}},
    "hy2mv": {"draft": {"steps": 25, "octree": 256}, "fine": {"steps": 50, "octree": 384}},
}
PRESET_CHOICES = [("草稿（快，先挑種子）", "draft"), ("精細（預設）", "fine")]
PRESET_LABEL = {"draft": "草稿", "fine": "精細", "finer": "更細", "ultra": "超細"}
# 第五輪：列印用（GLB＋STL）的面數跟手機預覽分開。原本預設 5 萬面，會把 Hunyuan 的 89 萬面丟掉 94 %。
# fine 的 40 萬：實驗 E6 量簡化＋修補的秒數（> 60 秒就改 30 萬）
FACE_BUDGET = {"draft": 100_000, "fine": 400_000, "finer": 800_000, "ultra": 800_000}
FACE_MAX = 1_000_000
PREVIEW_OVER = 150_000         # 主網格超過這麼多面 → 另存 preview.glb 給手機轉
PREVIEW_FACES = 100_000        # 預覽的面數（實驗 E6：手機轉起來會卡就改 60_000）
PREVIEW_MAX_FACES = PREVIEW_OVER   # 舊名字（第四輪以前）


# ── 二次精修（「超細」，UltraShape 1.0，第二套環境的背景程式 worker_refine.py） ──
# 一級一級往下：
# 預設：實驗 R1（2026-11-30，RTX 3090 24 GB，網頁沒開）量到 6 分 31 秒（含約 1 分鐘載入）、顯示記憶體高峰 23.9 GB，
#       輸出 386 萬面、不封閉 → 一定要經過簡化＋修補
# 步數 30 → 15（2026-12-26，RTX 3090）：真人、舞者整件並排看不出差別，精修本身從約 350 秒變成約 190 秒
REFINE_DEFAULT = {"steps": 15, "num_latents": 32768, "octree": 1024, "chunk": 8000}
# 省記憶體：上游 README 說的方向（latent 少一半、網格 768、一次算少一點）。**還沒在真的顯卡上跑過**。
# 顯示記憶體不到 REFINE_MIN_GB 的卡一開始就用；預設那一級顯示記憶體不足 → 背景程式重開一次、改用這一級
REFINE_REDUCED = {"steps": 30, "num_latents": 16384, "octree": 768, "chunk": 2048}
# 2026-11-30 實機（RTX 3090，預設那一級）：高峰 17.1 GB（nvidia-smi），所以 20 GB 的卡先試預設那一級
# （沒在 20 GB 的卡上跑過；不夠會自動改用省記憶體的那一級）
REFINE_MIN_GB = 19.0
REFINE_MODELS = ("hunyuan21", "triposg", "trellis2")     # 有網格＋去背圖的單張結果都可以精修
REFINE_TIMEOUT = 3600
ULTRA_MISSING_AUTO = ("（這台沒有裝「二次精修（超細）」，所以只做到精細。想要臉、毛髮更細：在電腦重跑 `start.ps1` 就會裝，"
                      "要 24 GB 顯示記憶體的卡。）")
ULTRA_MISSING = ("**想要更細？**「二次精修（超細）」這台沒有裝：在電腦重跑 `start.ps1`，它會一起裝"
                 "（第二套環境＋約 9 GB 權重，第一次約 10 分鐘；要 24 GB 顯示記憶體的卡）。")


# 第六輪
REFINE_SUBJECT_PX = 870        # 二次精修（UltraShape）把主體縮放到 1024 × 0.85 px：照片裡的主體比這個小，細節就受照片限制
FLATTEN_PAINT_ON = False       # 「先把臉上的彩繪抹平再精修」：實驗 F2 過了才打開（spec-round6 §6.4）
FACEFIX_OK_PRESETS = ("fine", "finer", "ultra")     # 草稿太粗，修平沒有意義
FACEFIX_FRONT = 768            # 臉部修平：點的那張正面圖的大小（px）
FACEFIX_STRENGTH = [("輕", "light"), ("中", "normal"), ("強", "strong")]
FACEFIX_MODES = [("只填凹痕（建議）", "fill"), ("整個磨平（鼻子也會變平）", "smooth")]
FACEFIX_MISS = "沒有點到模型，再點一次。"
FACEFIX_NOTHING = "這個範圍裡沒有要填的凹痕，沒有存新的。"
FACEFIX_ABOUT = ("二次精修有時會把「畫」在臉上的眼睛、嘴巴刻成凹痕，看起來像面具。這個工具只在你點的範圍裡，"
                 "把凹下去的地方填平；鼻子、嘴唇這些凸出來的不會動。不用顯卡，通常不到一分鐘。原本那件會留著。"
                 "（它只是把一塊表面整平，不會幫你雕出眼睛，也不是模型學會了什麼。）")
# 第七輪：臉多試幾次（spec-round7 §2.4）。標「實驗」的都還沒在真的顯卡上驗證，過了才打開
FACE_TRIES = (1, 2, 3, 4)       # 可以選幾次（1 = 不挑，壞掉才重算）
FACE_EXTRA = 2                  # 全部都壞掉 → 最多再自動多算幾個
FACE_TRIES_DEFAULT = 3
FACE_FALLBACKS = 1              # 預設那個做完才發現跑掉 → 最多再換幾個候選做完整的（只解碼，不重算）
FACE_KEEP_DAYS = 14             # 沒做成完整一件的候選留幾天
FACE_DIR = "_face"              # outputs/_face/<run>/
FACE_DETECT_ON = False          # 自動在照片上找臉：實驗 GD
FACE_HEAD_GUARD = True          # 先只量頭：壞掉的（憑空長東西、少一塊）不拿來做成完整的（docs/gpu-results-round7.md）
FACE_HEAD_LIMIT = 0.01          # 頭有超過這個比例的表面離原本很遠 → 壞掉
FACE_AUTO_PICK = False          # 預設用「跟其他幾個最像的」那個臉：實驗 G2
FACE_STEPS = None               # 臉多試幾次時的步數（None = 跟平常一樣 30）：實驗 G4
FACE_GUIDANCE = None            # 同上（None = 上游的 5.0）：實驗 G4
HEAD_FINE_ON = False            # 頭的部分用比較細的體素：實驗 G5
PREVIEW_OCTREE = 256            # 粗的整體（量跑掉用）
FACE_PCT = (4, 30, 8)           # 框的大小滑桿（%，最小、最大、預設）
FACE_CANDS = "face-cands.jpg"   # 候選並排（放在做出來的那一件裡）
FACE_STRIP_MD = "**臉的候選**（左到右 1、2、3；藍框是這一件，紅線是壞掉的；兩指放大看得比較清楚）"
FACE_NO_BOX = "先在照片上點一下臉的中間"
FACE_MISS = "沒有點到主體，再點一次。"
FACE_NOT_FOUND = "找不到臉在模型上的位置，這次照一般的二次精修做（一次）。"
FACE_GONE = "這個候選的資料已經清掉了（只留 %d 天）。可以用「換個種子再精修一次」重算。" % FACE_KEEP_DAYS

# 第八輪：頭單獨重做（docs/spec-round8.md）
HEAD_DIR = "_head"              # outputs/_head/<run>/
HEAD_MODELS = ("hunyuan21", "triposg")     # 輪流用：每個模型擅長的臉不一樣，各出幾個給使用者挑
HEAD_TRIES = (2, 4, 6)
HEAD_TRIES_DEFAULT = 4
HEAD_FACES = 400_000            # 一個頭的面數
HEAD_REF_FACES = 600_000        # 精修過頭髮的頭
HEAD_JOINS = 3                  # 第一個接不起來 → 最多試幾個
HEAD_CANDS = "head-cands.jpg"
HEAD_COMPARE = "head-compare.jpg"
HEAD_TIP_PCT = 18.0            # 臉的框比主體長邊的這個比例小 → 提醒可以頭單獨重做（第九輪：15 % 的臉已經糊掉、22 % 還看得出來）
HEAD_ABOUT = ("全身的照片裡臉很小，模型看不清楚，所以常常沒有五官。這裡把**照片裡的頭裁出來，當成一件單獨的東西生成**，"
              "再接回原本的身體（位置、大小照照片算，結果是封閉的，可以直接印）。原本那件會留著。\n\n"
              "做不到的：照片裡看不清楚的地方是模型猜的；很長的頭髮、拿到臉前面的手、圍巾會在脖子那裡看到接縫。")
HEAD_STRIP_MD = "**頭的候選**（左到右 1、2、3；藍框是這一件，紅線是跟照片差太多或接不起來的；兩指放大看）"
HEAD_GONE = "這個頭的資料已經清掉了（只留 %d 天）。回到原本那件再做一次「頭單獨重做」。" % FACE_KEEP_DAYS

REROLL_LINE = "同一個形狀、同一張照片，換一組亂數重新長細節。臉可能變好也可能變差；兩件都會留著，你挑。"


def face_budget(preset, ui_faces):
    """主網格（GLB＋STL）的面數。ui_faces = 滑桿（0 = 不簡化）。
    草稿：min(滑桿, 10 萬)（草稿只是用來挑種子；滑桿 0 也是 10 萬）；精細：滑桿；更細／超細：min(2 × 滑桿, 100 萬)。
    回傳 0 = 不簡化。"""
    try:
        ui = max(0, int(ui_faces or 0))
    except (TypeError, ValueError):
        ui = FACE_BUDGET["fine"]
    if preset == "draft":
        return min(ui, FACE_BUDGET["draft"]) if ui else FACE_BUDGET["draft"]
    if preset in ("finer", "ultra"):
        return min(2 * ui, FACE_MAX) if ui else 0
    return min(ui, FACE_MAX) if ui else 0

FAKE = False
PLATFORM = None                # platform_info.detect() 的結果（plat() 第一次用才算；測試設回 None 重算）
HOST = None                    # 網頁聽的位址（main() 決定）
AVAILABLE = ["triposg"]        # 這台裝好的單張模型（main() 依 setup.sh 的完成標記決定）
T2I_OK = False
REFINE_OK = False              # 二次精修（超細，UltraShape）裝好了嗎（detect_models 依完成標記決定）
ARB = None
GUARD = None
JOBS = None                    # 背景工作（jobs.JobManager；setup_jobs() 建立）
NOTE = notify.Notifier("", "")   # Telegram（setup_notifier() 換成真的；沒設定就是關閉的）
OPENCC = None
GPU = {}                       # 顯卡：name、total_gb、cap（main() 讀一次）
ARCH_NOTES = []                # 顯卡跟編譯時不一樣的提醒（顯示在最上面）
APP_T0 = time.time()
PORT = 7860
AUTO = "auto"
AUTO_LABEL = "自動（建議）"
SIZE_CHOICES = [("5 公分", 50), ("8 公分", 80), ("12 公分", 120), ("15 公分", 150), ("自訂", 0)]


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


# ───────────────────────── 顯卡、哪些模型裝好了 ─────────────────────────

def gpu_info():
    """顯卡名稱、總顯示記憶體（GB）、compute capability。只在 main() 讀一次，計時器不會碰顯卡。
    假模式：IMG3D_FAKE_GPU="RTX 4090,24"、IMG3D_GPU_CAP="8.9"。"""
    info = {"name": "", "total_gb": None, "cap": os.environ.get("IMG3D_GPU_CAP", "").strip()}
    raw = os.environ.get("IMG3D_FAKE_GPU", "") if FAKE else ""
    if not FAKE:
        try:
            import subprocess
            raw = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                 timeout=10).stdout.strip().splitlines()[0]
        except Exception:   # noqa: BLE001
            raw = ""
    parts = [x.strip() for x in raw.split(",")] if raw else []
    if parts:
        info["name"] = parts[0].replace("NVIDIA GeForce ", "").replace("NVIDIA ", "")
    if len(parts) >= 2:
        try:
            tot = float(parts[1])
            info["total_gb"] = tot / 1024.0 if tot > 200 else tot     # nvidia-smi 給 MiB；假的直接給 GB
        except ValueError:
            pass
    if len(parts) >= 3 and not info["cap"]:
        info["cap"] = parts[2]
    return info


def _arch_ok(venv, cap, name=".build-arch"):
    """venv/.build-arch（setup.sh 寫的，例如 8.6;8.9）有沒有這張卡。沒有那個檔（舊安裝）或不知道卡 → 當作可以。"""
    f = os.path.join(venv, name)
    if not cap or not os.path.exists(f):
        return True
    try:
        with open(f, encoding="utf-8") as fh:
            have = [x.strip() for x in fh.read().replace("\n", ";").split(";") if x.strip()]
    except OSError:
        return True
    return cap in have


def detect_models():
    """依 setup.sh 留下的完成標記決定要提供哪些模型。假模式全部都有（可用環境變數關掉來測）。
    網路硬碟換到另一種顯卡時：TRELLIS.2 的擴充不是替這張卡編譯的 → 先藏起來；diso（TripoSG）→ 只提醒。"""
    global AVAILABLE, T2I_OK
    del ARCH_NOTES[:]
    if FAKE:
        AVAILABLE = ["triposg", "hunyuan21"]
        if os.environ.get("IMG3D_FAKE_NO_TRELLIS") != "1":
            AVAILABLE.append("trellis2")
        T2I_OK = os.environ.get("IMG3D_FAKE_NO_T2I") != "1"
        set_refiner(os.environ.get("IMG3D_FAKE_NO_REFINE") != "1")
        return
    ok = ["triposg"]
    if (os.path.exists(os.path.join(WEIGHTS_DIR, ".done-hy21"))
            and os.path.exists(os.path.join(VENV_DIR, ".installed-hy21"))
            and os.path.isdir(os.path.join(HUNYUAN21_DIR, "hy3dshape", "hy3dshape"))):
        ok.append("hunyuan21")
    venv2 = os.path.exists(VENV2_PY) and os.path.exists(os.path.join(VENV2_DIR, ".installed-v1"))
    cap = (GPU.get("cap") or os.environ.get("IMG3D_GPU_CAP", "")).strip()
    if (venv2 and os.path.exists(os.path.join(VENV2_DIR, ".installed-trellis"))
            and os.path.exists(os.path.join(WEIGHTS_DIR, ".done-trellis2"))):
        if _arch_ok(VENV2_DIR, cap):
            ok.append("trellis2")
        else:
            ARCH_NOTES.append("TRELLIS.2 是替另一種顯卡編譯的，這台先不能用（重跑 start.ps1 會重新編譯）")
    if not _arch_ok(VENV_DIR, cap):
        ARCH_NOTES.append("TripoSG 用的 diso 是替另一種顯卡編譯的，可能會失敗（重跑 start.ps1 會重新編譯）")
    AVAILABLE = ok
    T2I_OK = venv2 and os.path.exists(os.path.join(WEIGHTS_DIR, ".done-t2i"))
    refine = (venv2 and os.path.exists(os.path.join(VENV2_DIR, ".installed-refine"))
              and os.path.exists(os.path.join(WEIGHTS_DIR, ".done-ultrashape"))
              and os.path.isdir(os.path.join(ULTRASHAPE_DIR, "ultrashape")))
    if refine and not _arch_ok(VENV2_DIR, cap, ".build-arch-refine"):
        ARCH_NOTES.append("二次精修（超細）用的 cubvh 是替另一種顯卡編譯的，這台先不能用（重跑 start.ps1 會重新編譯）")
        refine = False
    set_refiner(refine)


def set_refiner(ok):
    """二次精修有沒有裝：網頁的按鈕、自動優化的「超細」那一級都看這個。"""
    global REFINE_OK
    REFINE_OK = bool(ok)
    autoopt.REFINER_ON = REFINE_OK


# ───────────────────────── 載入模型（第一次用才載） ─────────────────────────

def _triposg_path():
    for p in (os.path.join(TRIPOSG_DIR, "scripts"), TRIPOSG_DIR):
        if p not in sys.path:
            sys.path.insert(0, p)


def get_rmbg():
    """RMBG-1.4（TripoSG 的 run_triposg 要一個去背模型當參數；我們傳 RGBA，它不會真的用到）。"""
    return prep._get_rmbg()


def load_triposg():
    import torch
    _triposg_path()
    from triposg.pipelines.pipeline_triposg import TripoSGPipeline
    return TripoSGPipeline.from_pretrained(os.path.join(WEIGHTS_DIR, "TripoSG")).to("cuda", torch.float16)


def load_hy2mv():
    import torch
    if HUNYUAN_DIR not in sys.path:
        sys.path.insert(0, HUNYUAN_DIR)
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    return Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(   # 合約：upstream_contract.py
        HY_REPO, subfolder=HY_SUBFOLDER, variant="fp16", device="cuda", dtype=torch.float16)


def load_hy21():
    import torch
    p = os.path.join(HUNYUAN21_DIR, "hy3dshape")
    if p not in sys.path:
        sys.path.insert(0, p)
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline as Hy21Pipeline
    return Hy21Pipeline.from_pretrained(   # 合約：upstream_contract.py
        HY21_REPO, subfolder=HY21_SUBFOLDER, variant="fp16", device="cuda", dtype=torch.float16)


def fake_loader(name):
    def load():
        time.sleep(0.2)
        return gpu.FakePipe(name)
    return load


def make_worker(name, script):
    py = sys.executable if FAKE else VENV2_PY
    argv = [py, os.path.join(HERE, script)] + (["--fake"] if FAKE else [])
    env = {"IMG3D_WS": WS, "WEIGHTS_DIR": WEIGHTS_DIR, "TRELLIS2_DIR": TRELLIS2_DIR, "ULTRASHAPE_DIR": ULTRASHAPE_DIR,
           "IMG3D_REFINE_STUBS": os.path.join(LOG_DIR, ".refine-stubs")}
    return gpu.Worker(name, argv, os.path.join(LOG_DIR, "worker-%s.log" % name), env=env, cwd=HERE)


def setup_arbiter():
    global ARB
    # 真的模式才看系統記憶體：不夠時把暫時不用的模型放掉，不要被系統砍掉（便宜的機器容器上限只有 31 GB）
    ARB = gpu.Arbiter(fake=FAKE, log=log, ram_free=None if FAKE else platform_info.ram_free_gb)
    if FAKE:
        for k in ("triposg", "hy2mv", "hunyuan21"):
            ARB.register_inproc(k, fake_loader(k))
    else:
        ARB.register_inproc("triposg", load_triposg)
        ARB.register_inproc("hy2mv", load_hy2mv)
        ARB.register_inproc("hunyuan21", load_hy21)
    ARB.register_worker("trellis", make_worker("trellis", "worker_trellis.py"))
    ARB.register_worker("t2i", make_worker("t2i", "worker_t2i.py"))
    ARB.register_worker("refine", make_worker("refine", "worker_refine.py"))   # 二次精修：要整張顯卡（EXCLUSIVE）
    ARB.exclusive_hooks.append(prep.park)                                      # 常駐顯卡的去背模型先搬走
    ARB.start_reaper(idle_secs=WORKER_IDLE, every=max(1, min(30, WORKER_IDLE // 2)))
    atexit.register(ARB.shutdown)
    prep.set_gate(ARB.lock)     # 上傳照片的去背／放大要等顯卡空出來（不會跟生成搶顯示記憶體）


# ───────────────────────── 閒置自動停機 ─────────────────────────

def arb_busy():
    """顯卡鎖被拿走 = 有東西在生成。"""
    if ARB is None:
        return False
    if ARB.lock.acquire(blocking=False):
        ARB.lock.release()
        return False
    return True


def guard_busy():
    """自動停機要不要等：顯卡鎖被拿走，或還有背景工作在排隊／進行中（第五版）。"""
    return arb_busy() or (JOBS is not None and JOBS.busy())


def P():
    """目前的設定（prefs.json 蓋在預設值上）。"""
    return prefs.load(PREFS_PATH, log=log)


def plat():
    """這台是 RunPod 還是一般主機（platform_info.detect()）。假模式沒有指定 IMG3D_PLATFORM 就當作 RunPod（照舊）。"""
    global PLATFORM
    if PLATFORM is None:
        info = platform_info.detect()
        if FAKE and not os.environ.get("IMG3D_PLATFORM"):
            info.update(kind="runpod", why="假模式")
        PLATFORM = info
    return PLATFORM


def on_runpod():
    return plat()["kind"] == "runpod"


def base_url():
    """這台的網址：RunPod 代理（不知道 Pod 編號就是空字串）；一般主機 IMG3D_PUBLIC_URL 或區網位址。"""
    return platform_info.base_url(plat(), PORT, HOST)


def _dur_s(secs):
    secs = int(round(secs))
    return "%d 分 %d 秒" % (secs // 60, secs % 60) if secs >= 60 else "%d 秒" % secs


def setup_notifier():
    global NOTE
    NOTE = notify.Notifier.from_env(TG_FILE, base_url(), log=log, fake=FAKE)
    log("Telegram 通知：%s" % ("開" if NOTE.enabled else "沒設定"))


def _button():
    return ("打開網頁", NOTE.base_url) if NOTE.base_url else None


def on_guard_event(kind, info):
    """閒置自動停機的事件 → Telegram。"""
    if not NOTE.enabled:
        return
    if kind == "warn":
        mins = max(1, int(round(info.get("remaining", 300) / 60)))
        NOTE.send("⚠️ 再 %d 分鐘沒有操作就會自動停機（Stop，作品庫保留）。還要用就打開網頁。" % mins, button=_button())
    elif kind == "stopping":
        if on_runpod():
            NOTE.send("🛑 閒置太久，自動停機（Stop）。作品庫還在。要再用：RunPod 按 Start／重新 Deploy。", wait=True)
        else:
            NOTE.send("🛑 閒置太久，執行停機指令（IMG3D_STOP_CMD）。作品庫還在。", wait=True)
    elif kind == "failed":
        if on_runpod():
            NOTE.send("⚠️ 自動停機失敗，請自己到 RunPod 按 Stop，不然會一直計費（%s）" % info.get("message", ""),
                      button=("打開 RunPod", "https://console.runpod.io/pods"))
        else:
            NOTE.send("⚠️ 自動停機指令失敗（%s）" % info.get("message", ""))


def contact_sheet(paths, size=512):
    """2×2 縮圖拼一張（Telegram 用）。回傳路徑。"""
    import uuid
    ims = []
    for p in paths[:4]:
        try:
            ims.append(Image.open(p).convert("RGB"))
        except OSError:
            pass
    if not ims:
        return None
    half = size // 2
    sheet = Image.new("RGB", (size, size if len(ims) > 2 else half), (255, 255, 255))
    for i, im in enumerate(ims):
        im = ImageOps.contain(im, (half - 4, half - 4))
        x, y = (i % 2) * half, (i // 2) * half
        sheet.paste(im, (x + (half - im.width) // 2, y + (half - im.height) // 2))
    d = os.path.join(OUT_DIR, "_tmp")
    os.makedirs(d, exist_ok=True)
    out = os.path.join(d, "sheet-%s.jpg" % uuid.uuid4().hex[:8])
    sheet.save(out, "JPEG", quality=85)
    return out


def _min_secs():
    try:
        return float(P()["telegram"].get("min_secs", 45))
    except (TypeError, ValueError):
        return 45.0


def note_done(t0, title, ids=(), photos=None, line=None):
    """做完：花的時間 ≥ telegram.min_secs 才傳（短的你一定還在看）。ids = 這次存進作品庫的編號。"""
    if not NOTE.enabled:
        return
    secs = time.time() - t0
    if secs < _min_secs():
        return
    try:
        metas = [m for m in (_detail(g)[1] for g in ids if g) if m]
        if photos is None:
            photos = [os.path.join(OUT_DIR, m["id"], m["files"]["thumb"]) for m in metas if m["files"].get("thumb")]
        if line is None and metas:
            pr = (metas[-1].get("result") or {}).get("print") or {}
            line = "封閉：%s" % ("是" if pr.get("watertight") else "否")
            if pr.get("volume_cm3") is not None:
                line += "、體積 %.1f cm³" % pr["volume_cm3"]
            if pr.get("fits") and not pr["fits"].get("ok"):
                line += "、超過列印範圍"
        photo = None
        if P()["telegram"].get("photo", True) and photos:
            photo = photos[0] if len(photos) == 1 else contact_sheet(photos)
        text = "✅ 完成：%s，%s" % (title, _dur_s(secs))
        if line:
            text += "\n" + line
        NOTE.send(text, photo=photo, button=_button())
    except Exception as e:   # noqa: BLE001 — 通知失敗不能影響結果
        log("Telegram 完成通知失敗：%r" % e)


def note_fail(t0, title, err):
    if not NOTE.enabled or time.time() - t0 < _min_secs():
        return
    msg = str(getattr(err, "message", None) or err).strip().splitlines()
    NOTE.send("❌ 失敗：%s\n%s" % (title, msg[0] if msg else type(err).__name__), button=_button())


def setup_guard():
    global GUARD
    idle_secs = IDLE_MIN * 60
    # 假模式預設不會真的停機；IMG3D_STOP_CMD 可以換成替身指令，IMG3D_FAKE_REAL_STOPPER=1 用真的找 Pod／金鑰流程
    if not on_runpod() and not os.environ.get("IMG3D_STOP_CMD"):
        # 一般主機：沒有「停機」這回事（要的話設 IMG3D_STOP_CMD，例如 systemctl suspend）
        stopper, idle_secs = idle_guard.FakeStopper(), 0
    elif FAKE and not os.environ.get("IMG3D_STOP_CMD") and os.environ.get("IMG3D_FAKE_REAL_STOPPER") != "1":
        stopper = idle_guard.FakeStopper()
    else:
        stopper = idle_guard.RunpodStopper.from_env(RUNPOD_KEY_FILE, log=log)
    GUARD = idle_guard.IdleGuard(idle_secs, stopper, extend_secs=IDLE_EXTEND_MIN * 60, busy_fn=guard_busy, log=log,
                                 on_event=on_guard_event)
    log("閒置自動停機：%s（%s）" % ({"armed": "%.0f 分鐘" % IDLE_MIN, "off": "關閉"}.get(GUARD.state, GUARD.state),
                               GUARD.message or "-"))
    GUARD.start(every=max(1.0, min(10.0, IDLE_TICK)))


@contextlib.contextmanager
def busy():
    """生成期間：自動停機不會發生；正在停機就不讓新的生成開始。"""
    if GUARD is None:
        yield
        return
    job = GUARD.job()
    try:
        job.__enter__()
    except RuntimeError as e:
        raise gr.Error(str(e)) from e
    try:
        yield
    finally:
        job.__exit__(None, None, None)


def _unexpected(e):
    """不是 gr.Error 的例外：完整紀錄寫進 app.log，網頁上只顯示一句中文（不顯示 Traceback）。"""
    import traceback
    log("未預期的錯誤：\n" + traceback.format_exc())
    short = (str(e).strip().splitlines() or [type(e).__name__])[0][:150] or type(e).__name__
    return gr.Error("出錯了：%s。已記在 app.log；到網頁最下面「其他設定」按「下載紀錄包」，把檔案傳回來。" % short, title="出錯了")


def _touching(fn):
    """網頁上任何操作都算「有人在用」（倒數重來）。生成函式是 generator 的要保持是 generator。
    沒處理到的例外一律變成中文的 gr.Error（原因＋已記在 app.log）。"""
    def touch():
        if GUARD is not None:
            GUARD.touch()

    if inspect.isgeneratorfunction(fn):
        @functools.wraps(fn)
        def gen(*a, **k):
            touch()
            try:
                yield from fn(*a, **k)
            except gr.Error:
                raise
            except Exception as e:   # noqa: BLE001
                raise _unexpected(e) from e
            finally:
                touch()
        return gen

    @functools.wraps(fn)
    def plain(*a, **k):
        touch()
        try:
            return fn(*a, **k)
        except gr.Error:
            raise
        except Exception as e:   # noqa: BLE001
            raise _unexpected(e) from e
        finally:
            touch()
    return plain


def wrap_activity(demo, skip):
    for bf in demo.fns.values():
        if bf.fn is not None and bf.fn not in skip:
            bf.fn = _touching(bf.fn)


def _mmss(secs):
    secs = int(round(secs))
    return "%d:%02d" % (secs // 60, secs % 60)


def _dur(minutes):
    return "%.0f 分鐘" % minutes if minutes >= 1 else "%.0f 秒" % (minutes * 60)


def _uptime_secs():
    """這台開機（容器啟動）多久了：/proc/1/stat 第 22 欄（開機後第幾個 tick 啟動）＋/proc/uptime。
    讀不到就用網頁啟動的時間。假模式：IMG3D_FAKE_UPTIME 秒。"""
    fake = os.environ.get("IMG3D_FAKE_UPTIME")
    if fake:
        try:
            return float(fake)
        except ValueError:
            pass
    try:
        with open("/proc/1/stat") as fh:
            st = fh.read()
        start_ticks = float(st[st.rindex(")") + 2:].split()[19])      # 第 22 欄（括號後面從第 3 欄算起）
        with open("/proc/uptime") as fh:
            up = float(fh.read().split()[0])
        age = up - start_ticks / os.sysconf("SC_CLK_TCK")
        if age > 0:
            return age
    except (OSError, ValueError, IndexError):
        pass
    return time.time() - APP_T0


_PREFS_CACHE = {"mtime": None, "data": None}


def _prefs_cached():
    """計時器每 10 秒讀一次：檔案沒改就不重讀。"""
    try:
        mt = os.path.getmtime(PREFS_PATH)
    except OSError:
        mt = None
    if _PREFS_CACHE["data"] is None or mt != _PREFS_CACHE["mtime"]:
        _PREFS_CACHE.update(mtime=mt, data=P())
    return _PREFS_CACHE["data"]


def status_strip():
    """RTX 4090・顯示記憶體 剩 21.3／24 GB・已開機 1:12・約 US$0.83（每小時 $0.69）"""
    parts = []
    if GPU.get("name"):
        parts.append(GPU["name"])
    tot = GPU.get("total_gb")
    if tot:
        v = ARB.vram() if (ARB is not None and "torch" in sys.modules) else None   # 不會為了這個 import torch
        parts.append("顯示記憶體 剩 %.1f／%.0f GB" % (v[0], tot) if v else "顯示記憶體 %.0f GB" % tot)
    up = _uptime_secs()
    parts.append("已開機 %d:%02d" % (up // 3600, (up % 3600) // 60))
    try:
        price = float(_prefs_cached().get("price_usd_hr") or 0)
    except (TypeError, ValueError):
        price = 0.0
    if price > 0:
        parts.append("約 US$%.2f（每小時 $%.2f）" % (up / 3600 * price, price))
    return "・".join(parts)


def idle_view():
    """倒數橫幅＋第二行狀態（顯卡、開機多久、花了多少）。每 IMG3D_IDLE_TICK 秒更新一次；這個本身不算「有人在用」。"""
    btn_label = "延長 %d 分鐘" % round(IDLE_EXTEND_MIN)
    sub = '<div class="idle-sub">%s</div>' % status_strip()
    if GUARD is None or GUARD.state == "off":
        return '<div class="idle">%s</div>' % sub, gr.update(visible=False)
    st = GUARD.status()
    rp = on_runpod()
    keep = "Stop 會保留安裝和作品庫；Terminate 才會刪掉" if rp else "作品庫會保留"
    yourself = "<b>用完記得自己到 RunPod 網站 Stop。</b>" if rp else ""
    if st["state"] == "unavailable":
        return ('<div class="idle idle-note">⚠️ 這台不能自動停機（%s）。%s%s</div>'
                % (st["message"], yourself, sub)), gr.update(visible=False)
    if st["state"] in ("stopped", "stopping"):
        again = "要再用：RunPod 網站按 Start（網頁會自己起來）。" if rp else ""
        return ('<div class="idle idle-stop">🛑 閒置太久，已自動停機%s。%s。%s%s</div>'
                % ("（Stop）" if rp else "", keep, again, sub)), gr.update(visible=False)
    if st["state"] == "failed":
        return ('<div class="idle idle-stop">⚠️ 自動停機失敗：%s。%s'
                '（按「%s」會在時間到時再試一次）%s</div>' % (st["message"], yourself, btn_label, sub)
                ), gr.update(visible=True, value=btn_label)
    if st["busy"]:
        return ('<div class="idle">⏱ 生成中，不會自動停機（做完後重新倒數 %s）%s</div>' % (_dur(st["idle_min"]), sub)
                ), gr.update(visible=True, value=btn_label)
    rem = st["remaining"]
    if rem <= GUARD.warn_secs():
        return ('<div class="idle idle-warn">⚠️ 再 <b>%s</b> 沒有操作就會<b>自動停機</b>（%s）。還要用就按「%s」。%s</div>'
                % (_mmss(rem), keep, btn_label, sub)), gr.update(visible=True, value=btn_label)
    left = "%d 分" % (rem // 60) if rem >= 60 else "%d 秒" % rem
    return ('<div class="idle">⏱ 閒置 %s自動停機（%s作品庫會保留）：還剩 %s%s</div>'
            % (_dur(st["idle_min"]), "Stop，" if rp else "", left, sub)), gr.update(visible=True, value=btn_label)


def idle_load():
    return idle_view()


def idle_extend():
    if GUARD is not None:
        GUARD.extend()
    return idle_view()


# ───────────────────────── 圖片處理 ─────────────────────────

def save_input(path, d, name):
    """照手機 EXIF 轉正，存成 PNG 到這次生成的資料夾，回傳新路徑。"""
    im = ImageOps.exif_transpose(Image.open(path))
    im = im.convert("RGBA") if im.mode in ("RGBA", "LA", "P") else im.convert("RGB")
    im.thumbnail((2000, 2000))
    out = os.path.join(d, name)
    im.save(out)
    return out


def has_real_alpha(im):
    return prep.has_real_alpha(im)


def cutout(path):
    """去背 → RGBA。已經去過背（有透明區）就直接用。BiRefNet（有裝）→ 失敗就 RMBG-1.4。"""
    im = prep.load_image(path)
    if has_real_alpha(im):
        return im.convert("RGBA")
    rgb = im.convert("RGB")
    a, _model, _note = prep.cut_alpha(rgb)
    if a.max() == 0:
        raise gr.Error("去背後什麼都沒剩，換一張主體比較清楚的照片")
    rgb.putalpha(Image.fromarray(a))
    return rgb


def preview_on_white(rgba, size=512):
    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    bg.alpha_composite(rgba)
    im = bg.convert("RGB")
    im.thumbnail((size, size))
    return im


def prep_single(image_path, keep_largest, grow, upscale, thin=0):
    """單張分頁：去背（快取）＋救援設定（thin = 去掉細長的支架 0／1／2）＋檢查。回傳 (RGBA, 檢查, info)。"""
    prep.set_checks(_prefs_cached().get("checks"))      # 改雲端 prefs.json 的門檻，不用重開
    r = prep.raw(image_path, bool(upscale))
    rgba, ck, info = prep.apply(r, bool(keep_largest), int(grow or 0), int(thin or 0))
    if np.asarray(rgba)[..., 3].max() == 0:
        raise gr.Error("去背後什麼都沒剩，換一張主體比較清楚的照片（或把「遮罩縮放」調回 0）")
    return rgba, ck, info


def prep_preview(image_path, keep_largest, grow, upscale, thin=0):
    """上傳圖片（或改救援設定）時馬上去背、檢查，還沒花 3D 的時間就先看得到問題。"""
    if not image_path:
        return None, ""
    with busy():
        try:
            rgba, ck, info = prep_single(image_path, keep_largest, grow, upscale, thin)
        except gr.Error as e:
            return None, "⚠️ " + str(e.message if hasattr(e, "message") else e)
    return preview_on_white(rgba), prep.advice_md(ck, info)


# ───────────────────────── 網格 ─────────────────────────

def fake_mesh(model, preset="fine"):
    """每個模型的假形狀比例不一樣，截圖就看得出是哪個在跑。故意放一些毛病給「列印前整理」修：
    TripoSG 有一顆漂浮碎塊＋重複的面，Hunyuan3D-2.1 頂端破一個洞。草稿的面比較少。"""
    time.sleep(FAKE_SECS * (0.5 if preset == "draft" else 1.0))
    m = trimesh.creation.icosphere(subdivisions=3 if preset == "draft" else 4, radius=0.8)
    m.apply_scale({"triposg": [1.0, 1.3, 0.8], "hunyuan21": [1.2, 1.0, 0.7]}.get(model, [1.0, 1.3, 0.5]))
    if model == "triposg":
        fl = trimesh.creation.icosphere(subdivisions=1, radius=0.06)
        fl.apply_translation([1.5, 0.3, 0])
        m = trimesh.util.concatenate([m, fl])
        m = trimesh.Trimesh(m.vertices, np.vstack([m.faces, m.faces[:30]]), process=False)
    elif model == "hunyuan21":
        m.update_faces(m.triangles_center[:, 1] < 0.6)
        m.remove_unreferenced_vertices()
    return m


SIMPLIFY_FLAGS = {"preservetopology": True, "preservenormal": True, "preserveboundary": True, "boundaryweight": 3,
                  "qualitythr": 1.0}
_SIMPLIFY_WARNED = []


def simplify(mesh, n_faces):
    """pymeshlab 二次誤差簡化（QEM）。第五輪：每個模型都用同一組保護拓樸／法線／邊界的設定
    （跟 Hunyuan 官方 FaceReducer 一樣的濾鏡，但不經過暫存的 PLY 檔）。舊版 pymeshlab 不認得參數 → 退回不帶參數（記一次）。"""
    import pymeshlab
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.asarray(mesh.vertices, dtype=np.float64),
                               face_matrix=np.asarray(mesh.faces, dtype=np.int32)))
    ms.meshing_merge_close_vertices()
    try:
        ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int(n_faces), **SIMPLIFY_FLAGS)
    except Exception as e:   # noqa: BLE001 — pymeshlab 的參數錯誤是它自己的例外型別
        if not _SIMPLIFY_WARNED:
            _SIMPLIFY_WARNED.append(1)
            log("簡化：pymeshlab 不認得保護參數（%r），改用預設值" % e)
        ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int(n_faces))
    cm = ms.current_mesh()
    return trimesh.Trimesh(vertices=cm.vertex_matrix(), faces=cm.face_matrix())


def to_printable(mesh, longest_mm, flat_pct=0.0, info=None):
    """轉成 3D 列印用：Z 朝上、（底部削平）、最長邊 = longest_mm 毫米、底部貼平台、置中。"""
    return pp.to_printable(mesh, longest_mm, flat_pct, info)


def load_glb(path):
    return trimesh.load(path, force="mesh", process=False)


# ───────────────────────── 生成 ─────────────────────────

OTHER_LABELS = {"hunyuan2mv": "Hunyuan3D-2mv", "t2i": "文字轉圖片", "refine": "二次精修（超細）"}


def is_oom(e):
    return type(e).__name__ == "OutOfMemoryError" or "out of memory" in str(e).lower()


def friendly_error(model, e):
    """把各種錯誤轉成給人看的中文。回傳字串。"""
    label = MODEL_INFO.get(model, {}).get("label") or OTHER_LABELS.get(model, model)
    if isinstance(e, gr.Error):
        return str(e.message if hasattr(e, "message") else e)
    if isinstance(e, gpu.WorkerError):
        if e.oom:
            return "%s 顯示記憶體不足。改用草稿或解析度 512 再按一次%s。" % (
                label, "（還是不行就換 48GB 顯卡的 Pod）" if on_runpod() else "")
        if e.died:
            tail = "\n".join(l for l in e.log_tail.splitlines()[-20:] if not l.startswith("====="))
            return ("%s 的背景程式中途結束（其他模型不受影響）。再按一次；還是不行，到最下面「其他設定」按「下載紀錄包」"
                    "傳回來（最後幾行）：\n%s"
                    % (label, tail))
        return "%s 失敗：%s。已記在 app.log；到網頁最下面「其他設定」按「下載紀錄包」，把檔案傳回來。" % (label, e)
    if is_oom(e):
        return "%s 顯示記憶體不足。改用草稿或解析度 512 再按一次。" % label
    return "%s 失敗：%s。已記在 app.log；到網頁最下面「其他設定」按「下載紀錄包」，把檔案傳回來。" % (label, e)


def _vram_reset():
    if FAKE:
        return
    try:
        import torch
        torch.cuda.reset_peak_memory_stats()
    except Exception:   # noqa: BLE001
        pass


def _vram_peak():
    if FAKE:
        return None
    try:
        import torch
        return round(torch.cuda.max_memory_allocated() / 2**30, 2)
    except Exception:   # noqa: BLE001
        return None


STAGES = ["去背", "載入模型", "生成", "修補＋報告", "存檔"]


def stage(progress, frac, i, text=None):
    """進度文字統一成「（2/5）載入模型…」。Gradio 的進度條本身會顯示經過幾秒，不另外計時。"""
    if progress is None:
        return
    progress(frac, desc="（%d/%d）%s…" % (i, len(STAGES), (text or STAGES[i - 1]).rstrip("…")))


def run_model(model, d, rgba, p, progress):
    """回傳 (trimesh, extra)。extra 有 faces_raw、res、stages（load／generate／simplify 秒數）、vram_peak_gb。
    rgba 已存成 d/cutout.png。"""
    cut_path = os.path.join(d, "cutout.png")
    faces = int(p.get("faces") or 0)
    stages = {}

    def sub(lo, hi, i=2):
        return lambda f, desc="": stage(progress, lo + (hi - lo) * float(f), i, desc or STAGES[i - 1])

    t0 = time.time()
    if model == "triposg":
        with ARB.use("triposg", sub(0.15, 0.3)) as pipe:
            stages["load"] = round(time.time() - t0, 2)
            _vram_reset()
            t1 = time.time()
            stage(progress, 0.3, 3, "TripoSG 生成中")
            if FAKE:
                mesh = fake_mesh("triposg", p.get("preset"))
            else:
                _triposg_path()
                from inference_triposg import run_triposg   # TripoSG/scripts/inference_triposg.py
                # 傳去背好的 RGBA：TripoSG 看到有效的透明通道就直接用它，再照官方方式裁切、留白。合約：upstream_contract.py
                mesh = run_triposg(pipe, image_input=cut_path, rmbg_net=get_rmbg(), seed=int(p["seed"]),
                                   num_inference_steps=int(p["steps"]), guidance_scale=float(p["guidance"]),
                                   faces=-1)
            stages["generate"] = round(time.time() - t1, 2)
            vram = _vram_peak()
        raw = len(mesh.faces)
        if faces > 0 and raw > faces and not FAKE:
            stage(progress, 0.8, 3, "簡化網格")
            t2 = time.time()
            mesh = simplify(mesh, faces)
            stages["simplify"] = round(time.time() - t2, 2)
        return mesh, {"faces_raw": raw, "stages": stages, "vram_peak_gb": vram}

    if model == "hunyuan21":
        return run_hy21(d, rgba, p, progress, sub, t0, stages)

    if model == "trellis2":
        raw_ply = os.path.join(d, "raw.ply")
        with ARB.use("trellis", sub(0.1, 0.25)) as w:
            stages["load"] = round(time.time() - t0, 2)
            t1 = time.time()
            stage(progress, 0.25, 3, "TRELLIS.2 生成中")
            r = w.call("run", on_progress=sub(0.25, 0.8, 3), image=cut_path, seed=int(p["seed"]),
                       pipeline_type=p.get("trellis_res") or "1024_cascade",
                       ss_steps=int(p["steps"]), shape_steps=int(p["steps"]),
                       ss_guidance=float(p["guidance"]), shape_guidance=float(p["guidance"]),
                       remesh=bool(p.get("remesh", True)), target_faces=faces, out=raw_ply)
            stages["generate"] = round(time.time() - t1, 2)
        mesh = trimesh.load(raw_ply, process=False)
        os.remove(raw_ply)
        cav = None
        if p.get("remesh", True):
            # 重建外殼的副產品：包在裡面、方向相反的「內層殼」。跟「自動修補」開不開無關，一定要刪
            mesh, cav = pp.drop_cavities(mesh)
            if cav.get("dropped"):
                log("TRELLIS.2：刪掉 %d 個內層殼（面積 %.0f%%）" % (cav["dropped"], 100 * cav.get("area_frac", 0)))
        if faces > 0 and len(mesh.faces) > faces * 1.15 and not FAKE:
            t2 = time.time()
            mesh = simplify(mesh, faces)
            stages["simplify"] = round(time.time() - t2, 2)
        return mesh, {"faces_raw": int(r.get("n_faces_raw", len(mesh.faces))), "res": r.get("res"),
                      "stages": stages, "vram_peak_gb": r.get("vram_peak_gb"), "cavities": cav,
                      "capped": bool(r.get("capped"))}

    raise gr.Error("不認得的模型 %s" % model)


def hy21_input(rgba):
    """Hunyuan3D-2.1 的輸入：prefs prep.preframe（預設開，實驗 E3 決定）→ 先裁好、抗鋸齒縮到 435 px、放在 512 畫布正中間。
    回傳 (RGBA, 紀錄)。cutout.png 不動（評分、精修要用全解析度的那張）。"""
    if not (P().get("prep") or {}).get("preframe", True):
        return rgba, {"mode": "none"}
    try:
        return prep.frame_square(rgba)
    except Exception as e:   # noqa: BLE001 — 裁不了就照原樣
        log("Hunyuan3D-2.1 輸入裁切失敗（照原樣）：%r" % e)
        return rgba, {"mode": "none", "error": repr(e)[:120]}


def hy21_decoder(p):
    """這筆用哪個解碼器：p["decoder"]；舊資料只有 flashvdm（草稿 True）→ flash，不然精細的預設。"""
    return p.get("decoder") or ("flash" if p.get("flashvdm") else hy21.FINE_DECODER)


def run_hy21(d, rgba, p, progress, sub, t0, stages):
    """Hunyuan3D-2.1（第五輪）：取樣 → 存 latent.npy → 解碼 → 簡化到這個品質的面數。回傳 (網格, extra)。"""
    faces = int(p.get("faces") or 0)
    decoder = hy21_decoder(p)
    octree = int(p.get("octree") or 384)
    steps = int(p["steps"])
    framed, finfo = hy21_input(rgba)
    with ARB.use("hunyuan21", sub(0.15, 0.3)) as pipe:
        stages["load"] = round(time.time() - t0, 2)
        _vram_reset()
        t1 = time.time()
        stage(progress, 0.3, 3, "Hunyuan3D-2.1 取樣中")
        on_step = (lambda f: stage(progress, 0.3 + 0.35 * f, 3, "Hunyuan3D-2.1 取樣中")) if progress else None
        if FAKE:
            for i in range(steps):
                if on_step and i % 10 == 9:
                    on_step((i + 1) / float(steps))
            latent = hy21.fake_latent(p["seed"])
        else:
            latent = hy21.sample(pipe, framed, steps, float(p["guidance"]), int(p["seed"]), on_step=on_step)
        stages["sample"] = round(time.time() - t1, 2)
        t2 = time.time()
        stage(progress, 0.68, 3, "Hunyuan3D-2.1 取出網格（%d）" % octree)
        if FAKE:
            if p.get("preset") == "draft":
                mesh = fake_mesh("hunyuan21", "draft")      # 草稿的假形狀照舊（頂端破洞，給修補測）
            else:
                mesh = hy21.fake_decode(latent, octree, p["seed"], FAKE_SECS)
            dinfo = {"octree": octree, "decoder": decoder, "nan_faces": 0, "vram_peak_gb": None}
        else:
            mesh, dinfo = hy21.decode(pipe, latent, octree, decoder, log=log)
            if mesh is None or len(mesh.faces) == 0:
                raise gr.Error("Hunyuan3D-2.1 這次沒有產生出表面，換個種子再試")
        stages["decode"] = round(time.time() - t2, 2)
        stages["generate"] = round(stages["sample"] + stages["decode"], 2)
        vram = _vram_peak()
    raw = len(mesh.faces)
    hy21.save_latent(d, latent)
    if faces > 0 and raw > faces:
        stage(progress, 0.8, 3, "簡化網格")
        t3 = time.time()
        mesh = simplify(mesh, faces)
        stages["simplify"] = round(time.time() - t3, 2)
    lat = {"model": "hunyuan21", "shape": list(latent.shape), "dtype": "float16", "steps": steps,
           "guidance": float(p["guidance"]), "seed": int(p["seed"]), "frame": finfo.get("mode")}
    return mesh, {"faces_raw": raw, "stages": stages, "vram_peak_gb": vram, "flashvdm": decoder == "flash",
                  "decoder": dinfo.get("decoder", decoder), "nan_faces": dinfo.get("nan_faces"), "latent": lat,
                  "frame": finfo}


def photo_for(d):
    for name in ("cutout.png", "cutout-front.png"):
        p = os.path.join(d, name)
        if os.path.exists(p):
            try:
                return Image.open(p).convert("RGBA")
            except OSError:
                return None
    return None


def build_mm():
    """印表機的列印範圍（prefs 的 build_mm，三個數字）；壞掉就 256³。"""
    try:
        b = [float(x) for x in P().get("build_mm") or []]
        if len(b) == 3 and all(x > 0 for x in b):
            return b
    except (TypeError, ValueError):
        pass
    return [256.0, 256.0, 256.0]


def write_outputs(d, meta, mesh, po, secs, extra, progress=None):
    """列印前整理 → 存 GLB／STL／預覽／縮圖，寫 meta.json（最後寫）。回傳 (預覽路徑, 下載清單)。

    po（列印設定）：longest（mm）、repair（修補，預設開）、flat（底部削平 %）、
                   thin（量壁厚，預設開）、render（模型縮圖，預設開）、build（列印範圍，預設讀 prefs）。"""
    gid = meta["id"]
    stages = dict(extra.get("stages") or {})
    longest = float(po.get("longest", 80))
    faces_model = int(len(mesh.faces))
    wt_raw = bool(mesh.is_watertight)
    rinfo = None
    if po.get("repair", True):
        t = time.time()
        fixed, rinfo = pp.repair(mesh, faces_cap=(meta.get("params") or {}).get("faces") or None, log=log)
        stages["repair"] = round(time.time() - t, 2)
        if rinfo.get("changed"):
            raw_name = gid + "-raw.glb"
            mesh.export(os.path.join(d, raw_name))     # 修補前的原樣，修壞了可以拿這個
            meta["files"]["raw"] = raw_name
        mesh = fixed
    level, sinfo = po.get("polish") or "off", None
    if level != "off":
        t = time.time()
        try:
            mesh, sinfo = polish.polish(mesh, level, keep_texture=level == polish.DEFAULT)
        except Exception as e:   # noqa: BLE001 — 磨不了就用沒磨過的
            log("表面磨順失敗：%r" % e)
            sinfo = {"level": level, "skipped": "失敗"}
        stages["polish"] = round(time.time() - t, 2)
    t = time.time()
    glb = gid + ".glb"
    mesh.export(os.path.join(d, glb))
    pinfo = {}
    pm = to_printable(mesh, longest, po.get("flat", 0), pinfo)
    stl = "%s-%dmm.stl" % (gid, int(longest))
    pm.export(os.path.join(d, stl))
    preview, light = None, mesh
    if len(mesh.faces) > PREVIEW_OVER:
        try:
            light = simplify(mesh, PREVIEW_FACES)
        except Exception as e:   # noqa: BLE001 — 預覽失敗不影響成品
            log("預覽簡化失敗：%r" % e)
            light = mesh
    try:
        # 第九輪：每一件都存一份帶平滑法線的給網頁看（沒有法線的，瀏覽器會畫成一格一格）
        render.shaded(light).export(os.path.join(d, "preview.glb"), include_normals=True)
        preview = "preview.glb"
    except Exception as e:   # noqa: BLE001
        log("預覽存檔失敗：%r" % e)
    stages["export"] = round(time.time() - t, 2)
    t = time.time()
    rep = pp.report(pm, thin=False, build=po.get("build") or build_mm())
    if po.get("thin", True):
        # 量壁厚用手機預覽那份（第五輪：40 萬面以上直接量要多 10 秒；它自己也會先簡化到 3 萬面）
        t1 = time.time()
        try:
            rep["thin"] = pp.thickness(pm if light is mesh else to_printable(light, longest, po.get("flat", 0)))
        except Exception as e:   # noqa: BLE001
            rep["thin"] = {"error": str(e)[:200]}
        rep["secs"] = round(rep.get("secs", 0) + time.time() - t1, 2)
    stages["report"] = round(time.time() - t, 2)
    stage(progress, 0.95, 5)
    if po.get("render", True):
        t = time.time()
        try:
            render.model_thumb(light, os.path.join(d, "thumb.jpg"), photo_for(d))   # 有預覽就用預覽（快）
            meta["files"]["thumb"] = "thumb.jpg"
            meta["thumb_kind"] = "render"
        except Exception as e:   # noqa: BLE001 — 縮圖失敗就用原本的照片縮圖
            log("模型縮圖失敗：%r" % e)
        stages["render"] = round(time.time() - t, 2)
    if po.get("score", True) and meta.get("mode") in ("single", "text", "multi"):
        ph = photo_for(d)
        if ph is not None:
            t = time.time()
            model = "hunyuan2mv" if meta.get("mode") == "multi" else meta.get("model")
            sc = scoring.score_mesh(light, ph, model, longest, score_cfg(), watertight=wt_raw, thin=rep.get("thin"))
            stages["score"] = round(time.time() - t, 2)
            if sc.get("error"):
                log("自動評分失敗（%s）：%s" % (gid, sc["error"]))
            else:
                meta["score"] = sc
    preset = (meta.get("params") or {}).get("preset")
    if po.get("score", True) and meta.get("mode") in ("single", "text") and preset not in (None, "draft") and not meta.get("head"):
        t = time.time()
        ph = photo_for(d)
        box = facepick.detect(ph) if ph is not None and not FAKE else None
        if box:                                              # 臉太小 → 說明裡提醒可以把頭單獨重做
            meta["face_seen"] = {"box": [int(b) for b in box], "pct": round(facepick.box_pct(ph, box) or 0, 1)}
        stages["face"] = round(time.time() - t, 2)
    if po.get("detail", preset not in (None, "draft")) and po.get("render", True):
        t = time.time()
        try:
            view = (meta.get("score") or {}).get("view")
            meta["files"]["detail"] = render.detail_sheet(mesh, os.path.join(d, "detail.jpg"), view,   # 用完整的網格
                                                          centre=detail_centre(meta, mesh))
        except Exception as e:   # noqa: BLE001 — 細節圖失敗不影響成品
            log("細節圖失敗：%r" % e)
        stages["detail"] = round(time.time() - t, 2)
    x, y, z = pm.extents
    meta["result"] = {
        "secs": round(secs, 1), "faces": int(len(mesh.faces)), "faces_raw": extra.get("faces_raw"),
        "faces_preview": int(len(light.faces)) if preview and light is not mesh else None,
        "watertight": bool(pm.is_watertight), "size_mm": [round(float(x), 1), round(float(y), 1), round(float(z), 1)],
        "print": rep,
    }
    if pinfo.get("flat"):
        meta["result"]["flat"] = pinfo["flat"]
    if extra.get("res"):
        meta["result"]["res"] = int(extra["res"])
    if extra.get("capped"):
        meta["result"]["capped"] = True
    meta["repair"] = rinfo or {"off": True}
    if sinfo:
        meta["polish"] = sinfo
    meta["print_opts"] = {"longest_mm": longest, "repair": bool(po.get("repair", True)),
                          "flat_pct": float(po.get("flat", 0) or 0)}
    total = sum(v for v in stages.values() if isinstance(v, (int, float)))
    meta["metrics"] = {
        "model": meta.get("model"), "preset": (meta.get("params") or {}).get("preset"),
        "stages_s": stages, "total_s": round(total + float((meta.get("prep") or {}).get("secs") or 0), 2),
        "vram_peak_gb": extra.get("vram_peak_gb"), "flashvdm": extra.get("flashvdm"),
        "faces_raw": extra.get("faces_raw"), "faces_model": faces_model, "faces_final": int(len(mesh.faces)),
        "watertight_before": rinfo["watertight_before"] if rinfo else wt_raw,
        "watertight_after": bool(pm.is_watertight),
        "repair_steps": [s["stage"] for s in (rinfo or {}).get("steps", [])
                         if "error" not in s and "skipped" not in s and "rejected" not in s],
    }
    if extra.get("cavities") is not None:
        meta["metrics"]["cavities"] = extra["cavities"]
    if extra.get("latent"):
        meta["files"]["latent"] = hy21.LATENT_FILE
        meta["latent"] = extra["latent"]
        meta["metrics"]["decoder"] = extra.get("decoder")
        if extra.get("nan_faces"):
            meta["metrics"]["nan_faces"] = extra["nan_faces"]
    if extra.get("frame") and isinstance(meta.get("prep"), dict):
        meta["prep"]["frame"] = extra["frame"]
    meta["files"]["glb"] = glb
    meta["files"]["stl"] = [stl]
    if preview:
        meta["files"]["preview"] = preview
    meta["stl_reports"] = {str(int(longest)): rep}
    store.write_meta(d, meta)
    return entry_view(d, meta), entry_files(d, meta)


def detail_centre(meta, mesh):
    """第六輪：細節圖放大哪裡。這筆（或它修平自／精修自的那筆）做過臉部修平 → 點的那個地方（模型座標）；
    第七輪：臉多試幾次的結果 → 臉的位置；沒有 → None（頭）。"""
    seen, m = set(), meta
    try:
        while m and m.get("id") not in seen:
            seen.add(m.get("id"))
            cn = (m.get("facefix") or {}).get("centre_n")
            if cn is None:
                cn = (m.get("face") or {}).get("centre_n")
            if cn is not None:
                return facefix.denormalise_centre(mesh, cn)
            nxt = m.get("fixed_from") or m.get("refined_from")
            m = _detail(nxt)[1] if nxt else None
    except Exception as e:   # noqa: BLE001 — 細節圖放大的位置找不到就放大頭
        log("細節圖的中心點：%r" % e)
    return None


def score_cfg():
    """自動評分的設定：score.DEFAULTS 蓋上 prefs["score"]（改雲端 prefs.json 就生效）。"""
    return scoring.config(_prefs_cached().get("score"))


def score_cap(meta):
    """縮圖說明用：「82 分」；沒有分數 → 空字串。"""
    sc = meta.get("score") or {}
    return "%.0f分" % sc["total"] if scoring.ok(sc) else ""


def best_line(metas, label):
    """一批／比較的表格下面那一行：誰最高、跟第二名差多少；差不多就說差不多。label(meta) → 「種子 44」。"""
    sc = [(m, m["score"]["total"]) for m in metas if scoring.ok(m.get("score"))]
    if len(sc) < 2:
        return ""
    sc.sort(key=lambda x: -x[1])
    gap = sc[0][1] - sc[1][1]
    if gap <= score_cfg()["tie"]:
        return "\n\n前兩名差不多（差 %.1f 分），自己看一眼比較準。%s" % (gap, scoring.EXPLAIN)
    return "\n\n自動評分最高：%s（比第二名高 %.1f 分）%s" % (label(sc[0][0]), gap, scoring.EXPLAIN)


def star_id(metas):
    """分數最高的那一件（同分取前面的）；沒有分數 → None。"""
    best = None
    for m in metas:
        if scoring.ok(m.get("score")) and (best is None or m["score"]["total"] > best["score"]["total"]):
            best = m
    return best["id"] if best else None


def entry_view(d, meta):
    f = meta["files"].get("preview") or meta["files"].get("glb")
    return os.path.join(d, f) if f else None


def entry_files(d, meta):
    out = []
    if meta["files"].get("glb"):
        out.append(os.path.join(d, meta["files"]["glb"]))
    out += [os.path.join(d, s) for s in meta["files"].get("stl", [])]
    if meta["files"].get("raw"):
        out.append(os.path.join(d, meta["files"]["raw"]))
    return [p for p in out if os.path.exists(p)]


MODE_LABEL = {"single": "單張", "multi": "多張", "text": "文字"}


def result_md(meta, done=True):
    r = meta.get("result", {})
    pr = meta.get("params", {})
    lines = []
    if done:
        s = "**完成**（%s・%s" % (MODE_LABEL.get(meta.get("mode"), ""), meta.get("model_label", ""))
        if pr.get("preset"):
            s += "・%s" % PRESET_LABEL.get(pr["preset"], pr["preset"])
        lines.append(s + "），花了 %.0f 秒　種子 `%s`" % (r.get("secs", 0), pr.get("seed", "?")))
        lines.append("")
    faces = r.get("faces")
    if faces is not None:
        s = "- 面數：%s" % format(faces, ",")
        bits = []
        if r.get("faces_raw") and r["faces_raw"] != faces:
            bits.append("原始 %s" % format(r["faces_raw"], ","))
        if r.get("faces_preview"):
            bits.append("手機預覽 %s" % format(r["faces_preview"], ","))
        if bits:
            s += "（%s）" % "；".join(bits)
        lines.append(s)
    if scoring.ok(meta.get("score")):
        lines.append("- %s%s" % (scoring.line(meta["score"]), scoring.EXPLAIN))
    seen = meta.get("face_seen") or {}
    if 0 < seen.get("pct", 0) < HEAD_TIP_PCT and not meta.get("head"):
        lines.append("- **臉在照片裡只佔 %.0f %%**，模型看不清楚，五官通常會糊掉 → 下面「頭單獨重做」可以把頭另外做清楚，"
                     "臉已經先幫你框好" % seen["pct"])
    if r.get("res"):
        lines.append("- 解析度：%d" % r["res"])
    sm = meta.get("polish") or {}
    if sm and not sm.get("skipped") and sm.get("level") != "off":
        lines.append("- 表面磨順：%s（去掉細波紋和鋸齒，邊角留著；最多移動 %.2f mm）" % (
            polish.LEVEL_ZH[sm["level"]], sm.get("max_pct", 0) / 100.0 * max(r.get("size_mm") or [0])))
    if r.get("capped"):
        lines.append("- TRELLIS.2 原始網格太大，已先簡化到 200 萬面")
    cav = (meta.get("metrics") or {}).get("cavities") or {}
    if cav.get("dropped"):
        lines.append("- 重建外殼：刪掉 %d 個包在裡面的內層殼（看不到，只會讓體積和面數加倍）" % cav["dropped"])
    if r.get("print"):
        lines += pp.report_lines(r["print"], meta.get("repair") if not (meta.get("repair") or {}).get("off") else None,
                                 r.get("flat"))
    else:   # 舊資料
        if r.get("size_mm"):
            x, y, z = r["size_mm"]
            lines.append("- 列印尺寸：寬 %.1f × 深 %.1f × 高 %.1f mm" % (x, y, z))
        if "watertight" in r:
            lines.append("- 封閉（可直接切片）：%s" % ("是" if r["watertight"] else "否（建議先用切片軟體或 Meshmixer 修補）"))
    return "\n".join(lines)


def pick_seed(seed, random_seed):
    return int(np.random.randint(0, 2**31 - 1)) if random_seed else int(seed or 0)


def new_entry(mode, model, group=None):
    os.makedirs(OUT_DIR, exist_ok=True)
    gid, d = store.new_id(OUT_DIR)
    ctl = jobq.current()
    if ctl is not None:      # 在背景工作裡：記下來（做完才算數；做一半被取消／失敗的會清掉）
        ctl.made(gid)
    return d, store.base_meta(gid, mode, model, group)


def prepare_input(image_path, d, cut_cache=None):
    """存原圖 → 去背 → 存 cutout.png、thumb.jpg。回傳 RGBA。"""
    inp = save_input(image_path, d, "input.png")
    if cut_cache and os.path.exists(cut_cache):
        rgba = Image.open(cut_cache).convert("RGBA")
    else:
        rgba = cutout(inp)
    rgba = pad_alpha(rgba)
    rgba.save(os.path.join(d, "cutout.png"))
    store.make_thumb(rgba, os.path.join(d, "thumb.jpg"))
    return rgba


PAD_BELOW = 0.03      # 全透明的像素少於 3% → 四周補透明邊
PAD_FRAC = 0.10       # 補的寬度：長邊的 10%


def pad_alpha(rgba):
    """主體塞滿整張圖時（全透明 < 3%），TripoSG 會認為透明通道「無效」，改用 RMBG-1.4 重新去背原圖，
    我們的去背和救援設定就白做了。四周補一圈透明邊就好（三個模型都會自己照透明通道裁切，不影響其他）。"""
    a = np.asarray(rgba.getchannel("A"))
    if a.size == 0 or (a == 0).mean() >= PAD_BELOW:
        return rgba
    border = max(1, int(round(max(rgba.size) * PAD_FRAC)))
    return ImageOps.expand(rgba, border, fill=(255, 255, 255, 0))


def store_input(image_path, d, rgba):
    """單張分頁：原圖、前處理好的去背圖、暫時的照片縮圖（生成完會換成模型縮圖）。回傳存下來的去背圖。"""
    save_input(image_path, d, "input.png")
    rgba = pad_alpha(rgba)
    rgba.save(os.path.join(d, "cutout.png"))
    store.make_thumb(rgba, os.path.join(d, "thumb.jpg"))
    return rgba


def model_params(model, steps, guidance, octree, tres, remesh, faces, seed, preset="fine"):
    """faces = 滑桿的值；存的 p["faces"] 是這個品質真正的面數（face_budget），p["faces_ui"] 是滑桿。"""
    preset = preset or "fine"
    p = {"seed": int(seed), "steps": int(steps), "guidance": float(guidance), "faces": face_budget(preset, faces),
         "faces_ui": int(faces or 0), "preset": preset}
    if model == "hunyuan21":
        p["octree"] = int(octree)
        p["decoder"] = PRESETS["hunyuan21"].get(preset, {}).get("decoder", hy21.FINE_DECODER)
        p["flashvdm"] = p["decoder"] == "flash"
    if model == "trellis2":
        p["trellis_res"] = tres
        p["remesh"] = bool(remesh)
    return p


def fine_params(model, seed, faces, remesh=True):
    """「精細」預設值（比較、用精細模式重做）。"""
    info = MODEL_INFO[model]
    f = PRESETS[model]["fine"]
    return model_params(model, f.get("steps", info["steps"]), info["guidance"], f.get("octree", 384),
                        f.get("tres", "1024_cascade"), remesh, faces, seed, "fine")


def polish_level():
    lv = P().get("polish")
    return lv if lv in polish.LEVELS else polish.DEFAULT


def print_opts(longest, repair, flat, smooth=None):
    """smooth = 表面磨順的力度；None = 照「其他設定」。從做好的作品改出來的（換頭、修平）要傳 "off"，不然會磨兩次。"""
    return {"longest": float(longest), "repair": bool(repair), "flat": float(flat or 0), "polish": smooth or polish_level()}


def generate_one(model, d, meta, rgba, p, po, progress):
    """跑一個模型並存檔。失敗就把資料夾刪掉再丟錯。回傳 (預覽, 檔案, 說明)。"""
    if model not in AVAILABLE:
        shutil.rmtree(d, ignore_errors=True)
        raise gr.Error("%s 這台沒有安裝" % MODEL_INFO.get(model, {}).get("label", model))
    meta["params"] = p
    meta["views"] = meta.get("views") or ["front"]
    meta["files"]["thumb"] = "thumb.jpg"
    t0 = time.time()
    try:
        mesh, extra = run_model(model, d, rgba, p, progress)
        stage(progress, 0.85, 4)
        view, files = write_outputs(d, meta, mesh, po, time.time() - t0, extra, progress)
    except Exception as e:
        shutil.rmtree(d, ignore_errors=True)
        log("%s 失敗：%r" % (model, e))
        if is_oom(e) and ARB is not None:
            ARB._empty_cache()      # 主程式裡的模型 OOM：把這次的暫存釋放掉，下一個種子才有空間
        if isinstance(e, gr.Error):
            raise
        raise gr.Error(friendly_error(model, e), duration=None, title="出錯了") from e
    info = result_md(meta) + "\n\n已存進「作品庫」（`%s`）。" % meta["id"] + next_step(meta)
    return view, files, info


NEXT_BATCH = "\n\n**下一步**：點上面的縮圖 → 「✓ 保留並用精細重做」"
NEXT_FINE = "\n\n**下一步**：下載 STL，或到作品庫換尺寸／切成兩半／列印分析"
NEXT_DRAFT = "\n\n**下一步**：喜歡就按「用精細模式重做這個種子」，不喜歡就換種子再按一次"


def next_step(meta):
    return NEXT_DRAFT if (meta.get("params") or {}).get("preset") == "draft" else NEXT_FINE


def _hide():
    return gr.update(visible=False)


_AUTO_CACHE = {"t": 0.0, "v": None}


def resolve_model(model):
    """「自動」→ 依作品庫的評分／保留挑模型（快取 60 秒）。回傳 (模型, 中文理由)；不是自動就 (model, "")。"""
    if model != AUTO:
        return model, ""
    now = time.time()
    if _AUTO_CACHE["v"] is None or now - _AUTO_CACHE["t"] > 60 or _AUTO_CACHE["v"][0] not in AVAILABLE:
        try:
            entries = store.list_entries(OUT_DIR)
        except Exception:   # noqa: BLE001
            entries = []
        _AUTO_CACHE.update(t=now, v=store.preferred_model(entries, AVAILABLE, list(MODEL_INFO)))
    return _AUTO_CACHE["v"]


def auto_second(model, was, meta, image_path, rgba, pinfo, preset, faces, seed, remesh, po, progress):
    """「自動」第一個不夠像：用另一個模型再做一次。兩件都留在作品庫、同一組，比較不像的標成候選。
    回傳 (預覽, 檔案, 說明, meta, 一句話)；第二個沒有比較好 → 前四個是 None；失敗 → None（第一個照樣有）。"""
    a = meta["score"]
    log("自動：%s 的輪廓只有 %.1f 分，換 %s 再做一次" % (was, a["sil"], model))
    d2, m2 = new_entry("single", model)
    m2.update(group=meta["id"], prep=pinfo)
    store_input(image_path, d2, rgba)
    try:
        out = generate_one(model, d2, m2, rgba, auto_params(model, preset, faces, seed, remesh), po,
                           lambda f, desc="": progress(0.6 + 0.4 * float(f), desc="換 %s 再試　%s" % (_label(model), desc)))
    except Exception as e:   # noqa: BLE001 — 第一個已經做好了，不要因為第二個失敗就整件失敗
        log("自動：第二個模型失敗，用第一個：%r" % e)
        return None
    b = m2.get("score") or {}
    better = scoring.better(b, a) > 0
    lose = meta if better else m2
    for m, d in ((meta, store.entry_dir(OUT_DIR, meta["id"])), (m2, d2)):
        m["group"] = meta["id"]
        m["candidate"] = m is lose
        store.write_meta(d, m)
    note = "第一個（%s）的輪廓只有 %.0f 分，所以又用 %s 做了一次（%.0f 分）→ 留 **%s**；另一個在作品庫「候選」" % (
        _label(was), a["sil"], _label(model), b.get("sil") or 0, _label(model if better else was))
    if not better and (b.get("sil") or 0) > a["sil"]:      # 輪廓比較像卻沒留：說清楚，不然看起來像挑錯
        note += "（它的輪廓比較像，但要扣分：%s，扣完沒有比較好）" % (scoring.pen_text(b.get("pen_why")) or "差距太小")
    return tuple(out) + (m2, note) if better else (None, None, None, None, note)


AUTO_NO_RATING = "還沒有評分"          # store.preferred_model 沒有評分可以參考時，理由的開頭
AUTO_RETRY = 95.0                       # 「自動」做完，輪廓分數低於這個 → 另一個模型也做一次、留比較像的


def auto_by_picture(why):
    """「自動」現在是不是我們決定（還沒有評分可以參考、兩個模型都有）。"""
    return why.startswith(AUTO_NO_RATING) and "triposg" in AVAILABLE and "hunyuan21" in AVAILABLE


def auto_first(model, why, preset):
    """沒有評分可以參考時先用哪個。第九輪 14 張圖實測：Hunyuan3D-2.1 的表面比較滑順、臉比較像、站得正（TripoSG 的馬克杯
    分數高，表面卻有小坑、整個是歪的）；草稿要快，照舊 TripoSG。回傳 (模型, 理由)。"""
    if preset == "draft" or not auto_by_picture(why):
        return model, why
    return "hunyuan21", "表面比較滑順、臉比較像"


def auto_other(model, meta, preset):
    """「自動」做完一個：輪廓不夠像 → 回傳另一個可以試的模型；夠像、草稿、沒有分數 → None。"""
    sil = (meta.get("score") or {}).get("sil")
    other = {"triposg": "hunyuan21", "hunyuan21": "triposg"}.get(model)
    if preset == "draft" or sil is None or sil >= AUTO_RETRY or other not in AVAILABLE:
        return None
    return other


def auto_params(model, preset, faces, seed, remesh=True):
    """「自動」不看進階設定：步數、guidance、網格解析度、TRELLIS.2 解析度都用該模型、該品質的建議值。"""
    info = MODEL_INFO[model]
    f = PRESETS[model].get(preset or "draft", {})
    p = model_params(model, f.get("steps", info["steps"]), info["guidance"], f.get("octree", 384),
                     f.get("tres", "1024_cascade"), remesh, faces, seed, preset or "draft")
    p["auto"] = True
    return p


def remember_ui(model, preset, count, longest_mm, faces, flat, repair, rnd):
    """按「生成」時記下用了什麼（存在雲端 prefs.json，換 Pod、換網址都在）。面數存成 print_faces（第五輪）。"""
    try:
        prefs.save(PREFS_PATH, {"ui": {"model": model, "preset": preset or "draft", "count": int(count or 1),
                                       "size_mm": int(round(float(longest_mm or 80))),
                                       "print_faces": int(faces or 0),
                                       "flat": float(flat or 0), "repair": bool(repair), "rnd": bool(rnd)}}, log=log)
    except Exception as e:   # noqa: BLE001
        log("存設定失敗：%r" % e)


def _label(model):
    return MODEL_INFO.get(model, {}).get("label") or OTHER_LABELS.get(model, model)


def generate_single(image_path, model, faces, longest_mm, steps, guidance, octree, tres, remesh, seed, random_seed,
                    preset, count, repair, flat, keep_largest, grow, upscale, thin=0, progress=gr.Progress()):
    """單張圖片。count > 1 = 一次產生幾個（種子依序 +1），每個都存進作品庫、標成「候選」，點一個保留。
    model 可以是「auto」（依評分挑）。
    輸出：預覽、檔案、說明、種子、去背圖、檢查、比較選單、比較狀態、候選圖、候選狀態、目前作品 id、保留鈕、重做鈕、
         保留並精細重做鈕。"""
    if not image_path:
        raise gr.Error("請先上傳一張圖片")
    t0 = time.time()
    n = max(1, min(4, int(count or 1)))
    remember_ui(model, preset, n, longest_mm, faces, flat, repair, random_seed)
    auto = model == AUTO
    model, why = resolve_model(model)
    if auto:
        model, why = auto_first(model, why, preset)
        log("自動選模型：%s（%s）" % (model, why))
    seed = pick_seed(seed, random_seed)
    title = "%s %s" % (_label(model), PRESET_LABEL.get(preset, ""))

    def params(s_):
        if auto:
            return auto_params(model, preset, faces, s_, remesh)
        return model_params(model, steps, guidance, octree, tres, remesh, faces, s_, preset)

    auto_md = "\n\n自動選了 **%s**：%s" % (_label(model), why) if auto else ""
    try:
        with busy():
            stage(progress, 0.02, 1)
            rgba, ck, pinfo = prep_single(image_path, keep_largest, grow, upscale, thin)
            cut, adv = preview_on_white(rgba), prep.advice_md(ck, pinfo)
            po = print_opts(longest_mm, repair, flat)
            if n == 1:
                d, meta = new_entry("single", model)
                store_input(image_path, d, rgba)
                meta["prep"] = pinfo
                p = params(seed)
                first = (lambda f, desc="": progress(float(f) * 0.6, desc=desc)) if auto and preset != "draft" else progress
                view, files, info = generate_one(model, d, meta, rgba, p, po, first)
                other = auto_other(model, meta, preset) if auto else None
                if other:
                    res = auto_second(other, model, meta, image_path, rgba, pinfo, preset, faces, seed, remesh, po, progress)
                    if res:
                        view, files, info, meta, note = res if res[0] is not None else (view, files, info, meta, res[4])
                        auto_md += "\n\n" + note
                yield (view, files, info + auto_md, seed, cut, adv, _hide(), {}, _hide(), None, meta["id"],
                       _hide(), gr.update(visible=preset == "draft"), _hide())
                note_done(t0, title, [meta["id"]])
                return

            rows, ids, metas = [], [], []
            group, cur, files = None, None, []

            def table():
                out = ["**一次 %d 個**（%s・%s，種子 %d–%d）" % (n, _label(model), PRESET_LABEL.get(preset, ""), seed,
                                                           seed + n - 1),
                       "", "| 種子 | 結果 | 評分 |", "|---|---|---|"] + rows
                out += ["", "沒保留的會在作品庫標成「候選」，之後可以一次刪掉。"]
                best = best_line(metas, lambda m: "種子 %s" % m["params"].get("seed"))
                return "\n".join(out) + best + auto_md + (NEXT_BATCH if preset == "draft" else
                                                          "\n\n**下一步**：點上面的縮圖預覽 → 「✓ 保留這個」")

            def gal():
                return gr.update(value=batch_items(ids), visible=True)

            for i in range(n):
                s_ = seed + i
                d, meta = new_entry("single", model)
                group = group or meta["id"]
                meta.update(group=group, candidate=True, batch={"index": i, "size": n})
                meta["prep"] = pinfo
                store_input(image_path, d, rgba)
                p = params(s_)

                def prog(f, desc="", _i=i):
                    progress((_i + float(f)) / n, desc="第 %d／%d 個 %s" % (_i + 1, n, desc))

                try:
                    view, fs, _ = generate_one(model, d, meta, rgba, p, po, prog)
                except Exception as e:   # noqa: BLE001 — 一個失敗不影響其他種子
                    rows.append("| %d | 失敗：%s | — |" % (s_, friendly_error(model, e).splitlines()[0].replace("|", "／")))
                    yield (cur, files, table(), seed, cut, adv, _hide(), {}, gal(), {"ids": ids}, None, _hide(),
                           _hide(), _hide())
                    continue
                r = meta["result"]
                rows.append("| %d | %.0f 秒・%s 面・封閉%s | %s |" % (s_, r["secs"], format(r["faces"], ","),
                                                                  "是" if r["watertight"] else "否",
                                                                  score_cap(meta) or "—"))
                ids.append(meta["id"])
                metas.append(meta)
                cur, files = view, fs
                yield (cur, files, table(), seed, cut, adv, _hide(), {}, gal(), {"ids": list(ids)}, meta["id"],
                       _hide(), _hide(), _hide())
            if not ids:
                raise gr.Error("%d 個都失敗了，看上面的表格" % n)
        note_done(t0, "%s × %d（%d 個成功）" % (title, n, len(ids)), ids)
    except Exception as e:
        note_fail(t0, title, e)
        raise


def batch_select(state, evt: gr.SelectData):
    """點一個候選：預覽它（還沒保留）。"""
    ids = (state or {}).get("ids") or []
    i = evt.index if evt is not None else None
    if isinstance(i, (list, tuple)):
        i = i[0]
    if i is None or not 0 <= int(i) < len(ids):
        return None, [], "", None, _hide(), _hide(), _hide()
    gid = ids[int(i)]
    d, meta, _ = _detail(gid)
    if not meta:
        return None, [], "這個已經刪掉了", None, _hide(), _hide(), _hide()
    draft = (meta.get("params") or {}).get("preset") == "draft"
    cand = bool(meta.get("candidate"))
    md = result_md(meta) + "\n\n" + ("**候選**：按「✓ 保留這個」留下" + ("，或「✓ 保留並用精細重做」一次做完。" if draft else "。")
                                     if cand else "✓ 已保留")
    return (entry_view(d, meta), entry_files(d, meta), md, gid, gr.update(visible=cand),
            gr.update(visible=draft), gr.update(visible=cand and draft))


def batch_keep(gid, state):
    """保留目前預覽的候選。回傳 (候選圖, 說明, 保留鈕, 保留並精細重做鈕)。"""
    d, meta, _ = _detail(gid)
    if not meta:
        raise gr.Error("先點一個縮圖")
    meta = store.update_meta(OUT_DIR, gid, candidate=False, picked=True)
    items = []
    for x in (state or {}).get("ids") or []:
        dd, mm, _ = _detail(x)
        if mm:
            cap = ("✓ " if not mm.get("candidate") else "") + "種子 %s" % mm["params"].get("seed")
            items.append((os.path.join(dd, mm["files"]["thumb"]), cap))
    md = result_md(meta) + "\n\n✓ 已保留。其他沒保留的在作品庫標成「候選」，可以按「刪除未選的候選」一次清掉。"
    return gr.update(value=batch_items((state or {}).get("ids")), visible=True), md, _hide(), _hide()


def _faces_ui(pr):
    """這筆當初的滑桿值；舊資料（第五輪以前，faces 多半是預設的 5 萬）→ 現在設定的列印面數。"""
    if pr.get("faces_ui") is not None:
        return int(pr["faces_ui"])
    return ui_faces(P()["ui"])


def refine_entry(gid, longest_mm=None, progress=None):
    """用精細模式、同一個種子、同一張去背圖重做一次 → 新的一筆（同一組）。回傳 (預覽, 檔案, 說明, 新 id)。"""
    d, meta, _ = _detail(gid)
    if not meta:
        raise gr.Error("找不到這筆作品")
    pr = meta.get("params") or {}
    model = "hunyuan2mv" if meta.get("mode") == "multi" else meta.get("model")
    if pr.get("preset") == "fine":
        raise gr.Error("這筆已經是精細模式了")
    if model not in AVAILABLE and model != "hunyuan2mv":
        raise gr.Error("%s 這台沒有安裝" % meta.get("model_label", model))
    po = dict(meta.get("print_opts") or {})
    po = print_opts(longest_mm or po.get("longest_mm", 80), po.get("repair", True), po.get("flat_pct", 0))
    seed = int(pr.get("seed", 0))
    prog = progress or (lambda *a, **k: None)
    group = meta.get("group") or gid
    if model == "hunyuan2mv":
        views = {}
        for t, _lbl in VIEWS:
            p = os.path.join(d, "cutout-%s.png" % t)
            if os.path.exists(p):
                views[t] = Image.open(p).convert("RGBA")
        if "front" not in views:
            raise gr.Error("這筆沒有存去背圖，不能重做")
        f = PRESETS["hy2mv"]["fine"]
        nd, nmeta = new_entry("multi", "hunyuan2mv", group)
        for t in views:
            for name in ("input-%s.png" % t, "cutout-%s.png" % t):
                if os.path.exists(os.path.join(d, name)):
                    shutil.copy(os.path.join(d, name), os.path.join(nd, name))
        nmeta["refined_from"] = gid
        nmeta["prep"] = meta.get("prep")
        params = {"seed": seed, "steps": f["steps"], "guidance": float(pr.get("guidance", 5.0)), "octree": f["octree"],
                  "faces": face_budget("fine", _faces_ui(pr)), "faces_ui": _faces_ui(pr), "preset": "fine"}
        view, files, info = run_multi(nd, nmeta, views, params, po, prog)
        return view, files, info, nmeta["id"]
    cut = os.path.join(d, "cutout.png")
    if not os.path.exists(cut):
        raise gr.Error("這筆沒有存去背圖，不能重做")
    rgba = Image.open(cut).convert("RGBA")
    nd, nmeta = new_entry(meta.get("mode") or "single", model, group)
    for name in ("input.png", "cutout.png", "thumb.jpg"):
        if os.path.exists(os.path.join(d, name)):
            shutil.copy(os.path.join(d, name), os.path.join(nd, name))
    nmeta.update(refined_from=gid, prep=meta.get("prep"), text=meta.get("text"))
    p = fine_params(model, seed, _faces_ui(pr), pr.get("remesh", True))
    view, files, info = generate_one(model, nd, nmeta, rgba, p, po, prog)
    return view, files, info + "\n\n（用精細模式重做 `%s` 的種子 %d）" % (gid, seed), nmeta["id"]


SAME_MM = 0.05      # 更細跟精細的表面差（95 % 的點）小於這個 → 「幾乎一樣」（prefs score.same_mm 可以改）


def finer_verdict(delta, same_mm=None):
    """更細跟精細比：表面差多少（給人看的一句）。回傳 (better?, 句子)。"""
    same = float(same_mm if same_mm is not None else (P().get("score") or {}).get("same_mm", SAME_MM))
    p95 = float((delta or {}).get("p95_mm") or 0.0)
    if p95 < same:
        return False, "更細跟精細幾乎一樣（95 %% 的表面相差不到 %.2f mm）→ 留精細，檔案比較小" % same
    return True, "跟精細比，表面最多差 %.2f mm（95 %% 的點在這以內）" % p95


def can_redecode(meta, d=None):
    """「再細一級」：Hunyuan3D-2.1 精細、有存 latent.npy、這台有裝。"""
    if not meta or meta.get("model") != "hunyuan21" or "hunyuan21" not in AVAILABLE:
        return False
    if (meta.get("params") or {}).get("preset") != "fine" or not meta["files"].get("latent"):
        return False
    d = d or store.entry_dir(OUT_DIR, meta["id"])
    return bool(d and os.path.exists(os.path.join(d, meta["files"]["latent"])))


def redecode_entry(gid, level="finer", longest_mm=None, progress=None):
    """再細一級：同一個 latent（同一個形狀）用 768 重新取網格 → 同一組的新一筆。不取樣，只花解碼和存檔的時間。
    回傳 (預覽, 檔案, 說明, 新 id)。顯示記憶體不足 → 新的那筆刪掉，原本的不動。"""
    d, meta, _ = _detail(gid)
    if not meta:
        raise gr.Error("找不到這筆作品")
    if not can_redecode(meta, d):
        if meta.get("model") != "hunyuan21":
            raise gr.Error("只有 Hunyuan3D-2.1 的作品可以再細一級（要有存下來的形狀 latent.npy）")
        if (meta.get("params") or {}).get("preset") != "fine":
            raise gr.Error("先用精細模式做一次，再按「再細一級」")
        raise gr.Error("這筆沒有存形狀（latent.npy，第五輪以前做的），不能再細一級；用精細模式重做一次就有")
    pr = dict(meta.get("params") or {})
    po = dict(meta.get("print_opts") or {})
    po = print_opts(longest_mm or po.get("longest_mm", 80), po.get("repair", True), po.get("flat_pct", 0))
    prog = progress or (lambda *a, **k: None)
    latent = hy21.load_latent(d)
    nd, nmeta = new_entry(meta.get("mode") or "single", "hunyuan21", meta.get("group") or gid)
    for name in ("input.png", "cutout.png", "thumb.jpg", hy21.LATENT_FILE):
        if os.path.exists(os.path.join(d, name)):
            shutil.copy(os.path.join(d, name), os.path.join(nd, name))
    f = PRESETS["hunyuan21"][level]
    p = dict(pr, preset=level, octree=f["octree"], decoder=f["decoder"], faces=face_budget(level, _faces_ui(pr)),
             faces_ui=_faces_ui(pr))
    p.pop("auto", None)
    nmeta.update(refined_from=gid, prep=meta.get("prep"), text=meta.get("text"), params=p, views=["front"])
    nmeta["files"]["thumb"] = "thumb.jpg"
    for k in ("auto",):
        if meta.get(k):
            nmeta[k] = dict(meta[k], rung=level, best=False)
    t0 = time.time()
    stages = {}
    try:
        with ARB.use("hunyuan21", lambda fr, desc="": stage(prog, 0.05 + 0.2 * float(fr), 2, desc)) as pipe:
            stages["load"] = round(time.time() - t0, 2)
            _vram_reset()
            t1 = time.time()
            stage(prog, 0.3, 3, "同一個形狀用 %d 重新取網格" % f["octree"])
            if FAKE:
                same = os.environ.get("IMG3D_FAKE_FINER_SAME") == "1"
                mesh = hy21.fake_decode(latent, 512 if same else f["octree"], pr.get("seed", 0), FAKE_SECS)
                dinfo = {"decoder": f["decoder"], "nan_faces": 0}
            else:
                mesh, dinfo = hy21.decode(pipe, latent, f["octree"], f["decoder"], log=log)
            stages["decode"] = round(time.time() - t1, 2)
            stages["generate"] = stages["decode"]
            vram = _vram_peak()
        raw = len(mesh.faces)
        if p["faces"] > 0 and raw > p["faces"]:
            stage(prog, 0.7, 3, "簡化網格")
            t2 = time.time()
            mesh = simplify(mesh, p["faces"])
            stages["simplify"] = round(time.time() - t2, 2)
        lat = dict(meta.get("latent") or {}, model="hunyuan21")
        stage(prog, 0.8, 4)
        view, files = write_outputs(nd, nmeta, mesh, po, time.time() - t0,
                                    {"faces_raw": raw, "stages": stages, "vram_peak_gb": vram,
                                     "decoder": dinfo.get("decoder"), "nan_faces": dinfo.get("nan_faces"),
                                     "latent": lat}, prog)
    except Exception as e:
        shutil.rmtree(nd, ignore_errors=True)
        log("再細一級失敗：%r" % e)
        if is_oom(e) and ARB is not None:
            ARB._empty_cache()
        if is_oom(e) or (isinstance(e, gpu.WorkerError) and e.oom):
            raise gr.Error("更細這一級顯示記憶體不足，精細那一件還在", duration=None, title="記憶體不足") from e
        if isinstance(e, gr.Error):
            raise
        raise gr.Error(friendly_error("hunyuan21", e), duration=None, title="出錯了") from e
    # 跟精細那一件比：表面差多少（mm，照列印尺寸）
    try:
        import score
        old = load_glb(os.path.join(d, meta["files"]["glb"]))
        delta = score.geom_delta(old, load_glb(os.path.join(nd, nmeta["files"]["glb"])), po["longest"])
    except Exception as e:   # noqa: BLE001
        log("更細的差距量不出來：%r" % e)
        delta = None
    better, why = finer_verdict(delta)
    nmeta = store.update_meta(OUT_DIR, nmeta["id"], redecode={"from": gid, "octree": f["octree"], "delta": delta,
                                                              "better": better, "why": why}) or nmeta
    info = (result_md(nmeta) + "\n\n已存進「作品庫」（`%s`）。" % nmeta["id"] +
            "\n\n**再細一級**（同一個形狀，網格 %d）：%s" % (f["octree"], why) + NEXT_FINE)
    return view, files, info, nmeta["id"]


def redecode_current(gid, longest_mm, progress=gr.Progress()):
    """單張分頁的「再細一級（同一個形狀）」（背景工作 redecode）。輸出跟 refine_current 一樣。"""
    if not gid:
        raise gr.Error("先生成一個（或點一個候選）")
    t0 = time.time()
    try:
        with busy():
            view, files, info, nid = redecode_entry(gid, "finer", longest_mm, progress)
    except Exception as e:
        note_fail(t0, "再細一級", e)
        raise
    note_done(t0, "再細一級", [nid])
    return view, files, info, nid, _hide(), _hide(), _hide()


def gallery_redecode(gid, mm, progress=gr.Progress()):
    """作品庫的「再細一級」（背景工作 gredecode）。回傳新的一筆的 id。"""
    if not gid:
        raise gr.Error("先點一個作品")
    t0 = time.time()
    try:
        with busy():
            _v, _f, _i, nid = redecode_entry(gid, "finer", mm, progress)
    except Exception as e:
        note_fail(t0, "再細一級", e)
        raise
    note_done(t0, "再細一級", [nid])
    return nid


# ───────────────────────── 二次精修（「超細」，第二階段） ─────────────────────────

def refine_settings(total_gb=None):
    """這張卡用哪一級設定。回傳 (設定, 說明或 None)。顯示記憶體不到 REFINE_MIN_GB → 一開始就用省記憶體的那一級。"""
    tot = total_gb if total_gb is not None else GPU.get("total_gb")
    if tot is not None and float(tot) < REFINE_MIN_GB:
        return dict(REFINE_REDUCED), "這張卡 %.0f GB，用省記憶體的設定（還沒實測過）" % float(tot)
    return dict(REFINE_DEFAULT), None


def can_ultra(meta, d=None):
    """「二次精修（超細）」能不能用在這一筆。回傳 (可以?, 不行的原因)。不管有沒有裝（那個另外說）。"""
    if not meta:
        return False, "找不到這筆作品"
    pr = meta.get("params") or {}
    if pr.get("preset") == "ultra":
        return False, "這筆已經是二次精修（超細）的結果了"
    if meta.get("head"):
        return False, "這件的頭是單獨做的，整件再精修會把臉蓋掉。要精修就先精修身體，再做「頭單獨重做」。"
    if meta.get("mode") not in ("single", "text") or meta.get("model") not in REFINE_MODELS:
        return False, "二次精修只能用在單張圖片的結果（Hunyuan3D-2.1、TripoSG、TRELLIS.2）"
    if not meta.get("files", {}).get("glb"):
        return False, "這筆沒有網格"
    d = d or store.entry_dir(OUT_DIR, meta["id"])
    if not d or not os.path.exists(os.path.join(d, "cutout.png")):
        return False, "這筆沒有存去背圖，不能精修"
    if not os.path.exists(os.path.join(d, meta["files"]["glb"])):
        return False, "這筆的網格檔不見了"
    return True, ""


def ultra_typical(n=5):
    """二次精修花多久（秒）：作品庫裡最近 n 次的中位數；少於 2 次 → 用實驗 R1 量的數字。回傳 (秒, 次數)。"""
    xs = []
    for m in store.list_entries(OUT_DIR):
        u = m.get("ultra") or {}
        if u.get("secs_total") and not u.get("face") and not u.get("tiles"):     # 臉多試幾次、分格精修的另外算
            xs.append(float(u["secs_total"]))
        if len(xs) >= n:
            break
    if len(xs) < 2:
        return float(autoopt.GUESS["ultra"]), len(xs)
    import statistics
    return statistics.median(xs), len(xs)


def _cost_md(secs):
    """「、約 US$0.04（NT$1）」；沒有設定每小時多少錢 → 空字串。"""
    try:
        price = float(P().get("price_usd_hr") or 0)
    except (TypeError, ValueError):
        price = 0.0
    if price <= 0:
        return ""
    usd = secs / 3600.0 * price
    return "、約 US$%.2f（NT$%.0f）" % (usd, usd * float((P().get("auto") or {}).get("usd_twd") or 32.0))


def ultra_plan_md(meta):
    """按鈕旁邊那一行：多久、多少錢、會做什麼；沒裝 → 怎麼裝；這筆不能用 → 為什麼。"""
    if not meta or (meta.get("params") or {}).get("preset") == "ultra":
        return ""
    ok, why = can_ultra(meta)
    if not REFINE_OK:
        return ULTRA_MISSING if ok else ""
    if not ok:
        return why if meta.get("mode") in ("single", "text") else ""
    secs, n = ultra_typical()
    t = "約 %d 分鐘%s" % (max(1, round(secs / 60.0)), "（依你之前 %d 次）" % n if n >= 2 else
                        "（RTX 3090 上量的，第一次是估的）")
    t += _cost_md(secs)
    _st, note = refine_settings()
    extra = ""
    if meta.get("model") == "trellis2":
        extra = "（TRELLIS.2 的結果方向不一定跟照片對齊，精修效果沒有驗證過）"
    elif meta.get("model") == "triposg":
        extra = "（實機只在 Hunyuan3D-2.1 的結果上試過）"
    if (meta.get("params") or {}).get("preset") == "draft":
        extra += "（草稿比較粗，先用精細做一次再精修比較好）"
    px = subject_px_line(subject_px(store.entry_dir(OUT_DIR, meta["id"])))
    return ("**二次精修（超細）**：用同一張照片、另一個專門補細節的模型，在這個形狀上再算一次細節"
            "（不是模型學會了什麼）。%s。整張顯卡都要用，這段時間不能做別的。原本這件會留著，做好會並排比較。"
            "偶爾會跑掉（憑空長出東西），量到就自動換種子重做一次，時間加倍。%s%s%s"
            % (t, ("（%s）" % note) if note else "", extra, ("\n\n" + px) if px else ""))


def subject_px(d):
    """第六輪 A4：去背圖裡主體的長邊（px，alpha 的外框）。讀不到 → None。"""
    if not d:
        return None
    try:
        with Image.open(os.path.join(d, "cutout.png")) as im:
            if im.mode != "RGBA":
                return max(im.size)
            bb = im.getchannel("A").point(lambda a: 255 if a > 127 else 0).getbbox()
    except (OSError, ValueError):
        return None
    return max(bb[2] - bb[0], bb[3] - bb[1]) if bb else None


def subject_px_line(s):
    """精修會用到照片的多少：主體不到 870 px → 說照片是瓶頸；夠大 → 空字串。"""
    if not s or s >= REFINE_SUBJECT_PX:
        return ""
    t = "照片裡主體只有 %d px，精修模型最多用到 %d px：照片再大一點細節會更多。" % (int(s), REFINE_SUBJECT_PX)
    if s < 600:
        t += "這張偏小，臉這種小地方容易做成凹痕。"
    return t


def _call_refiner(cmd, prog, settings, note=None, ladder=True, over=None, show=None, **kw):
    """叫背景程式做一個指令（run／sample／decode）。顯示記憶體不足 → 背景程式重開（arbiter：poisoned）→ 改用省記憶體的
    設定再一次（ladder=False：不要再試，直接丟出去）。over：蓋在每一級設定上面的值；show(f, desc)：執行中的進度。
    回傳 (背景程式的結果, 實際用的設定, lowered, 各階段秒數)。lowered：None／"small_card"／"oom"。"""
    stages = {}
    tries = [dict(settings)]
    if ladder and settings != REFINE_REDUCED:
        tries.append(dict(REFINE_REDUCED))
    lowered = "small_card" if note else None
    for i, base in enumerate(tries):
        st = dict(base, **(over or {}))
        t0 = time.time()
        try:
            with ARB.use("refine", lambda f, desc="": stage(prog, 0.05 + 0.15 * float(f), 2,
                                                             desc or "載入二次精修")) as w:
                stages["load"] = round(stages.get("load", 0) + time.time() - t0, 2)
                t1 = time.time()
                if show is None:
                    stage(prog, 0.2, 3, "二次精修中（約 %d 分鐘）" % max(1, round(ultra_typical()[0] / 60.0)))
                r = w.call(cmd, on_progress=show or (lambda f, desc="": stage(prog, 0.2 + 0.55 * float(f), 3,
                                                                              desc or "二次精修中")),
                           timeout=REFINE_TIMEOUT, **dict(kw, **st))
                stages["generate"] = round(stages.get("generate", 0) + time.time() - t1, 2)
            return r, st, lowered, stages
        except gpu.WorkerError as e:
            if e.oom and i + 1 < len(tries):
                log("二次精修顯示記憶體不足（%s）→ 背景程式重開一次，改用省記憶體的設定 %s" % (st, tries[i + 1]))
                stages["oom_first"] = round(time.time() - t0, 2)
                lowered = "oom"
                continue
            raise


def _run_refiner(mesh_path, cut, out, settings, seed, prog, note=None):
    """一般的二次精修：網格＋去背圖 → 一個新的網格（背景程式的 run）。回傳跟 _call_refiner 一樣。"""
    return _call_refiner("run", prog, settings, note, image=cut, mesh=mesh_path, out=out, seed=int(seed))


REFINE_ENGINES = ("ultrashape",)     # 第六輪：引擎表（Direct3D-V3 要等實驗 D 過了才加，spec-round6 §6.5）


def _refine_check(gid, longest_mm=None, seed=None, engine=None, image=None):
    """二次精修前的檢查＋要用的設定（還沒有建立新的一筆）。不行 → gr.Error（中文）。"""
    d, meta, _ = _detail(gid)
    if not meta:
        raise gr.Error("找不到這筆作品")
    if not REFINE_OK:
        raise gr.Error("二次精修（超細）這台沒有裝：在電腦重跑 start.ps1")
    ok, why = can_ultra(meta, d)
    if not ok:
        raise gr.Error(why)
    pr = dict(meta.get("params") or {})
    po = dict(meta.get("print_opts") or {})
    po = print_opts(longest_mm or po.get("longest_mm", 80), po.get("repair", True), po.get("flat_pct", 0))
    settings, note = refine_settings()
    engine = engine or "ultrashape"
    if engine not in REFINE_ENGINES:
        raise gr.Error("這台沒有「%s」這個精修引擎" % engine)
    src_seed = int(pr.get("seed", 0) or 0)
    seed = src_seed if seed is None else int(seed) % 2**31
    if image and not os.path.exists(image):
        raise gr.Error("精修要用的圖不見了，再按一次")
    return {"gid": gid, "d": d, "meta": meta, "pr": pr, "po": po, "settings": settings, "note": note, "engine": engine,
            "seed": seed, "src_seed": src_seed, "image": image, "cut": image or os.path.join(d, "cutout.png"),
            "mesh": os.path.join(d, meta["files"]["glb"])}


def _refine_begin(job, auto=None):
    """建立新的一筆（精修的結果要放的地方）：複製照片、寫好參數。job = _refine_check 的結果，會補上 nd、nmeta、p。"""
    d, meta, pr, image = job["d"], job["meta"], job["pr"], job["image"]
    faces_ui = _faces_ui(pr)
    nd, nmeta = new_entry(meta.get("mode") or "single", meta.get("model"), meta.get("group") or job["gid"])
    for name in ("input.png", "cutout.png", "thumb.jpg"):
        if os.path.exists(os.path.join(d, name)):
            shutil.copy(os.path.join(d, name), os.path.join(nd, name))
    p = {"seed": job["seed"], "preset": "ultra", "refiner": job["engine"], "from_preset": pr.get("preset"),
         "faces": face_budget("ultra", faces_ui) or FACE_MAX, "faces_ui": faces_ui}
    if job["seed"] != job["src_seed"]:
        p["seed_from"] = job["src_seed"]               # 換個種子再精修
    cut = os.path.join(d, "cutout.png")
    if image:
        shutil.copy(image, os.path.join(nd, "cutout-refine.png"))
        cut = os.path.join(nd, "cutout-refine.png")
        p["image"] = "flattened"
    p.update(job["settings"])
    nmeta.update(refined_from=job["gid"], prep=meta.get("prep"), text=meta.get("text"), params=p, views=["front"])
    nmeta["files"]["thumb"] = "thumb.jpg"
    if auto:
        nmeta["auto"] = dict(auto)
        nmeta["candidate"] = True
    job.update(nd=nd, nmeta=nmeta, p=p, cut=cut, auto=auto)
    return job


def _refine_finish(job, make, prog, t0, before=None, after=None, kept="原本那件"):
    """make(要寫的 .ply) → (背景程式的結果, 用的設定, lowered, 各階段秒數)；之後：簡化 → 修補 → 報告 → 評分 → 細節圖 → 把關 → 存檔。
    第七輪：before(nmeta) 在存檔前、after(nmeta, 資料夾) 在把關之後（臉多試幾次要多記一些東西）；
    kept：沒過的時候畫面留在哪一件。回傳 (預覽, 檔案, 說明, 新 id, verdict)。失敗 → 新的那筆整個刪掉。"""
    gid, d, meta, nd, nmeta, p = (job[k] for k in ("gid", "d", "meta", "nd", "nmeta", "p"))
    engine, seed, image, auto = job["engine"], job["seed"], job["image"], job["auto"]
    raw_ply = os.path.join(nd, "refine-raw.ply")
    try:
        r, used, lowered, stages = make(raw_ply)
        p.update(used)
        mesh = trimesh.load(raw_ply, force="mesh", process=False)
        os.remove(raw_ply)
        if mesh is None or len(mesh.faces) == 0:
            raise RuntimeError("二次精修的輸出是空的")
        raw = int(r.get("n_faces_raw") or len(mesh.faces))
        if p["faces"] > 0 and len(mesh.faces) > p["faces"]:
            stage(prog, 0.78, 4, "簡化網格（%s → %s 面）" % (format(len(mesh.faces), ","), format(p["faces"], ",")))
            t2 = time.time()
            mesh = simplify(mesh, p["faces"])
            stages["simplify"] = round(time.time() - t2, 2)
        nmeta["ultra"] = {"from": gid, "settings": used, "lowered": lowered, "note": job["note"], "engine": engine,
                          "seed": seed, "reroll": seed != job["src_seed"], "image": "flattened" if image else "cutout",
                          "watertight_raw": r.get("watertight_raw"), "faces_raw": raw,
                          "secs_refine": r.get("secs"), "vram_peak_gb": r.get("vram_peak_gb"),
                          "voxels": r.get("voxels"), "voxels_sha": r.get("voxels_sha")}
        if before:
            before(nmeta)
        stage(prog, 0.82, 4)
        view, files = write_outputs(nd, nmeta, mesh, job["po"], time.time() - t0,
                                    {"faces_raw": raw, "stages": stages, "vram_peak_gb": r.get("vram_peak_gb")}, prog)
    except Exception as e:
        shutil.rmtree(nd, ignore_errors=True)
        log("二次精修失敗：%r" % e)
        err = _refine_error(e)
        if err is e:
            raise
        raise err from e
    nmeta = store.read_meta(nd) or nmeta
    try:
        nmeta["ultra"]["drift"] = scoring.drift(load_glb(os.path.join(d, meta["files"]["glb"])),
                                                load_glb(os.path.join(nd, nmeta["files"]["glb"])))
    except Exception as e:   # noqa: BLE001 — 量不到就只看其他三項
        log("精修有沒有跑掉量不到：%r" % e)
    verdict, gwhy = autoopt.ultra_guard(meta, nmeta, score_cfg(), "原本那件")
    cmp_name = None
    src_det = os.path.join(d, meta["files"]["detail"]) if meta["files"].get("detail") else None
    new_det = os.path.join(nd, nmeta["files"]["detail"]) if nmeta["files"].get("detail") else None
    if src_det and new_det:
        try:
            if render.compare_strip([_src_detail(job, nmeta, src_det), new_det], os.path.join(nd, "compare.jpg")):
                cmp_name = "compare.jpg"
        except Exception as e:   # noqa: BLE001 — 比較圖失敗不影響成品
            log("精修前後比較圖失敗：%r" % e)
        if os.path.exists(os.path.join(nd, SRC_DETAIL_TMP)):
            os.remove(os.path.join(nd, SRC_DETAIL_TMP))
    secs = round(time.time() - t0, 1)
    u = dict(nmeta.get("ultra") or {}, verdict=verdict, why=gwhy, secs_total=secs,
             score_before=(meta.get("score") or {}).get("sil"), score_after=(nmeta.get("score") or {}).get("sil"))
    nmeta["ultra"] = u
    if cmp_name:
        nmeta["files"]["compare"] = cmp_name
    if image:
        nmeta["files"]["refine_input"] = "cutout-refine.png"
    nmeta["candidate"] = True if auto else verdict != "better"
    if after:
        after(nmeta, nd)
    store.write_meta(nd, nmeta)
    store.update_meta(OUT_DIR, gid, ultra_last={"gid": nmeta["id"], "verdict": verdict, "why": gwhy})
    info = result_md(nmeta) + "\n\n已存進「作品庫」（`%s`）。" % nmeta["id"] + "\n\n" + ultra_md_line(nmeta)
    if verdict != "better":
        info += "\n\n上面的預覽和下載是**%s**；超細那件在作品庫，標成候選。" % kept
    return view, files, info, nmeta["id"], verdict


def _refine_error(e):
    """二次精修失敗 → 給使用者看的 gr.Error（顯示記憶體不足另外說）。"""
    if ARB is not None and (is_oom(e) or (isinstance(e, gpu.WorkerError) and e.oom)):
        ARB._empty_cache()
        return gr.Error("二次精修顯示記憶體不足（省記憶體的設定也不夠）。原本那一件還在。", duration=None,
                        title="記憶體不足")
    if isinstance(e, gr.Error):
        return e
    return gr.Error(friendly_error("refine", e), duration=None, title="出錯了")


SRC_DETAIL_TMP = "src-detail.tmp.jpg"


def _src_detail(job, nmeta, src_det):
    """精修前後比較圖左邊那張。新的那件放大的是臉（第七輪：meta.face）→ 原本那件也用同一個地方重畫一張（暫存）；不是 → 照舊。"""
    cn = (nmeta.get("face") or {}).get("centre_n")
    if cn is None:
        return src_det
    mesh = load_glb(job["mesh"])
    out = os.path.join(job["nd"], SRC_DETAIL_TMP)
    render.detail_sheet(mesh, out, (nmeta.get("score") or {}).get("view") or (job["meta"].get("score") or {}).get("view"),
                        centre=facefix.denormalise_centre(mesh, cn))
    return out


def refine_ultra(gid, longest_mm=None, progress=None, auto=None, seed=None, engine=None, image=None):
    """二次精修：這一筆的網格＋同一張去背圖 → 背景程式（UltraShape）重新長細節 → 簡化到列印面數 → 修補 → 報告 → 評分
    → 細節圖 → 同一組的新一筆（refined_from，品質「超細」）。原本那筆不動。
    把關（autoopt.ultra_guard）：輪廓掉太多、要最後手段修補、多出很多塊 → 新的那筆只當候選。
    auto：自動優化傳進來的 meta.auto（新的一筆先當候選，最後由自動優化標最好的）。
    第六輪：seed（None = 這筆的種子；「換個種子再精修」傳別的）、engine（None = "ultrashape"）、
    image（給了 → 精修用這張圖代替 cutout.png，例如抹平彩繪的那張；存成新一筆的 cutout-refine.png，評分還是用 cutout.png）。
    回傳 (預覽, 檔案, 說明, 新 id, verdict)。"""
    job = _refine_begin(_refine_check(gid, longest_mm, seed, engine, image), auto)
    prog = progress or (lambda *a, **k: None)
    t0 = time.time()

    def make(raw_ply):
        stage(prog, 0.02, 1, "準備（原本的網格、去背圖）")
        return _run_refiner(job["mesh"], job["cut"], raw_ply, job["settings"], job["seed"], prog, job["note"])
    return _refine_finish(job, make, prog, t0)


REFINE_TRIES = 2       # 精修跑掉時最多做幾次（第一次＋自動換種子重做）。實機（2026-12-22）同一個公仔 6 次裡有 2 次跑掉


def _drifted(meta):
    dr = ((meta or {}).get("ultra") or {}).get("drift") or {}
    return max(float(dr.get("new") or 0), float(dr.get("lost") or 0)) > float(score_cfg()["guard_drift"])


def refine_retry(gid, longest_mm=None, progress=None, auto=None, seed=None, engine=None, image=None):
    """refine_ultra，但結果「跑掉」（憑空長東西、少一塊）就自動換下一個種子再做一次。其他原因沒過的不重做。
    跑掉的那件留在作品庫當候選。回傳跟 refine_ultra 一樣；兩次都跑掉 → 回傳最後那次（verdict = worse）。"""
    prog = progress or (lambda *a, **k: None)
    out = refine_ultra(gid, longest_mm, progress, auto=auto, seed=seed, engine=engine, image=image)
    for k in range(1, REFINE_TRIES):
        first = _detail(out[3])[1]
        if out[4] == "better" or not _drifted(first):
            return out
        nxt = (int(first["ultra"]["seed"]) + 1) % 2**31
        log("二次精修跑掉（種子 %s，%s）→ 換種子 %d 再做一次" % (first["ultra"]["seed"], first["ultra"]["drift"], nxt))

        def again(f, desc="", _k=k):
            prog(f, desc="第 %d 次（上一次跑掉，換了種子）%s" % (_k + 1, desc or ""))
        try:
            new = refine_ultra(gid, longest_mm, again, auto=auto, seed=nxt, engine=engine, image=image)
        except Exception as e:   # noqa: BLE001 — 重做失敗：第一次的結果還在，不要整個當失敗
            log("換種子重做失敗，留第一次的：%r" % e)
            return out
        nd, nm, _ = _detail(new[3])
        if nm:
            nm["ultra"]["retry_of"] = {"gid": out[3], "seed": first["ultra"]["seed"]}
            store.write_meta(nd, nm)
            new = new[:2] + (new[2] + "\n\n第一次精修（種子 %s）跑掉了，自動換了種子重做；第一次那件在作品庫當候選。"
                             % first["ultra"]["seed"],) + new[3:]
        out = new
    return out


def ultra_md_line(meta):
    """作品說明裡二次精修的那一段（新的一筆用）。"""
    u = meta.get("ultra") or {}
    if not u:
        return ""
    st = u.get("settings") or {}
    s = "**二次精修（超細）**：%s" % (u.get("why") or "")
    bits = ["latent %s、網格 %s、%s 步" % (format(int(st.get("num_latents") or 0), ","), st.get("octree"), st.get("steps"))]
    if u.get("reroll"):
        bits.append("換了種子（%s）" % u.get("seed"))
    if u.get("retry_of"):
        bits.append("第一次跑掉，自動重做的")
    if u.get("face"):
        fc = u["face"]
        bits.append("臉試了 %d 次，用的是第 %d 個（種子 %s）" % (fc["n"], fc["index"] + 1, fc["picked"]))
    if u.get("tiles"):
        s = s.replace("二次精修（超細）", "分格精修", 1)
        bits.append("切 %d 格，用了 %d 格%s" % (u["tiles"]["tiles"], u["tiles"]["used"], "" if u["tiles"]["tiles"] == u["tiles"]["used"]
                                            else "（其他的跑掉了，用原本的）"))
    if u.get("image") == "flattened":
        bits.append("用的是抹平臉上彩繪的照片")
    if u.get("lowered") == "oom":
        bits.append("預設設定顯示記憶體不足，改用省記憶體的設定")
    elif u.get("lowered") == "small_card":
        bits.append(u.get("note") or "省記憶體的設定")
    if u.get("faces_raw"):
        bits.append("原始 %s 面%s" % (format(int(u["faces_raw"]), ","), "、不封閉（已修補）" if u.get("watertight_raw") is False
                                    else ""))
    if u.get("vram_peak_gb"):
        bits.append("顯示記憶體高峰 %.1f GB" % u["vram_peak_gb"])
    if u.get("secs_total"):
        bits.append("花了 %s" % _dur_s(u["secs_total"]))
    return s + "（" + "；".join(bits) + "）"


def refine_cli(gid, work=None):
    """app.py --refine／--tiles <作品編號>：跟網頁的按鈕同一個函式。回傳結束代碼。"""
    t0 = time.time()
    try:
        _v, _f, info, nid, verdict = (work or refine_retry)(gid, None, lambda f, desc="": log("%3.0f%% %s" % (100 * f, desc)))
    except Exception as e:   # noqa: BLE001
        print("二次精修失敗：%s" % job_error_text(e), flush=True)
        return 1
    finally:
        if ARB is not None:
            ARB.shutdown()
    m = _detail(nid)[1] or {}
    print("NEW %s VERDICT %s SECS %.0f" % (nid, verdict, time.time() - t0), flush=True)
    print(json.dumps(m.get("ultra") or {}, ensure_ascii=False), flush=True)
    print(info, flush=True)
    return 0


def _ultra_single(gid, title, missing, work):
    """單張分頁上的二次精修類工作。把關沒過 → 畫面留在原本那件（新的那件在作品庫當候選）。"""
    if not gid:
        raise gr.Error(missing)
    t0 = time.time()
    try:
        with busy():
            view, files, info, nid, verdict = work()
    except Exception as e:
        note_fail(t0, title, e)
        raise
    _ultra_note(t0, nid, title)
    if verdict != "better":
        d, meta, _ = _detail(gid)
        if meta:
            return entry_view(d, meta), entry_files(d, meta), info, gid, _hide(), _hide(), _hide()
    return view, files, info, nid, _hide(), _hide(), _hide()


def _ultra_gallery(gid, title, work):
    """作品庫的二次精修類工作。回傳新的一筆的 id。"""
    if not gid:
        raise gr.Error("先點一個作品")
    t0 = time.time()
    try:
        with busy():
            _v, _f, _i, nid, _verdict = work()
    except Exception as e:
        note_fail(t0, title, e)
        raise
    _ultra_note(t0, nid, title)
    return nid


def ultra_current(gid, longest_mm, seed=None, engine=None, image=None, progress=gr.Progress()):
    """單張分頁的「二次精修（超細）」（背景工作 ultra）。輸出跟 refine_current 一樣。
    把關沒過 → 畫面留在原本那件（超細那件在作品庫當候選）。"""
    return _ultra_single(gid, "二次精修（超細）", "先生成一個（或點一個候選）",
                         lambda: refine_retry(gid, longest_mm, progress, seed=seed, engine=engine, image=image))


def gallery_ultra(gid, mm, seed=None, engine=None, image=None, progress=gr.Progress()):
    """作品庫的「二次精修（超細）」（背景工作 gultra）。回傳新的一筆的 id。"""
    return _ultra_gallery(gid, "二次精修（超細）",
                          lambda: refine_retry(gid, mm, progress, seed=seed, engine=engine, image=image))


def _ultra_note(t0, nid, title="二次精修（超細）"):
    """Telegram：照片用精修前後的比較圖；臉多試幾次的再多傳一張候選並排。"""
    d, meta, _ = _detail(nid)
    photos, line = None, None
    if meta:
        cmp_ = meta["files"].get("head_compare") if meta.get("head") else meta["files"].get("compare")
        if cmp_:
            photos = [os.path.join(d, cmp_)]
        line = (meta.get("ultra") or {}).get("why")
    note_done(t0, title, [nid], photos=photos, line=line)
    if meta and meta.get("head"):
        return
    strip = face_strip_path(meta) if meta else None
    if strip and NOTE.enabled and time.time() - t0 >= _min_secs() and P()["telegram"].get("photo", True):
        NOTE.send("臉的候選（左到右 1、2、3；藍框是這一件，紅線是壞掉的）", photo=strip)


# ───────────────────────── 第七輪：臉多試幾次 ─────────────────────────
#
# 臉在照片裡很小（大約 5 個圖片格、20 個體素），鼻子、嘴巴、瀏海是模型「想」出來的，每個種子都不一樣，有時還會壞掉。
# 做法：同一個形狀取樣幾次（每次一個 latent 檔），只把頭解出來並排；預設拿第 1 個沒壞的做成完整的一件，
# 其他的留 14 天，使用者想換就按「改用這個臉」（只解碼＋整理，不重算）。哪張臉好看由使用者決定（spec-round7 §1.5）。
#
# outputs/_face/<run>/  run.json、cand-<種子>.lat（latent）、cand-<種子>.jpg（頭的圖）、cand-<種子>-depth.npy

def face_run_dir(run_id):
    if not isinstance(run_id, str) or not store.ID_RE.match(run_id):
        return None
    return os.path.join(OUT_DIR, FACE_DIR, run_id)


def face_run(run_id):
    """讀 run.json；沒有 → None。"""
    d = face_run_dir(run_id)
    try:
        with open(os.path.join(d, "run.json"), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError, TypeError):
        return None


def _face_save(run):
    p = os.path.join(face_run_dir(run["id"]), "run.json")
    with open(p + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(run, fh, ensure_ascii=False, indent=1)
    os.replace(p + ".tmp", p)


def _face_file(run, name):
    """這次執行裡的檔案的完整路徑；沒有記、檔案不見了 → None。"""
    p = os.path.join(face_run_dir(run["id"]), name) if name else None
    return p if p and os.path.exists(p) else None


def face_cleanup(out_dir, days=FACE_KEEP_DAYS, log=print, folder=FACE_DIR, ends=(".lat", ".npy", ".ply", ".tmp")):
    """超過 days 天沒動過的執行：刪掉 latent 和深度圖；run.json 和小圖留著。作品庫不動。回傳清了幾個。
    頭單獨重做（folder=HEAD_DIR）刪的是頭的網格。"""
    base = os.path.join(out_dir, folder)
    try:
        names = [x for x in os.listdir(base) if store.ID_RE.match(x)]
    except OSError:
        return 0
    limit, n = time.time() - float(days) * 86400, 0
    for name in names:
        d = os.path.join(base, name)
        try:
            p = os.path.join(d, "run.json")
            if os.path.getmtime(p if os.path.exists(p) else d) > limit:
                continue
            gone = [f for f in os.listdir(d) if f.endswith(ends)]
            for f in gone:
                os.remove(os.path.join(d, f))
            n += bool(gone)
        except OSError as e:
            log("臉的候選清不掉（%s）：%r" % (name, e))
    if n:
        log("%s：清掉 %d 次執行的候選資料（超過 %g 天）" % ("頭單獨重做" if folder == HEAD_DIR else "臉多試幾次", n, float(days)))
    return n


def _face_rgba(d):
    try:
        with Image.open(os.path.join(d, "cutout.png")) as im:
            return im.convert("RGBA")
    except (OSError, ValueError, TypeError):
        return None


def face_of(meta, d=None):
    """這筆（精修前的那件）照片上的臉：{"v", "by": "auto"｜"tap"｜"none", "box", "pct"}；不知道 → None。
    FACE_DETECT_ON 開著才會自動找（第一次約 1 秒，結果記在 meta.face）。"""
    if not meta:
        return None
    if meta.get("face"):
        return meta["face"]
    if not (FACE_DETECT_ON and REFINE_OK and can_ultra(meta, d)[0]):
        return None
    d = d or store.entry_dir(OUT_DIR, meta["id"])
    rgba = _face_rgba(d)
    box = facepick.detect(rgba) if rgba is not None else None
    face = {"v": 1, "by": "auto" if box else "none", "box": list(box) if box else None,
            "pct": round(facepick.box_pct(rgba, box), 1) if box else None}
    store.update_meta(OUT_DIR, meta["id"], face=face)
    return face


def face_typical(n=5):
    """臉多試幾次每一段花多久（秒）：最近 n 次的中位數，沒做過的那一段用 autoopt.GUESS。
    回傳 {"sample", "prev", "decode", "post", "load", "runs": 做過幾次}。"""
    import statistics
    xs, runs = {"sample": [], "prev": [], "decode": [], "post": []}, set()
    for m in store.list_entries(OUT_DIR):
        u = m.get("ultra") or {}
        fc = u.get("face")
        if not fc:
            continue
        if len(xs["post"]) < n:
            for k in ("decode", "post"):
                if u.get("secs_" + k):
                    xs[k].append(float(u["secs_" + k]))
        if u.get("secs_sample") and fc.get("run") not in runs and len(runs) < n:     # 換臉做的那幾件沒有取樣
            runs.add(fc.get("run"))
            xs["sample"].append(float(u["secs_sample"]) / max(1, fc["n"]))
            xs["prev"].append(float(u.get("secs_prev") or 0) / max(1, fc["n"]))
    out = {k: statistics.median(v) if v else float(autoopt.GUESS["us_" + k]) for k, v in xs.items()}
    out.update(load=float(autoopt.GUESS["load"]), runs=len(runs))
    return out


def face_secs(n, t=None):
    """n 次大約幾秒（到一件完整的做好為止）。"""
    t = t or face_typical()
    return t["load"] + n * (t["sample"] + t["prev"]) + t["decode"] + t["post"]


def pick_secs(t=None):
    """「改用這個臉」大約幾秒：不用取樣。"""
    t = t or face_typical()
    return t["load"] + t["decode"] + t["post"]


def _min(secs):
    return max(1, int(round(secs / 60.0)))


def _tries(n):
    try:
        n = int(n)
    except (TypeError, ValueError):
        return FACE_TRIES_DEFAULT
    return n if n in FACE_TRIES else FACE_TRIES_DEFAULT


def face_plan_md(meta, n=FACE_TRIES_DEFAULT):
    """勾了「臉多試幾次」下面那一段：會做什麼、多久、多少錢。"""
    if not meta or not REFINE_OK or not can_ultra(meta)[0]:
        return ""
    n, t = _tries(n), face_typical()
    secs = face_secs(n, t)
    if FACE_AUTO_PICK:
        first, end = "先用跟其他幾個最像的那一個（最不會是壞掉的）做成完整的一件", ""
    else:
        first, end = "先用第 1 個沒壞的做成完整的一件", "還沒辦法自動判斷哪張臉最好看，所以由你挑。"
    est = "（時間是估的）" if t["runs"] < 2 else ""
    if n == 1:
        return ("**只算 1 次**：算完先只把頭解出來量，壞掉（憑空長出東西、少一塊）就自動換種子重算，最多再 %d 次；"
                "沒壞就直接做成完整的一件。約 %d 分鐘%s，每重算一次多約 %d 分鐘。%s想要幾張臉來挑就選 3 次。"
                % (FACE_EXTRA, _min(secs), _cost_md(secs), _min(t["sample"] + t["prev"]), est))
    return ("**臉多試幾次**：臉在照片裡很小，精修模型每次「想」出來的鼻子、嘴巴、瀏海都不一樣，大約三次有一次會壞掉。"
            "這裡同一個形狀算 %d 次，先只把頭解出來並排給你看；%s，另外幾個留 %d 天，"
            "不滿意按「改用這個臉」就好（約 %d 分鐘，不用重算）。約 %d 分鐘%s；只做一次約 %d 分鐘。%s%s"
            % (n, first, FACE_KEEP_DAYS, _min(pick_secs(t)), _min(secs), _cost_md(secs), _min(ultra_typical()[0]),
               est, end))


def _face_limit():
    return float(score_cfg()["guard_drift"])


def _face_drift(c):
    """量到的：做成完整的之後那次優先，沒有就用粗的整體量的；都沒有 → None。"""
    dr = c.get("drift_full") or c.get("drift")
    return None if not dr else max(float(dr.get("new") or 0), float(dr.get("lost") or 0))


def _head_bad(c):
    """頭的部分壞掉多少（0–1）；沒量到 → None。"""
    h = c.get("head")
    return None if not h else max(float(h.get("new") or 0), float(h.get("lost") or 0))


def _face_ok(c):
    """這個候選能不能用：頭沒有壞、整件沒有跑掉。粗的整體只看「長出來的」——太細的東西粗格子解不出來，
    「不見了」會誤判（實機：好的候選量到 0.64 %，做成完整的是 0）。"""
    if not c.get("lat"):
        return False
    if c.get("drift_full"):
        if _face_drift(c) > _face_limit():
            return False
    elif float((c.get("drift") or {}).get("new") or 0) > _face_limit():
        return False
    bad = _head_bad(c)
    return bad is None or bad <= FACE_HEAD_LIMIT


def _face_measured(c):
    return bool(c.get("head") or c.get("drift") or c.get("drift_full"))


def pick_order(cands):
    """拿哪幾個做成完整的：第一個 = 預設用的，後面的 = 前一個做完才發現跑掉時的替補。回傳 (編號的清單, "default"｜"auto")。"""
    order = [i for i, c in enumerate(cands) if c.get("lat")]
    if FACE_HEAD_GUARD and order:
        good = [i for i in order if _face_ok(cands[i])]
        order = good or [min(order, key=lambda i: (_head_bad(cands[i]) or 0.0, _face_drift(cands[i]) or 0.0))]
    if FACE_AUTO_PICK and sum(cands[i].get("consensus") is not None for i in order) >= 3:
        order.sort(key=lambda i: (cands[i].get("consensus") is None, cands[i].get("consensus") or 0.0))
        return order, "auto"
    return order, "default"


def pick_default(cands):
    """預設用第幾個（0 開始）；一個都沒算出來 → None。"""
    order = pick_order(cands)[0]
    return order[0] if order else None


def _face_show(prog, lo, span, text):
    return lambda f, desc="": stage(prog, lo + span * float(f), 3, "%s%s" % (text, ("・" + desc) if desc else ""))


def _face_preview(run, c, mesh, settings, prog, show):
    """一個候選先解兩塊：頭（格子跟完整的一樣細 → 並排的圖、深度圖）、粗的整體（量有沒有跑掉）。回傳深度圖或 None。
    解不出來只是少那一張圖／那個數字，候選還是可以用。"""
    rd, face, depth = face_run_dir(run["id"]), run["face"], None
    base = "cand-%d" % c["seed"]
    ply = os.path.join(rd, base + ".ply")

    def dec(octree, **kw):
        try:
            r = _call_refiner("decode", prog, settings, ladder=False, over={"octree": octree}, show=show,
                              latents=os.path.join(rd, c["lat"]), out=ply, **kw)[0]
            return None if r.get("empty") else facepick.decoded(ply, kw.get("bounds", 1.0), octree, mesh)
        finally:
            if os.path.exists(ply):
                os.remove(ply)
    try:
        bounds, octree = facepick.head_bounds(mesh, face)
        head = dec(octree, bounds=bounds)
        if head is not None:
            c["head"] = facepick.head_drift(head, mesh, face)
            im, depth = facepick.tiles(head, face)
            im.save(os.path.join(rd, base + ".jpg"), "JPEG", quality=90)
            c["tile"] = base + ".jpg"
            np.save(os.path.join(rd, base + "-depth.npy"), depth.astype(np.float32))
    except Exception as e:   # noqa: BLE001
        log("臉的候選（種子 %d）頭解不出來：%r" % (c["seed"], e))
    try:
        whole = dec(PREVIEW_OCTREE)
        if whole is not None:
            c["drift"] = scoring.drift(mesh, whole)
    except Exception as e:   # noqa: BLE001
        log("臉的候選（種子 %d）量不到有沒有跑掉：%r" % (c["seed"], e))
    return depth


def _face_sample(run, mesh, job, prog):
    """取樣 N 次（每次一個種子），每次都先解出頭和粗的整體。寫進 run.json。一個都沒做出來 → 丟第一個錯誤。
    算出來的全部都壞掉 → 自動多算（最多 FACE_EXTRA 個），有一個好的就停。"""
    rd, n = face_run_dir(run["id"]), len(run["seeds"])
    settings, first_err, depths = job["settings"], None, []
    over = {} if FACE_STEPS is None else {"steps": int(FACE_STEPS)}
    more = {} if FACE_GUIDANCE is None else {"guidance": float(FACE_GUIDANCE)}
    if HEAD_FINE_ON:
        more.update(head=facepick.head_sphere(mesh, run["face"]), head_fine=True)
    k = -1
    while True:
        k += 1
        if k >= n:
            got = [c for c in run["cands"] if c.get("lat")]
            if not FACE_HEAD_GUARD or k >= n + FACE_EXTRA or not got or any(_face_ok(c) for c in got):
                break
            run["seeds"].append((run["seeds"][-1] + 1) % 2**31)
            log("臉多試幾次：%d 個都壞掉 → 再多算一個（種子 %d）" % (k, run["seeds"][-1]))
        seed = run["seeds"][k]
        lo, span = (0.05 + 0.70 * k / n, 0.70 / n) if k < n else (0.75, 0.0)
        text = "第 %d／%d 個臉" % (k + 1, n) if k < n else "前面的都壞掉，再多算一個（第 %d 個）" % (k + 1)
        c = {"seed": seed, "lat": None, "tile": None, "drift": None, "head": None, "consensus": None, "secs_sample": None,
             "secs_prev": None, "voxels": None, "voxels_sha": None, "vram_peak_gb": None, "error": None}
        run["cands"].append(c)
        depths.append(None)
        stage(prog, lo, 3, text + "：計算中")
        name = "cand-%d.lat" % seed
        try:
            r, used, lowered, st = _call_refiner(
                "sample", prog, settings, job["note"], ladder=k == 0, over=over,
                show=_face_show(prog, lo, span * 0.9, text), image=job["cut"], mesh=job["mesh"], seed=int(seed),
                latents=os.path.join(rd, name), **more)
            if k == 0:                                    # 第一個不夠就整批都用省記憶體的，才能互相比
                run["settings"], run["lowered"] = used, lowered
                if lowered == "oom":
                    settings = dict(REFINE_REDUCED)
            c.update(lat=name, secs_sample=st["generate"], **{x: r.get(x) for x in ("voxels", "voxels_sha",
                                                                                    "vram_peak_gb")})
            t1 = time.time()
            depths[-1] = _face_preview(run, c, mesh, settings, prog, _face_show(prog, lo + span * 0.9, span * 0.1,
                                                                                text + "：先看頭"))
            c["secs_prev"] = round(time.time() - t1, 1)
        except Exception as e:   # noqa: BLE001 — 一個候選失敗不影響其他的
            log("臉多試幾次：種子 %d 失敗：%r" % (seed, e))
            c["error"] = job_error_text(_refine_error(e))[:200]
            first_err = first_err or e
            if k == 0 and isinstance(e, gpu.WorkerError) and e.oom:
                _face_save(run)
                break                                      # 省記憶體的設定也不夠：再試別的種子也一樣
        _face_save(run)
    if not any(c.get("lat") for c in run["cands"]):
        err = _refine_error(first_err)
        if err is first_err:
            raise err
        raise err from first_err
    have = [i for i, d in enumerate(depths) if d is not None]
    for i, v in zip(have, facepick.consensus([depths[i] for i in have])):
        run["cands"][i]["consensus"] = round(float(v), 4)
    _face_save(run)


def _face_strip(run, index, out):
    cs = run["cands"]
    return facepick.strip([_face_file(run, c.get("tile")) for c in cs], index, out,
                          bad=[i for i, c in enumerate(cs) if _face_measured(c) and not _face_ok(c)])


def _face_make(run, index, by, longest_mm, prog, t0, kept="原本那件"):
    """第 index 個候選 → 完整的一件（只解碼，不取樣）→ 平常的整理、把關。回傳跟 refine_ultra 一樣。"""
    c = run["cands"][index]
    image = _face_file(run, run.get("refine_input"))
    job = _refine_check(run["from"], longest_mm, c["seed"], None, image)
    job["settings"] = dict(run.get("settings") or job["settings"])
    _refine_begin(job)
    mark = {}

    def make(raw_ply):
        stage(prog, 0.76, 3, "第 %d 個臉：解出完整的形狀" % (index + 1))
        st = {k: v for k, v in job["settings"].items() if k in REFINE_DEFAULT}
        r, used, lowered, stages = _call_refiner(
            "decode", prog, st, job["note"], show=_face_show(prog, 0.76, 0.02, "第 %d 個臉：解出完整的形狀" % (index + 1)),
            latents=os.path.join(face_run_dir(run["id"]), c["lat"]), out=raw_ply)
        mark["decoded"] = time.time()
        peaks = [x for x in [r.get("vram_peak_gb")] + [q.get("vram_peak_gb") for q in run["cands"]] if x]
        r = dict(r, vram_peak_gb=max(peaks) if peaks else None, voxels=c.get("voxels"), voxels_sha=c.get("voxels_sha"))
        decode = stages.pop("generate", 0)
        mark["decode"] = decode
        if by != "user":
            stages["sample"] = round(sum(q.get("secs_sample") or 0 for q in run["cands"]), 1)
        stages["decode"] = decode
        return r, dict(job["settings"], octree=used["octree"], chunk=used["chunk"]), \
            "oom" if "oom" in (lowered, run.get("lowered")) else lowered, stages

    def before(nmeta):
        f = run["face"]
        nmeta["face"] = {"centre_n": f["centre_n"], "radius_n": f["radius_n"], "by": f.get("by"), "run": run["id"]}

    def after(nmeta, nd):
        u = nmeta["ultra"]
        c["drift_full"] = u.get("drift")
        u["face"] = {"run": run["id"], "n": len(run["cands"]), "picked": c["seed"], "index": index, "by": by,
                     "cands": [{"seed": q["seed"], "drift": q.get("drift_full") or q.get("drift"), "head": q.get("head"),
                                "consensus": q.get("consensus"), "ok": _face_ok(q), "error": q.get("error")}
                               for q in run["cands"]]}
        u["secs_decode"] = round(mark["decode"], 1)
        u["secs_post"] = round(time.time() - mark["decoded"], 1)
        if by != "user":
            u["secs_sample"] = round(sum(q.get("secs_sample") or 0 for q in run["cands"]), 1)
            u["secs_prev"] = round(sum(q.get("secs_prev") or 0 for q in run["cands"]), 1)
        try:
            _face_strip(run, index, os.path.join(nd, FACE_CANDS))
            nmeta["files"]["face_cands"] = FACE_CANDS
        except Exception as e:   # noqa: BLE001 — 並排圖失敗不影響成品
            log("臉的候選並排圖失敗：%r" % e)
    out = _refine_finish(job, make, prog, t0, before, after, kept=kept)
    run["results"][str(c["seed"])] = out[3]
    _face_save(run)
    store.update_meta(OUT_DIR, run["from"], face_run=run["id"])
    return out


def refine_faces(gid, longest_mm=None, progress=None, tries=None, box=None, seed=None, image=None):
    """臉多試幾次：同一個形狀取樣 tries 次、只解出頭並排，先用一個做成完整的一件，其他的留著可以換（face_pick）。
    box：照片上臉的框 (x, y, w, h)；None = 這筆記著的。seed：第一個種子（None = 這筆的）。
    做出來那件量到跑掉（把關）→ 自動換下一個候選（不重新取樣），最多 FACE_FALLBACKS 次。
    臉對不到模型上 → 照一般的二次精修做。回傳跟 refine_ultra 一樣的 (預覽, 檔案, 說明, 新 id, verdict)。"""
    job = _refine_check(gid, longest_mm, seed, None, image)
    prog = progress or (lambda *a, **k: None)
    known = job["meta"].get("face") or {}
    by = "auto" if known.get("by") == "auto" and (box is None or list(box) == list(known.get("box") or [])) else "tap"
    box = box or known.get("box")
    if not box:
        raise gr.Error(FACE_NO_BOX)
    n, t0 = _tries(tries), time.time()
    stage(prog, 0.02, 1, "找臉在模型上的位置")
    mesh = load_glb(job["mesh"])
    try:
        face = facepick.locate(mesh, _face_rgba(job["d"]), (job["meta"].get("score") or {}).get("view"), box)
    except Exception as e:   # noqa: BLE001 — 找不到就照平常做，不要整個失敗
        log("臉的位置算不出來：%r" % e)
        face = None
    if face is None:
        log("臉多試幾次：%s 的臉對不到模型上（框 %s）→ 照一般的二次精修做" % (gid, list(box)))
        out = refine_retry(gid, longest_mm, progress, seed=seed, image=image)
        return out[:2] + (out[2] + "\n\n" + FACE_NOT_FOUND,) + out[3:]
    log("臉多試幾次：%s 的臉在 %s、半徑 %.3f（%.0f 秒）" % (gid, [round(x, 3) for x in face["centre"]], face["radius"],
                                                   time.time() - t0))
    os.makedirs(os.path.join(OUT_DIR, FACE_DIR), exist_ok=True)
    rid, rd = store.new_id(os.path.join(OUT_DIR, FACE_DIR))
    run = {"v": 1, "id": rid, "from": gid, "created": time.time(), "face": dict(face, by=by, box=[int(x) for x in box]),
           "settings": dict(job["settings"]), "lowered": None, "image": "flattened" if image else "cutout",
           "refine_input": None, "seeds": [(job["seed"] + k) % 2**31 for k in range(n)], "cands": [], "results": {}}
    if image:
        run["refine_input"] = "cutout-refine.png"
        shutil.copy(image, os.path.join(rd, run["refine_input"]))
    _face_save(run)
    _face_sample(run, mesh, job, prog)
    order, how = pick_order(run["cands"])
    out, first = None, None
    for j, i in enumerate(order[:1 + FACE_FALLBACKS]):
        try:
            new = _face_make(run, i, how if j == 0 else "fallback", longest_mm, prog, t0)
        except Exception as e:   # noqa: BLE001
            if out is None:
                raise
            log("換另一個臉失敗，留前一個：%r" % e)
            break
        if out is not None:
            new = new[:2] + (new[2] + "\n\n第 %d 個臉做成完整的之後量到跑掉了，自動改用第 %d 個；第 %d 個在作品庫當候選。"
                             % (first + 1, i + 1, first + 1),) + new[3:]
        out, first = new, i
        if new[4] == "better" or not _drifted(_detail(new[3])[1]):
            break
        log("臉多試幾次：第 %d 個做成完整的之後量到跑掉" % (i + 1))
    total = max(n, len(run["cands"]))
    info = out[2] + "\n\n臉試了 %d 次，這一件用的是第 %d 個。" % (total, first + 1)
    if total > 1:
        info += "下面是 %d 個臉並排；想換就選一個按「改用這個臉」。" % total
    broken = [str(i + 1) for i, c in enumerate(run["cands"]) if c.get("lat") and _face_measured(c) and not _face_ok(c)]
    if broken:
        info += "第 %s 個壞掉了（憑空長出東西或少一塊），畫了紅線。" % "、".join(broken)
    if len(broken) == len(run["cands"]):
        info += "**全部都壞掉**，這件是裡面最不嚴重的；可以再按一次「換個種子再精修」。"
    lost = [str(i + 1) for i in range(total) if i >= len(run["cands"]) or not run["cands"][i].get("lat")]
    if lost:
        info += "（第 %s 個沒算出來。）" % "、".join(lost)
    return out[:2] + (info,) + out[3:]


def _face_holder(meta):
    """哪一件帶著候選：這件就是臉多試幾次的結果 → 自己；這件最近一次臉多試幾次沒過把關（畫面留在這件）→ 那一次的結果。
    沒有 → None。"""
    if not meta:
        return None
    if (meta.get("ultra") or {}).get("face"):
        return meta
    last = meta.get("ultra_last") or {}
    if last.get("verdict") == "worse" and meta.get("face_run"):
        m = _detail(last.get("gid"))[1] if last.get("gid") else None
        if m and ((m.get("ultra") or {}).get("face") or {}).get("run") == meta["face_run"]:
            return m
    return None


def face_pick(gid, index, longest_mm=None, progress=None):
    """「改用這個臉」：那一次留著的候選 → 完整的一件（不重新取樣）。已經做過 → 直接回那一件。index 從 0 開始。
    回傳跟 refine_ultra 一樣。"""
    holder = _face_holder(_detail(gid)[1] if gid else None)
    if holder is None:
        raise gr.Error("這件沒有臉的候選可以換")
    run = face_run(holder["ultra"]["face"]["run"])
    index = int(index)
    if run is None or not 0 <= index < len(run["cands"]):
        raise gr.Error(FACE_GONE)
    c = run["cands"][index]
    done = run["results"].get(str(c["seed"]))
    d, meta, _ = _detail(done) if done else (None, None, None)
    if meta:
        return (entry_view(d, meta), entry_files(d, meta),
                result_md(meta) + "\n\n這個臉已經做成完整的一件了（`%s`），直接顯示它。" % done, done,
                (meta.get("ultra") or {}).get("verdict") or "better")
    if not _face_file(run, c.get("lat")):
        raise gr.Error(FACE_GONE)
    if not _detail(run["from"])[1]:
        raise gr.Error("精修前的那一筆已經刪掉了，不能再換臉")
    return _face_make(run, index, "user", longest_mm, progress or (lambda *a, **k: None), time.time(), kept="目前這件")


def face_choices(meta):
    """「改用哪一個」的選項：還留著資料、還沒做成完整一件的候選。回傳 (選項, 執行, 帶候選的那件)。"""
    holder = _face_holder(meta)
    if holder is None:
        return [], None, None
    run = face_run(holder["ultra"]["face"]["run"])
    out = []
    for i, c in enumerate((run or {}).get("cands") or []):
        if holder is meta and i == holder["ultra"]["face"]["index"]:
            continue
        made = run["results"].get(str(c["seed"]))
        if not (made and _detail(made)[1]) and not _face_file(run, c.get("lat")):
            continue
        bits = ["種子 %d" % c["seed"]]
        if _face_measured(c) and not _face_ok(c):
            bits.append("壞掉")
        if made and _detail(made)[1]:
            bits.append("已經做過")
        out.append(("第 %d 個（%s）" % (i + 1, "，".join(bits)), i))
    return out, run, holder


def face_strip_path(holder):
    if not holder or not holder["files"].get("face_cands"):
        return None
    p = os.path.join(store.entry_dir(OUT_DIR, holder["id"]) or "", holder["files"]["face_cands"])
    return p if os.path.exists(p) else None


def pick_plan_md(choices, run):
    if not choices and run and len(run["cands"]) == 1:
        return ""                                         # 只算了一個，本來就沒有別的可以換
    if not choices:
        return "候選已經清掉了（只留 %d 天）。" % FACE_KEEP_DAYS
    secs = pick_secs()
    try:
        from datetime import datetime
        t = os.path.getmtime(os.path.join(face_run_dir(run["id"]), "run.json")) + FACE_KEEP_DAYS * 86400
        until = "候選留到 %s。" % datetime.fromtimestamp(t, store.TPE).strftime("%Y-%m-%d")
    except OSError:
        until = ""
    return ("約 %d 分鐘%s（估的），不用重算，只是把那一次的結果完整解出來、整理成可以列印的。這一件會留著。%s"
            % (_min(secs), _cost_md(secs), until))


def uface_current(gid, longest_mm, tries=None, box=None, seed=None, image=None, progress=gr.Progress()):
    """單張分頁的「臉多試幾次」（背景工作 uface）。輸出跟 ultra_current 一樣。"""
    return _ultra_single(gid, "二次精修（臉試 %d 次）" % _tries(tries), "先生成一個（或點一個候選）",
                         lambda: refine_faces(gid, longest_mm, progress, tries, box, seed, image))


def gallery_uface(gid, mm, tries=None, box=None, seed=None, image=None, progress=gr.Progress()):
    return _ultra_gallery(gid, "二次精修（臉試 %d 次）" % _tries(tries),
                          lambda: refine_faces(gid, mm, progress, tries, box, seed, image))


def upick_current(gid, index, longest_mm, progress=gr.Progress()):
    """單張分頁的「改用這個臉」（背景工作 upick）。"""
    return _ultra_single(gid, "改用第 %d 個臉" % (int(index) + 1), "先點一個作品",
                         lambda: face_pick(gid, index, longest_mm, progress))


def gallery_upick(gid, index, mm, progress=gr.Progress()):
    return _ultra_gallery(gid, "改用第 %d 個臉" % (int(index) + 1), lambda: face_pick(gid, index, mm, progress))


# ───────────────────────── 第八輪：頭單獨重做 ─────────────────────────
#
# outputs/_head/<run>/  run.json、head.png（照片裁出來的頭）、cutout.png（給模型的，可能放大過）、
#                       cand-<i>.glb（生成的頭）、cand-<i>-fine.glb（頭髮精修過的）、cand-<i>.jpg（小圖）
# 幾何都在 headswap.py；這裡只管流程：裁頭 → 兩個模型輪流生成幾個 → 分數最高又接得起來的那個做成完整的一件 → 其他的留著給使用者換。

def can_head(meta, d=None):
    """「頭單獨重做」能不能用在這一筆。回傳 (可以?, 原因)。"""
    if not meta:
        return False, "找不到這筆作品"
    if meta.get("mode") not in ("single", "text"):
        return False, "頭單獨重做只能用在單張圖片的結果"
    if (meta.get("params") or {}).get("preset") == "draft":
        return False, "草稿太粗，先用精細做一次"
    d = d or store.entry_dir(OUT_DIR, meta["id"])
    if not d or not os.path.exists(os.path.join(d, "cutout.png")):
        return False, "這筆沒有存去背圖"
    if not meta.get("files", {}).get("glb") or not os.path.exists(os.path.join(d, meta["files"]["glb"])):
        return False, "這筆的網格檔不見了"
    if not head_models():
        return False, "這台沒有可以用的模型"
    return True, ""


def head_models():
    return [m for m in HEAD_MODELS if m in AVAILABLE] or list(AVAILABLE)[:1]


def head_run_dir(run_id):
    if not isinstance(run_id, str) or not store.ID_RE.match(run_id):
        return None
    return os.path.join(OUT_DIR, HEAD_DIR, run_id)


def head_run(run_id):
    try:
        with open(os.path.join(head_run_dir(run_id), "run.json"), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError, TypeError):
        return None


def _head_save(run):
    p = os.path.join(head_run_dir(run["id"]), "run.json")
    with open(p + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(run, fh, ensure_ascii=False, indent=1)
    os.replace(p + ".tmp", p)


def _head_file(run, name):
    p = os.path.join(head_run_dir(run["id"]), name) if name else None
    return p if p and os.path.exists(p) else None


def _head_tries(n):
    try:
        n = int(n)
    except (TypeError, ValueError):
        return HEAD_TRIES_DEFAULT
    return n if n in HEAD_TRIES else HEAD_TRIES_DEFAULT


def head_typical():
    """(一個頭幾秒, 接回去＋存檔幾秒, 頭髮精修幾秒, 量過嗎)：最近 5 次的中位數，沒做過用 autoopt.GUESS。"""
    import statistics
    xs = {"cand": [], "join": [], "fine": []}
    for m in store.list_entries(OUT_DIR):
        h = m.get("head") or {}
        for k, v in (h.get("secs") or {}).items():
            if v and k in xs and len(xs[k]) < 5:
                xs[k].append(float(v))
    return tuple(statistics.median(xs[k]) if xs[k] else float(autoopt.GUESS["head_" + k])
                 for k in ("cand", "join", "fine")) + (bool(xs["cand"]),)


def head_plan_md(n=HEAD_TRIES_DEFAULT, meta=None):
    n = _head_tries(n)
    c, j, _f, known = head_typical()
    secs = autoopt.GUESS["load"] + n * c + j
    t = "生成 %d 個頭（%s），先把最像照片、接得起來的那個接回去，其他的並排給你挑。約 %d 分鐘%s%s。" % (
        n, "、".join(_label(m) for m in head_models()), _min(secs), _cost_md(secs), "" if known else "（估的）")
    if meta and REFINE_OK and (meta.get("params") or {}).get("preset") != "ultra" and not meta.get("head"):
        t += "\n\n身體也想要更細：**先**按「二次精修（超細）」，做好再對那一件做這個（順序反過來臉會被蓋掉）。"
    return t


def _head_err(e):
    return gr.Error(str(e), duration=None, title="頭接不回去")


def _head_tile(run, i, mesh, cam):
    """候選的小圖：跟照片同一個方向看。"""
    im = render.render_view(mesh, az=cam["az"] if cam else 0, el=cam["el"] if cam else 0, size=facepick.TILE)
    name = "cand-%d.jpg" % i
    im.convert("RGB").save(os.path.join(head_run_dir(run["id"]), name), "JPEG", quality=90)
    return name


def _head_generate(run, body, cb, prog):
    """輪流用幾個模型各生成幾個頭。一個失敗不影響其他的；全部失敗 → 丟第一個錯誤。"""
    rd, models, n = head_run_dir(run["id"]), head_models(), run["n"]
    head_rgba = Image.open(os.path.join(rd, "head.png")).convert("RGBA")
    cut = Image.open(os.path.join(rd, "cutout.png")).convert("RGBA")
    first = None
    for i in range(n):
        model, seed = models[i % len(models)], (run["seed"] + i // len(models)) % 2**31
        c = {"model": model, "seed": seed, "file": None, "tile": None, "score": None, "iou": None, "error": None, "secs": None}
        run["cands"].append(c)
        t0 = time.time()

        def show(f, desc="", _i=i):
            prog(0.04 + 0.76 * (_i + float(f)) / n, desc="第 %d／%d 個頭 %s" % (_i + 1, n, desc))
        try:
            if FAKE:
                time.sleep(FAKE_SECS)
                mesh = headswap.old_head(body, cb, head_rgba, run["off"])
                mesh.apply_scale([1.0 + 0.01 * i, 1.0, 1.0])
            else:
                mesh, _x = run_model(model, rd, cut, auto_params(model, "fine", HEAD_FACES, seed), show)
                lat = os.path.join(rd, hy21.LATENT_FILE)
                if os.path.exists(lat):
                    os.remove(lat)
            mesh, _r = pp.repair(mesh, faces_cap=HEAD_FACES, log=log)
            c["file"] = "cand-%d.glb" % i
            mesh.export(os.path.join(rd, c["file"]))
            try:
                cam = headswap.camera(mesh, head_rgba, None, 0.0, "頭")
                c["iou"] = round(cam["iou"], 3)
                c["score"] = scoring.score_mesh(mesh, head_rgba, model, 80, score_cfg(), watertight=mesh.is_watertight).get("total")
            except headswap.SwapError as e:
                cam, c["error"] = None, str(e)
            if cam and cam["iou"] < headswap.VIEW_IOU:
                c["error"] = "跟照片差太多（輪廓 %.0f%%）" % (100 * cam["iou"])
            c["tile"] = _head_tile(run, i, mesh, cam)
        except Exception as e:   # noqa: BLE001 — 一個失敗不影響其他的
            log("頭單獨重做：第 %d 個（%s 種子 %d）失敗：%r" % (i + 1, model, seed, e))
            if is_oom(e) and ARB is not None:
                ARB._empty_cache()
            c["error"] = friendly_error(model, e).splitlines()[0][:200]
            first = first or e
        c["secs"] = round(time.time() - t0, 1)
        _head_save(run)
    if not any(c["file"] for c in run["cands"]):
        raise first if isinstance(first, gr.Error) else gr.Error(friendly_error("refine", first), duration=None, title="出錯了") from first


def _head_fine(run, i, prog):
    """第 i 個頭送去二次精修，頭髮和帽子用精修過的、臉用原本的 → cand-<i>-fine.glb。已經做過就直接用。"""
    c, rd = run["cands"][i], head_run_dir(run["id"])
    name = "cand-%d-fine.glb" % i
    if _head_file(run, name):
        return name
    settings, note = refine_settings()
    t0, ply = time.time(), os.path.join(rd, "fine.ply")
    try:
        _call_refiner("run", prog, settings, note, image=os.path.join(rd, "cutout.png"),
                      mesh=os.path.join(rd, c["file"]), out=ply, seed=int(c["seed"]))
        fine = trimesh.load(ply, force="mesh", process=False)
    finally:
        if os.path.exists(ply):
            os.remove(ply)
    stage(prog, 0.76, 4, "把精修過的頭髮跟原本的臉合在一起")
    if len(fine.faces) > FACE_BUDGET["ultra"]:
        fine = simplify(fine, FACE_BUDGET["ultra"])
    fine, _r = pp.repair(fine, faces_cap=FACE_BUDGET["ultra"], log=log)
    raw = load_glb(os.path.join(rd, c["file"]))
    fine.apply_transform(headswap.align(fine, raw))
    cam = headswap.camera(raw, Image.open(os.path.join(rd, "head.png")).convert("RGBA"), None, headswap.VIEW_IOU, "頭")
    x, y, w, h = run["box"]
    out = headswap.blend(raw, fine, cam, (x - run["off"][0], y - run["off"][1], w, h), log)
    if len(out.faces) > HEAD_REF_FACES:
        light = simplify(out, HEAD_REF_FACES)
        out = light if light.is_watertight else out        # 簡化後不封閉就不要簡化
    out.export(os.path.join(rd, name))
    c["secs_fine"] = round(time.time() - t0, 1)
    _head_save(run)
    return name


def _head_strip(run, index, out):
    return facepick.strip([_head_file(run, c.get("tile")) for c in run["cands"]], index, out,
                          bad=[i for i, c in enumerate(run["cands"]) if c.get("error")])


def _head_make(run, index, fine, by, longest_mm, prog, t0, body=None, cb=None):
    """第 index 個頭接回身體 → 新的一筆。回傳 (預覽, 檔案, 說明, 新 id, "better")。接不起來 → headswap.SwapError。"""
    gid, c = run["from"], run["cands"][index]
    d, meta, _ = _detail(gid)
    if not meta:
        raise gr.Error("原本的那一筆已經刪掉了，不能再換頭")
    rd, x, y, w, h = (head_run_dir(run["id"]),) + tuple(run["box"])
    t1 = time.time()
    body = load_glb(os.path.join(d, meta["files"]["glb"])) if body is None else body
    cb = cb or headswap.camera(body, _face_rgba(d), (meta.get("score") or {}).get("view", {}).get("az"), what="身體")
    name, fine_note = c["file"], ""
    if fine:
        try:
            name = _head_fine(run, index, prog)
        except Exception as e:   # noqa: BLE001 — 精修不成就用沒精修的
            log("頭單獨重做：頭髮精修失敗，用沒精修的：%r" % e)
            if is_oom(e) and ARB is not None:
                ARB._empty_cache()
            fine, fine_note = False, "\n\n頭髮精修沒有成功（%s），這件用的是沒精修的頭。" % (
                str(e) if isinstance(e, headswap.SwapError) else friendly_error("refine", e).splitlines()[0])
    t2 = time.time()
    stage(prog, 0.82, 4, "把頭接回身體")
    head = load_glb(os.path.join(rd, name))
    ch = headswap.camera(head, Image.open(os.path.join(rd, "head.png")).convert("RGBA"), None, headswap.VIEW_IOU, "頭")
    mesh, info = headswap.swap(body, cb, head, ch, run["off"], (x + w / 2.0, y + h / 2.0), log, y + h)
    po = dict(meta.get("print_opts") or {})
    longest = float(longest_mm or po.get("longest_mm", 80))
    nd, nmeta = new_entry(meta.get("mode") or "single", meta.get("model"), meta.get("group") or gid)
    try:
        for f in ("input.png", "cutout.png", "thumb.jpg"):
            if os.path.exists(os.path.join(d, f)):
                shutil.copy(os.path.join(d, f), os.path.join(nd, f))
        radius = w / cb["px"]
        nmeta.update(fixed_from=gid, prep=meta.get("prep"), text=meta.get("text"), params=dict(meta.get("params") or {}),
                     views=meta.get("views") or ["front"],
                     head={"from": gid, "run": run["id"], "index": index, "n": len(run["cands"]), "model": c["model"],
                           "seed": c["seed"], "fine": bool(fine), "by": by, "join": info},
                     face={"centre_n": facefix.normalise_centre(mesh, np.asarray(info["face"])),
                           "radius_n": float(radius / float(max(mesh.extents))), "by": "tap", "box": run["box"]})
        nmeta["files"]["thumb"] = "thumb.jpg"
        stage(prog, 0.88, 4)
        # headswap 保證是封閉的：不要再修補（可能重建外殼，把臉弄糊）
        view, files = write_outputs(nd, nmeta, mesh, print_opts(longest, False, po.get("flat_pct", 0), "off"), time.time() - t0,
                                    {"faces_raw": int(len(mesh.faces)), "stages": {"generate": round(t2 - t0, 1)}}, prog)
    except Exception:
        shutil.rmtree(nd, ignore_errors=True)
        raise
    nmeta = store.read_meta(nd) or nmeta
    try:
        tmp = [os.path.join(nd, "head-%d.tmp.jpg" % k) for k in (0, 1)]
        for q, m in zip(tmp, (body, mesh)):
            render.render_view(m, az=cb["az"], el=cb["el"], size=640, frame=(np.asarray(info["face"]), 1.15 * radius)).convert(
                "RGB").save(q, "JPEG", quality=90)
        if render.compare_strip(tmp, os.path.join(nd, HEAD_COMPARE), 640):
            nmeta["files"]["head_compare"] = HEAD_COMPARE
        for q in tmp:
            os.remove(q)
        _head_strip(run, index, os.path.join(nd, HEAD_CANDS))
        nmeta["files"]["head_cands"] = HEAD_CANDS
    except Exception as e:   # noqa: BLE001 — 比較圖失敗不影響成品
        log("頭單獨重做的比較圖失敗：%r" % e)
    gen = [q["secs"] for q in run["cands"] if q.get("secs") and q.get("file")]
    nmeta["head"]["secs"] = {"cand": round(sum(gen) / len(gen), 1) if gen and by != "user" else None,
                             "join": round(time.time() - t2, 1), "fine": round(t2 - t1, 1) if fine and t2 - t1 > 30 else None}
    store.write_meta(nd, nmeta)
    run["results"]["%d%s" % (index, "f" if fine else "")] = nmeta["id"]
    _head_save(run)
    store.update_meta(OUT_DIR, gid, head_last={"gid": nmeta["id"], "run": run["id"]})
    text = result_md(nmeta) + "\n\n已存進「作品庫」（`%s`）。\n\n%s" % (nmeta["id"], head_md_line(nmeta)) + fine_note
    return view, files, text, nmeta["id"], "better"


def head_md_line(meta):
    h = meta["head"]
    s = "頭單獨重做自 `%s`：第 %d 個（%s 種子 %s）%s" % (h.get("from"), h.get("index", 0) + 1, _label(h.get("model")), h.get("seed"),
                                            "，頭髮精修過" if h.get("fine") else "")
    extra = (h.get("join") or {}).get("pieces", 1) - 1
    return s + ("；整件有 %d 塊沒連在一起的（多半是原本就分開的配件）" % (extra + 1) if extra > 0 else "")


def head_remake(gid, longest_mm=None, progress=None, tries=None, box=None):
    """頭單獨重做：裁頭 → 生成幾個 → 最像照片又接得起來的做成新的一件。回傳跟 refine_ultra 一樣。"""
    d, meta, _ = _detail(gid)
    ok, why = can_head(meta, d)
    if not ok:
        raise gr.Error(why)
    if not box:
        raise gr.Error(FACE_NO_BOX)
    prog, t0, n = progress or (lambda *a, **k: None), time.time(), _head_tries(tries)
    stage(prog, 0.01, 1, "把照片裡的頭裁出來")
    rgba = _face_rgba(d)
    box = [int(round(float(t))) for t in list(box)[:4]]
    base = os.path.join(OUT_DIR, HEAD_DIR)
    try:
        im, off = headswap.crop(rgba, box)
        body = load_glb(os.path.join(d, meta["files"]["glb"]))
        cb = headswap.camera(body, rgba, (meta.get("score") or {}).get("view", {}).get("az"), what="身體")
        headswap.solid(body.vertices, body.faces, "這一件")       # 先確定接得起來，才花顯卡的時間
    except headswap.SwapError as e:
        raise _head_err(e) from None
    os.makedirs(base, exist_ok=True)
    rid, rd = store.new_id(base)
    im.save(os.path.join(rd, "head.png"))
    try:
        cut = prep_single(os.path.join(rd, "head.png"), False, 0, True)[0]      # 小圖放大再給模型
    except Exception as e:   # noqa: BLE001 — 放大不了就用原來的
        log("頭單獨重做：放大失敗，用原來的大小：%r" % e)
        cut = im
    pad_alpha(cut).save(os.path.join(rd, "cutout.png"))
    run = {"v": 1, "id": rid, "from": gid, "created": time.time(), "box": box, "off": [int(t) for t in off], "n": n,
           "size": list(im.size), "seed": int((meta.get("params") or {}).get("seed") or 0), "cands": [], "results": {}}
    _head_save(run)
    _head_generate(run, body, cb, prog)
    order = sorted((i for i, c in enumerate(run["cands"]) if c["file"]),
                   key=lambda i: (bool(run["cands"][i]["error"]), -(run["cands"][i]["score"] or 0)))
    err = None
    for i in order[:HEAD_JOINS]:
        try:
            out = _head_make(run, i, False, "auto", longest_mm, prog, t0, body, cb)
            break
        except headswap.SwapError as e:
            log("頭單獨重做：第 %d 個接不起來：%s" % (i + 1, e))
            run["cands"][i]["error"] = str(e)
            err = err or e
            _head_save(run)
    else:
        raise _head_err(err)
    text = out[2] + "\n\n下面是 %d 個頭並排。想換就選一個按「改用這個頭」%s。" % (
        len(run["cands"]), "；勾「頭髮精修」會更細" if REFINE_OK else "")
    return out[:2] + (text,) + out[3:]


def head_pick(gid, index, fine=False, longest_mm=None, progress=None):
    """「改用這個頭」：那一次留著的頭 → 接回身體，做成新的一件。做過一樣的 → 直接回那一件。"""
    _seed, run = _hpick_check(gid, index)
    index, fine = int(index), bool(fine and REFINE_OK)
    done = run["results"].get("%d%s" % (index, "f" if fine else ""))
    d, meta, _ = _detail(done) if done else (None, None, None)
    if meta:
        return (entry_view(d, meta), entry_files(d, meta),
                result_md(meta) + "\n\n這個頭已經做過了（`%s`），直接顯示它。" % done, done, "better")
    try:
        return _head_make(run, index, fine, "user", longest_mm, progress or (lambda *a, **k: None), time.time())
    except headswap.SwapError as e:
        raise _head_err(e) from None


def head_choices(meta):
    """「改用哪一個頭」的選項。回傳 (選項, 執行)。"""
    h = (meta or {}).get("head")
    run = head_run(h["run"]) if h else None
    out = []
    for i, c in enumerate((run or {}).get("cands") or []):
        if not _head_file(run, c.get("file")):
            continue
        bits = [_label(c["model"]), "種子 %d" % c["seed"]]
        if i == h["index"]:
            bits.append("現在用的" + ("，頭髮精修過" if h.get("fine") else ""))
        if c.get("error"):
            bits.append("不建議")
        out.append(("第 %d 個（%s）" % (i + 1, "，".join(bits)), i))
    return out, run


def head_current(gid, longest_mm, tries=None, box=None, progress=gr.Progress()):
    return _ultra_single(gid, "頭單獨重做", "先生成一個（或點一個作品）",
                         lambda: head_remake(gid, longest_mm, progress, tries, box))


def gallery_head(gid, mm, tries=None, box=None, progress=gr.Progress()):
    return _ultra_gallery(gid, "頭單獨重做", lambda: head_remake(gid, mm, progress, tries, box))


def hpick_current(gid, index, fine, longest_mm, progress=gr.Progress()):
    return _ultra_single(gid, "改用第 %d 個頭" % (int(index) + 1), "先點一個作品",
                         lambda: head_pick(gid, index, fine, longest_mm, progress))


def gallery_hpick(gid, index, fine, mm, progress=gr.Progress()):
    return _ultra_gallery(gid, "改用第 %d 個頭" % (int(index) + 1), lambda: head_pick(gid, index, fine, mm, progress))


# ───────────────────────── 第六輪：臉部修平、換個種子再精修、抹平彩繪 ─────────────────────────

def can_facefix(meta, d=None):
    """「臉部修平」能不能用在這一筆。回傳 (可以?, 不行的原因)。不用顯卡，什麼模型的結果都可以（草稿除外）。"""
    if not meta:
        return False, "找不到這筆作品"
    if meta.get("mode") not in ("single", "text", "multi"):
        return False, "臉部修平只能用在生成的作品"
    if ((meta.get("params") or {}).get("preset") or "fine") not in FACEFIX_OK_PRESETS:
        return False, "草稿太粗，先用精細做一次再修平"
    glb = (meta.get("files") or {}).get("glb")
    if not glb:
        return False, "這筆沒有網格"
    d = d or store.entry_dir(OUT_DIR, meta["id"])
    if not d or not os.path.exists(os.path.join(d, glb)):
        return False, "這筆的網格檔不見了"
    return True, ""


def _facefix_view(meta):
    """正面圖的方向：評分找到的那個（照片的方向），沒有就 az 0、el 10。"""
    v = (meta.get("score") or {}).get("view") or {}
    return {"az": float(v.get("az", 0.0) or 0.0), "el": float(v.get("el", 10.0) if v.get("el") is not None else 10.0)}


_FF_MESH = {}


def _ff_mesh(path):
    """讀網格（同一個檔案、沒改過就用記憶體裡的；最多留 4 個）。"""
    try:
        key = (path, os.path.getmtime(path))
    except OSError:
        return None
    m = _FF_MESH.get(key)
    if m is None:
        m = load_glb(path)
        if len(_FF_MESH) >= 4:
            _FF_MESH.pop(next(iter(_FF_MESH)))
        _FF_MESH[key] = m
    return m


def _ff_camera_mesh(d, meta):
    """點的那張正面圖是用哪個網格畫的：有手機預覽就用預覽（快；外框跟主網格一樣），沒有就主網格。"""
    f = meta["files"].get("preview") or meta["files"]["glb"]
    return _ff_mesh(os.path.join(d, f))


def facefix_front(gid):
    """臉部修平：點的那張正面圖（768 px，存成作品資料夾裡的 facefix-front.jpg，下次直接用）。回傳路徑或 None。"""
    d, meta, _ = _detail(gid) if gid else (None, None, None)
    if not meta or not can_facefix(meta, d)[0]:
        return None
    p = os.path.join(d, "facefix-front.jpg")
    src = os.path.join(d, meta["files"].get("preview") or meta["files"]["glb"])
    try:
        if os.path.exists(p) and os.path.getmtime(p) >= os.path.getmtime(src):
            return p
        v = _facefix_view(meta)
        render.render_view(_ff_camera_mesh(d, meta), v["az"], v["el"], FACEFIX_FRONT).save(p, "JPEG", quality=88)
    except Exception as e:   # noqa: BLE001 — 畫不出來就不顯示
        log("臉部修平的正面圖失敗：%r" % e)
        return None
    return p


def _tap_xy(tap_xy):
    try:
        x, y = (float(t) for t in list(tap_xy)[:2])
    except (TypeError, ValueError):
        raise gr.Error("先在正面圖上點一下臉的中間") from None
    return x, y


def _radius_pct(radius_pct):
    lo, hi, dflt = facefix.RADIUS_PCT
    try:
        return float(min(hi, max(lo, float(radius_pct))))
    except (TypeError, ValueError):
        return float(dflt)


def facefix_preview(gid, tap_xy, radius_pct):
    """點了以後：正面圖上畫出會處理的範圍（用預覽的網格算，不到 1 秒，不排工作）。
    點到背景 → gr.Error（沒有點到模型）。回傳 PIL 圖。"""
    d, meta, _ = _detail(gid) if gid else (None, None, None)
    if not meta:
        raise gr.Error("先點一個作品")
    front = facefix_front(gid)
    if not front:
        raise gr.Error("這筆畫不出正面圖")
    x, y = _tap_xy(tap_xy)
    v = _facefix_view(meta)
    cam = _ff_camera_mesh(d, meta)
    hit = facefix.pick_point(cam, v["az"], v["el"], FACEFIX_FRONT, x, y)
    if hit is None:
        raise gr.Error(FACEFIX_MISS)
    radius = _radius_pct(radius_pct) / 100.0 * float(np.max(cam.extents))
    with Image.open(front) as im:
        return facefix.ring_overlay(im, cam, v["az"], v["el"], hit[0], radius)


def facefix_md_line(meta):
    """作品說明裡臉部修平的那一句（新的一筆用）。"""
    ff = meta.get("facefix") or {}
    st = ff.get("stats") or {}
    if not ff:
        return ""
    mm = int((meta.get("print_opts") or {}).get("longest_mm") or 80)
    s = "**臉部修平**：動了 %s 個點，最多%s了 %.1f mm（以最長邊 %d mm 計）。" % (
        format(int(st.get("moved") or 0), ","), "填" if ff.get("mode") == "fill" else "磨", float(st.get("max_mm") or 0), mm)
    s += "（範圍 %g %%、力度%s、%s）" % (float(ff.get("radius_pct") or 0), dict((v, k) for k, v in FACEFIX_STRENGTH).get(
        ff.get("strength"), ff.get("strength")), "只填凹痕" if ff.get("mode") == "fill" else "整個磨平")
    return s


def face_fix(gid, tap_xy, radius_pct=None, strength="normal", mode="fill", longest_mm=None, progress=None):
    """臉部修平：這一筆的主網格 → 點的地方附近把凹痕填平（facefix.relax）→ 列印前整理 → 同一組的新一筆（fixed_from）。
    tap_xy：768 px 正面圖上的 (x, y)（gr.SelectData.index）。原本那筆不動（只記 facefix_last）。
    點到背景 → gr.Error；範圍裡沒有要填的 → gr.Error（沒有新的一筆）。回傳 (預覽, 檔案, 說明, 新 id)。"""
    d, meta, _ = _detail(gid) if gid else (None, None, None)
    if not meta:
        raise gr.Error("找不到這筆作品")
    ok, why = can_facefix(meta, d)
    if not ok:
        raise gr.Error(why)
    x, y = _tap_xy(tap_xy)
    rpct = _radius_pct(radius_pct if radius_pct is not None else facefix.RADIUS_PCT[2])
    strength = strength if strength in facefix.ROUNDS else "normal"
    mode = "smooth" if mode == "smooth" else "fill"
    prog = progress or (lambda *a, **k: None)
    t0 = time.time()
    stages = {}
    stage(prog, 0.05, 2, "讀網格")
    mesh = load_glb(os.path.join(d, meta["files"]["glb"]))
    view = _facefix_view(meta)
    cam = _ff_camera_mesh(d, meta)
    hit = facefix.pick_point(mesh, view["az"], view["el"], FACEFIX_FRONT, x, y, ref=np.asarray(cam.vertices))
    if hit is None:
        raise gr.Error(FACEFIX_MISS)
    centre, view_dir = hit
    scale = float(np.max(mesh.extents)) or 1.0
    radius = rpct / 100.0 * scale
    stages["load"] = round(time.time() - t0, 2)
    stage(prog, 0.15, 3, "填平凹痕")
    try:
        new_v, st = facefix.relax(mesh, centre, radius, view_dir, mode, facefix.ROUNDS[strength])
    except facefix.FacefixError as e:
        raise gr.Error(str(e)) from None
    stages["generate"] = st.get("secs", 0)
    if not st.get("moved"):
        raise gr.Error(FACEFIX_NOTHING)
    pr = dict(meta.get("params") or {})
    po = dict(meta.get("print_opts") or {})
    longest = float(longest_mm or po.get("longest_mm", 80))
    st["max_mm"] = round(float(st.get("max", 0.0)) / scale * longest, 2)
    new = trimesh.Trimesh(new_v, np.asarray(mesh.faces), process=False)
    # 原本就封閉、修平後還是 manifold → 不用再修補（修補可能重建外殼，會把剛填好的細節弄糊）
    keep_closed = bool(mesh.is_watertight) and pp.is_manifold(new) is True
    nd, nmeta = new_entry(meta.get("mode") or "single", meta.get("model"), meta.get("group") or gid)
    for name in sorted(os.listdir(d)):
        if name in ("thumb.jpg",) or (name.startswith(("input", "cutout")) and name.endswith(".png")):
            shutil.copy(os.path.join(d, name), os.path.join(nd, name))
    ff = {"from": gid, "tap": [x, y], "centre": [round(float(c), 6) for c in centre],
          "centre_n": [round(float(c), 6) for c in facefix.normalise_centre(mesh, centre)],
          "radius": round(radius, 6), "radius_pct": rpct, "strength": strength, "mode": mode, "view": view,
          "repaired": not keep_closed,
          "stats": {k: st.get(k) for k in ("moved", "max_mm", "k", "rounds", "roi_verts", "secs", "flipped")}}
    pr["facefix"] = {"tap": [x, y], "radius_pct": rpct, "strength": strength, "mode": mode}
    nmeta.update(fixed_from=gid, prep=meta.get("prep"), text=meta.get("text"), params=pr,
                 views=meta.get("views") or ["front"], facefix=ff)
    if os.path.exists(os.path.join(nd, "thumb.jpg")):
        nmeta["files"]["thumb"] = "thumb.jpg"
    try:
        stage(prog, 0.3, 4)
        po2 = print_opts(longest, po.get("repair", True) and not keep_closed, po.get("flat_pct", 0), "off")
        out_view, files = write_outputs(nd, nmeta, new, po2, time.time() - t0,
                                        {"faces_raw": int(len(mesh.faces)), "stages": stages}, prog)
        nmeta = store.read_meta(nd) or nmeta
        stage(prog, 0.97, 5, "前後比較圖")
        try:
            after = load_glb(os.path.join(nd, nmeta["files"]["glb"]))
            zoom = facefix.closeup_zoom(mesh, radius)
            tmp = [os.path.join(nd, "facefix-before.jpg"), os.path.join(nd, "facefix-after.jpg")]
            render.closeup(mesh, view, centre, zoom).save(tmp[0], "JPEG", quality=88)
            render.closeup(after, view, facefix.denormalise_centre(after, ff["centre_n"]), zoom).save(
                tmp[1], "JPEG", quality=88)
            if render.compare_strip(tmp, os.path.join(nd, "facefix-compare.jpg")):
                nmeta["files"]["facefix_compare"] = "facefix-compare.jpg"
            for t in tmp:
                os.remove(t)
        except Exception as e:   # noqa: BLE001 — 比較圖失敗不影響成品
            log("臉部修平前後比較圖失敗：%r" % e)
        nmeta["facefix"]["secs_total"] = round(time.time() - t0, 1)
        store.write_meta(nd, nmeta)
    except Exception as e:
        shutil.rmtree(nd, ignore_errors=True)
        log("臉部修平失敗：%r" % e)
        if isinstance(e, gr.Error):
            raise
        raise _unexpected(e) from e
    store.update_meta(OUT_DIR, gid, facefix_last={"gid": nmeta["id"]})
    info = (result_md(nmeta) + "\n\n已存進「作品庫」（`%s`）。" % nmeta["id"] + "\n\n" + facefix_md_line(nmeta))
    return out_view, files, info, nmeta["id"]


def facefix_compare(meta, d=None):
    """臉部修平前後的比較圖：這筆就是修平的 → 它自己的；這筆修平過 → 最近那次的。沒有 → None。"""
    d = d or store.entry_dir(OUT_DIR, meta["id"])
    f = meta["files"].get("facefix_compare")
    if f and d and os.path.exists(os.path.join(d, f)):
        return os.path.join(d, f)
    last = (meta.get("facefix_last") or {}).get("gid")
    if last:
        dd, mm, _ = _detail(last)
        if mm and mm["files"].get("facefix_compare") and os.path.exists(os.path.join(dd, mm["files"]["facefix_compare"])):
            return os.path.join(dd, mm["files"]["facefix_compare"])
    return None


def facefix_status_md(meta):
    """修平區下面那一行：這筆修平過 → 指到新的那筆。（這筆本身是修平的：結果已經在作品說明裡，不重複。）"""
    last = (meta.get("facefix_last") or {}).get("gid")
    if last and _detail(last)[1]:
        return "上次修平存成 `%s`（在作品庫）。" % last
    return ""


def facefix_current(gid, tap_xy, radius_pct, strength, mode, longest_mm, progress=gr.Progress()):
    """單張分頁的「臉部修平」（背景工作 facefix；不用顯卡）。輸出跟 ultra_current 一樣。"""
    if not gid:
        raise gr.Error("先生成一個（或點一個候選）")
    t0 = time.time()
    try:
        with busy():
            view, files, info, nid = face_fix(gid, tap_xy, radius_pct, strength, mode, longest_mm, progress)
    except Exception as e:
        note_fail(t0, "臉部修平", e)
        raise
    _facefix_note(t0, nid)
    return view, files, info, nid, _hide(), _hide(), _hide()


def gallery_facefix(gid, tap_xy, radius_pct, strength, mode, mm, progress=gr.Progress()):
    """作品庫的「臉部修平」（背景工作 gfacefix）。回傳新的一筆的 id。"""
    if not gid:
        raise gr.Error("先點一個作品")
    t0 = time.time()
    try:
        with busy():
            _v, _f, _i, nid = face_fix(gid, tap_xy, radius_pct, strength, mode, mm, progress)
    except Exception as e:
        note_fail(t0, "臉部修平", e)
        raise
    _facefix_note(t0, nid)
    return nid


def _facefix_note(t0, nid):
    d, meta, _ = _detail(nid)
    photos = None
    if meta and meta["files"].get("facefix_compare"):
        photos = [os.path.join(d, meta["files"]["facefix_compare"])]
    note_done(t0, "臉部修平", [nid], photos=photos, line=facefix_md_line(meta or {}).replace("**", "") or None)


# ───────────────────────── 第十輪：把照片上的圖案刻上去 ─────────────────────────

ENGRAVE_ABOUT = ("模型只有形狀，照片裡「畫上去」的花紋、字、商標做出來是平的。這裡把照片上**比旁邊深的地方**淺淺刻進表面"
                 "（豹紋、商標、衣服花樣、眼睛）。\n\n- 只刻照片看得到的那一面，背面不動；素面的東西不需要用；很重的影子和反光還是可能被刻進去"
                 "\n- 不用顯卡，約 1 分鐘，存成新的一件，原本那件留著")


def can_engrave(meta, d=None):
    """「把照片上的圖案刻上去」能不能用在這一筆。回傳 (可以?, 原因)。"""
    ok, why = can_facefix(meta, d)
    if not ok:
        return False, why.replace("臉部修平", "刻圖案").replace("修平", "刻")
    if meta.get("mode") not in ("single", "text"):
        return False, "刻圖案只能用在一張照片做的作品"
    if meta.get("engrave"):
        return False, "這件已經刻過了。要換深淺，到作品庫點原本那件再刻一次"
    d = d or store.entry_dir(OUT_DIR, meta["id"])
    if not os.path.exists(os.path.join(d, "cutout.png")):
        return False, "這筆沒有留下去背的照片"
    return True, ""


def engrave_md_line(meta):
    e = meta.get("engrave") or {}
    if not e:
        return ""
    mm = float((meta.get("print_opts") or {}).get("longest_mm") or 80)
    return "**刻上照片的圖案**：深淺「%s」，最深 %.2f mm（以最長邊 %d mm 計）。" % (
        engrave.LEVEL_ZH.get(e.get("level"), e.get("level")), float(e.get("max_pct") or 0) / 100 * mm, mm)


def engrave_entry(gid, level="normal", longest_mm=None, progress=None):
    """這一筆的主網格＋它的去背照片 → 刻上圖案 → 同一組的新一筆（fixed_from）。回傳 (預覽, 檔案, 說明, 新 id)。"""
    d, meta, _ = _detail(gid) if gid else (None, None, None)
    if not meta:
        raise gr.Error("找不到這筆作品")
    ok, why = can_engrave(meta, d)
    if not ok:
        raise gr.Error(why)
    level = level if engrave.LEVELS.get(level) else "normal"
    prog = progress or (lambda *a, **k: None)
    t0 = time.time()
    stage(prog, 0.05, 2, "讀網格")
    mesh = load_glb(os.path.join(d, meta["files"]["glb"]))
    stage(prog, 0.1, 3, "對照片、刻圖案")
    try:
        with Image.open(os.path.join(d, "cutout.png")) as im:
            new, info = engrave.engrave(mesh, im.convert("RGBA"), level, scoring.prior_for(meta.get("model")), log)
    except engrave.EngraveError as e:
        raise gr.Error(str(e)) from None
    po = dict(meta.get("print_opts") or {})
    longest = float(longest_mm or po.get("longest_mm", 80))
    keep_closed = bool(mesh.is_watertight) and pp.is_manifold(new) is True
    nd, nmeta = new_entry(meta.get("mode") or "single", meta.get("model"), meta.get("group") or gid)
    try:
        for name in sorted(os.listdir(d)):
            if name.startswith(("input", "cutout")) and name.endswith(".png"):
                shutil.copy(os.path.join(d, name), os.path.join(nd, name))
        nmeta.update(fixed_from=gid, prep=meta.get("prep"), text=meta.get("text"), params=dict(meta.get("params") or {}, engrave=level),
                     views=meta.get("views") or ["front"], face_seen=meta.get("face_seen"), engrave=dict(info, **{"from": gid}))
        po2 = print_opts(longest, po.get("repair", True) and not keep_closed, po.get("flat_pct", 0), "off")
        out_view, files = write_outputs(nd, nmeta, new, po2, time.time() - t0,
                                        {"faces_raw": int(len(mesh.faces)), "stages": {"engrave": info["secs"]}}, prog)
        nmeta = store.read_meta(nd) or nmeta
        stage(prog, 0.97, 5, "前後比較圖")
        tmp = []
        try:
            for k, m in enumerate((mesh, new)):
                tmp.append(os.path.join(nd, "engrave-%d.jpg" % k))
                render.render_view(m, info["az"], info["el"], 640).save(tmp[-1], "JPEG", quality=88)
            if render.compare_strip(tmp, os.path.join(nd, "engrave-compare.jpg")):
                nmeta["files"]["engrave_compare"] = "engrave-compare.jpg"
        except Exception as e:   # noqa: BLE001 — 比較圖失敗不影響成品
            log("刻圖案的比較圖失敗：%r" % e)
        for t in tmp:
            if os.path.exists(t):
                os.remove(t)
        store.write_meta(nd, nmeta)
    except Exception as e:
        shutil.rmtree(nd, ignore_errors=True)
        log("刻圖案失敗：%r" % e)
        if isinstance(e, gr.Error):
            raise
        raise _unexpected(e) from e
    info_md = result_md(nmeta) + "\n\n已存進「作品庫」（`%s`）。" % nmeta["id"] + "\n\n" + engrave_md_line(nmeta)
    return out_view, files, info_md, nmeta["id"]


def _engrave_job(gid, level, mm, progress):
    t0 = time.time()
    try:
        with busy():
            out = engrave_entry(gid, level, mm, progress)
    except Exception as e:
        note_fail(t0, "刻圖案", e)
        raise
    d, meta, _ = _detail(out[3])
    f = (meta or {}).get("files", {}).get("engrave_compare")
    note_done(t0, "刻圖案", [out[3]], photos=[os.path.join(d, f)] if f else None,
              line=engrave_md_line(meta or {}).replace("**", "") or None)
    return out


def engrave_current(gid, level, longest_mm, progress=gr.Progress()):
    """單張分頁（背景工作 engrave；不用顯卡）。輸出跟 facefix_current 一樣。"""
    return _engrave_job(gid, level, longest_mm, progress) + (_hide(), _hide(), _hide())


def gallery_engrave(gid, level, mm, progress=gr.Progress()):
    """作品庫（背景工作 gengrave）。回傳新的一筆的 id。"""
    return _engrave_job(gid, level, mm, progress)[3]


def _engrave_check(gid):
    meta = _detail(gid)[1] if gid else None
    if not meta:
        raise gr.Error("先生成一個（或點一個作品）")
    ok, why = can_engrave(meta)
    if not ok:
        raise gr.Error(why)
    return "刻圖案・%s 種子 %s" % (meta.get("model_label", ""), (meta.get("params") or {}).get("seed", "?"))


def submit_engrave(gid, level, longest_mm, b_state=None):
    title = _engrave_check(gid)
    return _accepted("engrave", title, {"gid": gid, "level": level, "longest_mm": longest_mm},
                     extra={"ctx": b_state if isinstance(b_state, dict) else None})


def submit_gengrave(gid, level, mm):
    return _accepted("gengrave", _engrave_check(gid) + "（%s）" % gid, {"gid": gid, "level": level, "mm": mm})


# ───────────────────────── 第十二輪：分格精修（照片放大切成幾格，一格一格精修，再拼回一整件） ─────────────────────────

TILES_ABOUT = ("照片放大、切成 %d 格，每一格跟模型上那一塊一起再精修一次，最後拼回一整件。字、商標、手、衣服這種小地方會更清楚。"
               "\n\n- 差最多的是全身人像（臉、眼鏡、項鍊、手）；東西本來就佔滿照片的，差不多，不用特地跑"
               "\n- 要整張顯卡，約半小時\n- 還沒做過二次精修的，會先整件精修一次（那件也會留在作品庫）"
               "\n- 某一格跑掉（憑空長出東西）會換種子重做一次，還是不行就用原本的，不會壞掉整件" % tiles.CELLS)


def can_tiles(meta, d=None):
    """「分格精修」能不能用在這一筆。回傳 (可以?, 原因)。"""
    if not meta:
        return False, "找不到這筆作品"
    if (meta.get("ultra") or {}).get("tiles"):
        return False, "這件已經分格精修過了"
    if meta.get("engrave"):
        return False, "這件刻過圖案了：先分格精修，再刻圖案"
    if (meta.get("params") or {}).get("preset") == "draft":
        return False, "草稿太粗，先用精細模式重做再分格精修"
    pr = dict(meta.get("params") or {})
    if pr.get("preset") == "ultra":
        pr["preset"] = "fine"
    ok, why = can_ultra(dict(meta, params=pr), d)
    return ok, why.replace("二次精修", "分格精修")


def tiles_plan_md(meta):
    if not REFINE_OK:
        return ULTRA_MISSING
    first = (meta.get("params") or {}).get("preset") != "ultra"
    secs = (tiles.CELLS * TILE_COST + first) * ultra_typical()[0]
    return "%s精修 %d 格，約 %d 分鐘%s。可以離開網頁，做好會通知。" % (
        "先整件精修一次，再" if first else "", tiles.CELLS, max(1, round(secs / 60.0)), _cost_md(secs))


def _tiles_work(job, prog):
    """回傳 make(raw_ply)：切格 → 每一格精修 → 拼回。給 _refine_finish 用。"""
    def make(out):
        nd, t0 = job["nd"], time.time()
        whole = load_glb(job["mesh"])
        rgba = Image.open(job["cut"]).convert("RGBA")
        stage(prog, 0.02, 1, "找照片的角度、切格子")
        try:
            fr, cam = tiles.frame(whole, rgba, scoring.prior_for(job["meta"].get("model")))
            parts = tiles.cut(whole, rgba, fr, cam)
        except (tiles.TileError, headswap.SwapError) as e:
            raise gr.Error(str(e)) from None
        stages, used, lowered, peak = {"cut": round(time.time() - t0, 2)}, dict(job["settings"]), None, 0.0
        lim = float((score_cfg() or scoring.DEFAULTS).get("guard_drift", scoring.DEFAULTS["guard_drift"]))
        rows, secs = [], 0.0
        for i, p in enumerate(parts):
            lo = 0.05 + 0.65 * i / len(parts)
            name = "第 %d／%d 格" % (i + 1, len(parts))
            base = os.path.join(nd, "tile")
            p["mesh"].export(base + ".glb")
            p["image"].save(base + ".png")
            for t in range(1 + TILE_RETRY):                 # 跑掉（憑空長出東西）→ 換個種子再做一次；還是不行 → 用原本的
                r, st, low, sg = _call_refiner(
                    "run", prog, used, job["note"], over=TILE_OVER, image=base + ".png", mesh=base + ".glb", out=base + ".ply", seed=job["seed"] + t,
                    show=lambda f, desc="", lo=lo, name=name, t=t: stage(prog, lo + 0.65 / len(parts) * float(f), 3, "%s%s：%s" % (
                        name, "（重做）" if t else "", desc or "精修中")))
                used, lowered, peak = st, lowered or low, max(peak, float(r.get("vram_peak_gb") or 0))
                secs += float(r.get("secs") or 0)
                for k, x in sg.items():
                    stages[k] = round(stages.get(k, 0) + x, 2)
                fine = trimesh.load(base + ".ply", force="mesh", process=False)
                if len(fine.faces) > TILE_FACES:
                    fine = simplify(fine, TILE_FACES)
                fine, extra = tiles.prune(p["mesh"], fine.apply_transform(tiles.fit(fine, p["mesh"])))
                if extra:
                    log("分格精修：%s刪掉 %d 塊憑空長出來的碎塊" % (name, extra))
                try:
                    headswap.solid(fine.vertices, fine.faces)
                except headswap.SwapError:                  # 精修的輸出有時候有破洞（例如鞋底）：先補起來再看有沒有跑掉
                    fine, _r = pp.repair(fine, faces_cap=TILE_FACES, log=log)
                dr = tiles.drift(p["mesh"], fine, cam, p["cell"])
                bad = max(float(dr.get("new") or 0), float(dr.get("lost") or 0)) > lim
                if not bad:
                    break
                log("分格精修：%s跑掉了（種子 %d，%s）" % (name, job["seed"] + t, dr))
            rows.append({"box": [round(x, 1) for x in p["box"]], "seed": job["seed"] + t, "drift": dr, "kept": not bad})
            if not bad:
                p["fine"] = fine
            for ext in (".glb", ".png", ".ply"):
                if os.path.exists(base + ext):
                    os.remove(base + ext)
        if not any(x["kept"] for x in rows):
            raise gr.Error("每一格精修都跑掉了（憑空長出東西），所以沒有存。原本那件還在。", duration=None)
        stage(prog, 0.72, 4, "把每一格拼回去")
        t1 = time.time()
        try:
            new, info = tiles.merge(whole, cam, parts, log, TILES_MAX)
        except (tiles.TileError, headswap.SwapError) as e:
            raise gr.Error(str(e)) from None
        stages["merge"] = round(time.time() - t1, 2)
        new.export(out)
        job["tiles"] = dict(info, rows=rows, lens=cam.lens)
        return ({"n_faces_raw": len(new.faces), "watertight_raw": bool(new.is_watertight), "secs": round(secs, 1),
                 "vram_peak_gb": peak or None}, used, lowered, stages)
    return make


TILE_FACES = 800_000              # 每一格
TILES_MAX = 1_500_000             # 拼好的一整件
TILE_RETRY = 1
# 一格的步數跟整件一樣（15）；點數（num_latents）減半的話，很密的細節（舞者腳上的網飾）會變亂，所以不減
# scale：切開的一格常常剛好頂到計算範圍的邊（腳底），那裡會破洞、旁邊憑空長出薄片；留 6 % 的邊就沒有了
TILE_OVER = {"steps": 15, "scale": 0.94}
TILE_COST = 1.2                   # 一格要花整件精修的幾倍時間（含切、對位、整理；實測四格約 23 分半）


def tiles_make(gid, longest_mm=None, progress=None):
    """分格精修。回傳跟 refine_ultra 一樣的 (預覽, 檔案, 說明, 新 id, verdict)。"""
    d, meta, _ = _detail(gid)
    if not REFINE_OK:
        raise gr.Error("二次精修（超細）這台沒有裝：在電腦重跑 start.ps1")
    ok, why = can_tiles(meta, d)
    if not ok:
        raise gr.Error(why)
    prog, t0 = progress or (lambda *a, **k: None), time.time()
    if (meta.get("params") or {}).get("preset") != "ultra":
        first = refine_retry(gid, longest_mm, progress)
        if first[4] == "better":                            # 沒過的話就直接從原本那件切
            gid = first[3]
            d, meta, _ = _detail(gid)
    pr, po = dict(meta.get("params") or {}), dict(meta.get("print_opts") or {})
    settings, note = refine_settings()
    seed = int(pr.get("seed", 0) or 0)
    job = {"gid": gid, "d": d, "meta": meta, "pr": pr, "settings": settings, "note": note, "engine": "ultrashape", "seed": seed,
           "po": print_opts(longest_mm or po.get("longest_mm", 80), po.get("repair", True), po.get("flat_pct", 0)),
           "src_seed": seed, "image": None, "cut": os.path.join(d, "cutout.png"), "mesh": os.path.join(d, meta["files"]["glb"])}
    _refine_begin(job)
    job["p"]["faces"] = TILES_MAX
    return _refine_finish(job, _tiles_work(job, prog), prog, t0, before=lambda m: m["ultra"].update(tiles=job["tiles"]))


def tiles_current(gid, longest_mm, progress=gr.Progress()):
    """單張分頁（背景工作 tiles）。輸出跟 ultra_current 一樣。"""
    return _ultra_single(gid, "分格精修", "先生成一個（或點一個作品）", lambda: tiles_make(gid, longest_mm, progress))


def gallery_tiles(gid, mm, progress=gr.Progress()):
    """作品庫（背景工作 gtiles）。回傳新的一筆的 id。"""
    return _ultra_gallery(gid, "分格精修", lambda: tiles_make(gid, mm, progress))


def _tiles_check(gid):
    meta = _detail(gid)[1] if gid else None
    if not meta:
        raise gr.Error("先生成一個（或點一個作品）")
    if not REFINE_OK:
        raise gr.Error("二次精修（超細）這台沒有裝：在電腦重跑 start.ps1")
    ok, why = can_tiles(meta)
    if not ok:
        raise gr.Error(why)
    return "分格精修・%s 種子 %s" % (meta.get("model_label", ""), (meta.get("params") or {}).get("seed", "?"))


def submit_tiles(gid, longest_mm, b_state=None):
    title = _tiles_check(gid)
    return _accepted("tiles", title, {"gid": gid, "longest_mm": longest_mm},
                     extra={"ctx": b_state if isinstance(b_state, dict) else None})


def submit_gtiles(gid, mm):
    return _accepted("gtiles", _tiles_check(gid) + "（%s）" % gid, {"gid": gid, "mm": mm})


def tiles_extras(meta, d):
    """entry_extras 最後兩個（第十二輪）：分格精修那一格、要多久。"""
    on = bool(meta and can_tiles(meta, d)[0])
    return gr.update(visible=on, open=False), gr.update(value=tiles_plan_md(meta) if on else "")


def can_reroll(meta):
    """「換個種子再精修一次」：這筆是二次精修的結果、原本那筆還在、而且可以精修。回傳 (可以?, 原因)。"""
    if not meta or (meta.get("params") or {}).get("preset") != "ultra" or not meta.get("refined_from") \
            or not meta.get("ultra"):
        return False, "只有二次精修（超細）的結果可以換種子再精修"
    src = _detail(meta["refined_from"])[1]
    if not src:
        return False, "精修前的那一筆已經刪掉了，不能再精修"
    return can_ultra(src)


def reroll_plan_md(meta):
    if not REFINE_OK or not can_reroll(meta)[0]:
        return ""
    px = subject_px_line(subject_px(store.entry_dir(OUT_DIR, meta["refined_from"])))
    return "**換個種子再精修一次**：%s約 %d 分鐘，整張顯卡都要用。%s" % (
        REROLL_LINE, max(1, round(ultra_typical()[0] / 60.0)), ("\n\n" + px) if px else "")


def _reroll_check(gid):
    """回傳 (精修前那筆的 id, 新種子, 引擎, 要用的圖或 None, 標題)。"""
    meta = _detail(gid)[1] if gid else None
    if not meta:
        raise gr.Error("先生成一個（或點一個作品）")
    if not REFINE_OK:
        raise gr.Error("二次精修（超細）這台沒有裝：在電腦重跑 start.ps1")
    ok, why = can_reroll(meta)
    if not ok:
        raise gr.Error(why)
    pr = meta.get("params") or {}
    seed = int(pr.get("seed", 0) or 0)
    fc = (meta.get("ultra") or {}).get("face")
    if fc:                                             # 臉多試幾次的那幾個種子已經算過了（同一個種子 = 同一個結果）
        seed = (seed + fc["n"] - 1 - fc["index"]) % 2**31
    seed = (seed + 1) % 2**31
    engine = pr.get("refiner") or "ultrashape"
    img = None
    if (meta.get("ultra") or {}).get("image") == "flattened":       # 上次用抹平的照片 → 這次也用同一張
        p = os.path.join(store.entry_dir(OUT_DIR, gid), "cutout-refine.png")
        img = p if os.path.exists(p) else None
    title = "換個種子再精修・%s 種子 %s" % (meta.get("model_label", ""), seed)
    return meta["refined_from"], seed, engine, img, title


def submit_reroll(gid, longest_mm, b_state=None):
    """單張分頁的「換個種子再精修一次」：精修前那一筆用 種子 + 1 再精修（背景工作 ultra）。"""
    src, seed, engine, img, title = _reroll_check(gid)
    return _accepted("ultra", title, {"gid": src, "longest_mm": longest_mm, "seed": seed, "engine": engine},
                     files={"image": img} if img else None,
                     extra={"ctx": b_state if isinstance(b_state, dict) else None})


def submit_greroll(gid, mm):
    src, seed, engine, img, title = _reroll_check(gid)
    return _accepted("gultra", title + "（%s）" % src, {"gid": src, "mm": mm, "seed": seed, "engine": engine},
                     files={"image": img} if img else None)


def _facefix_args(gid, tap, radius_pct, strength, mode):
    meta = _detail(gid)[1] if gid else None
    if not meta:
        raise gr.Error("先生成一個（或點一個作品）")
    ok, why = can_facefix(meta)
    if not ok:
        raise gr.Error(why)
    if not tap:
        raise gr.Error("先在正面圖上點一下臉的中間")
    x, y = _tap_xy(tap)
    return meta, {"gid": gid, "tap_xy": [round(x, 1), round(y, 1)], "radius_pct": _radius_pct(radius_pct),
                  "strength": strength if strength in facefix.ROUNDS else "normal",
                  "mode": "smooth" if mode == "smooth" else "fill"}


def submit_facefix(gid, tap, radius_pct, strength, mode, longest_mm, b_state=None):
    """單張分頁的「修平，存成新的一件」（背景工作 facefix；不用顯卡）。"""
    meta, a = _facefix_args(gid, tap, radius_pct, strength, mode)
    a["longest_mm"] = longest_mm
    return _accepted("facefix", "臉部修平・%s 種子 %s" % (meta.get("model_label", ""), (meta.get("params") or {}).get(
        "seed", "?")), a, extra={"ctx": b_state if isinstance(b_state, dict) else None})


def submit_gfacefix(gid, tap, radius_pct, strength, mode, mm):
    meta, a = _facefix_args(gid, tap, radius_pct, strength, mode)
    a["mm"] = mm
    return _accepted("gfacefix", "臉部修平・%s（%s）" % (meta.get("model_label", ""), gid), a)


def facefix_open(gid):
    """打開「臉部修平」：正面圖（第一次要畫，約 1–2 秒）；點的位置清掉。"""
    p = facefix_front(gid)
    hint = "點一下臉的中間。" if p else "這筆畫不出正面圖。"
    return gr.update(value=p), None, hint


def facefix_tap(gid, radius_pct, evt: gr.SelectData):
    """點了正面圖：記下位置、畫出範圍。點到背景 → 圖不變、說「沒有點到模型」。"""
    tap = list(evt.index)[:2] if evt is not None and evt.index is not None else None
    try:
        im = facefix_preview(gid, tap, radius_pct)
    except gr.Error as e:
        return gr.update(value=facefix_front(gid)), None, str(e.message if hasattr(e, "message") else e)
    return gr.update(value=im), tap, ("外面的紅圈是範圍（圈外一點都不動），細的內圈是全力處理的地方，越往外越輕："
                                      "眼睛、嘴巴要在內圈裡。不對就再點一次；滑桿可以改大小。")


def facefix_radius(gid, tap, radius_pct):
    """滑桿放開：重畫範圍。"""
    if not tap:
        return gr.update()
    try:
        return gr.update(value=facefix_preview(gid, tap, radius_pct))
    except gr.Error:
        return gr.update()


# ── 抹平彩繪（A5；FLATTEN_PAINT_ON 才顯示） ──

def flatten_box(size, tap, pct, subject):
    """照片上點的位置 → 正方形框（半邊 = 主體長邊 × pct %），不超出圖。"""
    x, y = _tap_xy(tap)
    half = max(4.0, float(subject or max(size)) * float(pct) / 100.0)
    w, h = size
    return (int(max(0, x - half)), int(max(0, y - half)), int(min(w, x + half)), int(min(h, y + half)))


def flatten_for(gid, tap, pct):
    """這筆的 cutout.png → 框裡的彩繪抹平 → (新圖, 框, 抹掉幾成, 不行的原因)。"""
    d, meta, _ = _detail(gid) if gid else (None, None, None)
    if not meta or not os.path.exists(os.path.join(d, "cutout.png")):
        raise gr.Error("這筆沒有存去背圖")
    with Image.open(os.path.join(d, "cutout.png")) as im:
        rgba = im.convert("RGBA")
    box = flatten_box(rgba.size, tap, pct, subject_px(d))
    out, frac, why = prep.flatten_paint(rgba, box)
    return out, box, frac, why


def flatten_preview(gid, tap, pct):
    """抹平前後（只有框那一塊，左：原本，右：抹平）。回傳 (圖, 說明)。"""
    if not tap:
        return None, "在照片上點一下臉的中間。"
    out, box, frac, why = flatten_for(gid, tap, pct)
    d = store.entry_dir(OUT_DIR, gid)
    with Image.open(os.path.join(d, "cutout.png")) as im:
        before = preview_on_white(im.convert("RGBA").crop(box), 256)
    after = preview_on_white(out.crop(box), 256)
    strip = Image.new("RGB", (516, 256), (255, 255, 255))
    strip.paste(ImageOps.contain(before, (256, 256)), (0, 0))
    strip.paste(ImageOps.contain(after, (256, 256)), (260, 0))
    if why:
        return strip, why
    return strip, "框裡抹掉 %.0f %%（眼睛、眉毛、嘴巴換成旁邊的膚色）。只有精修用的那份照片會改，原圖不動。" % (100 * frac)


def flatten_image_file(gid, tap, pct):
    """送出前：抹平的那張存成暫存檔（背景工作會再複製一份）。不行 → gr.Error。"""
    out, _box, _frac, why = flatten_for(gid, tap, pct)
    if why:
        raise gr.Error(why)
    tmp = os.path.join(OUT_DIR, "_tmp", "flat")
    os.makedirs(tmp, exist_ok=True)
    p = os.path.join(tmp, "%s-%d.png" % (gid, int(time.time() * 1000)))
    out.save(p)
    return p


def flatten_open(gid, on):
    """勾了「先抹平」→ 顯示這筆的去背圖（點臉的位置）。"""
    if not on or not gid:
        return gr.update(visible=False), gr.update(value=None), None, None, ""
    d = store.entry_dir(OUT_DIR, gid)
    p = os.path.join(d, "cutout.png") if d else None
    if not p or not os.path.exists(p):
        return gr.update(visible=True), gr.update(value=None), None, None, "這筆沒有存去背圖"
    return gr.update(visible=True), gr.update(value=p), None, None, "在照片上點一下臉的中間。"


def flatten_tap(gid, pct, evt: gr.SelectData):
    tap = list(evt.index)[:2] if evt is not None and evt.index is not None else None
    im, md = flatten_preview(gid, tap, pct)
    return tap, im, md


def refine_current(gid, longest_mm, progress=gr.Progress()):
    if not gid:
        raise gr.Error("先生成一個（或點一個候選）")
    t0 = time.time()
    try:
        with busy():
            view, files, info, nid = refine_entry(gid, longest_mm, progress)
    except Exception as e:
        note_fail(t0, "精細重做", e)
        raise
    note_done(t0, "精細重做", [nid])
    return view, files, info, nid, _hide(), _hide(), _hide()


def compare_single(image_path, faces, longest_mm, seed, random_seed, repair, flat, keep_largest, grow, upscale,
                   thin=0, progress=gr.Progress()):
    """三個模型依序跑（同一張去背圖、同一個種子、各自的精細預設值），每跑完一個就更新畫面。
    每個結果都是作品庫裡獨立的一筆，共用同一個 group。一個失敗不影響其他的。"""
    if not image_path:
        raise gr.Error("請先上傳一張圖片")
    seed = pick_seed(seed, random_seed)
    order = list(MODEL_INFO)
    todo = [k for k in order if k in AVAILABLE]
    if not todo:
        raise gr.Error("沒有可用的模型")
    rows = {k: ("等待中…" if k in AVAILABLE else "沒安裝，略過") for k in order}
    scores = {}
    done = []
    views = {}
    po = print_opts(longest_mm, repair, flat)

    def table():
        out = ["**模型比較**　種子 `%d`（每個模型用自己的精細預設值）" % seed, "",
               "| 模型 | 結果 | 評分 |", "|---|---|---|"]
        for k in order:
            out.append("| %s | %s | %s |" % (MODEL_INFO[k]["label"], rows[k], scores.get(k, "—")))
        out.append("")
        out.append("每個結果都存成作品庫裡的一筆（同一組），不要的可以到作品庫刪掉。")
        return "\n".join(out) + best_line(done, lambda m: m.get("model_label", ""))

    def radio():
        ch = [(MODEL_INFO[k]["label"], k) for k in order if k in views]
        if not ch:
            return gr.update(choices=[], value=None, visible=False)
        return gr.update(choices=ch, value=ch[-1][1], visible=True)

    t0 = time.time()
    ids = []
    cur, files, group = None, [], None   # cur：目前預覽；不要 yield gr.update() 給 Model3D（Gradio 5.50 前端會出錯）
    try:
        with busy():
            stage(progress, 0.02, 1)
            rgba, ck, pinfo = prep_single(image_path, keep_largest, grow, upscale, thin)
            cut, adv = preview_on_white(rgba), prep.advice_md(ck, pinfo)
            yield (cur, files, table(), seed, cut, adv, radio(), views, _hide())
            for i, k in enumerate(todo):
                d, meta = new_entry("single", k)
                group = group or meta["id"]
                meta["group"] = group
                meta["prep"] = pinfo
                rows[k] = "執行中…"
                yield (cur, files, table(), seed, cut, adv, radio(), views, _hide())

                def prog(f, desc="", _i=i, _k=k):
                    progress((_i + float(f)) / len(todo), desc="%s %s" % (MODEL_INFO[_k]["label"], desc))

                try:
                    store_input(image_path, d, rgba)
                    p = fine_params(k, seed, faces)
                    view, fs, _info = generate_one(k, d, meta, rgba, p, po, prog)
                except Exception as e:   # noqa: BLE001 — 一個失敗不能拖垮其他的
                    shutil.rmtree(d, ignore_errors=True)
                    msg = friendly_error(k, e).splitlines()[0]
                    rows[k] = "失敗：%s" % msg.replace("|", "／")
                    yield (cur, files, table(), seed, cut, adv, radio(), views, _hide())
                    continue
                r = meta["result"]
                rows[k] = "%.0f 秒・%s 面・封閉%s・`%s`" % (r["secs"], format(r["faces"], ","),
                                                       "是" if r["watertight"] else "否", meta["id"])
                scores[k] = score_cap(meta) or "—"
                done.append(meta)
                ids.append(meta["id"])
                views[k] = view
                cur = view
                files = files + fs
                yield (cur, files, table(), seed, cut, adv, radio(), views, _hide())
    except Exception as e:
        note_fail(t0, "模型比較", e)
        raise
    note_done(t0, "模型比較（%d 個成功）" % len(ids), ids)


def show_compare(key, views):
    return (views or {}).get(key)


def run_multi(d, meta, views, params, po, progress):
    """多張圖片：Hunyuan3D-2mv。views = {視角: RGBA}（已存 cutout-*.png）。回傳 (預覽, 檔案, 說明)。"""
    meta["views"] = [t for t, _ in VIEWS if t in views]
    meta["files"]["thumb"] = "thumb.jpg"
    meta["params"] = params
    if not os.path.exists(os.path.join(d, "thumb.jpg")):
        store.make_thumb(views["front"], os.path.join(d, "thumb.jpg"))
    stages = {}
    t0 = time.time()
    try:
        def sub(f, desc=""):
            stage(progress, 0.1 + 0.2 * float(f), 2, desc or STAGES[1])

        with ARB.use("hy2mv", sub) as pipe:
            stages["load"] = round(time.time() - t0, 2)
            _vram_reset()
            t1 = time.time()
            stage(progress, 0.3, 3, "生成中（%d 個角度 → 3D 形狀）" % len(views))
            if FAKE:
                mesh = fake_mesh("hy2mv", params.get("preset"))
                raw = len(mesh.faces)
            else:
                import torch
                from hy3dgen.shapegen import DegenerateFaceRemover, FloaterRemover
                # 合約：upstream_contract.py
                mesh = pipe(image=views, num_inference_steps=int(params["steps"]),
                            guidance_scale=float(params["guidance"]), octree_resolution=int(params["octree"]),
                            num_chunks=20000, generator=torch.manual_seed(int(params["seed"])),
                            output_type="trimesh")[0]
                if mesh is None:
                    raise gr.Error("這次沒有產生出表面，換個種子再試")
                mesh = FloaterRemover()(mesh)
                mesh = DegenerateFaceRemover()(mesh)
                raw = len(mesh.faces)
                faces = int(params.get("faces") or 0)
                if faces > 0 and raw > faces:
                    mesh = simplify(mesh, faces)      # 第五輪：跟其他模型同一個簡化（保護拓樸／邊界）
            stages["generate"] = round(time.time() - t1, 2)
            vram = _vram_peak()
        stage(progress, 0.85, 4)
        view, files = write_outputs(d, meta, mesh, po, time.time() - t0,
                                    {"faces_raw": raw, "stages": stages, "vram_peak_gb": vram}, progress)
    except Exception as e:
        shutil.rmtree(d, ignore_errors=True)
        log("多張模式失敗：%r" % e)
        if isinstance(e, gr.Error):
            raise
        raise gr.Error(friendly_error("hunyuan2mv", e), duration=None, title="出錯了") from e
    info = result_md(meta).replace("多張・", "多張 %d 個角度・" % len(views)) + \
        "\n\n已存進「作品庫」（`%s`）。" % meta["id"] + next_step(meta)
    return view, files, info


VIEW_ZH = {t: lbl.split("（")[0] for t, lbl in VIEWS}


def prep_multi(paths, keep_largest, grow, upscale):
    """多張：每個角度去背（快取）＋檢查，加上「距離不一樣」的檢查。
    回傳 ({視角: RGBA}, {視角: info}, {視角: [檢查]})。"""
    views, infos, cks = {}, {}, {}
    for tag, path in paths.items():
        rgba, ck, info = prep_single(path, keep_largest, grow, upscale)
        views[tag], infos[tag], cks[tag] = rgba, info, list(ck)
    for tag, c in prep.scale_checks(infos).items():
        cks[tag].append(c)
        infos[tag]["checks"] = infos[tag].get("checks", []) + [c["code"]]
    return views, infos, cks


def multi_advice(infos, cks):
    """多張的檢查結果：有問題的角度一行。"""
    lines = []
    for tag, _l in VIEWS:
        for c in cks.get(tag, []):
            lines.append("- ⚠️ **%s**：%s" % (VIEW_ZH[tag], c["text"]))
    models = sorted({i.get("cutout_model", "?") for i in infos.values()})
    head = "去背：%s" % "、".join(models)
    up = [VIEW_ZH[t] for t, i in infos.items() if i.get("upscaled")]
    if up:
        head += "；%s主體太小，已放大" % "、".join(up)
    if not lines:
        return head + "\n\n✅ %d 張看起來都沒問題。" % len(infos)
    return head + "\n\n" + "\n".join(lines) + "\n\n（只是提醒，還是可以直接生成。）"


def prep_preview_multi(front, left, back, right, keep_largest, grow, upscale):
    """多張分頁：上傳（或改救援設定）就去背、檢查。回傳 (去背圖清單, 說明)。"""
    given = {k: v for k, v in zip(["front", "left", "back", "right"], [front, left, back, right]) if v}
    if not given:
        return [], ""
    with busy():
        try:
            views, infos, cks = prep_multi(given, keep_largest, grow, upscale)
        except gr.Error as e:
            return [], "⚠️ " + str(e.message if hasattr(e, "message") else e)
    gal = [(preview_on_white(views[t]), VIEW_ZH[t]) for t, _ in VIEWS if t in views]
    return gal, multi_advice(infos, cks)


def generate_multi(front, left, back, right, faces, longest_mm, steps, guidance, octree, seed, random_seed,
                   preset, repair, flat, keep_largest=False, grow=0, upscale=True, progress=gr.Progress()):
    given = {k: v for k, v in zip(["front", "left", "back", "right"], [front, left, back, right]) if v}
    if "front" not in given:
        raise gr.Error("正面一定要上傳")
    if len(given) < 2:
        raise gr.Error("至少要正面＋另一個角度；只有一張請用「單張圖片」分頁")
    seed = pick_seed(seed, random_seed)
    t0 = time.time()
    title = "多張 Hunyuan3D-2mv %s" % PRESET_LABEL.get(preset or "fine", "")
    try:
        with busy():
            d, meta = new_entry("multi", "hunyuan2mv")
            try:
                stage(progress, 0.05, 1)
                views, infos, cks = prep_multi(given, keep_largest, grow, upscale)
                for tag, path in given.items():
                    save_input(path, d, "input-%s.png" % tag)
                    views[tag].save(os.path.join(d, "cutout-%s.png" % tag))
            except Exception:
                shutil.rmtree(d, ignore_errors=True)
                raise
            meta["prep"] = {"views": infos}
            previews = [(preview_on_white(views[t]), VIEW_ZH[t]) for t, _ in VIEWS if t in views]
            params = {"seed": seed, "steps": int(steps), "guidance": float(guidance), "octree": int(octree),
                      "faces": face_budget(preset or "fine", faces), "faces_ui": int(faces or 0),
                      "preset": preset or "fine"}
            view, files, info = run_multi(d, meta, views, params, print_opts(longest_mm, repair, flat), progress)
    except Exception as e:
        note_fail(t0, title, e)
        raise
    note_done(t0, title, [meta["id"]])
    return view, files, info, seed, previews, multi_advice(infos, cks)


# ───────────────────────── 文字轉 3D ─────────────────────────

PROMPT_ZH = ("{subject}。單一物體的產品照，整個物體完整入鏡、置中、佔畫面約七成，稍微從斜前方 45 度、略高的角度拍攝。"
             "純白色背景，柔和均勻的攝影棚燈光，沒有陰影，沒有地面，沒有其他物品，沒有文字，沒有浮水印，沒有人手。"
             "{style}")
PROMPT_EN = ("{subject}. A studio product photo of one single object, the entire object fully visible, centered, "
             "filling about 70% of the frame, three-quarter front view from slightly above. Pure white seamless "
             "background, soft even studio lighting, no shadow, no ground, no other objects, no text, no watermark, "
             "no hands. {style}")
STYLES = {   # 風格：換掉提示詞最後一句（中文, 英文）
    "公仔／玩具": ("造型厚實、輪廓清楚，像一個可以 3D 列印的實體公仔或模型，啞光單色材質。",
              "Solid, chunky, clearly defined silhouette, like a physical 3D-printed figurine or model, "
              "matte single-colour material."),
    "寫實物品": ("造型寫實、比例正確、輪廓清楚，像一個可以 3D 列印的實體物品，啞光單色材質。",
             "Realistic shape and proportions, clearly defined silhouette, like a physical 3D-printed object, "
             "matte single-colour material."),
    "Q版卡通": ("Q 版卡通造型，大頭小身體，圓潤厚實、輪廓清楚，像一個可以 3D 列印的公仔，啞光單色材質。",
              "Chibi cartoon style, big head and small body, round and chunky, clearly defined silhouette, "
              "like a 3D-printed figurine, matte single-colour material."),
    "低多邊形": ("低多邊形（low poly）風格，平面切面明顯，造型厚實，像一個可以 3D 列印的模型，啞光單色材質。",
             "Low-poly style with clear flat facets, chunky form, like a 3D-printed model, "
             "matte single-colour material."),
}
CJK_RE = re.compile(r"[㐀-鿿豈-﫿]")


def build_prompt(text, style, to_simplified=False):
    text = (text or "").strip().rstrip("。.")
    zh, en = STYLES.get(style, STYLES["公仔／玩具"])
    if CJK_RE.search(text):
        prompt = PROMPT_ZH.format(subject=text, style=zh)
        if to_simplified and OPENCC is not None:
            prompt = OPENCC.convert(prompt)
        return prompt
    return PROMPT_EN.format(subject=text, style=en)


def t2i_generate(text, style, n, seed, random_seed, to_simp, prev_sel, progress=gr.Progress()):
    if not T2I_OK:
        raise gr.Error("文字轉 3D 沒有安裝成功（重跑 start.ps1，看安裝訊息）")
    if not (text or "").strip():
        raise gr.Error("請先寫一段描述，例如：一隻戴安全帽的柴犬")
    seed = pick_seed(seed, random_seed)
    prompt = build_prompt(text, style, bool(to_simp))
    out_dir = os.path.join(OUT_DIR, "_t2i", store.now_tpe().strftime("%Y%m%d-%H%M%S") + "-%04x" % (seed % 65536))
    os.makedirs(out_dir, exist_ok=True)

    def sub(lo, hi):
        return lambda f, desc="": progress(lo + (hi - lo) * float(f), desc=desc)

    t0 = time.time()
    title = "文字轉圖片 %d 張" % int(n)
    try:
        with busy():
            try:
                with ARB.use("t2i", sub(0.0, 0.2)) as w:
                    r = w.call("run", on_progress=sub(0.2, 1.0), prompt=prompt, seed=seed, n=int(n),
                               width=1024, height=1024, steps=9, out_dir=out_dir)
            except gpu.WorkerError as e:
                log("文字轉圖片失敗：%r" % e)
                raise gr.Error(friendly_error("t2i", e), duration=None, title="出錯了") from e
    except Exception as e:
        note_fail(t0, title, e)
        raise
    files, seeds = r["files"], r["seeds"]
    note_done(t0, title, photos=list(files), line="圖片好了，回去挑一張")
    state = {"files": files, "seeds": seeds, "prompt_user": text.strip(), "prompt_final": prompt,
             "style": style, "dir": out_dir}
    gal = [(f, "種子 %d" % s) for f, s in zip(files, seeds)]
    md = "點一張圖來用。都不滿意就換種子或改描述再產生一次。\n\n<details><summary>實際送出的提示詞</summary>\n\n%s\n\n</details>" % prompt
    # 前端會保留上一輪反白的位置（再點它不會觸發 select），所以直接把那一格當成已選取
    if prev_sel is None:
        return gal, state, None, seed, md, None, None, ""
    sel = min(int(prev_sel), len(files) - 1)
    big, cut, adv = _t2i_pick(files[sel])
    return gal, state, sel, seed, md, big, cut, adv


def t2i_select(state, evt: gr.SelectData):
    if not state or evt is None or evt.index is None:
        return None, None, None, ""
    i = int(evt.index if not isinstance(evt.index, (list, tuple)) else evt.index[0])
    if not 0 <= i < len(state["files"]):
        return None, None, None, ""
    big, cut, adv = _t2i_pick(state["files"][i])
    return big, cut, i, adv


def _t2i_prep(f):
    """候選圖去背＋檢查（主體太小會自動放大），結果快取在圖旁邊（-cutout.png、-prep.json）。
    文字轉的圖是白底，不提供救援設定：圖不好重畫一張比較快。回傳 (RGBA, info, 檢查)。"""
    import json
    cache, meta_p = f[:-4] + "-cutout.png", f[:-4] + "-prep.json"
    if os.path.exists(cache) and os.path.exists(meta_p):
        try:
            with open(meta_p, encoding="utf-8") as fh:
                saved = json.load(fh)
            return Image.open(cache).convert("RGBA"), saved["info"], saved["checks"]
        except (OSError, ValueError, KeyError):
            pass
    prep.set_checks(_prefs_cached().get("checks"))
    rgba, ck, info = prep.apply(prep.raw(f, True))
    if np.asarray(rgba)[..., 3].max() == 0:
        raise gr.Error("去背後什麼都沒剩，換一張圖或重新產生")
    rgba.save(cache)
    with open(meta_p, "w", encoding="utf-8") as fh:
        json.dump({"info": info, "checks": ck}, fh, ensure_ascii=False)
    return rgba, info, ck


def _t2i_pick(f):
    """選中的候選圖。回傳 (原圖, 去背預覽, 檢查說明)。"""
    rgba, info, ck = _t2i_prep(f)
    return Image.open(f), preview_on_white(rgba), prep.advice_md(ck, info)


def t2i_to_3d(state, sel, model, faces, longest_mm, steps, guidance, octree, tres, remesh, seed, random_seed,
              preset, repair, flat, progress=gr.Progress()):
    if not state or sel is None:
        raise gr.Error("先產生圖片，再點一張")
    f = state["files"][int(sel)]
    t0 = time.time()
    remember_ui(model, preset, P()["ui"].get("count", 4), longest_mm, faces, flat, repair, random_seed)
    auto = model == AUTO
    model, why = resolve_model(model)
    seed = pick_seed(seed, random_seed)
    title = "文字 → 3D：%s %s" % (_label(model), PRESET_LABEL.get(preset, ""))
    try:
        with busy():
            if auto:
                model, why = auto_first(model, why, preset)
                title = "文字 → 3D：%s %s" % (_label(model), PRESET_LABEL.get(preset, ""))
            d, meta = new_entry("text", model)
            meta["text"] = {"prompt_user": state["prompt_user"], "prompt_final": state["prompt_final"],
                            "style": state.get("style"), "t2i_model": T2I_MODEL, "t2i_seed": state["seeds"][int(sel)]}
            stage(progress, 0.05, 1)
            try:
                _rgba, pinfo, _ck = _t2i_prep(f)
                meta["prep"] = pinfo
                rgba = prepare_input(f, d, cut_cache=f[:-4] + "-cutout.png")
            except Exception:
                shutil.rmtree(d, ignore_errors=True)
                raise
            if auto:
                p = auto_params(model, preset, faces, seed, remesh)
            else:
                p = model_params(model, steps, guidance, octree, tres, remesh, faces, seed, preset)
            view, files, info = generate_one(model, d, meta, rgba, p, print_opts(longest_mm, repair, flat), progress)
    except Exception as e:
        note_fail(t0, title, e)
        raise
    note_done(t0, title, [meta["id"]])
    if auto:
        info += "\n\n自動選了 **%s**：%s" % (_label(model), why)
    return view, files, info, seed


# ───────────────────────── 作品庫 ─────────────────────────

GALLERY_PAGE = 60
GALLERY_FILTERS = [("全部", "all")] + [(v, k) for k, v in store.MODEL_LABELS.items()]


def caption(meta):
    c = meta.get("created", "")
    when = "%s-%s %s" % (c[5:7], c[8:10], c[11:16]) if len(c) >= 16 else meta.get("id", "")
    s = "%s · %s" % (when, meta.get("model_label", ""))
    if meta.get("auto"):
        s = ("自動★ · " if meta["auto"].get("best") else "自動 · ") + s
    if (meta.get("params") or {}).get("preset") == "ultra":
        s = ("分格超細 · " if (meta.get("ultra") or {}).get("tiles") else "超細 · ") + s
    if meta.get("facefix"):
        s = "修平 · " + s
    if meta.get("engrave"):
        s = "刻圖案 · " + s
    if meta.get("head"):
        s = "換頭 · " + s
    if meta.get("candidate"):
        s = "候選 · " + s
    if meta.get("favorite"):
        s = "★ " + s
    if meta.get("rating"):
        s += " · %d星" % meta["rating"]
    if meta.get("title"):
        s += " · " + meta["title"]
    if scoring.ok(meta.get("score")):
        s += " · %.0f分" % meta["score"]["total"]
    return s


def rating_line(entries):
    summ = store.rating_summary(entries)
    if not summ:
        return ""
    parts = ["%s %s %.1f 星（%d 件）" % (m, PRESET_LABEL.get(p, p), avg, n)
             for (m, p), (avg, n) in sorted(summ.items(), key=lambda kv: -kv[1][0])]
    return "\n\n評分平均：" + "、".join(parts)


def gallery_list(model, fav_only, limit):
    """回傳 (縮圖清單, id 清單, 標頭, 載入更多鈕, 刪候選鈕)。"""
    everything = store.list_entries(OUT_DIR)
    entries = [m for m in everything if (model in (None, "all") or m.get("model") == model)
               and (not fav_only or m.get("favorite"))]
    shown = entries[:int(limit or GALLERY_PAGE)]
    items, ids = [], []
    for m in shown:
        d = os.path.join(OUT_DIR, m["id"])
        thumb = m["files"].get("thumb")
        tp = os.path.join(d, thumb) if thumb else None
        if not tp or not os.path.exists(tp):
            tp = store.placeholder_thumb(OUT_DIR)
        items.append((tp, caption(m)))
        ids.append(m["id"])
    more = len(entries) > len(shown)
    head = store.storage_line(OUT_DIR)
    if (model not in (None, "all")) or fav_only:
        head += "　篩選後 %d 件" % len(entries)
    if len(entries) != len(shown):
        head += "　（顯示最新 %d／%d 件）" % (len(shown), len(entries))
    if not entries:
        head += "\n\n還沒有作品。到其他分頁生成一個，就會出現在這裡。"
    head += rating_line(everything)
    agree, tot = store.score_agreement(everything, score_cfg()["tie"])
    if tot >= 3:
        head += "\n\n自動評分跟你挑的一樣：%d／%d 組" % (agree, tot)
    rs = store.repair_stats(everything)
    if rs["voxel"] or rs["open"]:
        head += "\n\n修補：最後手段重建 %d 件、仍不封閉 %d 件" % (rs["voxel"], rs["open"])
    ncand = sum(1 for m in everything if m.get("candidate") and not m.get("favorite"))
    cand_btn = gr.update(visible=ncand > 0, value="刪除未選的候選（%d 件）" % ncand)
    return items, ids, head, gr.update(visible=more), cand_btn


# Gradio 5.50 的 Gallery 沒辦法從 Python 清掉選取（selected_index=None 會被丟掉），
# 而再點「已選取」的那格不會觸發 select。所以改成：下面的詳細資料「永遠顯示目前反白的那格」。
# 清單一變，前端會把反白位置夾在範圍內（min(舊位置, 新長度-1)），這裡用同樣的規則算出要顯示哪一筆。

def detail_outputs(gid, note=""):
    """回傳詳細區的 14 個輸出：sel, detail 顯示, 預覽, 說明, 檔案, 收藏鈕, 確認列, 名字, 評分, 保留鈕, 重做鈕,
    切面預覽圖, 列印分析說明, 列印分析圖（換一件作品時清掉）。"""
    d, meta, md = _detail(gid) if gid else (None, None, None)
    clear = (None, "", gr.update(value=None, visible=False))
    if not meta:
        return (None, gr.update(visible=False), None, "", [], gr.update(), gr.update(visible=False), "",
                gr.update(value=None), _hide(), _hide()) + clear
    pr = meta.get("params") or {}
    can_refine = pr.get("preset") == "draft" and (
        os.path.exists(os.path.join(d, "cutout.png")) or os.path.exists(os.path.join(d, "cutout-front.png")))
    return (gid, gr.update(visible=True), entry_view(d, meta), md + note, entry_files(d, meta),
            gr.update(value="取消收藏" if meta.get("favorite") else "★ 收藏"), gr.update(visible=False),
            meta.get("title", ""), gr.update(value=meta.get("rating")),
            gr.update(visible=bool(meta.get("candidate"))), gr.update(visible=can_refine)) + clear


def gallery_refresh(model, fav_only, limit, selidx, note=""):
    """重新列出作品，詳細區跟著反白位置。輸出：清單 5 個 + 詳細 14 個 + selidx。"""
    items, ids, head, more, cand = gallery_list(model, fav_only, limit)
    gid = None
    if selidx is not None and ids:
        selidx = min(int(selidx), len(ids) - 1)
        gid = ids[selidx]
    return (items, ids, head, more, cand) + detail_outputs(gid, note) + (selidx,)


def gallery_more(model, fav_only, limit):
    limit = int(limit or GALLERY_PAGE) + GALLERY_PAGE
    items, ids, head, more, _cand = gallery_list(model, fav_only, limit)
    return items, ids, head, more, limit


def detail_md(meta):
    lines = ["**%s**　%s・%s" % (meta.get("title") or meta["id"], MODE_LABEL.get(meta.get("mode"), ""),
                                  meta.get("model_label", ""))]
    c = meta.get("created", "")
    pr = meta.get("params", {})
    lines.append("")
    if meta.get("candidate"):
        lines.append("- **候選**（「一次產生幾個」沒選的；按「保留」就不會被「刪除未選的候選」刪掉）")
    lines.append("- 時間：%s" % c.replace("T", " ")[:16])
    ps = "- 種子 `%s`" % pr.get("seed", "?")
    if pr.get("preset"):
        ps += "・%s" % PRESET_LABEL.get(pr["preset"], pr["preset"])
    if pr.get("steps"):
        ps += "・步數 %s・guidance %s" % (pr["steps"], pr.get("guidance"))
    if pr.get("octree"):
        ps += "・網格解析度 %s" % pr["octree"]
    if pr.get("trellis_res"):
        ps += "・%s" % pr["trellis_res"]
    if "remesh" in pr:
        ps += "・重建外殼 %s" % ("開" if pr["remesh"] else "關")
    if pr.get("auto"):
        ps += "・模型是「自動」選的"
    lines.append(ps)
    if meta.get("views") and meta.get("mode") == "multi":
        lines.append("- 角度：%s" % "、".join(meta["views"]))
    pi = meta.get("prep") or {}
    if pi.get("views"):                      # 多張：每個角度一份
        for tag, _l in VIEWS:
            if tag in pi["views"]:
                lines.append(prep_line(pi["views"][tag], VIEW_ZH.get(tag, tag)))
    elif pi.get("cutout_model"):
        lines.append(prep_line(pi))
    if meta.get("result", {}).get("secs"):
        lines.append("- 花了 %.0f 秒" % meta["result"]["secs"])
    mt = meta.get("metrics") or {}
    if mt.get("stages_s"):
        zh = {"load": "載入", "generate": "生成", "simplify": "簡化", "repair": "修補", "export": "存檔",
              "report": "報告", "render": "縮圖", "sample": "取樣", "decode": "取網格", "score": "評分",
              "detail": "細節圖"}
        st = "、".join("%s %.1f" % (zh.get(k, k), v) for k, v in mt["stages_s"].items())
        s = "- 各階段（秒）：%s" % st
        if mt.get("vram_peak_gb"):
            s += "；顯示記憶體高峰 %.1f GB" % mt["vram_peak_gb"]
        lines.append(s)
    body = result_md(meta, done=False)
    if body:
        lines.append(body)
    for sp in meta.get("splits") or []:
        lines.append("- 切成兩半：%d mm、%s、%.0f%%（定位孔 %d 個）" % (
            sp.get("mm", 0), {"z": "上下", "x": "左右", "y": "前後"}.get(sp.get("axis"), sp.get("axis")),
            float(sp.get("frac", 0.5)) * 100, sp.get("pins", 0)))
    for mm, an in sorted((meta.get("analysis") or {}).items(), key=lambda kv: int(kv[0])):
        if an.get("error"):
            continue
        h2 = [h for h in an.get("hollow", []) if h.get("wall_mm") == 2.0]
        s = "- 列印分析（%s mm）：實心 %.1f cm³" % (mm, an.get("solid_cm3", 0))
        if h2:
            s += "；挖空壁厚 2 mm 省 %.0f%%" % h2[0]["saved_pct"]
        if an.get("thin_points"):
            s += "；有太薄的地方"
        lines.append(s)
    if meta.get("text"):
        lines.append("- 描述：%s" % meta["text"].get("prompt_user", ""))
    if meta.get("group"):
        lines.append("- 同一組：`%s`" % meta["group"])
    if meta.get("auto"):
        lines.append(auto_md_detail(meta))
    if meta.get("facefix"):
        lines.append("- 臉部修平自 `%s`：%s" % (meta["facefix"].get("from"), facefix_md_line(meta)))
    if meta.get("engrave"):
        lines.append("- 刻圖案自 `%s`：%s" % (meta["engrave"].get("from"), engrave_md_line(meta)))
    if meta.get("head"):
        lines.append("- " + head_md_line(meta))
    if meta.get("redecode"):
        lines.append("- 再細一級自 `%s`（同一個形狀，網格 %s）：%s" % (meta["redecode"].get("from"),
                                                       meta["redecode"].get("octree"), meta["redecode"].get("why", "")))
    elif meta.get("ultra") and not meta.get("head"):
        lines.append("- 二次精修自 `%s`：%s" % (meta["ultra"].get("from"), ultra_md_line(meta)))
    elif meta.get("refined_from"):
        lines.append("- 用精細模式重做自 `%s`" % meta["refined_from"])
    if meta.get("rating"):
        lines.append("- 評分：%s" % ("★" * int(meta["rating"])))
    if meta.get("migrated"):
        lines.append("- （舊版資料，自動搬進作品庫）")
    lines.append("- 編號：`%s`" % meta["id"])
    return "\n".join(lines)


CHECK_ZH = {"border": "碰邊", "multi": "不只一個東西", "small": "主體太小", "lowres": "解析度低", "blur": "糊",
            "empty": "去背是空的", "scale": "距離不一樣", "thin": "細長的東西"}


def prep_line(pi, who=""):
    """去背／檢查的一行；有警告時附上原始量測（之後拿來校正門檻）。"""
    s = "- %s去背：%s" % (who + " " if who else "", pi.get("cutout_model", "?"))
    if pi.get("upscaled"):
        s += "；放大 %d 倍（%s）" % (pi["upscaled"]["factor"], pi["upscaled"]["model"])
    if pi.get("keep_largest"):
        s += "；只留最大塊"
    if pi.get("grow"):
        s += "；遮罩 %+d" % pi["grow"]
    dt = pi.get("drop_thin") or {}
    if dt.get("strength"):
        s += "；去掉細長的支架（%s，去掉 %d 塊）" % ({1: "弱", 2: "強"}.get(dt["strength"], dt["strength"]),
                                         dt.get("dropped", 0))
    if pi.get("checks"):
        s += "；提醒：%s" % "、".join(CHECK_ZH.get(c, c) for c in pi["checks"])
        me = pi.get("measures") or {}
        if me:
            s += "（%s）" % "、".join("%s %s" % (k, me[k]) for k in sorted(me))
    return s


def _detail(gid):
    d = store.entry_dir(OUT_DIR, gid)
    meta = store.read_meta(d) if d else None
    if not meta:
        return None, None, None
    return d, meta, detail_md(meta)


def gallery_select(ids, evt: gr.SelectData):
    i = evt.index if evt is not None else None
    if isinstance(i, (list, tuple)):
        i = i[0]
    if i is None or not ids or not 0 <= int(i) < len(ids):
        return detail_outputs(None) + (None,)
    return detail_outputs(ids[int(i)]) + (int(i),)


def gallery_fav(gid, model, fav_only, limit, selidx):
    meta = _detail(gid)[1]
    if not meta:
        raise gr.Error("先點一個作品")
    store.update_meta(OUT_DIR, gid, favorite=not meta.get("favorite"))
    return gallery_refresh(model, fav_only, limit, selidx)


def gallery_keep(gid, model, fav_only, limit, selidx):
    if not _detail(gid)[1]:
        raise gr.Error("先點一個作品")
    store.update_meta(OUT_DIR, gid, candidate=False, picked=True)
    return gallery_refresh(model, fav_only, limit, selidx, note="\n\n✓ 已保留（不再是候選）")


def gallery_rate(gid, rating):
    if not _detail(gid)[1]:
        raise gr.Error("先點一個作品")
    store.update_meta(OUT_DIR, gid, rating=int(rating) if rating else None)
    return _detail(gid)[2]


def gallery_title(gid, title, model, fav_only, limit, selidx):
    if not _detail(gid)[1]:
        raise gr.Error("先點一個作品")
    store.update_meta(OUT_DIR, gid, title=(title or "").strip()[:40])
    return gallery_refresh(model, fav_only, limit, selidx)


def gallery_restl(gid, mm):
    """用存好的 GLB 重新產生另一個尺寸的 STL（只用 CPU，幾秒），附列印報告。"""
    d, meta, _ = _detail(gid)
    if not meta or not meta["files"].get("glb"):
        raise gr.Error("先點一個作品")
    mm = int(mm)
    flat = float((meta.get("print_opts") or {}).get("flat_pct") or 0)
    pinfo = {}
    pm = to_printable(load_glb(os.path.join(d, meta["files"]["glb"])), mm, flat, pinfo)
    name = "%s-%dmm.stl" % (gid, mm)
    pm.export(os.path.join(d, name))
    rep = pp.report(pm, build=build_mm())
    stls = sorted(set(meta["files"].get("stl", []) + [name]))
    files = dict(meta["files"], stl=stls)
    reps = dict(meta.get("stl_reports") or {})
    reps[str(mm)] = rep
    meta = store.update_meta(OUT_DIR, gid, files=files, stl_reports=reps)
    md = detail_md(meta) + "\n\n**已產生 %d mm 版**：\n" % mm + "\n".join(pp.report_lines(rep, None, pinfo.get("flat")))
    return entry_files(d, meta), md


def gallery_delete(gid, model, fav_only, limit, selidx):
    if not store.delete_entry(OUT_DIR, gid):
        raise gr.Error("刪除失敗（找不到這筆）")
    log("刪除作品 %s" % gid)
    return gallery_refresh(model, fav_only, limit, selidx, note="\n\n（已刪除 `%s`，現在顯示的是下一件）" % gid)


def gallery_delete_candidates(model, fav_only, limit, selidx):
    n = store.delete_candidates(OUT_DIR)
    log("刪除 %d 件候選" % n)
    out = gallery_refresh(model, fav_only, limit, selidx, note="\n\n（已刪除 %d 件沒選的候選）" % n)
    return out + (_hide(),)


def gallery_refine(gid, mm, progress=gr.Progress()):
    """作品庫：用精細模式重做這個種子（背景工作）。回傳新的一筆的 id；網頁收到後把它排在最前面、顯示它。"""
    if not gid:
        raise gr.Error("先點一個作品")
    t0 = time.time()
    try:
        with busy():
            _view, _files, _info, nid = refine_entry(gid, mm, progress)
    except Exception as e:
        note_fail(t0, "精細重做", e)
        raise
    note_done(t0, "精細重做", [nid])
    return nid


_PM_CACHE = {}


def printable_for(gid, mm):
    """作品 gid 在 mm 大小時的列印用網格（跟重出 STL 一樣：Z 朝上、照當初的底部削平）。快取最近 3 個。"""
    d, meta, _ = _detail(gid)
    if not meta or not meta["files"].get("glb"):
        raise gr.Error("先點一個作品")
    mm = int(mm)
    flat = float((meta.get("print_opts") or {}).get("flat_pct") or 0)
    glb = os.path.join(d, meta["files"]["glb"])
    key = (gid, mm, flat, os.path.getmtime(glb))
    if key not in _PM_CACHE:
        pinfo = {}
        _PM_CACHE[key] = (to_printable(load_glb(glb), mm, flat, pinfo), pinfo)
        while len(_PM_CACHE) > 3:
            _PM_CACHE.pop(next(iter(_PM_CACHE)))
    pm, pinfo = _PM_CACHE[key]
    return d, meta, pm.copy(), pinfo


CUT_AXES = [("上下（建議）", "z"), ("左右", "x"), ("前後", "y")]


def gallery_cut_preview(gid, mm, axis, pos):
    """切面預覽（側視圖＋紅線）。CPU 約 0.3 秒。"""
    if not gid:
        return None
    _d, _meta, pm, _ = printable_for(gid, mm)
    return render.cut_preview(pm, axis or "z", float(pos or 50) / 100.0, 256)


def gallery_split(gid, mm, axis, pos, pins):
    """切成兩半：<id>-<mm>mm-A.stl、-B.stl、（-pins.stl），記在 meta.splits（同樣尺寸＋切法會蓋掉舊的）。"""
    d, meta, pm, _ = printable_for(gid, mm)
    mm = int(mm)
    frac = float(pos or 50) / 100.0
    try:
        a, b, pins_mesh, info = pp.split(pm, axis or "z", frac, pins=bool(pins), build=build_mm())
    except ValueError as e:
        raise gr.Error(str(e) + "。", title="切不了") from e
    base = "%s-%dmm" % (gid, mm)
    names = [base + "-A.stl", base + "-B.stl"]
    a.export(os.path.join(d, names[0]))
    b.export(os.path.join(d, names[1]))
    if pins_mesh is not None:
        names.append(base + "-pins.stl")
        pins_mesh.export(os.path.join(d, names[2]))
    elif os.path.exists(os.path.join(d, base + "-pins.stl")):
        os.remove(os.path.join(d, base + "-pins.stl"))
    old = [x for x in meta["files"].get("stl", []) if not x.startswith(base + "-")]
    files = dict(meta["files"], stl=sorted(set(old + names)))
    rec = {"mm": mm, "axis": info["axis"], "frac": info["frac"], "pins": info["pins"], "files": names,
           "parts": [{"bbox_mm": p["bbox_mm"], "volume_cm3": p.get("volume_cm3"), "fits": p.get("fits")}
                     for p in info["parts"]]}
    # 同一個尺寸只留最新的切法（檔名一樣，舊的檔案已經被蓋掉了）
    splits = [x for x in (meta.get("splits") or []) if x.get("mm") != mm] + [rec]
    meta = store.update_meta(OUT_DIR, gid, files=files, splits=splits)
    log("切成兩半 %s：%s" % (gid, rec))
    md = detail_md(meta) + "\n\n**已切成兩半（%d mm）**：\n" % mm + "\n".join(pp.split_lines(info))
    return entry_files(d, meta), md


def gallery_analyse(gid, mm):
    """列印分析：挖空能省多少、哪裡太薄（只量，不挖）。存在 meta.analysis[mm]。回傳 (說明, 紅點圖)。"""
    d, meta, pm, _ = printable_for(gid, mm)
    mm = int(mm)
    with busy():
        an, pts = pp.analyse(pm, return_points=True)
    img = gr.update(value=None, visible=False)
    if not an.get("error"):
        reps = dict(meta.get("analysis") or {})
        reps[str(mm)] = an
        meta = store.update_meta(OUT_DIR, gid, analysis=reps)
        if len(pts):
            path = os.path.join(d, "thin-%d.jpg" % mm)
            render.thin_overlay(pm, pts, path)
            img = gr.update(value=path, visible=True)
    try:
        price = float(P().get("price_twd_cm3") or 0)
    except (TypeError, ValueError):
        price = 0.0
    return "\n".join(pp.analysis_lines(an, price)), img


def seed_fake_gallery(n):
    """假模式：先放 n 筆假作品（測分頁、篩選、刪除）。縮圖用色塊（快），每 5 筆有一筆是候選。"""
    models = ["triposg", "hunyuan21", "trellis2", "hunyuan2mv"]
    colors = [(230, 120, 80), (90, 160, 220), (120, 200, 120), (200, 170, 60)]
    for i in range(n):
        model = models[i % len(models)]
        d, meta = new_entry("multi" if model == "hunyuan2mv" else "single", model)
        im = Image.new("RGB", (384, 384), colors[i % len(colors)])
        im.save(os.path.join(d, "input.png"))
        store.make_thumb(im, os.path.join(d, "thumb.jpg"))
        mesh = trimesh.creation.icosphere(subdivisions=2, radius=0.8)
        meta["params"] = {"seed": i, "steps": 50, "guidance": 7.0, "faces": 50000,
                          "preset": "draft" if i % 3 == 0 else "fine"}
        meta["files"]["thumb"] = "thumb.jpg"
        meta["favorite"] = (i % 7 == 0)
        meta["candidate"] = (i % 5 == 1)
        if i % 4 == 0:
            meta["rating"] = 1 + i % 5
        meta["created"] = "2026-11-%02dT%02d:%02d:00+08:00" % (1 + i % 15, i % 24, i % 60)
        write_outputs(d, meta, mesh, {"longest": 80, "repair": False, "thin": False, "render": False, "score": False}, 1.0,
                      {"faces_raw": len(mesh.faces)})


# ───────────────────────── 背景工作（第五版：離開網頁也會繼續做） ─────────────────────────
# 按「生成」只排一個工作（jobs.py），馬上回來；真正的生成在背景執行緒裡跑上面那些函式（generate_single…），
# 每 yield 一次就存成工作的 payload。網頁用 gr.Timer 每幾秒問一次：有新的 payload → 改隱藏的 sig 文字框 →
# 它的 change 事件再把畫面畫出來（Model3D 一定拿到真的值，不會收到空的 gr.update()）。

JOB_POLL_ACTIVE = float(os.environ.get("IMG3D_JOB_POLL", "2"))        # 有工作時網頁幾秒問一次
JOB_POLL_IDLE = float(os.environ.get("IMG3D_JOB_POLL_IDLE", "8"))     # 沒工作時
JOB_KEEP = int(os.environ.get("IMG3D_JOB_KEEP", "200"))                # 生成紀錄最多留幾筆
JOB_FRESH_SECS = 1800       # 作品庫：多久以內做完的精細重做／列印分析，打開網頁時直接顯示

# 種類 → (生成函式的名字, 畫在哪裡)。函式用名字找，測試可以換掉。
JOB_KINDS = {
    "single": ("generate_single", "single"), "compare": ("compare_single", "single"),
    "refine": ("refine_current", "single"), "multi": ("generate_multi", "multi"),
    "t2i": ("t2i_generate", "t2i"), "t2i3d": ("t2i_to_3d", "t3d"),
    "grefine": ("gallery_refine", "gallery"), "analyse": ("gallery_analyse", "gallery"),
    "redecode": ("redecode_current", "single"), "gredecode": ("gallery_redecode", "gallery"),
    "auto": ("auto_job", "single"), "auto_promote": ("auto_promote_job", "single"),
    "auto_extend": ("auto_extend_job", "single"),
    "ultra": ("ultra_current", "single"), "gultra": ("gallery_ultra", "gallery"),     # 二次精修（超細）
    "facefix": ("facefix_current", "single"), "gfacefix": ("gallery_facefix", "gallery"),   # 第六輪：臉部修平
    "uface": ("uface_current", "single"), "guface": ("gallery_uface", "gallery"),           # 第七輪：臉多試幾次
    "upick": ("upick_current", "single"), "gupick": ("gallery_upick", "gallery"),           # 第七輪：改用這個臉
    "head": ("head_current", "single"), "ghead": ("gallery_head", "gallery"),               # 第八輪：頭單獨重做
    "engrave": ("engrave_current", "single"), "gengrave": ("gallery_engrave", "gallery"),   # 第十輪：刻圖案
    "tiles": ("tiles_current", "single"), "gtiles": ("gallery_tiles", "gallery"),           # 第十二輪：分格精修
    "hpick": ("hpick_current", "single"), "ghpick": ("gallery_hpick", "gallery"),           # 第八輪：改用這個頭
}
TAB_SLOTS = {"single": ("single",), "multi": ("multi",), "text": ("t2i", "t3d"), "gallery": ("gallery",)}
TAB_ZH = {"single": "單張圖片", "multi": "多張圖片", "t2i": "文字轉 3D", "t3d": "文字轉 3D", "gallery": "作品庫"}


def job_error_text(e):
    """工作失敗 → 給人看的一段中文（gr.Error 照原樣；其他的跟網頁上一樣：原因＋已記在 app.log）。"""
    if isinstance(e, gr.Error):
        return str(e.message if hasattr(e, "message") else e)
    return str(_unexpected(e).message)


def _entry_ok(gid):
    d = store.entry_dir(OUT_DIR, gid)
    return bool(d and store.read_meta(d))


def _discard_entry(gid):
    """做到一半（沒有 meta.json）的作品資料夾：刪掉。完整的絕對不刪。"""
    d = store.entry_dir(OUT_DIR, gid)
    if d and not store.read_meta(d):
        shutil.rmtree(d, ignore_errors=True)


def run_job(job, ctl):
    """背景執行緒：跑一個工作。生成函式本身沒改，只是 progress 換成工作的、yield 出來的存成 payload。"""
    name, _slot = JOB_KINDS[job["kind"]]
    fn = globals()[name]
    args = dict(job["args"])
    if job["kind"] == "t2i3d":           # 選中的那張圖（已複製進工作資料夾）
        st = dict(args["state"])
        st["files"] = [args.pop("img")]
        args.pop("img-cutout", None)
        args.pop("img-prep", None)
        args["state"], args["sel"] = st, 0
    if "progress" in inspect.signature(fn).parameters:
        args["progress"] = ctl.progress
    res = fn(**args)
    if inspect.isgenerator(res):
        try:
            for out in res:
                ctl.payload(out)
                if job["kind"] not in AUTO_KINDS:   # 自動優化自己在兩個候選之間停（做好的留著）
                    ctl.checkpoint()          # 兩個種子／兩個模型之間：按了取消就停在這裡
        finally:
            res.close()
    else:
        ctl.payload(res)


def setup_jobs(start=True):
    global JOBS
    JOBS = jobq.JobManager(os.path.join(OUT_DIR, "_jobs"), run_job, entry_ok=_entry_ok, discard=_discard_entry,
                           describe_error=job_error_text, log=log, keep=JOB_KEEP, on_interrupted=_on_interrupted)
    JOBS.load()
    if start:
        JOBS.start()
    return JOBS


def _guard_ok():
    if GUARD is not None and GUARD.state in ("stopping", "stopped"):
        raise gr.Error("這台 Pod 正在自動停機，不能再開始新的生成")


def _file_sig(path):
    try:
        h = hashlib.sha1()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()[:16]
    except (OSError, TypeError):
        return str(path)


def _dedupe_key(kind, args, files):
    sig = dict(args)
    for k, p in files.items():
        sig[k] = _file_sig(p)
    raw = json.dumps(sig, sort_keys=True, ensure_ascii=False, default=str)
    return kind + ":" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _args(fn, loc):
    return {k: loc[k] for k in inspect.signature(fn).parameters if k != "progress" and k in loc}


def _model_title(model):
    if model == AUTO:
        return "自動＝" + _label(resolve_model(AUTO)[0])
    return _label(model)


def enqueue(kind, title, args, files=None, extra=None):
    """排一個工作，回傳 (工作, 是不是新排的)。files = {參數名: 上傳的檔案}（會先複製一份）。"""
    if JOBS is None:
        raise gr.Error("背景工作還沒準備好，等幾秒再按一次")
    _guard_ok()
    files = {k: v for k, v in (files or {}).items() if v}
    job, new = JOBS.submit(kind, JOB_KINDS[kind][1], title, args, files=files,
                           dedupe=_dedupe_key(kind, args, files), extra=extra)
    if new:
        for k, src in files.items():
            prep.alias(src, job["args"].get(k))      # 上傳時已經去過背的，不用再算一次
    return job, new


def _accepted(kind, title, args, files=None, extra=None):
    """按鈕的回應：排好就回來（畫面由計時器更新）。連點的第二下會被擋掉。"""
    _job, new = enqueue(kind, title, args, files, extra)
    if not new:
        gr.Info("剛才已經排了一個一樣的，不會重複做")
    return jobs_tick()


def submit_single(image_path, model, faces, longest_mm, steps, guidance, octree, tres, remesh, seed, random_seed,
                  preset, count, repair, flat, keep_largest, grow, upscale, thin=0):
    if not image_path:
        raise gr.Error("請先上傳一張圖片")
    n = max(1, min(4, int(count or 1)))
    title = "單張・%s %s" % (_model_title(model), PRESET_LABEL.get(preset, "")) + (" × %d" % n if n > 1 else "")
    return _accepted("single", title, _args(generate_single, locals()), {"image_path": image_path})


def submit_compare(image_path, faces, longest_mm, seed, random_seed, repair, flat, keep_largest, grow, upscale,
                   thin=0):
    if not image_path:
        raise gr.Error("請先上傳一張圖片")
    n = len([k for k in MODEL_INFO if k in AVAILABLE])
    if not n:
        raise gr.Error("沒有可用的模型")
    return _accepted("compare", "單張・%d 個模型比較" % n, _args(compare_single, locals()), {"image_path": image_path})


def submit_refine(gid, longest_mm, b_state=None):
    if not gid:
        raise gr.Error("先生成一個（或點一個候選）")
    meta = _detail(gid)[1]
    if not meta:
        raise gr.Error("找不到這筆作品")
    if (meta.get("params") or {}).get("preset") == "fine":
        raise gr.Error("這筆已經是精細模式了")
    title = "精細重做・%s 種子 %s" % (meta.get("model_label", ""), (meta.get("params") or {}).get("seed", "?"))
    return _accepted("refine", title, {"gid": gid, "longest_mm": longest_mm},
                     extra={"ctx": b_state if isinstance(b_state, dict) else None})


def submit_redecode(gid, longest_mm, b_state=None):
    meta = _detail(gid)[1] if gid else None
    if not meta:
        raise gr.Error("先生成一個（或點一個候選）")
    if not can_redecode(meta):
        raise gr.Error("這筆不能再細一級（要 Hunyuan3D-2.1 精細、有存形狀）")
    title = "再細一級・Hunyuan3D-2.1 種子 %s" % (meta.get("params") or {}).get("seed", "?")
    return _accepted("redecode", title, {"gid": gid, "longest_mm": longest_mm},
                     extra={"ctx": b_state if isinstance(b_state, dict) else None})


def submit_gredecode(gid, mm):
    meta = _detail(gid)[1] if gid else None
    if not meta:
        raise gr.Error("先點一個作品")
    if not can_redecode(meta):
        raise gr.Error("這筆不能再細一級（要 Hunyuan3D-2.1 精細、有存形狀）")
    return _accepted("gredecode", "再細一級・Hunyuan3D-2.1（%s）" % gid, {"gid": gid, "mm": mm})


def _ultra_check(gid):
    meta = _detail(gid)[1] if gid else None
    if not meta:
        raise gr.Error("先生成一個（或點一個作品）")
    if not REFINE_OK:
        raise gr.Error("二次精修（超細）這台沒有裝：在電腦重跑 start.ps1")
    ok, why = can_ultra(meta)
    if not ok:
        raise gr.Error(why)
    return meta


def _flat_files(gid, flat, flat_tap, flat_pct):
    """「先把臉上的彩繪抹平再精修」（FLATTEN_PAINT_ON 才有）：勾了 → 抹平的那張當精修的輸入。"""
    if not (FLATTEN_PAINT_ON and flat):
        return None
    if not flat_tap:
        raise gr.Error("勾了「先抹平」：先在照片上點一下臉的中間")
    return {"image": flatten_image_file(gid, flat_tap, flat_pct or 12)}


def _face_args(gid, meta, box, n, pct=None):
    """勾了「臉多試幾次」→ 工作的參數；使用者自己點（或改過大小）的框記在這筆的 meta.face，下次打開就在。"""
    if not box:
        raise gr.Error(FACE_NO_BOX)
    box = [int(round(float(x))) for x in list(box)[:4]]
    if list((meta.get("face") or {}).get("box") or []) != box:
        store.update_meta(OUT_DIR, gid, face={"v": 1, "by": "tap", "box": box, "pct": _face_pct(pct)})
    return {"tries": _tries(n), "box": box}


def submit_ultra(gid, longest_mm, b_state=None, flat=False, flat_tap=None, flat_pct=None, face=False, face_box=None,
                 face_n=None, face_pct=None):
    """單張分頁的「二次精修（超細）」：排一個工作就回來（約 5 分鐘，可以離開網頁）。
    face：勾了「臉多試幾次」→ 換成工作 uface；沒勾 → 跟以前完全一樣。"""
    meta = _ultra_check(gid)
    if face:
        args = dict({"gid": gid, "longest_mm": longest_mm}, **_face_args(gid, meta, face_box, face_n, face_pct))
        return _accepted("uface", "二次精修（臉試 %d 次）・%s 種子 %s" % (
            args["tries"], meta.get("model_label", ""), (meta.get("params") or {}).get("seed", "?")), args,
            files=_flat_files(gid, flat, flat_tap, flat_pct),
            extra={"ctx": b_state if isinstance(b_state, dict) else None})
    title = "二次精修（超細）・%s 種子 %s" % (meta.get("model_label", ""), (meta.get("params") or {}).get("seed", "?"))
    files = _flat_files(gid, flat, flat_tap, flat_pct)
    return _accepted("ultra", title + ("（先抹平彩繪）" if files else ""), {"gid": gid, "longest_mm": longest_mm},
                     files=files, extra={"ctx": b_state if isinstance(b_state, dict) else None})


def submit_gultra(gid, mm, flat=False, flat_tap=None, flat_pct=None, face=False, face_box=None, face_n=None,
                  face_pct=None):
    meta = _ultra_check(gid)
    if face:
        args = dict({"gid": gid, "mm": mm}, **_face_args(gid, meta, face_box, face_n, face_pct))
        return _accepted("guface", "二次精修（臉試 %d 次）・%s（%s）" % (args["tries"], meta.get("model_label", ""), gid),
                         args, files=_flat_files(gid, flat, flat_tap, flat_pct))
    files = _flat_files(gid, flat, flat_tap, flat_pct)
    return _accepted("gultra", "二次精修（超細）・%s（%s）%s" % (meta.get("model_label", ""), gid, "（先抹平彩繪）" if files else ""),
                     {"gid": gid, "mm": mm}, files=files)


def _upick_check(gid, index):
    """「改用這個臉」按下去先檢查（不用等排到才說）。回傳 (候選的種子, 作品的 meta)。"""
    meta = _detail(gid)[1] if gid else None
    if not meta:
        raise gr.Error("先點一個作品")
    if not REFINE_OK:
        raise gr.Error("二次精修（超細）這台沒有裝：在電腦重跑 start.ps1")
    choices, run, holder = face_choices(meta)
    if holder is None:
        raise gr.Error("這件沒有臉的候選可以換")
    if index is None:
        raise gr.Error("先選要改用哪一個")
    if int(index) not in [i for _l, i in choices]:
        raise gr.Error(FACE_GONE)
    return run["cands"][int(index)]["seed"], meta


def submit_upick(gid, index, longest_mm, b_state=None):
    """單張分頁的「改用這個臉，做成完整的一件」（背景工作 upick；不重新取樣）。"""
    seed, meta = _upick_check(gid, index)
    return _accepted("upick", "改用第 %d 個臉・%s 種子 %s" % (int(index) + 1, meta.get("model_label", ""), seed),
                     {"gid": gid, "index": int(index), "longest_mm": longest_mm},
                     extra={"ctx": b_state if isinstance(b_state, dict) else None})


def submit_gupick(gid, index, mm):
    seed, meta = _upick_check(gid, index)
    return _accepted("gupick", "改用第 %d 個臉・%s 種子 %s（%s）" % (int(index) + 1, meta.get("model_label", ""), seed, gid),
                     {"gid": gid, "index": int(index), "mm": mm})


# ── 臉多試幾次：照片上的框 ──

FACE_PHOTO = 900         # 照片畫框的那張圖，長邊最多幾 px


def _face_pct(pct):
    lo, hi, dflt = FACE_PCT
    try:
        return float(min(hi, max(lo, float(pct))))
    except (TypeError, ValueError):
        return float(dflt)


def face_photo(rgba, box=None):
    """去背圖貼在灰底上（白衣服也看得出邊）、畫上紅框；太大就縮小。"""
    k = min(1.0, FACE_PHOTO / float(max(rgba.size)))
    im = Image.new("RGBA", rgba.size, (206, 208, 212, 255))
    im.alpha_composite(rgba)
    im = im.convert("RGB")
    if k < 1:
        im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS)
    if box:
        x, y, w, h = [float(t) * k for t in box]
        ImageDraw.Draw(im).rectangle([x, y, x + w, y + h], outline=(225, 40, 40), width=max(3, im.width // 200))
    return im


def _face_src(gid):
    d, meta, _ = _detail(gid) if gid else (None, None, None)
    return meta, (_face_rgba(d) if meta else None)


def _face_hint(face):
    if (face or {}).get("box"):
        return "紅框裡是臉的話，就按上面的「二次精修（超細）」；不對就點一下臉的中間。"
    if (face or {}).get("by") == "none":
        return "這張照片沒有自動找到臉。請在照片上點一下臉的中間。"
    return "請在照片上點一下臉的中間。"


def face_open(gid, on, n=FACE_TRIES_DEFAULT):
    """勾／取消「臉多試幾次」。輸出：那一區、照片、框、框的大小、提示、計畫。"""
    if not on or not gid:
        return _hide(), gr.update(value=None), None, gr.update(), "", ""
    meta, rgba = _face_src(gid)
    if rgba is None:
        return gr.update(visible=True), gr.update(value=None), None, gr.update(), "這筆沒有存去背圖", ""
    face = face_of(meta) or {}
    box = face.get("box")
    return (gr.update(visible=True), gr.update(value=face_photo(rgba, box)), box,
            gr.update(value=int(round(_face_pct(face.get("pct"))))), _face_hint(face), face_plan_md(meta, n))


def face_place(gid, xy, pct, box=None):
    """在畫框那張圖上點了 xy（那張圖的像素）→ (圖, 框, 提示)。點到背景 → 框不變。"""
    _meta, rgba = _face_src(gid)
    if rgba is None:
        return gr.update(), box, "這筆沒有存去背圖"
    k = min(1.0, FACE_PHOTO / float(max(rgba.size)))
    new = facepick.box_from_tap(rgba, float(xy[0]) / k, float(xy[1]) / k, _face_pct(pct)) if xy else None
    if new is None:
        return gr.update(value=face_photo(rgba, box)), box, FACE_MISS
    return gr.update(value=face_photo(rgba, new)), list(new), _face_hint({"box": new})


def face_tap(gid, pct, box, evt: gr.SelectData):
    xy = list(evt.index)[:2] if evt is not None and evt.index is not None else None
    return face_place(gid, xy, pct, box)


def face_resize(gid, box, pct):
    """滑桿放開：框的中心不動，大小換掉。輸出：圖、框。"""
    _meta, rgba = _face_src(gid)
    if rgba is None or not box:
        return gr.update(), box
    x, y, w, h = [float(t) for t in box]
    side = max(8.0, facepick._subject(np.asarray(rgba)[..., 3]) * _face_pct(pct) / 100.0)
    new = [int(round(t)) for t in (x + (w - side) / 2, y + (h - side) / 2, side, side)]
    return gr.update(value=face_photo(rgba, new)), new


def face_plan(gid, n):
    return face_plan_md(_detail(gid)[1] if gid else None, n)


# ── 第八輪：頭單獨重做 ──

def _head_check(gid, box):
    d, meta, _ = _detail(gid) if gid else (None, None, None)
    ok, why = can_head(meta, d) if meta else (False, "先生成一個（或點一個作品）")
    if not ok:
        raise gr.Error(why)
    if not box:
        raise gr.Error(FACE_NO_BOX)
    try:
        headswap.crop(_face_rgba(d), box)                  # 太小、點錯：現在就說，不用排隊
    except headswap.SwapError as e:
        raise gr.Error(str(e)) from None
    return meta, [int(round(float(t))) for t in list(box)[:4]]


def submit_head(gid, longest_mm, box, n, b_state=None):
    meta, box = _head_check(gid, box)
    return _accepted("head", "頭單獨重做（%d 個）・%s" % (_head_tries(n), meta.get("model_label", "")),
                     {"gid": gid, "longest_mm": longest_mm, "tries": _head_tries(n), "box": box},
                     extra={"ctx": b_state if isinstance(b_state, dict) else None})


def submit_ghead(gid, mm, box, n):
    meta, box = _head_check(gid, box)
    return _accepted("ghead", "頭單獨重做（%d 個）・%s（%s）" % (_head_tries(n), meta.get("model_label", ""), gid),
                     {"gid": gid, "mm": mm, "tries": _head_tries(n), "box": box})


def _hpick_check(gid, index):
    meta = _detail(gid)[1] if gid else None
    if not meta or not meta.get("head"):
        raise gr.Error("這件沒有頭的候選可以換")
    if index is None:
        raise gr.Error("先選要改用哪一個")
    choices, run = head_choices(meta)
    if int(index) not in [i for _l, i in choices]:
        raise gr.Error(HEAD_GONE)
    if not _detail(run["from"])[1]:
        raise gr.Error("原本的那一筆已經刪掉了，不能再換頭")
    return run["cands"][int(index)]["seed"], run


def submit_hpick(gid, index, fine, longest_mm, b_state=None):
    seed, _run = _hpick_check(gid, index)
    return _accepted("hpick", "改用第 %d 個頭%s・種子 %s" % (int(index) + 1, "（頭髮精修）" if fine else "", seed),
                     {"gid": gid, "index": int(index), "fine": bool(fine), "longest_mm": longest_mm},
                     extra={"ctx": b_state if isinstance(b_state, dict) else None})


def submit_ghpick(gid, index, fine, mm):
    seed, _run = _hpick_check(gid, index)
    return _accepted("ghpick", "改用第 %d 個頭%s・種子 %s（%s）" % (int(index) + 1, "（頭髮精修）" if fine else "", seed, gid),
                     {"gid": gid, "index": int(index), "fine": bool(fine), "mm": mm})


def head_preview(rgba, box):
    """(裁出來的頭（灰底）, 提示)。"""
    if rgba is None or not box:
        return gr.update(value=None, visible=False), "在照片上點一下臉的中間。"
    try:
        im, _off = headswap.crop(rgba, box)
    except headswap.SwapError as e:
        return gr.update(value=None, visible=False), "⚠️ " + str(e)
    side = min(im.size)
    warn = "" if side >= 400 else "　頭只有 %d 像素，偏小；有更大張的照片會更清楚。" % side
    return (gr.update(value=face_photo(im), visible=True),
            "下面是裁出來的頭：要看得到**整個頭髮／帽子和一小段脖子**，不要有肩膀。不對就調框的大小，或再點一次。" + warn)


def head_open(gid):
    """打開「頭單獨重做」那一格。輸出：照片、框、框的大小、裁出來的頭、提示、計畫。"""
    meta, rgba = _face_src(gid)
    if rgba is None:
        return gr.update(value=None), None, gr.update(), gr.update(value=None, visible=False), "這筆沒有存去背圖", ""
    face = meta.get("face") or {}
    box = face.get("box") or (meta.get("face_seen") or {}).get("box") or facepick.detect(rgba)
    pct = face.get("pct") or (facepick.box_pct(rgba, box) if box else None)
    prev, hint = head_preview(rgba, box)
    return (gr.update(value=face_photo(rgba, box)), list(box) if box else None,
            gr.update(value=int(round(_face_pct(pct)))), prev, hint, head_plan_md(HEAD_TRIES_DEFAULT, meta))


def head_place(gid, xy, pct, box=None):
    """點了照片 → (圖, 框, 裁出來的頭, 提示)。"""
    im, new, hint = face_place(gid, xy, pct, box)
    if hint == FACE_MISS or new is None:
        return im, new, gr.update(), hint
    prev, hint = head_preview(_face_src(gid)[1], new)
    return im, new, prev, hint


def head_tap(gid, pct, box, evt: gr.SelectData):
    return head_place(gid, list(evt.index)[:2] if evt is not None and evt.index is not None else None, pct, box)


def head_resize(gid, box, pct):
    im, new = face_resize(gid, box, pct)
    prev, hint = head_preview(_face_src(gid)[1], new)
    return im, new, prev, hint


def head_plan(gid, n):
    return head_plan_md(n, _detail(gid)[1] if gid else None)


def submit_multi(front, left, back, right, faces, longest_mm, steps, guidance, octree, seed, random_seed,
                 preset, repair, flat, keep_largest=False, grow=0, upscale=True):
    given = {k: v for k, v in zip(["front", "left", "back", "right"], [front, left, back, right]) if v}
    if "front" not in given:
        raise gr.Error("正面一定要上傳")
    if len(given) < 2:
        raise gr.Error("至少要正面＋另一個角度；只有一張請用「單張圖片」分頁")
    title = "多張 %d 個角度・Hunyuan3D-2mv %s" % (len(given), PRESET_LABEL.get(preset or "fine", ""))
    return _accepted("multi", title, _args(generate_multi, locals()), given)


def submit_t2i(text, style, n, seed, random_seed, to_simp, prev_sel):
    if not T2I_OK:
        raise gr.Error("文字轉 3D 沒有安裝成功（重跑 start.ps1，看安裝訊息）")
    if not (text or "").strip():
        raise gr.Error("請先寫一段描述，例如：一隻戴安全帽的柴犬")
    short = text.strip()[:16] + ("…" if len(text.strip()) > 16 else "")
    return _accepted("t2i", "文字→圖片 %d 張：%s" % (int(n), short), _args(t2i_generate, locals()))


def submit_t2i3d(state, sel, model, faces, longest_mm, steps, guidance, octree, tres, remesh, seed, random_seed,
                 preset, repair, flat):
    if not state or sel is None:
        raise gr.Error("先產生圖片，再點一張")
    i = int(sel)
    f = state["files"][i]
    args = _args(t2i_to_3d, locals())
    args["state"] = dict(state, files=[f], seeds=[state["seeds"][i]])
    args["sel"] = 0
    files = {"img": f, "img-cutout": f[:-4] + "-cutout.png", "img-prep": f[:-4] + "-prep.json"}
    files = {k: v for k, v in files.items() if os.path.exists(v)}
    title = "文字→3D・%s %s" % (_model_title(model), PRESET_LABEL.get(preset, ""))
    return _accepted("t2i3d", title, args, files)


def submit_grefine(gid, mm):
    meta = _detail(gid)[1] if gid else None
    if not meta:
        raise gr.Error("先點一個作品")
    if (meta.get("params") or {}).get("preset") == "fine":
        raise gr.Error("這筆已經是精細模式了")
    return _accepted("grefine", "精細重做・%s（%s）" % (meta.get("model_label", ""), gid), {"gid": gid, "mm": mm})


def submit_analyse(gid, mm):
    meta = _detail(gid)[1] if gid else None
    if not meta or not meta["files"].get("glb"):
        raise gr.Error("先點一個作品")
    return _accepted("analyse", "列印分析 %d mm（%s）" % (int(mm), meta.get("title") or gid), {"gid": gid, "mm": mm})


def cancel_tab(tab):
    """分頁上的「取消」：取消這個分頁正在跑（或下一個要跑）的工作。"""
    job = JOBS.latest(TAB_SLOTS[tab], active=True) if JOBS is not None else None
    if job is None:
        gr.Info("沒有在排隊或進行中的工作")
    else:
        gr.Info(JOBS.cancel(job["id"]))
    return jobs_tick()


# ── 網頁每幾秒問一次 ──

def _ago(ts):
    """台灣時間（跟作品庫一樣；雲端主機的時區通常是 UTC）。"""
    from datetime import datetime
    return datetime.fromtimestamp(ts, store.TPE).strftime("%m-%d %H:%M") if ts else ""


def _job_secs(job):
    if not job.get("started"):
        return None
    return (job.get("finished") or time.time()) - job["started"]


def _leave_hint():
    tg = "，Telegram 也會通知" if NOTE.enabled else "（有設定 Telegram 的話也會通知）"
    return "已開始，可以離開這個網頁或關掉螢幕，做好會在這裡和作品庫%s" % tg


def _bar(frac):
    if frac is None:
        return '<div class="jbar"><div class="jbar-in jbar-busy"></div></div>'
    return '<div class="jbar"><div class="jbar-in" style="width:%d%%"></div></div>' % int(round(frac * 100))


def job_status_html(slots):
    """分頁上那一行：排隊（第幾個）／進行中（進度）／上一次的結果（失敗原因）。"""
    if JOBS is None:
        return ""
    job = JOBS.latest(slots, active=True) or JOBS.latest(slots)
    if job is None:
        return ""
    esc = html.escape
    st = job["status"]
    title = esc(job["title"])
    others = [j for j in JOBS.active() if j["id"] != job["id"]]
    more = ('<div class="jsub">另外還有 %d 個工作在排隊或進行中（到「作品庫」最上面的「生成紀錄」看）</div>' % len(others)
            if others and st in jobq.ACTIVE else "")
    note = ""
    if job.get("notes"):
        note = '<div class="jsub">%s</div>' % esc(job["notes"][-1])
    if st == "queued":
        pos = JOBS.position(job["id"]) or 0
        ahead = "前面還有 %d 個" % pos if pos else "下一個就是它"
        return ('<div class="jst jst-q">⏳ <b>排隊中</b>：%s（%s）%s<div class="jsub">%s</div>%s</div>'
                % (title, ahead, _bar(0.0), esc(_leave_hint().replace("已開始", "已排好")), more))
    if st == "running":
        pr = job.get("progress") or {}
        frac = pr.get("frac")
        pct = " %d%%" % round(frac * 100) if frac is not None else ""
        secs = _job_secs(job) or 0
        stopping = "（停止中：做完這一步就停）" if job.get("cancel_requested") else ""
        return ('<div class="jst jst-r">▶ <b>進行中%s</b>：%s%s・已 %s%s<div class="jsub">%s</div>'
                '<div class="jsub">%s</div>%s%s</div>'
                % (pct, title, stopping, _mmss(secs), _bar(frac), esc(pr.get("desc") or "準備中…"),
                   esc(_leave_hint()), note, more))
    secs = _job_secs(job)
    took = "，花了 %s" % _dur_s(secs) if secs is not None else ""
    when = _ago(job.get("finished") or job.get("created"))
    if st == "done":
        return '<div class="jst jst-d">✓ 上一次（%s）：%s%s%s</div>' % (when, title, took, note)
    if st == "failed":
        return ('<div class="jst jst-f">❌ <b>失敗</b>（%s）：%s%s<div class="jerr">%s</div></div>'
                % (when, title, took, esc(job.get("error") or "")))
    if st == "cancelled":
        return '<div class="jst jst-c">⏹ 已取消（%s）：%s<div class="jsub">%s</div></div>' % (
            when, title, esc(job.get("error") or ""))
    again = "接著做" if job.get("kind") in AUTO_KINDS else "重跑"
    return ('<div class="jst jst-f">⚠️ <b>中斷</b>（%s）：%s<div class="jsub">%s。到「作品庫」最上面的「生成紀錄」按「%s」。</div></div>'
            % (when, title, esc(job.get("error") or ""), again))


def _cancel_btn(slots):
    job = JOBS.latest(slots, active=True) if JOBS is not None else None
    if job is None:
        return gr.update(visible=False)
    return gr.update(visible=True, value="取消排隊" if job["status"] == "queued" else "停止（做完這一步）")


def _sig(slots):
    job = JOBS.latest(slots, with_payload=True) if JOBS is not None else None
    return "%s:%d" % (job["id"], job.get("rev", 0)) if job else ""


def _gal_sig():
    job = JOBS.latest(("gallery",), terminal=True) if JOBS is not None else None
    return "%s:%s" % (job["id"], job["status"]) if job else ""


def _hist_sig():
    if JOBS is None:
        return ""
    parts = []
    for j in JOBS.list(60):
        f = (j.get("progress") or {}).get("frac")
        parts.append("%s%s%d%s" % (j["id"], j["status"], len(j.get("entries") or []),
                                   "" if f is None else int(f * 20)))
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:12]


def jobs_tick():
    """計時器：狀態列（4 個分頁）、取消鈕、隱藏的 sig（變了才重畫）、下一次多久後再問。不算「有人在用」。"""
    active = JOBS is not None and JOBS.busy()
    timer = gr.Timer(value=JOB_POLL_ACTIVE if active else JOB_POLL_IDLE)
    sigs = [_sig(("single",)), _sig(("multi",)), _sig(("t2i",)), _sig(("t3d",)), _gal_sig(), _hist_sig()]
    sts = [job_status_html(TAB_SLOTS[t]) for t in ("single", "multi", "text", "gallery")]
    xs = [_cancel_btn(TAB_SLOTS[t]) for t in ("single", "multi", "text", "gallery")]
    return [timer] + sigs + sts + xs + [gr.update(label=history_label())]


def history_label():
    """作品庫最上面「生成紀錄」那一列的標題：有在跑的、失敗／中斷的一眼看得到。"""
    base = "生成紀錄（每次生成的結果）"
    if JOBS is None:
        return base
    jobs = JOBS.list(JOB_KEEP)
    run = sum(1 for j in jobs if j["status"] == "running")
    q = sum(1 for j in jobs if j["status"] == "queued")
    day = time.time() - 86400
    bad = sum(1 for j in jobs if j["status"] in ("failed", "interrupted") and (j.get("finished") or 0) > day)  # 今天
    parts = []
    if run:
        parts.append("%d 個進行中" % run)
    if q:
        parts.append("%d 個排隊" % q)
    if bad:
        parts.append("%d 個失敗" % bad)
    return "生成紀錄：" + "、".join(parts) if parts else base


# ── 把工作的結果畫回分頁上（重新整理、從別的 App 回來、程式重開之後都一樣） ──

def _alive(v):
    """存起來的畫面可能指到已經刪掉的作品：檔案不在了就拿掉（Gradio 找不到檔案會出錯）。"""
    root = os.path.realpath(OUT_DIR)
    if isinstance(v, str):
        if os.path.isabs(v) and os.path.realpath(v).startswith(root) and not os.path.exists(v):
            return None
        return v
    if isinstance(v, list):
        out = []
        for x in v:
            if isinstance(x, list) and len(x) == 2 and isinstance(x[0], str) and isinstance(x[1], (str, type(None))):
                if _alive(x[0]) is None:
                    continue            # 縮圖清單裡的一格
                out.append(x)
            elif isinstance(x, str) and _alive(x) is None:
                continue                # 下載清單裡的一個檔案
            else:
                out.append(_alive(x))
        return out
    if isinstance(v, dict):
        return {k: _alive(x) for k, x in v.items()}
    return v


def job_payload(job):
    if not job or job.get("payload") is None:
        return None
    p = jobq.decode(job["payload"])
    if not isinstance(p, list):
        return _alive(p)
    # 最上層一格對一個輸出：檔案不在了就換成 None（不能把格子拿掉，順序會亂）
    return [None if (isinstance(x, str) and _alive(x) is None) else _alive(x) for x in p]


def batch_items(ids):
    """一批候選的縮圖（照目前的作品庫：保留過的打 ✓；刪掉的不顯示）。說明「種子 43・82 分」，分數最高的加 ★。"""
    rows = []
    for x in ids or []:
        dd, mm, _ = _detail(x)
        if mm and mm["files"].get("thumb"):
            rows.append((dd, mm))
    star = star_id([mm for _dd, mm in rows])
    items = []
    for dd, mm in rows:
        cap = ("✓ " if not mm.get("candidate") else "") + "種子 %s" % (mm.get("params") or {}).get("seed")
        if score_cap(mm):
            cap += "・" + score_cap(mm)
        if mm["id"] == star:
            cap += " ★"
        items.append((os.path.join(dd, mm["files"]["thumb"]), cap))
    return items


def _auto_input(job):
    """自動優化：照片在 outputs/_auto/<編號>/input.png。"""
    ref = (job.get("extra") or {}).get("ref")
    try:
        p = os.path.join(autoopt.run_dir(ref), "input.png")
    except ValueError:
        return None
    return p if os.path.exists(p) else None


def _job_input(job):
    """這個工作用的照片（還沒做完用工作資料夾裡那份；做完了那份馬上會被刪，用作品庫第一筆的 input.png）。"""
    p = (job.get("args") or {}).get("image_path")
    if job.get("status") != "done" and isinstance(p, str) and os.path.exists(p):
        return p
    for gid in job.get("entries") or []:
        d = store.entry_dir(OUT_DIR, gid)
        if d and os.path.exists(os.path.join(d, "input.png")):
            return os.path.join(d, "input.png")
    return None


def render_single(_sig=None, cur_img=None):
    """單張分頁：跟 generate_single 一樣的 14 個輸出＋照片。照片欄是空的（重新打開網頁）才放回這次用的照片，
    使用者已經換了新照片就不動。"""
    out = _render_single()
    img = gr.update()
    if not cur_img:
        job = JOBS.latest(("single",), with_payload=True) if JOBS is not None else None
        if job is not None and job["kind"] in ("single", "compare", "auto"):
            img = _job_input(job) or _auto_input(job) or gr.update()
    return tuple(out) + (img,)


def _render_single():
    job = JOBS.latest(("single",), with_payload=True) if JOBS is not None else None
    p = job_payload(job)
    keep = gr.update()
    if not p:
        return (None, keep, keep, keep, keep, keep, keep, {}, keep, None, None, keep, keep, keep)
    kind = job["kind"]
    if kind == "single":
        out = list(p) + [None] * (14 - len(p))
        st = out[9] if isinstance(out[9], dict) else None
        if st and st.get("ids"):                       # 一批：縮圖照目前的作品庫重畫（✓ 保留過的）
            out[8] = gr.update(value=batch_items(st["ids"]), visible=True)
        out[7] = out[7] if isinstance(out[7], dict) else {}
        return tuple(out)
    if kind in AUTO_KINDS:
        v = auto_view(p if isinstance(p, dict) else {}, job)
        return (v[7], v[8], v[9], keep, v[13] or keep, v[14] or keep, _hide(), {}, _hide(), None, v[15],
                _hide(), _hide(), _hide())
    if kind == "compare":
        out = list(p) + [None] * (9 - len(p))
        out[7] = out[7] if isinstance(out[7], dict) else {}
        return tuple(out[:9]) + (None, None, _hide(), _hide(), _hide())
    # 精細重做／再細一級：上面那一批（如果是從一批裡挑的）照樣顯示
    view, files, info, nid, b1, b2, b3 = (list(p) + [None] * 7)[:7]
    ctx = (job.get("extra") or {}).get("ctx") or None
    gal = gr.update(value=batch_items(ctx["ids"]), visible=True) if ctx and ctx.get("ids") else _hide()
    return (view, files, info, keep, keep, keep, _hide(), {}, gal, ctx, nid, b1 or _hide(), b2 or _hide(),
            b3 or _hide())


def render_multi(_sig=None):
    job = JOBS.latest(("multi",), with_payload=True) if JOBS is not None else None
    p = job_payload(job)
    if not p:
        return (None,) + (gr.update(),) * 5
    return tuple((list(p) + [None] * 6)[:6])


def render_t2i(_sig=None):
    """文字分頁的圖片那一半：候選圖、狀態、選了第幾張、種子、說明、選中的圖、去背、檢查。"""
    job = JOBS.latest(("t2i",), with_payload=True) if JOBS is not None else None
    p = job_payload(job)
    if not p:
        return (gr.update(), None, None) + (gr.update(),) * 5
    out = (list(p) + [None] * 8)[:8]
    st = out[1] if isinstance(out[1], dict) else None
    if st:
        files = [f for f in st.get("files") or [] if os.path.exists(f)]
        if len(files) != len(st.get("files") or []):
            st = None if not files else dict(st, files=files, seeds=st["seeds"][:len(files)])
    out[1] = st
    if st is None:
        out[2] = None
    return tuple(out)


def render_t3d(_sig=None):
    job = JOBS.latest(("t3d",), with_payload=True) if JOBS is not None else None
    p = job_payload(job)
    if not p:
        return (None,) + (gr.update(),) * 3
    return tuple((list(p) + [None] * 4)[:4])


def render_gallery(_sig, model, fav_only, limit, selidx, seen):
    """作品庫：剛做完的精細重做 → 排在最前面並顯示；列印分析 → 結果顯示在那件作品下面。
    輸出：清單＋詳細（跟 gallery_refresh 一樣 20 個）＋看過的工作 id。"""
    job = JOBS.latest(("gallery",), terminal=True) if JOBS is not None else None
    fresh = (job is not None and job["id"] != seen
             and time.time() - (job.get("finished") or 0) < JOB_FRESH_SECS)
    new_seen = job["id"] if job else seen
    if not fresh or job["status"] != "done":
        return tuple(gallery_refresh(model, fav_only, limit, selidx)) + (new_seen,)
    p = job_payload(job)
    if job["kind"] in ("grefine", "gredecode", "gultra", "gfacefix", "guface", "gupick", "ghead", "ghpick", "gengrave", "gtiles"):
        # 工作回傳的那一件（跑掉自動重做的話，entries 的第一個是沒過的那件）；沒有就第一個
        nid = p if isinstance(p, str) else (job.get("entries") or [None])[0]
        ids = gallery_list(model, fav_only, limit)[1]
        pos = ids.index(nid) if nid in ids else 0      # 新的一筆通常是第一個（同一秒建的就不一定）
        done = {"gredecode": "再細一級做好了", "gultra": "二次精修（超細）做好了",
                "gfacefix": "臉部修平做好了", "guface": "二次精修（臉多試幾次）做好了",
                "gupick": "換了臉的那一件做好了", "ghead": "頭單獨重做好了", "gengrave": "刻好圖案的那一件做好了", "gtiles": "分格精修做好了", "ghpick": "換了頭的那一件做好了"}.get(job["kind"], "用精細模式重做好了")
        out = list(gallery_refresh(model, fav_only, limit, pos, note="\n\n（%s，這是新的一筆）" % done))
        out[0] = gr.update(value=out[0], selected_index=pos)
        return tuple(out) + (new_seen,)
    out = list(gallery_refresh(model, fav_only, limit, selidx))
    gid = (job.get("args") or {}).get("gid")
    if p and out[5] == gid:                            # 詳細區正在看這件 → 顯示分析結果
        md, img = (list(p) + [None, None])[:2]
        out[17] = md
        out[18] = img if isinstance(img, dict) else gr.update(value=None, visible=False)
    return tuple(out) + (new_seen,)


# ── 生成紀錄（分頁） ──

def _file_url(path):
    import urllib.parse
    return "gradio_api/file=" + urllib.parse.quote(path)


def _job_thumbs(job):
    """這個工作做出來的東西：作品庫的縮圖（點了到作品庫），文字轉圖片就是那幾張圖。回傳 [(路徑, 作品 id 或 None)]。"""
    out = []
    for gid in job.get("entries") or []:
        d = store.entry_dir(OUT_DIR, gid)
        meta = store.read_meta(d) if d else None
        if meta and meta["files"].get("thumb") and os.path.exists(os.path.join(d, meta["files"]["thumb"])):
            out.append((os.path.join(d, meta["files"]["thumb"]), gid))
    if job["kind"] == "t2i" and job.get("payload"):
        st = jobq.decode(job["payload"])[1] if len(job["payload"]) > 1 else None
        for f in (st or {}).get("files") or []:
            if os.path.exists(f):
                out.append((f, None))
    return out[:8]


def _js_btn(box, action, jid, label, cls=""):
    return ('<button class="jbtn %s" onclick="img3dJob(\'%s\',\'%s:%s\')">%s</button>'
            % (cls, box, action, jid, label))


def history_html(_sig=None):
    """「生成紀錄」：新的在上面。每筆：時間、做什麼、狀態（進度／失敗原因）、花多久、做出來的縮圖、按鈕。"""
    if JOBS is None:
        return ""
    jobs = JOBS.list(JOB_KEEP)
    if not jobs:
        return '<div class="jempty">還沒有紀錄。按任何一個「生成」之後，這裡會列出每一次做了什麼、成功或失敗。</div>'
    esc = html.escape
    rows = []
    for j in jobs:
        st = j["status"]
        label = jobq.STATUS_ZH.get(st, st)
        extra = ""
        if st == "queued":
            pos = JOBS.position(j["id"])
            label += "（前面 %d 個）" % pos if pos else "（下一個）"
        elif st == "running":
            f = (j.get("progress") or {}).get("frac")
            label += " %d%%" % round(f * 100) if f is not None else ""
            extra = '<div class="jsub">%s</div>%s' % (esc((j.get("progress") or {}).get("desc") or ""), _bar(f))
        if st in ("failed", "interrupted", "cancelled") and j.get("error"):
            extra += '<div class="%s">%s</div>' % ("jerr" if st != "cancelled" else "jsub", esc(j["error"]))
        secs = _job_secs(j)
        sub = [_ago(j.get("created")), TAB_ZH.get(j.get("slot"), "")]
        if secs is not None:
            sub.append(("已 " if st == "running" else "花了 ") + _dur_s(secs))
        n_ent = len(j.get("entries") or [])
        if n_ent:
            sub.append("%d 件進作品庫" % n_ent)
        thumbs = ""
        th = _job_thumbs(j)
        if th:
            cells = []
            for path, gid in th:
                if gid:
                    cells.append('<img src="%s" alt="" title="到作品庫看" onclick="img3dJob(\'job-open\',\'%s\')">'
                                 % (_file_url(path), gid))
                else:
                    cells.append('<img src="%s" alt="">' % _file_url(path))
            thumbs = '<div class="jthumbs">%s</div>' % "".join(cells)
        btns = []
        if st in jobq.ACTIVE:
            btns.append(_js_btn("job-cmd", "cancel", j["id"], "取消" if st == "queued" else "停止", "jbtn-stop"))
        else:
            if st in ("failed", "interrupted", "cancelled") and j.get("kind") in AUTO_KINDS and \
                    (j.get("extra") or {}).get("ref"):
                btns.append(_js_btn("job-cmd", "resume", j["id"], "接著做", "jbtn-main"))
            elif st in ("failed", "interrupted", "cancelled"):
                btns.append(_js_btn("job-cmd", "rerun", j["id"], "重跑", "jbtn-main"))
            btns.append(_js_btn("job-cmd", "remove", j["id"], "從紀錄移除"))
        rows.append('<div class="jrow jrow-%s"><div class="jtop"><b>%s</b><span class="jlabel">%s</span></div>'
                    '<div class="jsub">%s</div>%s%s<div class="jbtns">%s</div></div>'
                    % (st, esc(j["title"]), esc(label), "・".join(x for x in sub if x), extra, thumbs, "".join(btns)))
    head = '<div class="jsub">共 %d 筆（最多留 %d 筆；從紀錄移除不會刪作品庫）</div>' % (len(jobs), JOB_KEEP)
    return '<div class="jlist">%s%s</div>' % (head, "".join(rows))


def history_cmd(val):
    """紀錄上的按鈕（網頁的 JavaScript 把「動作:工作編號|時間」寫進隱藏的文字框）。回傳新的紀錄。"""
    if JOBS is None or not val:
        return history_html()
    action, _, rest = str(val).partition(":")
    jid = rest.split("|")[0]
    if action == "cancel":
        gr.Info(JOBS.cancel(jid))
    elif action == "rerun":
        job = JOBS.get(jid)
        if job is not None:
            _guard_ok()
        new, why = JOBS.rerun(jid)
        if new is None:
            gr.Warning(why)
        else:
            gr.Info("已重新排一次：%s（到「%s」分頁看進度）" % (new["title"], TAB_ZH.get(new["slot"], "")))
    elif action == "resume":
        new, why = resume_job(jid)
        if new is None:
            gr.Warning(why)
        else:
            gr.Info("接著做：%s（到「單張圖片」分頁看進度）" % new["title"])
    elif action == "remove":
        if not JOBS.remove(jid):
            gr.Warning("還在排隊或進行中的不能移除（先取消）")
    return history_html()


def history_open(val, model, fav_only, limit):
    """點紀錄上的縮圖 → 切到作品庫、顯示那一件。輸出：分頁、篩選三個、清單＋詳細 20 個、尺寸滑桿。"""
    gid = str(val or "").split("|")[0]
    ids = [m["id"] for m in store.list_entries(OUT_DIR)]
    keep = gr.update()
    if gid not in ids:
        gr.Warning("這件已經刪掉了")
        out = gallery_refresh(model, fav_only, limit, None)
        return (gr.Tabs(selected="gallery"), keep, keep, limit) + tuple(out) + (keep,)
    pos = ids.index(gid)
    lim = max(int(limit or GALLERY_PAGE), (pos // GALLERY_PAGE + 1) * GALLERY_PAGE)
    out = list(gallery_refresh("all", False, lim, pos))
    out[0] = gr.update(value=out[0], selected_index=pos)
    return ((gr.Tabs(selected="gallery"), "all" if model != "all" else keep, False if fav_only else keep, lim)
            + tuple(out) + (gallery_mm(gid),))


# ── 一件作品打包下載 ──

ZIP_SKIP = ("preview.glb", "facefix-front.jpg")


def gallery_zip(gid):
    """作品庫：這件作品的所有東西（原圖、去背、GLB、STL、切好的兩半、meta.json）打包成一個 .zip。"""
    import zipfile
    d, meta, _ = _detail(gid) if gid else (None, None, None)
    if not meta:
        raise gr.Error("先點一個作品")
    out_dir = os.path.join(OUT_DIR, "_tmp", "zip")
    os.makedirs(out_dir, exist_ok=True)
    name = re.sub(r"[^\w\-]+", "_", meta.get("title") or "").strip("_")
    path = os.path.join(out_dir, "%s%s.zip" % (gid, "-" + name if name else ""))
    n = 0
    with zipfile.ZipFile(path + ".tmp", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(d)):
            p = os.path.join(d, f)
            if f.startswith(".") or f in ZIP_SKIP or not os.path.isfile(p):
                continue
            z.write(p, arcname="%s/%s" % (gid, f))
            n += 1
    os.replace(path + ".tmp", path)
    log("打包 %s：%d 個檔案，%.1f MB" % (gid, n, os.path.getsize(path) / 2**20))
    return gr.update(value=path, visible=True)


# ───────────────────────── 自動優化（第五輪：多試幾個 → 挑最好 → 越做越細） ─────────────────────────
# 迴圈本身在 autoopt.py（不 import app）；這裡把它要用的東西交給它（_AutoAPI），再包成背景工作。

AUTO_KINDS = ("auto", "auto_promote", "auto_extend")
AUTO_ABOUT = ("**自動優化做的事**：同一張圖換種子多做幾個 → 每個都跟照片比輪廓、打分數 → 分數最高的那個，"
              "用同一個形狀重新取出更細的網格。**做不到的事**：模型不會因此變聰明；背面還是用猜的；"
              "分數只看輪廓像不像，看不出臉細不細，所以最後請自己看一眼細節圖。"
              "有背面或側面的照片？用「多張圖片」，背面就不用猜。")


def auto_ok():
    return "hunyuan21" in AVAILABLE


def _fake_fail(seed):
    bad = [x.strip() for x in os.environ.get("IMG3D_FAKE_FAIL_SEEDS", "").split(",") if x.strip()]
    return str(int(seed)) in bad


class _AutoAPI(object):
    """autoopt.bind() 要的東西。都即時讀 app 的全域變數（測試會換 OUT_DIR）。"""

    @property
    def out_dir(self):
        return OUT_DIR

    @property
    def fake(self):
        return FAKE

    def log(self, msg):
        log(msg)

    def cfg(self):
        pf = _prefs_cached()
        try:
            price = float(pf.get("price_usd_hr") or 0)
        except (TypeError, ValueError):
            price = 0.0
        return {"score": score_cfg(), "auto": dict(pf.get("auto") or {}), "price": price, "tg": bool(NOTE.enabled)}

    def prep(self, image_path, ui):
        return prep_single(image_path, ui.get("keep_largest"), ui.get("grow"), ui.get("upscale", True),
                           ui.get("thin", 0))

    def store_input(self, image_path, d, rgba):
        return store_input(image_path, d, rgba)

    def frame(self, rgba):
        return hy21_input(rgba)

    def advice(self, ck, info):
        return prep.advice_md(ck, info)

    def gpu(self, key):
        return ARB.use(key)

    def sample(self, pipe, rgba, steps, guidance, seed, on_step=None):
        if FAKE:
            if _fake_fail(seed):
                raise RuntimeError("（假）種子 %d 取樣失敗" % int(seed))
            for i in range(5):
                time.sleep(FAKE_SECS * 0.1)
                if on_step:
                    on_step((i + 1) / 5.0)
            return hy21.fake_latent(seed)
        return hy21.sample(pipe, rgba, steps, guidance, seed, on_step=on_step)

    def decode(self, pipe, latent, octree, decoder):
        if FAKE:
            if int(octree) > 512 and os.environ.get("IMG3D_FAKE_FINER_SAME") == "1":
                octree = 512
            t = time.time()
            mesh = hy21.fake_decode(latent, octree, None, FAKE_SECS * 0.5)
            return mesh, {"octree": int(octree), "decoder": decoder, "nan_faces": 0, "secs": round(time.time() - t, 2),
                          "vram_peak_gb": None, "faces_raw": len(mesh.faces)}
        return hy21.decode(pipe, latent, octree, decoder, log=log)

    def simplify(self, mesh, faces):
        return simplify(mesh, faces)

    def thumb(self, mesh, path):
        render.model_thumb(mesh, path, None, size=256, back=False)

    def write_entry(self, run, k, mesh, level, extra):
        return auto_write_entry(run, k, mesh, level, extra)

    def entry(self, gid):
        d, meta, _ = _detail(gid)
        if not meta:
            return None
        det = meta["files"].get("detail")
        return {"view": entry_view(d, meta), "files": entry_files(d, meta), "meta": meta,
                "glb": os.path.join(d, meta["files"]["glb"]) if meta["files"].get("glb") else None,
                "detail": os.path.join(d, det) if det and os.path.exists(os.path.join(d, det)) else None,
                "info": result_md(meta, done=False)}

    def mark(self, gid, best=False, **auto):
        meta = _detail(gid)[1]
        if not meta:
            return None
        a = dict(meta.get("auto") or {}, best=bool(best))
        a.update({k: v for k, v in auto.items() if v is not None})
        return store.update_meta(OUT_DIR, gid, auto=a, candidate=not best)

    def refine(self, gid, run=None, k=None, progress=None):
        """自動優化的「超細」那一級：app.refine_ultra 做完整一筆（同一組、meta.auto、先當候選）。沒裝 → None。"""
        if not REFINE_OK:
            return None
        auto = None
        if run is not None:
            c = autoopt._cand(run, k) or {}
            auto = {"run": run["id"], "rung": "ultra", "cand": int(k or 0), "seed": c.get("seed"), "best": False,
                    "tried": sum(1 for x in run["cands"] if x.get("status") == "done"), "stop": run.get("stop")}
        return refine_retry(gid, (run or {}).get("print", {}).get("longest"), progress, auto=auto)[3]

    def empty_cache(self):
        if ARB is not None:
            ARB._empty_cache()

    def is_oom(self, e):
        return is_oom(e) or (isinstance(e, gpu.WorkerError) and e.oom)

    def friendly_error(self, e):
        return friendly_error("hunyuan21", e)

    def note_done(self, run, text, photo=None):
        if not NOTE.enabled or float(run.get("secs_total") or 0) < _min_secs():
            return
        use_photo = photo if (photo and P()["telegram"].get("photo", True)) else None
        NOTE.send(text, photo=use_photo, button=_button())

    def note_fail(self, run, text):
        if not NOTE.enabled or float(run.get("secs_total") or 0) < _min_secs():
            return
        NOTE.send("❌ " + text, button=_button())


autoopt.bind(_AutoAPI())


def auto_write_entry(run, k, mesh, level, extra):
    """自動優化的一級（精細／更細／草稿）→ 作品庫的一筆：同一組、meta.auto、latent.npy、先標成候選。回傳 id。"""
    rd = autoopt.run_dir(run["id"])
    c = autoopt._cand(run, k)
    d, meta = new_entry("single", "hunyuan21", run.get("group"))
    try:
        for name in ("input.png", "cutout.png"):
            if os.path.exists(os.path.join(rd, name)):
                shutil.copy(os.path.join(rd, name), os.path.join(d, name))
        store.make_thumb(Image.open(os.path.join(d, "cutout.png")).convert("RGBA"), os.path.join(d, "thumb.jpg"))
        lat_src = os.path.join(autoopt.cand_dir(run, k), hy21.LATENT_FILE)
        shutil.copy(lat_src, os.path.join(d, hy21.LATENT_FILE))
        spec = autoopt.RUNGS.get(level) or {"octree": run["draft"]["octree"], "decoder": run["draft"]["decoder"]}
        pr = run["print"]
        p = {"seed": int(c["seed"]), "steps": int(run["sample"]["steps"]), "guidance": float(c["guidance"]),
             "octree": int(spec["octree"]), "decoder": spec.get("decoder") or hy21.FINE_DECODER, "preset": level,
             "faces": face_budget(level, pr.get("faces_ui")), "faces_ui": int(pr.get("faces_ui") or 0)}
        meta.update(params=p, prep=run.get("prep"), views=["front"], candidate=True,
                    group=run.get("group") or meta["id"])
        meta["files"]["thumb"] = "thumb.jpg"
        meta["auto"] = {"run": run["id"], "rung": level, "cand": int(k), "seed": int(c["seed"]), "best": False,
                        "tried": sum(1 for x in run["cands"] if x.get("status") == "done"), "stop": run.get("stop")}
        info = (extra or {}).get("decode") or {}
        stages = {"decode": round(float(info.get("secs") or 0), 2)}
        raw = len(mesh.faces)
        if p["faces"] > 0 and raw > p["faces"]:
            t = time.time()
            mesh = simplify(mesh, p["faces"])
            stages["simplify"] = round(time.time() - t, 2)
        stages["generate"] = stages["decode"]
        lat = {"model": "hunyuan21", "shape": list(hy21.LATENT_SHAPE), "dtype": "float16", "steps": p["steps"],
               "guidance": p["guidance"], "seed": p["seed"], "frame": ((run.get("prep") or {}).get("frame") or {}).get("mode")}
        write_outputs(d, meta, mesh, print_opts(pr["longest"], pr.get("repair", True), pr.get("flat", 0)),
                      float((extra or {}).get("secs") or 0), {"faces_raw": raw, "stages": stages, "latent": lat,
                                                             "decoder": info.get("decoder"),
                                                             "nan_faces": info.get("nan_faces"),
                                                             "vram_peak_gb": info.get("vram_peak_gb")})
    except Exception:
        shutil.rmtree(d, ignore_errors=True)
        raise
    return meta["id"]


def _soft_progress(ctl, frac, text):
    """背景工作的進度，但按了停止也不丟例外（自動優化自己在兩個候選之間停）。"""
    if ctl is not None:
        ctl.set_progress(frac, text)


def _auto_ctx():
    ctl = jobq.current()
    return autoopt.Ctx(progress=lambda f, t: _soft_progress(ctl, f, t),
                       cancelled=lambda: ctl is not None and ctl.cancel.is_set()), ctl


def _drive_auto(gen, rid, ctl):
    """跑 autoopt 的產生器：每份 payload 交給背景工作。程式在中途出事（例外）→ run.json 標成中斷（可以接著做）。
    最後狀態是「失敗」→ 丟 gr.Error（工作紀錄顯示原因）。"""
    last = None
    try:
        for p in gen:
            last = p
            yield p
    except GeneratorExit:
        autoopt.mark_interrupted(rid)
        raise
    except BaseException:
        autoopt.mark_interrupted(rid)
        raise
    if last and last.get("state") == "failed":
        raise gr.Error(last.get("stop_text") or "自動優化失敗", duration=None, title="自動優化失敗")


def auto_job(image_path=None, mode="standard", longest_mm=80, faces=400000, repair=True, flat=0, keep_largest=False,
             grow=0, upscale=True, thin=0, seed=42, random_seed=False, resume=None):
    """背景工作 auto：建一次執行（或接著做 resume＝編號）→ autoopt.run。一直 yield payload（dict）。"""
    ctx, ctl = _auto_ctx()
    with busy():
        if resume:
            rid = resume
        else:
            ui = {"longest": float(longest_mm or 80), "faces_ui": int(faces or 0), "repair": bool(repair),
                  "flat": float(flat or 0), "keep_largest": bool(keep_largest), "grow": int(grow or 0),
                  "upscale": bool(upscale), "thin": int(thin or 0), "seed": pick_seed(seed, random_seed)}
            rid = autoopt.create(image_path, mode, ui)["id"]
        if ctl is not None:
            ctl.set_extra(ref=rid)
            try:
                r = autoopt.load(rid)
                r["job"] = ctl.jid
                autoopt.save(r)
            except (OSError, ValueError):
                pass
        yield from _drive_auto(autoopt.run(rid, ctx), rid, ctl)


def auto_promote_job(run=None, k=None):
    ctx, ctl = _auto_ctx()
    with busy():
        if ctl is not None:
            ctl.set_extra(ref=run)
        yield from _drive_auto(autoopt.promote(run, int(k), ctx), run, ctl)


def auto_extend_job(run=None):
    ctx, ctl = _auto_ctx()
    with busy():
        if ctl is not None:
            ctl.set_extra(ref=run)
        yield from _drive_auto(autoopt.extend(run, ctx), run, ctl)


def submit_auto(image_path, mode, longest_mm, faces, repair, flat, keep_largest, grow, upscale, thin=0, seed=42,
                random_seed=False):
    """「自動優化」按鈕：排一個工作就回來（去背、候選、越做越細都在背景做）。"""
    if not image_path:
        raise gr.Error("請先上傳一張圖片")
    if not auto_ok():
        raise gr.Error("自動優化要 Hunyuan3D-2.1（這台沒裝好）")
    mode = mode if mode in autoopt.MODES else "standard"
    try:
        prefs.save(PREFS_PATH, {"auto": {"mode": mode}}, log=log)
    except Exception as e:   # noqa: BLE001
        log("存設定失敗：%r" % e)
    title = "自動優化（%s）・Hunyuan3D-2.1" % autoopt.MODE_ZH[mode]
    return _accepted("auto", title, _args(auto_job, locals()), {"image_path": image_path})


def submit_auto_promote(run_id, k):
    if not run_id or k is None:
        raise gr.Error("先點一個候選")
    r = autoopt.load(run_id)
    c = autoopt._cand(r, int(k))
    if c is None or c.get("status") != "done":
        raise gr.Error("這個候選沒有做好，不能用")
    return _accepted("auto_promote", "自動優化・改用種子 %d" % c["seed"], {"run": run_id, "k": int(k)})


def submit_auto_extend(run_id):
    if not run_id:
        raise gr.Error("沒有自動優化可以接著試")
    return _accepted("auto_extend", "自動優化・再多試 4 個", {"run": run_id})


def resume_job(jid):
    """生成紀錄的「接著做」：同一次自動優化（run.json）接著做。回傳 (新工作, 說明)。"""
    job = JOBS.get(jid) if JOBS is not None else None
    if job is None:
        return None, "找不到這個工作"
    ref = (job.get("extra") or {}).get("ref")
    if not ref:
        return JOBS.rerun(jid)        # 還沒建好執行就中斷了 → 從頭（輸入圖片還在）
    _guard_ok()
    new, _ = JOBS.submit("auto", "single", job["title"].split("（接著做）")[0] + "（接著做）", {"resume": ref},
                         extra={"ref": ref, "resume_of": jid})
    return new, ""


def _on_interrupted(job):
    """程式重開：沒做完的自動優化 → run.json 標成中斷（J6）。"""
    if job.get("kind") in AUTO_KINDS and (job.get("extra") or {}).get("ref"):
        autoopt.mark_interrupted(job["extra"]["ref"])


def auto_plan_md(mode):
    mode = mode if mode in autoopt.MODES else "standard"
    c = _AutoAPI().cfg()
    loaded = ARB is not None and ARB.on_gpu == "hunyuan21"
    t = autoopt.plan(mode, OUT_DIR, c["price"], (c["auto"] or {}).get("usd_twd", 32.0), refiner=autoopt.REFINER_ON,
                     tg=c["tg"], loaded=loaded)["text"]
    if not REFINE_OK:
        t += "\n\n" + ULTRA_MISSING_AUTO
    return t


def _auto_items(p):
    items = []
    for c in p.get("cands") or []:
        if not c.get("thumb") or not os.path.exists(c["thumb"]):
            continue
        cap = ("★ " if c.get("star") else "") + "種子 %d" % c["seed"]   # ★ 放前面：手機上說明太長會被截掉
        if c.get("total") is not None:
            cap += "・%.0f分" % c["total"]
        items.append((c["thumb"], cap))
    return items


def auto_view(p, job=None):
    """payload → [auto_box, auto_md, auto_gal, auto_stop, auto_use, auto_more, auto_strip, view, files, info,
    detail_img, finer_btn, ultra_btn, cut, advice, cur_gid, auto_run]。只有 kind／run／state 也要能畫（排隊中）。"""
    p = p or {}
    state = p.get("state") or "new"
    active = state in ("new", "sampling", "ladder")
    if job is not None and job.get("status") in jobq.ACTIVE:
        active = True
    elif job is not None:
        active = False
    stopping = bool(job and job.get("cancel_requested"))
    md = p.get("md") or ("**自動優化** 排隊中，輪到它就開始（可以先離開這個網頁）" if active else "")
    best = p.get("best") or {}
    view = best.get("view")
    if not view:
        done = [c for c in (p.get("cands") or []) if c.get("status") == "done" and c.get("draft")
                and os.path.exists(c["draft"])]
        star = [c for c in done if c.get("star")]
        view = (star or done[-1:] or [{}])[0].get("draft") if done else None
    det = best.get("detail")
    gid = best.get("gid")
    meta = _detail(gid)[1] if gid else None
    return (gr.update(visible=True), md, gr.update(value=_auto_items(p), visible=bool(p.get("cands"))),
            gr.update(visible=active, value="正在停…" if stopping else "停止（做完這一個就停）"),
            gr.update(visible=False),
            gr.update(visible=bool(p.get("can_more")) and not active),
            gr.update(value=p.get("strip"), visible=bool(p.get("strip"))),
            view, best.get("files") or [], best.get("info") or "",
            gr.update(value=det, visible=bool(det)), gr.update(visible=bool(meta) and can_redecode(meta)),
            gr.update(visible=False), p.get("cut"), p.get("advice") or "", gid, p.get("run"))


def render_single_extra(_sig=None):
    """單張分頁：自動優化的區塊（候選、停止、改用、再多試、比較圖）。最新的單張工作不是自動優化 → 收起來。"""
    job = JOBS.latest(("single",), with_payload=True) if JOBS is not None else None
    act = JOBS.latest(("single",), active=True) if JOBS is not None else None
    if act is not None and act["kind"] in AUTO_KINDS and act.get("payload") is None:
        job = act                         # 排隊中、還沒有畫面
    if job is None or job["kind"] not in AUTO_KINDS:
        return (gr.update(visible=False), "", gr.update(value=[], visible=False), _hide(), _hide(), _hide(),
                gr.update(value=None, visible=False), None)
    p = job_payload(job) or {"kind": "auto", "run": (job.get("extra") or {}).get("ref"), "state": "new"}
    out = auto_view(p, job)
    return out[:7] + (out[16],)


def auto_select(run_id, evt: gr.SelectData):
    """點一個候選：在預覽看它的草稿網格、看分數；做完（或停下來）而且不是目前挑的 → 可以「改用這個候選」。
    輸出：預覽、說明、選的第幾個、改用鈕。"""
    i = evt.index if evt is not None else None
    if isinstance(i, (list, tuple)):
        i = i[0]
    try:
        r = autoopt.load(run_id)
    except (OSError, ValueError, TypeError):
        return None, "", None, _hide()
    shown = [c for c in r["cands"] if os.path.exists(os.path.join(autoopt.cand_dir(r, c["k"]), "thumb.jpg"))]
    if i is None or not 0 <= int(i) < len(shown):
        return None, "", None, _hide()
    c = shown[int(i)]
    sc = c.get("score") or {}
    md = "**候選：種子 %d**（第 %d 輪；這是草稿網格，選它之後才會做精細）\n\n" % (c["seed"], c["round"])
    md += ("- " + scoring.line(sc) + scoring.EXPLAIN) if scoring.ok(sc) else "- 沒有分數"
    pk = (r.get("pick") or {}).get("k")
    can = r.get("state") in ("done", "stopped") and c["k"] != pk and c.get("status") == "done"
    if c["k"] == pk:
        md += "\n\n（這就是目前挑的那個）"
    draft = os.path.join(autoopt.cand_dir(r, c["k"]), "draft.glb")
    return (draft if os.path.exists(draft) else None), md, c["k"], gr.update(visible=can)


def auto_md_detail(meta):
    """作品庫詳細：自動優化的那一段。"""
    a = meta.get("auto") or {}
    if not a:
        return ""
    s = "- 自動優化：試了 %s 個，這是第 %s 個候選（種子 %s）的%s%s。" % (
        a.get("tried", "?"), int(a.get("cand", 0)) + 1, a.get("seed", "?"), autoopt.RUNG_ZH.get(a.get("rung"), ""),
        "（最好的那一級）" if a.get("best") else "")
    try:
        r = autoopt.load(a.get("run"))
        if r.get("stop_text"):
            s += r["stop_text"]
    except (OSError, ValueError, TypeError):
        pass
    return s


# ───────────────────────── 介面 ─────────────────────────

CSS = """
.gradio-container {max-width: 820px !important; margin: auto;}
.idle {font-size: 0.9em; padding: 6px 10px; border-radius: 8px; opacity: 0.85;}
.idle-sub {font-size: 0.85em; opacity: 0.75; margin-top: 2px;}
.idle-warn, .idle-note {background: rgba(255, 170, 0, 0.18); border: 1px solid rgba(255, 140, 0, 0.6); opacity: 1;}
.idle-stop {background: rgba(220, 40, 40, 0.15); border: 1px solid rgba(220, 40, 40, 0.6); opacity: 1;}
/* 快停機時整條釘在畫面最上面（捲到哪都看得到「延長」） */
#idle-bar:has(.idle-warn), #idle-bar:has(.idle-stop) {position: fixed; top: 0; left: 0; right: 0; z-index: 1000;
  background: var(--body-background-fill); padding: 6px 16px; box-shadow: 0 2px 8px rgba(0, 0, 0, 0.15);}
#go, #m-go, #t-go {font-size: 1.15em; min-height: 52px;}
.plan {font-size: 0.92em; opacity: 0.9;}
/* 自我檢查的結果：手機上長的一行要折行，不能把整頁撐寬 */
#doctor-out {max-width: 100%; overflow-x: hidden;}
#doctor-out pre, #doctor-out code {white-space: pre-wrap !important; overflow-wrap: anywhere; word-break: break-word;
  font-size: 0.82em; max-width: 100%;}
/* 手機：四個分頁按鈕的左右留白縮小，整排才不會把頁面撐得比螢幕寬（iPhone 13 原本 411 px > 390 px） */
@media (max-width: 480px) {
  .tab-container button {padding-left: 9px !important; padding-right: 9px !important;}
  main.app {padding-left: 14px !important; padding-right: 14px !important;}
}
/* 背景工作（第五版） */
#h-acc .label-wrap, #h-acc .label-wrap span {white-space: normal; text-align: left; min-width: 0;}
.gfoot code {word-break: break-all;}
/* 作品庫的縮圖格：Gradio 每格至少 100 px，三格＋留白會把手機的頁面撐寬（390 → 396 px） */
#g-gal .grid-container {grid-template-columns: repeat(3, minmax(0, 1fr)) !important;}
.img3d-hidden {display: none !important;}
.jst {font-size: 0.92em; padding: 8px 10px; border-radius: 8px; border: 1px solid rgba(128, 128, 128, 0.3);
  overflow-wrap: anywhere;}
.jst-r, .jst-q {background: rgba(60, 130, 230, 0.10); border-color: rgba(60, 130, 230, 0.5);}
.jst-f {background: rgba(220, 40, 40, 0.10); border-color: rgba(220, 40, 40, 0.5);}
.jst-d, .jst-c {opacity: 0.8;}
.jsub {font-size: 0.88em; opacity: 0.8; margin-top: 3px;}
.jerr {font-size: 0.88em; margin-top: 4px; white-space: pre-wrap; color: #c62828; max-height: 12em; overflow-y: auto;}
.jbar {height: 6px; border-radius: 3px; background: rgba(128, 128, 128, 0.25); margin-top: 6px; overflow: hidden;}
.jbar-in {height: 100%; background: #3c82e6; transition: width 0.6s;}
.jbar-busy {width: 30%; animation: jbusy 1.4s infinite ease-in-out;}
@keyframes jbusy {0% {margin-left: -30%;} 100% {margin-left: 100%;}}
.jlist {display: flex; flex-direction: column; gap: 8px;}
.jrow {padding: 8px 10px; border-radius: 8px; border: 1px solid rgba(128, 128, 128, 0.3); overflow-wrap: anywhere;}
.jrow-running, .jrow-queued {border-color: rgba(60, 130, 230, 0.6);}
.jrow-failed, .jrow-interrupted {border-color: rgba(220, 40, 40, 0.5);}
.jtop {display: flex; justify-content: space-between; gap: 8px; align-items: baseline;}
.jlabel {white-space: nowrap; font-size: 0.9em;}
.jthumbs {display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px;}
.jthumbs img {width: 72px; height: 72px; object-fit: cover; border-radius: 6px; cursor: pointer;
  border: 1px solid rgba(128, 128, 128, 0.3);}
.jbtns {display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px;}
.jbtn {font-size: 0.85em; padding: 4px 12px; border-radius: 6px; border: 1px solid rgba(128, 128, 128, 0.5);
  background: var(--button-secondary-background-fill); color: var(--body-text-color); min-height: 32px;}
.jbtn-main {background: var(--button-primary-background-fill); color: var(--button-primary-text-color);}
.jbtn-stop {border-color: rgba(220, 40, 40, 0.6);}
.jempty {opacity: 0.8; padding: 8px 0;}
"""

# 生成紀錄的按鈕：把「動作:工作編號|時間」寫進隱藏的文字框（Python 收到再做）；從別的 App 切回來馬上問一次進度
JOB_JS = """<script>
window.img3dJob = function (box, val) {
  var el = document.querySelector('#' + box + ' textarea') || document.querySelector('#' + box + ' input');
  if (!el) { return; }
  el.value = val + '|' + Date.now();
  el.dispatchEvent(new Event('input', {bubbles: true}));
  if (box === 'job-open') {      // 點了縮圖：等作品詳細出來，捲過去
    setTimeout(function () { var d = document.getElementById('g-detail'); if (d) { d.scrollIntoView({behavior: 'smooth'}); } }, 1500);
  }
};
document.addEventListener('visibilitychange', function () {
  if (!document.hidden) { var b = document.getElementById('job-poke'); if (b) { b.click(); } }
});
</script>"""

TIPS_SINGLE = """
- **單一物體**、背景單純（會自動去背，上傳後馬上顯示去背結果和檢查）
- 正面或斜 45 度，整個物體都要在畫面裡、不要被切掉
- 光線均勻，避免強烈陰影與反光；卡通、手繪草圖也可以

只有一張圖時，**背面是模型猜的**，同一張圖換種子結果差很多。所以預設是「草稿 × 4 個」：
挑一個最好的，按「✓ 保留並用精細重做」。模型選「自動」會照你在作品庫的評分挑。
不知道哪個模型好，就在「設定」裡按「三個模型都跑（比較）」，結果都會進作品庫。
"""

TIPS_MULTI = """
- 物體放桌上**不要動**，人繞著它走，每轉 90 度拍一張；**高度、距離都一樣**，鏡頭跟物體中心同高
- 「左側」是**物體自己的左手邊**：拍出來它的正面會朝畫面**左邊**；「右側」反過來
- 正面必填，至少再加一張；**背面最有用**（正＋左＋背就很夠）
- 盡量平拍、不要仰拍俯拍，也不要用廣角近拍（會變形）
- 背景單純、光線均勻；上傳後上面會顯示去背結果和檢查，有缺角就重拍那一張
"""

TIPS_TEXT = """
- 寫**一個東西**就好，越具體越好：「一隻戴黃色安全帽、坐著的柴犬」比「狗」好
- 中文、英文都可以；背景、光線、角度程式會自動補上，不用寫
- 先看圖再決定要不要做 3D：圖不好就換種子或改描述，**不用花 3D 的時間**
- 選圖時看下面的去背結果，有缺角就換一張
"""

FOOT = """
模型只產生**形狀**（沒有顏色貼圖）。要對齊螺絲孔或舵機的機構零件，還是用 CAD 畫比較準。
"""

def gallery_foot():
    """作品庫最下面的說明（路徑照實際位置；一般主機沒有 Stop／Terminate 這回事）。"""
    rate = "評分（1–5 星）會記在每件作品裡，模型選「自動」就是照這個挑。"
    if not on_runpod():
        return "\n作品庫存在這台主機的 `%s`。\n%s\n" % (OUT_DIR, rate)
    return ("\n作品庫存在**雲端硬碟**（`%s`）。Stop（包括閒置自動停機）不會消失；\n"
            "用網路硬碟（Network Volume）的話 Terminate 也不會消失，否則 **Terminate 會全部刪掉**——"
            "先在電腦跑 `fetch.ps1` 下載。\n%s\n" % (OUT_DIR, rate))


def round7_block(pre):
    """第七輪的控制項（單張分頁、作品庫各一份）：臉多試幾次（勾選、照片上的框、試幾次、計畫）、候選並排、改用這個臉。"""
    w = {}
    w["face_cb"] = gr.Checkbox(value=False, visible=False, elem_id=pre + "face-cb",
                               label="臉多試幾次（公仔、人像用；時間大約兩倍）")
    with gr.Column(visible=False) as w["face_col"]:
        # 標題放在圖的上面：手機上 Image 的 label 會蓋住圖的最上面，剛好是頭
        gr.Markdown("**照片：紅框是臉。不對的話點一下臉的中間**")
        w["face_img"] = gr.Image(show_label=False, interactive=False, height=360, elem_id=pre + "face-img",
                                 show_download_button=False, show_fullscreen_button=False)
        w["face_hint"] = gr.Markdown(elem_classes="plan", elem_id=pre + "face-hint")
        lo, hi, dflt = FACE_PCT
        w["face_pct"] = gr.Slider(lo, hi, value=dflt, step=1, label="框的大小（%，照片裡主體的長邊）",
                                  elem_id=pre + "face-pct")
        w["face_n"] = gr.Radio([("1 次（壞掉才重算）" if k == 1 else "%d 次" % k, k) for k in FACE_TRIES], value=FACE_TRIES_DEFAULT, label="試幾次",
                               elem_id=pre + "face-n")
        w["face_md"] = gr.Markdown(elem_classes="plan", elem_id=pre + "face-md")
    w["face_box"] = gr.State(None)
    w["strip_md"] = gr.Markdown(visible=False, elem_id=pre + "strip-md")
    w["face_strip"] = gr.Image(show_label=False, interactive=False, visible=False, elem_id=pre + "face-strip",
                               show_download_button=False, show_fullscreen_button=False)
    w["pick_n"] = gr.Radio([], label="改用哪一個", visible=False, elem_id=pre + "pick-n")
    w["pick_btn"] = gr.Button("改用這個臉，做成完整的一件", size="sm", visible=False, elem_id=pre + "pick-btn")
    w["pick_md"] = gr.Markdown(visible=False, elem_classes="plan", elem_id=pre + "pick-md")
    return w


def round7_outputs(w):
    """entry_extras 第 16 個以後的輸出（順序要跟 face_extras 一樣）。"""
    return [w[k] for k in ("face_cb", "face_col", "face_img", "face_box", "face_pct", "face_hint", "face_md",
                           "face_strip", "pick_n", "pick_btn", "pick_md", "strip_md")]


def round7_wire(w, gid, mm, tick_out, sub, ctx=None):
    # input（不是 change）：只有使用者自己勾才動；程式預先勾好的時候 entry_extras 已經把框畫好了
    w["face_cb"].input(face_open, [gid, w["face_cb"], w["face_n"]],
                       [w["face_col"], w["face_img"], w["face_box"], w["face_pct"], w["face_hint"], w["face_md"]],
                       show_progress="hidden")
    w["face_img"].select(face_tap, [gid, w["face_pct"], w["face_box"]], [w["face_img"], w["face_box"], w["face_hint"]],
                         concurrency_id="cpu", show_progress="hidden")
    w["face_pct"].release(face_resize, [gid, w["face_box"], w["face_pct"]], [w["face_img"], w["face_box"]],
                          concurrency_id="cpu", show_progress="hidden")
    w["face_n"].input(face_plan, [gid, w["face_n"]], w["face_md"], show_progress="hidden")
    if ctx is not None:
        w["pick_btn"].click(submit_upick, [gid, w["pick_n"], mm, ctx], tick_out, **sub)
    else:
        w["pick_btn"].click(submit_gupick, [gid, w["pick_n"], mm], tick_out, **sub)


def round7_submit(w):
    """「二次精修（超細）」按鈕多傳的東西（submit_ultra／submit_gultra 最後四個參數）。"""
    return [w["face_cb"], w["face_box"], w["face_n"], w["face_pct"]]


def round8_block(pre):
    """第八輪：頭單獨重做（收合的一格）、結果（前後比較、候選並排、改用這個頭）。"""
    w = {}
    w["hd_cmp_md"] = gr.Markdown(visible=False, elem_id=pre + "hd-cmp-md")        # 標題放圖的上面：label 會蓋住頭頂
    w["hd_cmp"] = gr.Image(show_label=False, interactive=False, visible=False, elem_id=pre + "hd-cmp",
                           show_download_button=False, show_fullscreen_button=False)
    w["hd_strip_md"] = gr.Markdown(visible=False, elem_id=pre + "hd-strip-md")
    w["hd_strip"] = gr.Image(show_label=False, interactive=False, visible=False, elem_id=pre + "hd-strip",
                             show_download_button=False, show_fullscreen_button=False)
    w["hd_pick"] = gr.Radio([], label="改用哪一個頭", visible=False, elem_id=pre + "hd-pick")
    w["hd_fine"] = gr.Checkbox(value=False, visible=False, label="頭髮精修（頭髮、帽子更細，臉維持原樣）", elem_id=pre + "hd-fine")
    w["hd_pick_btn"] = gr.Button("改用這個頭", size="sm", visible=False, elem_id=pre + "hd-pick-btn")
    w["hd_pick_md"] = gr.Markdown(visible=False, elem_classes="plan", elem_id=pre + "hd-pick-md")
    with gr.Accordion("頭單獨重做（臉太小、沒有五官時用）", open=False, visible=False, elem_id=pre + "hd-acc") as w["hd_acc"]:
        gr.Markdown(HEAD_ABOUT, elem_classes="plan")
        gr.Markdown("**照片：點一下臉的中間，紅框要剛好框住臉（額頭到下巴）**")
        w["hd_img"] = gr.Image(show_label=False, interactive=False, height=360, elem_id=pre + "hd-img",
                               show_download_button=False, show_fullscreen_button=False)
        lo, hi, dflt = FACE_PCT
        w["hd_pct"] = gr.Slider(lo, hi, value=dflt, step=1, label="框的大小（%，照片裡主體的長邊）", elem_id=pre + "hd-pct")
        w["hd_hint"] = gr.Markdown(elem_classes="plan", elem_id=pre + "hd-hint")
        w["hd_prev"] = gr.Image(show_label=False, interactive=False, height=260, visible=False, elem_id=pre + "hd-prev",
                                show_download_button=False, show_fullscreen_button=False)
        w["hd_n"] = gr.Radio([("%d 個" % k, k) for k in HEAD_TRIES], value=HEAD_TRIES_DEFAULT, label="生成幾個頭來挑",
                             elem_id=pre + "hd-n")
        w["hd_md"] = gr.Markdown(elem_classes="plan", elem_id=pre + "hd-md")
        w["hd_btn"] = gr.Button("把頭單獨重做，存成新的一件", variant="primary", size="sm", elem_id=pre + "hd-btn")
    w["hd_box"] = gr.State(None)
    # 第十輪：把照片上的圖案刻上去
    w["en_cmp_md"] = gr.Markdown(visible=False, elem_id=pre + "en-cmp-md")
    w["en_cmp"] = gr.Image(show_label=False, interactive=False, visible=False, elem_id=pre + "en-cmp",
                           show_download_button=False, show_fullscreen_button=False)
    with gr.Accordion("把照片上的圖案刻上去（花紋、字、商標）", open=False, visible=False, elem_id=pre + "en-acc") as w["en_acc"]:
        gr.Markdown(ENGRAVE_ABOUT, elem_classes="plan")
        w["en_lv"] = gr.Radio([(engrave.LEVEL_ZH[k], k) for k in engrave.LEVELS if engrave.LEVELS[k]], value="normal",
                              label="刻多深（100 mm 的模型：淺 0.25、中 0.4、深 0.6 mm）", elem_id=pre + "en-lv")
        w["en_btn"] = gr.Button("刻上去，存成新的一件", variant="primary", size="sm", elem_id=pre + "en-btn")
    # 第十二輪：分格精修
    with gr.Accordion("分格精修（最細，比較久）", open=False, visible=False, elem_id=pre + "tl-acc") as w["tl_acc"]:
        gr.Markdown(TILES_ABOUT, elem_classes="plan")
        w["tl_md"] = gr.Markdown(elem_classes="plan", elem_id=pre + "tl-md")
        w["tl_btn"] = gr.Button("一格一格精修，存成新的一件", variant="primary", size="sm", elem_id=pre + "tl-btn")
    return w


def round8_outputs(w):
    """entry_extras 第 28 個以後的輸出（順序要跟 head_extras 一樣）。"""
    return [w[k] for k in ("hd_acc", "hd_img", "hd_box", "hd_prev", "hd_hint", "hd_cmp", "hd_strip_md", "hd_strip", "hd_pick",
                           "hd_fine", "hd_pick_btn", "hd_pick_md", "hd_cmp_md", "en_acc", "en_cmp_md", "en_cmp", "tl_acc", "tl_md")]


def round8_wire(w, gid, mm, tick_out, sub, ctx=None):
    w["hd_acc"].expand(head_open, gid, [w["hd_img"], w["hd_box"], w["hd_pct"], w["hd_prev"], w["hd_hint"], w["hd_md"]],
                       concurrency_id="cpu", show_progress="hidden")
    out = [w["hd_img"], w["hd_box"], w["hd_prev"], w["hd_hint"]]
    w["hd_img"].select(head_tap, [gid, w["hd_pct"], w["hd_box"]], out, concurrency_id="cpu", show_progress="hidden")
    w["hd_pct"].release(head_resize, [gid, w["hd_box"], w["hd_pct"]], out, concurrency_id="cpu", show_progress="hidden")
    w["hd_n"].input(head_plan, [gid, w["hd_n"]], w["hd_md"], show_progress="hidden")
    if ctx is not None:
        w["hd_btn"].click(submit_head, [gid, mm, w["hd_box"], w["hd_n"], ctx], tick_out, **sub)
        w["hd_pick_btn"].click(submit_hpick, [gid, w["hd_pick"], w["hd_fine"], mm, ctx], tick_out, **sub)
        w["en_btn"].click(submit_engrave, [gid, w["en_lv"], mm, ctx], tick_out, **sub)
        w["tl_btn"].click(submit_tiles, [gid, mm, ctx], tick_out, **sub)
    else:
        w["hd_btn"].click(submit_ghead, [gid, mm, w["hd_box"], w["hd_n"]], tick_out, **sub)
        w["hd_pick_btn"].click(submit_ghpick, [gid, w["hd_pick"], w["hd_fine"], mm], tick_out, **sub)
        w["en_btn"].click(submit_gengrave, [gid, w["en_lv"], mm], tick_out, **sub)
        w["tl_btn"].click(submit_gtiles, [gid, mm], tick_out, **sub)


def round6_block(pre):
    """第六輪的控制項（單張分頁、作品庫各一份；pre = elem_id 前綴）：換個種子再精修、抹平彩繪（FLATTEN_PAINT_ON 才看得到）、
    臉部修平（收合的一格）、修平的結果和前後比較圖。回傳 dict。"""
    w = {}
    w["reroll"] = gr.Button("換個種子再精修一次", size="sm", visible=False, elem_id=pre + "reroll-btn")
    w["reroll_md"] = gr.Markdown(visible=False, elem_classes="plan", elem_id=pre + "reroll-md")
    w["flat_cb"] = gr.Checkbox(value=False, visible=False, elem_id=pre + "flat-cb",
                               label="先把臉上的彩繪抹平再精修（避免眼睛、嘴巴被刻成凹痕）")
    with gr.Column(visible=False) as w["flat_col"]:
        w["flat_img"] = gr.Image(label="照片：點一下臉的中間", interactive=False, height=300, elem_id=pre + "flat-img")
        w["flat_pct"] = gr.Slider(5, 30, value=12, step=1, label="框的大小（%，照片裡主體的長邊）")
        w["flat_prev"] = gr.Image(label="抹平前後（左：原本，右：抹平；只有精修用的那份會改）", interactive=False,
                                  height=180)
        w["flat_md"] = gr.Markdown(elem_classes="plan")
    w["flat_tap"] = gr.State(None)
    with gr.Accordion("臉部修平（把刻進去的眼睛、嘴巴填平）", open=False, visible=False,
                      elem_id=pre + "ff-acc") as w["ff_acc"]:
        gr.Markdown(FACEFIX_ABOUT, elem_classes="plan")
        w["ff_img"] = gr.Image(label="正面圖：點一下臉的中間", interactive=False, elem_id=pre + "ff-img",
                               show_download_button=False)
        w["ff_hint"] = gr.Markdown(elem_classes="plan", elem_id=pre + "ff-hint")
        lo, hi, dflt = facefix.RADIUS_PCT
        w["ff_r"] = gr.Slider(lo, hi, value=dflt, step=1, label="範圍（%）",
                              elem_id=pre + "ff-r")
        w["ff_str"] = gr.Radio(FACEFIX_STRENGTH, value="normal", label="力度", elem_id=pre + "ff-str")
        w["ff_mode"] = gr.Radio(FACEFIX_MODES, value="fill", label="方式", elem_id=pre + "ff-mode")
        w["ff_btn"] = gr.Button("修平，存成新的一件", variant="primary", size="sm", elem_id=pre + "ff-btn")
    w["ff_tap"] = gr.State(None)
    w["ff_res"] = gr.Markdown(visible=False, elem_classes="plan", elem_id=pre + "ff-res")
    w["ff_cmp"] = gr.Image(label="臉部修平前後（左：修平前，右：修平後；放大點的地方）", interactive=False,
                           visible=False, elem_id=pre + "ff-cmp")
    return w


def round6_outputs(w):
    """entry_extras 第 6 個以後的輸出（順序要跟 entry_extras 一樣）。"""
    return [w["ff_acc"], w["ff_img"], w["ff_hint"], w["ff_tap"], w["ff_res"], w["ff_cmp"], w["reroll"], w["reroll_md"],
            w["flat_cb"], w["flat_col"]]


def round6_wire(w, gid, mm, tick_out, sub, ctx=None):
    """接線：gid = 目前作品的元件，mm = 列印尺寸的元件；ctx（單張分頁的 b_state）。"""
    single = ctx is not None
    w["ff_acc"].expand(facefix_open, gid, [w["ff_img"], w["ff_tap"], w["ff_hint"]], show_progress="hidden")
    w["ff_img"].select(facefix_tap, [gid, w["ff_r"]], [w["ff_img"], w["ff_tap"], w["ff_hint"]], concurrency_id="cpu")
    w["ff_r"].release(facefix_radius, [gid, w["ff_tap"], w["ff_r"]], w["ff_img"], concurrency_id="cpu")
    ff_in = [gid, w["ff_tap"], w["ff_r"], w["ff_str"], w["ff_mode"], mm]
    if single:
        w["ff_btn"].click(submit_facefix, ff_in + [ctx], tick_out, **sub)
        w["reroll"].click(submit_reroll, [gid, mm, ctx], tick_out, **sub)
    else:
        w["ff_btn"].click(submit_gfacefix, ff_in, tick_out, **sub)
        w["reroll"].click(submit_greroll, [gid, mm], tick_out, **sub)
    w["flat_cb"].change(flatten_open, [gid, w["flat_cb"]],
                        [w["flat_col"], w["flat_img"], w["flat_tap"], w["flat_prev"], w["flat_md"]],
                        show_progress="hidden")
    w["flat_img"].select(flatten_tap, [gid, w["flat_pct"]], [w["flat_tap"], w["flat_prev"], w["flat_md"]],
                         concurrency_id="cpu")
    w["flat_pct"].release(flatten_preview, [gid, w["flat_tap"], w["flat_pct"]], [w["flat_prev"], w["flat_md"]],
                          concurrency_id="cpu")


def output_block():
    view = gr.Model3D(label="預覽（可旋轉）", height=380, clear_color=[0.92, 0.92, 0.92, 1.0])
    files = gr.File(label="下載（.glb 模型、.stl 列印用）", file_count="multiple")
    info = gr.Markdown()
    return view, files, info


def _size_value(mm):
    """存的毫米數 → (尺寸選項, 自訂滑桿要不要顯示)。"""
    mm = int(round(float(mm or 80)))
    return (mm, False) if mm in [v for _l, v in SIZE_CHOICES if v] else (0, True)


def print_settings(defaults):
    """列印尺寸（每個分頁都有，放在按鈕上面）：常用尺寸＋自訂。回傳 (size, longest)。"""
    mm = int(round(float(defaults.get("size_mm") or 80)))
    sv, custom = _size_value(mm)
    size = gr.Radio(SIZE_CHOICES, value=sv, label="列印尺寸（最長邊）")
    longest = gr.Slider(10, 300, value=mm, step=1, label="自訂最長邊（mm）", visible=custom)
    size.change(lambda v, cur: gr.update(visible=v == 0, value=v if v else cur), [size, longest], longest,
                show_progress="hidden")
    return size, longest


def quality_settings(defaults):
    """面數、底部削平、自動修補（放在「設定」裡）。"""
    c = {}
    c["faces"] = gr.Slider(0, FACE_MAX, value=ui_faces(defaults), step=50000,
                           label="列印用面數上限（0 = 不簡化；草稿固定最多 10 萬）")
    gr.Markdown("手機預覽另外用 10 萬面的簡化版，不影響下載的 STL。", elem_classes="plan")
    c["flat"] = gr.Slider(0, 15, value=float(defaults.get("flat", 0)), step=1,
                          label="底部削平（%，0 = 不削；站得穩、少支撐）")
    c["repair"] = gr.Checkbox(value=bool(defaults.get("repair", True)),
                              label="列印前自動修補（補洞、刪碎塊、合併重疊的殼；建議開）")
    return c


def model_choices():
    return [(AUTO_LABEL, AUTO)] + [(MODEL_INFO[k]["choice"], k) for k in MODEL_INFO if k in AVAILABLE]


def on_model_change(model, preset="fine"):
    """換模型／品質：進階設定顯示那個模型的建議值；「自動」顯示它選了誰、為什麼。"""
    key, why = resolve_model(model)
    i = MODEL_INFO.get(key, MODEL_INFO["triposg"])
    pr = PRESETS.get(key, {}).get(preset or "fine", {})
    hint = i["hint"]
    if model == AUTO and auto_by_picture(why):
        hint = ("自動＝先用 **Hunyuan3D-2.1**（表面比較滑順）；做完如果輪廓不夠像（低於 %d 分），"
                "會自動換 TripoSG 再做一次、留比較像的。草稿用比較快的 TripoSG。（自動時不看進階設定，用建議值）" % AUTO_RETRY)
    elif model == AUTO:
        hint = "自動＝**%s**：%s。（自動時不看進階設定，用建議值）" % (i["label"], why)
    return (gr.update(value=pr.get("steps", i["steps"])), gr.update(value=i["guidance"]),
            gr.update(visible=key == "hunyuan21", value=pr.get("octree", 384)),
            gr.update(visible=key == "trellis2", value=pr.get("tres", "1024_cascade")),
            gr.update(visible=key == "trellis2"), hint)


def model_controls(defaults, with_count=False):
    """模型（含「自動」）＋品質＋（一次幾個）＋面數／削平／修補＋進階設定。單張、文字分頁共用，放在「設定」裡。"""
    c = {}
    m0 = defaults.get("model", AUTO)
    if m0 != AUTO and m0 not in AVAILABLE:
        m0 = AUTO
    c["model"] = gr.Radio(model_choices(), value=m0, label="模型")
    c["hint"] = gr.Markdown()
    c["preset"] = gr.Radio(PRESET_CHOICES, value=defaults.get("preset", "draft"),
                           label="品質（草稿：步數少、解析度低，先挑種子用）")
    if with_count:
        c["count"] = gr.Radio(COUNT_CHOICES, value=int(defaults.get("count", 4)), label="一次產生幾個（不同種子）")
    c.update(quality_settings(defaults))
    with gr.Accordion("進階設定（選「自動」時不用）", open=False):
        c["steps"] = gr.Slider(4, 100, value=50, step=1, label="生成步數（越多越細、越慢）")
        c["guidance"] = gr.Slider(1.0, 15.0, value=7.0, step=0.5, label="貼近圖片的程度（guidance）")
        c["octree"] = gr.Radio([256, 384, 512], value=512, label="網格解析度（512 最細，但更慢、更吃記憶體）",
                               visible=False)
        c["tres"] = gr.Radio(TRELLIS_RES, value="1024_cascade", label="TRELLIS.2 解析度", visible=False)
        c["remesh"] = gr.Checkbox(value=True, label="TRELLIS.2 重建外殼（列印建議開；關掉可看原始網格）",
                                  visible=False)
        c["seed"] = gr.Number(value=42, precision=0, label="種子（同一張圖換種子會得到不同結果）")
        c["rnd"] = gr.Checkbox(value=bool(defaults.get("rnd", False)), label="每次隨機種子")
    outs = [c["steps"], c["guidance"], c["octree"], c["tres"], c["remesh"], c["hint"]]
    c["model"].change(on_model_change, [c["model"], c["preset"]], outs, show_progress="hidden")
    c["preset"].change(on_model_change, [c["model"], c["preset"]], outs, show_progress="hidden")
    return c


COUNT_CHOICES = [("1 個", 1), ("2 個", 2), ("4 個（挑最好的）", 4)]


def _history_n(entries, model, preset, n=20):
    k = 0
    for m in entries:
        if (m.get("model") == model and ((m.get("params") or {}).get("preset") or "fine") == preset
                and (m.get("metrics") or {}).get("total_s")):
            k += 1
            if k >= n:
                break
    return k


def plan_md(model, preset, count=1):
    """按鈕上面那一行：會做什麼、大概多久（依你之前的紀錄）。"""
    key, why = resolve_model(model)
    if model == AUTO:
        key, why = auto_first(key, why, preset or "draft")
    n = max(1, int(count or 1))
    preset = preset or "draft"
    s = "會做：%s%s %s" % ("自動＝" if model == AUTO else "", _label(key), PRESET_LABEL.get(preset, preset))
    if n > 1:
        s += " × %d" % n
    try:
        entries = store.list_entries(OUT_DIR)
    except Exception:   # noqa: BLE001
        entries = []
    t = store.typical_secs(entries, key, preset)
    if t:
        s += "（約 %s，依你之前 %d 次）" % (_dur_s(t * n), _history_n(entries, key, preset))
    else:
        s += "（第一次用，時間還不知道）"
    if preset == "draft":
        s += " → 挑一個 → 精細重做" if n > 1 else " → 喜歡再精細重做"
    else:
        s += " → 下載 STL"
    return s


def ui_values(ui):
    """prefs["ui"] → 單張分頁的元件值（load_prefs、恢復建議設定共用）。"""
    m0 = ui.get("model", AUTO)
    if m0 != AUTO and m0 not in AVAILABLE:
        m0 = AUTO
    mm = int(round(float(ui.get("size_mm") or 80)))
    sv, custom = _size_value(mm)
    return [m0, ui.get("preset", "draft"), int(ui.get("count", 4)), sv, gr.update(value=mm, visible=custom),
            ui_faces(ui), float(ui.get("flat", 0)), bool(ui.get("repair", True)),
            bool(ui.get("rnd", False)), plan_md(m0, ui.get("preset", "draft"), ui.get("count", 4)),
            on_model_change(m0, ui.get("preset", "draft"))[-1]]


def ui_faces(ui):
    """prefs["ui"] 的列印面數。舊的 "faces"（5 萬，多半不是自己選的）不用。"""
    try:
        return max(0, min(FACE_MAX, int(ui.get("print_faces", FACE_BUDGET["fine"]))))
    except (TypeError, ValueError):
        return FACE_BUDGET["fine"]


def other_values(pf):
    b = list(pf.get("build_mm") or [256, 256, 256]) + [256, 256, 256]
    return [float(pf.get("price_usd_hr") or 0), b[0], b[1], b[2], float(pf.get("price_twd_cm3") or 0),
            pf.get("polish") if pf.get("polish") in polish.LEVELS else polish.DEFAULT]


def load_prefs():
    """每次打開網頁：把上次的設定放回去（存在雲端 prefs.json，換網址也在）。"""
    pf = P()
    return ui_values(pf["ui"]) + other_values(pf)


def reset_prefs():
    ui = dict(prefs.DEFAULTS["ui"])
    prefs.save(PREFS_PATH, {"ui": ui}, log=log)
    gr.Info("已恢復建議設定：自動、草稿、一次 4 個、8 公分")
    return ui_values(ui)


def save_other(price, bx, by, bz, twd, smooth=None):
    vals = [float(x or 0) for x in (price, bx, by, bz, twd)]
    if min(vals[1:4]) <= 0:
        raise gr.Error("列印範圍三個數字都要大於 0")
    prefs.save(PREFS_PATH, {"price_usd_hr": vals[0], "build_mm": vals[1:4], "price_twd_cm3": vals[4],
                            "polish": smooth if smooth in polish.LEVELS else polish_level()}, log=log)
    gr.Info("設定已存（存在雲端，換網址也在）")
    return idle_view()[0]


def test_notify():
    if not NOTE.enabled:
        raise gr.Error("Telegram 沒設定：在電腦跑 start.ps1 -TelegramToken …（見使用手冊 docs/manual.md「Telegram 通知」）")
    ok = NOTE.send("測試：圖片轉 3D 的通知正常。%s" % (NOTE.base_url or ""), button=_button(), wait=True)
    if ok:
        gr.Info("已傳出，看一下 Telegram")
    else:
        raise gr.Error("傳不出去（看 app.log 的 Telegram 那幾行）")


# ───────────────────────── 自我檢查、紀錄包（網頁按鈕） ─────────────────────────

DOCTOR_TIMEOUT = 180


def _doctor_argv(args):
    """正式：bash doctor.sh …（跟 SSH 跑的一樣）。假模式：直接跑 doctor.py，用一份假的 RunPod 4090 資料（不碰這台機器）。"""
    if not FAKE:
        return ["bash", os.path.join(HERE, "doctor.sh")] + args, {"IMG3D_WS": WS}
    import json
    d = os.path.join(OUT_DIR, "_tmp", "doctor-demo")
    os.makedirs(os.path.join(d, "img-to-3d"), exist_ok=True)
    fx = os.path.join(d, "fixture.json")
    with open(fx, "w", encoding="utf-8") as fh:
        json.dump({"env": {"RUNPOD_POD_ID": "fakepod"}, "disk_gb": 150, "ram_gb": 62,
                   "which": {k: "/usr/bin/" + k for k in ("nvcc", "gcc", "g++", "git", "curl", "runpodctl")},
                   "run": {"nvidia-smi": [0, "0, NVIDIA GeForce RTX 4090, 24564, 8.9, 570.86\n"],
                           "nvcc": [0, "Cuda compilation tools, release 12.8, V12.8.93\n"],
                           "torch": [0, json.dumps({"version": "2.6.0+cu126", "cuda": "12.6", "available": True,
                                                    "python": "3.12.3", "arch": ["sm_80", "sm_86", "sm_90"]})],
                           "ldconfig": [0, "libOpenGL.so.0\n"]}}, fh)
    return [sys.executable, os.path.join(HERE, "doctor.py")] + args + ["--fake", fx, "--ws", d, "--app", LOG_DIR], {}


def run_doctor():
    """其他設定 →「自我檢查」：doctor quick（不到 1 分鐘，不佔顯卡），結果整段顯示（手機截圖最後一段就夠）。"""
    import subprocess
    argv, env = _doctor_argv(["quick"])
    t0 = time.time()
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=DOCTOR_TIMEOUT, env=dict(os.environ, **env),
                           cwd=HERE)
        out = (r.stdout or "") + (("\n" + r.stderr[-1500:]) if r.returncode and r.stderr else "")
    except subprocess.TimeoutExpired:
        out = "自我檢查超過 %d 秒沒有跑完（可能卡在網路）。用 SSH 跑 bash %s/doctor.sh 看是哪一項" % (DOCTOR_TIMEOUT, HERE)
    log("自我檢查（網頁）：%.0f 秒" % (time.time() - t0))
    return "```\n%s\n```" % (out.strip() or "（沒有輸出）").replace("```", "")


def make_bundle():
    """其他設定 →「下載紀錄包」：去掉權杖、金鑰、密碼的紀錄包（.tar.gz）。出錯的時候傳回來的就是這個。"""
    import subprocess
    out_dir = os.path.join(OUT_DIR, "_tmp")
    os.makedirs(out_dir, exist_ok=True)
    argv, env = _doctor_argv(["bundle", "--out", out_dir])
    r = subprocess.run(argv, capture_output=True, text=True, timeout=DOCTOR_TIMEOUT, env=dict(os.environ, **env),
                       cwd=HERE)
    m = re.search(r"紀錄包：(\S+\.tar\.gz)", r.stdout or "")
    if r.returncode or not m or not os.path.exists(m.group(1)):
        log("紀錄包失敗：%s %s" % (r.stdout[-500:], r.stderr[-1500:]))
        raise gr.Error("紀錄包做不出來（%s）。用 SSH 跑 bash %s/doctor.sh bundle" %
                       (((r.stderr or r.stdout).strip().splitlines() or ["?"])[-1][:120], HERE))
    log("紀錄包：%s" % m.group(1))
    gr.Info("紀錄包好了：下載後傳回來（權杖、金鑰、密碼都已經去掉）")
    return gr.update(value=m.group(1), visible=True)


def status_line():
    have = [MODEL_INFO[k]["label"] for k in MODEL_INFO if k in AVAILABLE]
    s = "單張可用：" + "、".join(have)
    if "trellis2" not in AVAILABLE and not any("TRELLIS" in n for n in ARCH_NOTES):
        s += "（TRELLIS.2 沒裝：要 Hugging Face 權杖，見說明）"
    if not T2I_OK:
        s += "；文字轉 3D 沒裝"
    s += "；二次精修（超細）%s" % ("可用" if REFINE_OK else "沒裝")
    ps = prep.status()
    s += "；去背 %s" % ("BiRefNet" if ps["birefnet"] else "RMBG-1.4（BiRefNet 沒裝）")
    if not ps["esrgan"]:
        s += "；小圖放大沒裝"
    libs = pp.available()
    miss = [k for k, v in libs.items() if not v and k != "igl"]
    if miss:
        s += "；修補少了 %s" % "、".join(miss)
    s += "；Telegram 通知：%s" % ("開" if NOTE.enabled else "沒設定")
    for n in ARCH_NOTES:
        s += "\n\n⚠️ " + n
    return s


def build_ui():
    pf = P()
    ui = pf["ui"]
    with gr.Blocks(title="圖片轉 3D", css=CSS, theme=gr.themes.Soft(), head=JOB_JS) as demo:
        with gr.Row(equal_height=False, elem_id="idle-bar"):
            idle_html = gr.HTML()
            idle_btn = gr.Button("延長 %d 分鐘" % round(IDLE_EXTEND_MIN), size="sm", scale=0, min_width=110,
                                 visible=False)
        gr.Markdown("# 圖片轉 3D\n" + status_line()
                    + ("\n\n⚠️ **假模式**：沒有載入模型，只會產生假形狀。" if FAKE else ""))
        timer = gr.Timer(IDLE_TICK)
        timer.tick(idle_view, None, [idle_html, idle_btn], concurrency_limit=None, show_progress="hidden")
        demo.load(idle_load, None, [idle_html, idle_btn], concurrency_limit=None, show_progress="hidden")
        idle_btn.click(idle_extend, None, [idle_html, idle_btn], concurrency_limit=None)
        # 背景工作：計時器、隱藏的 sig（變了才重畫那個分頁）、生成紀錄的按鈕用的文字框、切回來時按的鈕
        jt = gr.Timer(JOB_POLL_IDLE)
        hid = dict(elem_classes="img3d-hidden", container=False, show_label=False)
        sig = {k: gr.Textbox("", **hid) for k in ("single", "multi", "t2i", "t3d", "gal", "hist")}
        h_cmd = gr.Textbox("", elem_id="job-cmd", **hid)
        h_open = gr.Textbox("", elem_id="job-open", **hid)
        poke = gr.Button("poke", elem_id="job-poke", elem_classes="img3d-hidden")
        st, xb = {}, {}

        def status_row(tab):
            st[tab] = gr.HTML()
            xb[tab] = gr.Button("取消", size="sm", variant="stop", visible=False)

        with gr.Tabs() as tabs:
            # ── 單張圖片：照片 → 去背 → 尺寸 → 一顆大按鈕；其他都收在「設定」 ──
            with gr.Tab("單張圖片", id="single"):
                with gr.Row():
                    with gr.Column():
                        img = gr.Image(label="圖片（手機點這裡可以直接拍照）", type="filepath",
                                       sources=["upload", "clipboard"], height=280)
                        cut = gr.Image(label="去背結果（餵給模型的就是這張）", height=160, interactive=False)
                        advice = gr.Markdown()
                        size, longest = print_settings(ui)
                        plan = gr.Markdown(elem_classes="plan")
                        btn = gr.Button("生成 3D 模型", variant="primary", size="lg", elem_id="go")
                        status_row("single")
                        a_ok = auto_ok()
                        a_mode0 = (pf.get("auto") or {}).get("mode") or "standard"
                        auto_mode = gr.Radio([(autoopt.mode_label(k), k) for k in autoopt.MODES],
                                             value=a_mode0 if a_mode0 in autoopt.MODES else "standard",
                                             label="自動優化要花多少時間", visible=a_ok, elem_id="auto-mode")
                        auto_plan = gr.Markdown(elem_classes="plan", visible=a_ok)
                        auto_btn = gr.Button("自動優化（多試幾個 → 挑最好 → 越做越細）", size="lg", elem_id="auto-go",
                                             visible=a_ok)
                        gr.Markdown("自動優化要 Hunyuan3D-2.1（這台沒裝好）。", visible=not a_ok, elem_classes="plan")
                        with gr.Accordion("設定（模型、品質、一次幾個）", open=False):
                            s = model_controls(ui, with_count=True)
                            count = s["count"]
                            cmp_btn = gr.Button("三個模型都跑（比較）" if len(AVAILABLE) >= 3 else
                                                "%d 個模型都跑（比較）" % len(AVAILABLE),
                                                visible=len(AVAILABLE) >= 2, size="sm")
                            reset_btn = gr.Button("恢復建議設定", size="sm")
                        with gr.Accordion("去背不理想？", open=False):
                            keep = gr.Checkbox(value=False, label="只留最大塊（拍到旁邊的東西時）")
                            grow = gr.Slider(-10, 10, value=0, step=1,
                                             label="遮罩縮放（負 = 往內縮、去掉背景殘邊；正 = 往外擴、補回缺角）")
                            upscale = gr.Checkbox(value=True, label="主體太小時自動放大（Real-ESRGAN）")
                            thin = gr.Radio([("不要", 0), ("弱", 1), ("強（支架、桿子）", 2)], value=0,
                                            label="去掉細長的支架（伸得很遠的細東西；手指、頭髮不會被去掉）")
                    with gr.Column():
                        with gr.Column(visible=False, elem_id="auto-box") as auto_box:
                            auto_md = gr.Markdown(elem_id="auto-md")
                            auto_gal = gr.Gallery(label="候選（★ = 分數最高；點一個看大圖）", columns=2,
                                                  allow_preview=False, height="auto", object_fit="contain",
                                                  elem_id="auto-gal")
                            with gr.Row():
                                auto_stop = gr.Button("停止（做完這一個就停）", size="sm", variant="stop",
                                                      elem_id="auto-stop")
                                auto_use = gr.Button("改用這個候選", size="sm", visible=False, elem_id="auto-use")
                                auto_more = gr.Button("再多試 4 個", size="sm", visible=False, elem_id="auto-more")
                            auto_strip = gr.Image(label="越做越細的比較（左到右）", interactive=False, visible=False,
                                                  elem_id="auto-strip")
                            gr.Markdown(AUTO_ABOUT, elem_classes="plan")
                        b_gal = gr.Gallery(label="這一批（點一個預覽）", columns=2, allow_preview=False,
                                           height="auto", object_fit="contain", visible=False)
                        view, files, info = output_block()
                        with gr.Row():
                            b_keep = gr.Button("✓ 保留這個", size="sm", visible=False)
                            b_keep_refine = gr.Button("✓ 保留並用精細重做", variant="primary", size="sm",
                                                      visible=False)
                            refine_btn = gr.Button("用精細模式重做這個種子", size="sm", visible=False)
                        finer_btn = gr.Button("再細一級（同一個形狀）", size="sm", visible=False, elem_id="finer-btn")
                        ultra_btn = gr.Button("二次精修（超細）", size="sm", visible=False, elem_id="ultra-btn")
                        ultra_md = gr.Markdown(visible=False, elem_classes="plan", elem_id="ultra-md")
                        r7 = round7_block("")
                        r8 = round8_block("")
                        ultra_cmp = gr.Image(label="二次精修前後（左：原本，右：超細；放大頭部那一半）", interactive=False,
                                             visible=False, elem_id="ultra-cmp")
                        r6 = round6_block("")
                        detail_img = gr.Image(label="細節圖（用完整的網格算的，不是手機預覽）", interactive=False,
                                              visible=False, elem_id="detail-img")
                        cmp_pick = gr.Radio([], label="比較：看哪一個", visible=False)
                cmp_state = gr.State({})
                b_state = gr.State(None)
                cur_gid = gr.State(None)
                auto_run = gr.State(None)
                auto_sel = gr.State(None)
                with gr.Accordion("拍照小技巧", open=False):
                    gr.Markdown(TIPS_SINGLE + FOOT)
                prep_in = [img, keep, grow, upscale, thin]
                # 用 upload 不用 change：change 在檔案還在上傳時就會先觸發一次（前端跳「等待上傳」警告）。
                # 手機的「拍照」是作業系統的相機，拍完一樣是 upload。
                for ev in (img.upload, keep.change, grow.change, upscale.change, thin.change):
                    ev(prep_preview, prep_in, [cut, advice], concurrency_id="prep")
                img.clear(lambda: (None, ""), None, [cut, advice])
                for comp in (s["model"], s["preset"], count):
                    comp.change(plan_md, [s["model"], s["preset"], count], plan, show_progress="hidden")
                single_in = [img, s["model"], s["faces"], longest, s["steps"], s["guidance"], s["octree"],
                             s["tres"], s["remesh"], s["seed"], s["rnd"], s["preset"], count, s["repair"], s["flat"],
                             keep, grow, upscale, thin]
                single_out = [view, files, info, s["seed"], cut, advice, cmp_pick, cmp_state, b_gal, b_state,
                              cur_gid, b_keep, refine_btn, b_keep_refine]
                cmp_in = [img, s["faces"], longest, s["seed"], s["rnd"], s["repair"], s["flat"], keep, grow, upscale,
                          thin]
                cmp_pick.change(show_compare, [cmp_pick, cmp_state], view)
                b_gal.select(batch_select, [b_state], [view, files, info, cur_gid, b_keep, refine_btn, b_keep_refine])
                b_keep.click(batch_keep, [cur_gid, b_state], [b_gal, info, b_keep, b_keep_refine])
                refine_in = [cur_gid, longest, b_state]
                single_pref = [s["model"], s["preset"], count, size, longest, s["faces"], s["flat"], s["repair"],
                               s["rnd"], plan, s["hint"]]
                reset_btn.click(reset_prefs, None, single_pref)

            # ── 多張圖片 ──
            with gr.Tab("多張圖片", id="multi"):
                with gr.Row():
                    with gr.Column():
                        mv = {}
                        for row in (VIEWS[:2], VIEWS[2:]):
                            with gr.Row():
                                for tag, lbl in row:
                                    mv[tag] = gr.Image(label=lbl, type="filepath",
                                                       sources=["upload", "clipboard"], height=200)
                        m_cut = gr.Gallery(label="去背結果（有缺角就重拍那一張）", columns=4, height=150,
                                           allow_preview=False)
                        m_adv = gr.Markdown()
                        m_size, m_longest = print_settings(ui)
                        m_btn = gr.Button("用多張圖生成 3D 模型", variant="primary", size="lg", elem_id="m-go")
                        status_row("multi")
                        with gr.Accordion("設定", open=False):
                            m_preset = gr.Radio(PRESET_CHOICES, value="fine", label="品質")
                            mq = quality_settings(ui)
                            gr.Markdown("**去背不理想？**（四張一起套用）")
                            m_keep = gr.Checkbox(value=False, label="只留最大塊（拍到旁邊的東西時）")
                            m_grow = gr.Slider(-10, 10, value=0, step=1,
                                               label="遮罩縮放（負 = 往內縮、去掉背景殘邊；正 = 往外擴、補回缺角）")
                            m_up = gr.Checkbox(value=True, label="主體太小時自動放大（Real-ESRGAN）")
                            with gr.Accordion("進階設定", open=False):
                                m_steps = gr.Slider(10, 100, value=50, step=1, label="生成步數（越多越細、越慢）")
                                m_guidance = gr.Slider(1.0, 15.0, value=5.0, step=0.5,
                                                       label="貼近圖片的程度（guidance）")
                                m_octree = gr.Radio([256, 384, 512], value=384,
                                                    label="網格解析度（512 最細，但更慢、更吃記憶體）")
                                m_seed = gr.Number(value=42, precision=0, label="種子")
                                m_rnd = gr.Checkbox(value=False, label="每次隨機種子")
                    with gr.Column():
                        m_view, m_files, m_info = output_block()
                with gr.Accordion("多張圖片怎麼拍", open=False):
                    gr.Markdown(TIPS_MULTI + FOOT)
                m_prep_in = [mv["front"], mv["left"], mv["back"], mv["right"], m_keep, m_grow, m_up]
                for ev in [mv[t].upload for t, _ in VIEWS] + [mv[t].clear for t, _ in VIEWS] + \
                        [m_keep.change, m_grow.change, m_up.change]:
                    ev(prep_preview_multi, m_prep_in, [m_cut, m_adv], concurrency_id="prep")
                m_preset.change(lambda p: (gr.update(value=PRESETS["hy2mv"][p]["steps"]),
                                           gr.update(value=PRESETS["hy2mv"][p]["octree"])),
                                m_preset, [m_steps, m_octree])
                multi_in = [mv["front"], mv["left"], mv["back"], mv["right"], mq["faces"], m_longest,
                            m_steps, m_guidance, m_octree, m_seed, m_rnd, m_preset, mq["repair"], mq["flat"],
                            m_keep, m_grow, m_up]
                multi_out = [m_view, m_files, m_info, m_seed, m_cut, m_adv]

            # ── 文字轉 3D ──
            text_pref = []
            t2i_out = t3d_out = None
            with gr.Tab("文字轉 3D", id="text"):
                if not T2I_OK:
                    status_row("text")
                    gr.Markdown("**文字轉 3D 沒有安裝成功。**\n\n重跑一次 `start.ps1`，看安裝訊息哪裡出錯；"
                                "或到最下面「其他設定」按「自我檢查」「下載紀錄包」。其他分頁不受影響。")
                else:
                    t_text = gr.Textbox(label="描述（中文、英文都可以）", lines=2,
                                        placeholder="例如：一隻戴黃色安全帽、坐著的柴犬")
                    t_style = gr.Radio(list(STYLES), value="公仔／玩具", label="風格")
                    t_n = gr.Slider(1, 4, value=4, step=1, label="張數")
                    with gr.Accordion("圖片的進階設定", open=False):
                        t_seed = gr.Number(value=1, precision=0, label="種子（第 2 張起依序 +1）")
                        t_rnd = gr.Checkbox(value=True, label="每次隨機種子")
                        t_simp = gr.Checkbox(value=False, label="轉成簡體再送出（中文描述效果不好時試試）",
                                             visible=OPENCC is not None)
                    t_btn = gr.Button("① 產生圖片", variant="primary")
                    status_row("text")
                    t_md = gr.Markdown()
                    t_gal = gr.Gallery(label="候選圖片（點一張來用）", columns=2, allow_preview=False,
                                       height="auto", object_fit="contain")
                    with gr.Row():
                        t_big = gr.Image(label="選中的圖", height=200, interactive=False)
                        t_cut = gr.Image(label="去背結果", height=200, interactive=False)
                    t_adv = gr.Markdown()
                    t_state = gr.State(None)
                    t_sel = gr.State(None)
                    with gr.Accordion("3D 設定（模型、品質）", open=False):
                        tc = model_controls(ui)
                    t_size, t_longest = print_settings(ui)
                    t_go = gr.Button("② 用這張圖生成 3D", variant="primary", size="lg", elem_id="t-go")
                    t_view, t_files, t_info = output_block()
                    with gr.Accordion("怎麼寫描述", open=False):
                        gr.Markdown(TIPS_TEXT + FOOT)
                    t2i_in = [t_text, t_style, t_n, t_seed, t_rnd, t_simp, t_sel]
                    t2i_out = [t_gal, t_state, t_sel, t_seed, t_md, t_big, t_cut, t_adv]
                    t_gal.select(t2i_select, [t_state], [t_big, t_cut, t_sel, t_adv])
                    t3d_in = [t_state, t_sel, tc["model"], tc["faces"], t_longest, tc["steps"],
                              tc["guidance"], tc["octree"], tc["tres"], tc["remesh"], tc["seed"], tc["rnd"],
                              tc["preset"], tc["repair"], tc["flat"]]
                    t3d_out = [t_view, t_files, t_info, tc["seed"]]
                    text_pref = [tc["model"], tc["preset"], t_size, t_longest, tc["faces"], tc["flat"],
                                 tc["repair"], tc["rnd"], tc["hint"]]

            # ── 作品庫 ──
            with gr.Tab("作品庫", id="gallery") as g_tab:
                status_row("gallery")
                # 生成紀錄放在作品庫最上面（手機上第五個分頁放不下）
                with gr.Accordion("生成紀錄（每次生成的結果）", open=False, elem_id="h-acc") as h_acc:
                    gr.Markdown("**生成是在伺服器上跑的**：手機切到別的 App、關掉螢幕、關掉網頁都會繼續做，回來就看得到。"
                                "新的在上面；點縮圖看那一件作品。", elem_classes="plan")
                    h_refresh = gr.Button("重新整理", size="sm")
                    h_html = gr.HTML()
                g_head = gr.Markdown()
                with gr.Row():
                    g_model = gr.Dropdown(GALLERY_FILTERS, value="all", label="模型", scale=2, min_width=140)
                    g_fav = gr.Checkbox(value=False, label="只看收藏", scale=1, min_width=100)
                with gr.Row():
                    g_refresh = gr.Button("重新整理", size="sm", min_width=90)
                    g_cand = gr.Button("刪除未選的候選", size="sm", variant="stop", visible=False, min_width=120)
                with gr.Row(visible=False) as g_cand_confirm:
                    g_cand_yes = gr.Button("確定刪除所有候選（不能復原；收藏的不會刪）", variant="stop", size="sm")
                    g_cand_no = gr.Button("取消", size="sm")
                g_gal = gr.Gallery(columns=3, allow_preview=False, height="auto", object_fit="cover", elem_id="g-gal",
                                   show_label=False, show_download_button=False, show_share_button=False)
                g_more = gr.Button("載入更多", visible=False, size="sm")
                g_ids = gr.State([])
                g_limit = gr.State(GALLERY_PAGE)
                g_sel = gr.State(None)       # 詳細區顯示的作品 id
                g_selidx = gr.State(None)    # 它在清單裡的位置（= 前端反白的那格）
                with gr.Column(visible=False, elem_id="g-detail") as g_detail:
                    g_view = gr.Model3D(label="預覽（可旋轉）", height=340, clear_color=[0.92, 0.92, 0.92, 1.0])
                    g_md = gr.Markdown()
                    g_files = gr.File(label="下載", file_count="multiple")
                    g_rate = gr.Radio([("1", 1), ("2", 2), ("3", 3), ("4", 4), ("5", 5)], label="評分（幾顆星）")
                    with gr.Row():
                        g_keep = gr.Button("✓ 保留（不是候選）", size="sm", variant="primary", visible=False)
                        g_refine = gr.Button("用精細模式重做這個種子", size="sm", visible=False)
                        g_finer = gr.Button("再細一級（同一個形狀）", size="sm", visible=False, elem_id="g-finer")
                        g_ultra = gr.Button("二次精修（超細）", size="sm", visible=False, elem_id="g-ultra")
                    g_ultra_md = gr.Markdown(visible=False, elem_classes="plan", elem_id="g-ultra-md")
                    g_r7 = round7_block("g-")
                    g_r8 = round8_block("g-")
                    g_ultra_cmp = gr.Image(label="二次精修前後（左：原本，右：超細；放大頭部那一半）", interactive=False,
                                           visible=False, elem_id="g-ultra-cmp")
                    g_r6 = round6_block("g-")
                    g_detail_img = gr.Image(label="細節圖（用完整的網格算的，不是手機預覽）", interactive=False,
                                            visible=False)
                    with gr.Row():
                        g_favbtn = gr.Button("★ 收藏", size="sm")
                        g_del = gr.Button("刪除", variant="stop", size="sm")
                    with gr.Row(visible=False) as g_confirm:
                        g_del_yes = gr.Button("確定刪除（不能復原）", variant="stop", size="sm")
                        g_del_no = gr.Button("取消", size="sm")
                    g_mm = gr.Slider(10, 300, value=80, step=1,
                                     label="列印尺寸：最長邊（mm）——下面的重出 STL、切成兩半、列印分析都用這個")
                    with gr.Accordion("換尺寸／取名字", open=False):
                        g_restl = gr.Button("重新產生這個尺寸的 STL", size="sm")
                        g_title = gr.Textbox(label="名字（顯示在縮圖下面）", max_lines=1)
                        g_title_btn = gr.Button("存名字", size="sm")
                    with gr.Accordion("切成兩半（太大印不下時）", open=False) as g_cut_acc:
                        g_cut_axis = gr.Radio(CUT_AXES, value="z", label="怎麼切")
                        g_cut_pos = gr.Slider(20, 80, value=50, step=1, label="切的位置（%，從底部／一側算起）")
                        g_cut_img = gr.Image(label="紅線 = 切的位置", height=256, interactive=False)
                        g_cut_pins = gr.Checkbox(value=True, label="加定位孔（附兩根定位銷）")
                        g_cut_btn = gr.Button("切開", size="sm", variant="primary")
                    g_an_btn = gr.Button("列印分析（挖空能省多少、哪裡太薄）", size="sm")
                    g_an_md = gr.Markdown()
                    g_an_img = gr.Image(label="紅點 = 太薄的地方", height=300, interactive=False, visible=False)
                    g_zip = gr.Button("全部打包下載（.zip：原圖、去背、GLB、STL）", size="sm")
                    g_zip_file = gr.File(label="打包好了，點檔名下載", visible=False)
                gr.Markdown(gallery_foot(), elem_classes="gfoot")

                lst_in = [g_model, g_fav, g_limit, g_selidx]
                det = [g_sel, g_detail, g_view, g_md, g_files, g_favbtn, g_confirm, g_title, g_rate, g_keep, g_refine,
                       g_cut_img, g_an_md, g_an_img]
                lst_out = [g_gal, g_ids, g_head, g_more, g_cand] + det + [g_selidx]
                g_tab.select(gallery_refresh, lst_in, lst_out)
                g_refresh.click(gallery_refresh, lst_in, lst_out)
                g_model.change(gallery_refresh, lst_in, lst_out)
                g_fav.change(gallery_refresh, lst_in, lst_out)
                g_more.click(gallery_more, lst_in[:3], [g_gal, g_ids, g_head, g_more, g_limit])
                g_seen = gr.State(None)      # 作品庫已經顯示過哪個背景工作的結果
                g_gal.select(gallery_select, [g_ids], det + [g_selidx]).then(
                    gallery_mm, [g_sel], g_mm, show_progress="hidden").then(
                    lambda: gr.update(value=None, visible=False), None, g_zip_file, show_progress="hidden")
                g_favbtn.click(gallery_fav, [g_sel] + lst_in, lst_out)
                g_keep.click(gallery_keep, [g_sel] + lst_in, lst_out)
                g_rate.input(gallery_rate, [g_sel, g_rate], g_md)
                g_title_btn.click(gallery_title, [g_sel, g_title] + lst_in, lst_out)
                g_restl.click(gallery_restl, [g_sel, g_mm], [g_files, g_md])
                g_del.click(lambda: gr.update(visible=True), None, g_confirm)
                g_del_no.click(lambda: gr.update(visible=False), None, g_confirm)
                g_del_yes.click(gallery_delete, [g_sel] + lst_in, lst_out)
                g_cand.click(lambda: gr.update(visible=True), None, g_cand_confirm)
                g_cand_no.click(lambda: gr.update(visible=False), None, g_cand_confirm)
                g_cand_yes.click(gallery_delete_candidates, lst_in, lst_out + [g_cand_confirm])
                cut_in = [g_sel, g_mm, g_cut_axis, g_cut_pos]
                g_cut_acc.expand(gallery_cut_preview, cut_in, g_cut_img, concurrency_id="cpu")
                g_cut_pos.release(gallery_cut_preview, cut_in, g_cut_img, concurrency_id="cpu")
                g_cut_axis.change(gallery_cut_preview, cut_in, g_cut_img, concurrency_id="cpu")
                g_cut_btn.click(gallery_split, [g_sel, g_mm, g_cut_axis, g_cut_pos, g_cut_pins], [g_files, g_md],
                                concurrency_id="cpu")
                g_zip.click(gallery_zip, [g_sel], g_zip_file, concurrency_id="cpu")


        # ── 背景工作的接線 ──
        tick_out = [jt, sig["single"], sig["multi"], sig["t2i"], sig["t3d"], sig["gal"], sig["hist"],
                    st["single"], st["multi"], st["text"], st["gallery"],
                    xb["single"], xb["multi"], xb["text"], xb["gallery"], h_acc]
        quiet = dict(show_progress="hidden", concurrency_limit=None)
        jt.tick(jobs_tick, None, tick_out, **quiet)
        demo.load(jobs_tick, None, tick_out, **quiet)
        poke.click(jobs_tick, None, tick_out, **quiet)
        sub = dict(concurrency_id="submit", concurrency_limit=1)
        btn.click(submit_single, single_in, tick_out, **sub)
        cmp_btn.click(submit_compare, cmp_in, tick_out, **sub)
        b_keep_refine.click(batch_keep, [cur_gid, b_state], [b_gal, info, b_keep, b_keep_refine]).then(
            submit_refine, refine_in, tick_out, **sub)
        refine_btn.click(submit_refine, refine_in, tick_out, **sub)
        m_btn.click(submit_multi, multi_in, tick_out, **sub)
        g_refine.click(submit_grefine, [g_sel, g_mm], tick_out, **sub)
        g_finer.click(submit_gredecode, [g_sel, g_mm], tick_out, **sub)
        finer_btn.click(submit_redecode, refine_in, tick_out, **sub)
        ultra_btn.click(submit_ultra, refine_in + [r6["flat_cb"], r6["flat_tap"], r6["flat_pct"]] + round7_submit(r7),
                        tick_out, **sub)
        g_ultra.click(submit_gultra, [g_sel, g_mm, g_r6["flat_cb"], g_r6["flat_tap"], g_r6["flat_pct"]]
                      + round7_submit(g_r7), tick_out, **sub)
        extras_out = [detail_img, finer_btn, ultra_btn, ultra_md, ultra_cmp] + round6_outputs(r6) + round7_outputs(r7) \
            + round8_outputs(r8)
        cur_gid.change(entry_extras, cur_gid, extras_out, **quiet)
        g_sel.change(entry_extras, g_sel, [g_detail_img, g_finer, g_ultra, g_ultra_md, g_ultra_cmp] + round6_outputs(g_r6)
                     + round7_outputs(g_r7) + round8_outputs(g_r8), **quiet)
        round6_wire(r6, cur_gid, longest, tick_out, sub, ctx=b_state)
        round6_wire(g_r6, g_sel, g_mm, tick_out, sub)
        round7_wire(r7, cur_gid, longest, tick_out, sub, ctx=b_state)
        round7_wire(g_r7, g_sel, g_mm, tick_out, sub)
        round8_wire(r8, cur_gid, longest, tick_out, sub, ctx=b_state)
        round8_wire(g_r8, g_sel, g_mm, tick_out, sub)
        g_an_btn.click(submit_analyse, [g_sel, g_mm], tick_out, **sub)
        # 精修的把關沒過時目前的作品不變（cur_gid 沒變）：畫完再更新一次比較圖
        sig["single"].change(render_single, [sig["single"], img], single_out + [img], **quiet).then(
            entry_extras, cur_gid, extras_out, **quiet)
        auto_out = [auto_box, auto_md, auto_gal, auto_stop, auto_use, auto_more, auto_strip, auto_run]
        sig["single"].change(render_single_extra, sig["single"], auto_out, **quiet)
        demo.load(render_single_extra, None, auto_out, **quiet)
        auto_in = [img, auto_mode, longest, s["faces"], s["repair"], s["flat"], keep, grow, upscale, thin, s["seed"],
                   s["rnd"]]
        auto_btn.click(submit_auto, auto_in, tick_out, **sub)
        auto_stop.click(functools.partial(cancel_tab, "single"), None, tick_out, concurrency_limit=None).then(
            lambda: gr.update(value="正在停…"), None, auto_stop, **quiet)
        auto_gal.select(auto_select, [auto_run], [view, info, auto_sel, auto_use])
        auto_use.click(submit_auto_promote, [auto_run, auto_sel], tick_out, **sub)
        auto_more.click(submit_auto_extend, [auto_run], tick_out, **sub)
        auto_mode.change(auto_plan_md, auto_mode, auto_plan, **quiet)
        demo.load(auto_plan_md, auto_mode, auto_plan, **quiet)
        sig["multi"].change(render_multi, sig["multi"], multi_out, **quiet)
        if t2i_out:
            t_btn.click(submit_t2i, t2i_in, tick_out, **sub)
            t_go.click(submit_t2i3d, t3d_in, tick_out, **sub)
            sig["t2i"].change(render_t2i, sig["t2i"], t2i_out, **quiet)
            sig["t3d"].change(render_t3d, sig["t3d"], t3d_out, **quiet)
        sig["gal"].change(render_gallery, [sig["gal"]] + lst_in + [g_seen], lst_out + [g_seen], **quiet)
        for tab in ("single", "multi", "text", "gallery"):
            xb[tab].click(functools.partial(cancel_tab, tab), None, tick_out, concurrency_limit=None)
        sig["hist"].change(history_html, sig["hist"], h_html, **quiet)
        h_acc.expand(history_html, None, h_html, **quiet)
        h_refresh.click(lambda: history_html(), None, h_html)
        h_cmd.change(history_cmd, h_cmd, h_html, concurrency_limit=None).then(jobs_tick, None, tick_out, **quiet)
        h_open.change(history_open, [h_open, g_model, g_fav, g_limit], [tabs, g_model, g_fav, g_limit] + lst_out + [g_mm])

        # ── 其他設定（整頁最下面） ──
        with gr.Accordion("其他設定（表面磨順、花費、印表機大小、Telegram 測試、自我檢查）", open=False):
            o_price = gr.Number(value=0, label="這台每小時多少美元（RunPod 網站上看；0 = 不顯示花費）", precision=2)
            gr.Markdown("印表機（或代印）最大列印範圍，mm：")
            with gr.Row():
                o_bx = gr.Number(value=256, label="寬", precision=0, min_width=60)
                o_by = gr.Number(value=256, label="深", precision=0, min_width=60)
                o_bz = gr.Number(value=256, label="高", precision=0, min_width=60)
            o_twd = gr.Number(value=0, label="代印每 cm³ 幾元（列印分析估價用；0 = 不顯示）", precision=1)
            o_smooth = gr.Radio([(polish.LEVEL_ZH[k], k) for k in polish.LEVELS], value=polish.DEFAULT, elem_id="o-smooth",
                                label="表面磨順（之後新生成的都會套用；「一般」遇到毛會自動保留）")
            with gr.Row():
                o_save = gr.Button("存設定", size="sm", variant="primary")
                o_test = gr.Button("傳一則測試通知", size="sm")
            gr.Markdown("**有東西怪怪的？** 先按「自我檢查」看哪一項打 ✘；要回報時按「下載紀錄包」，把檔案傳回來"
                        "（權杖、金鑰、密碼會自動去掉）。")
            with gr.Row():
                o_doc = gr.Button("自我檢查（約 1 分鐘）", size="sm", elem_id="doctor-btn")
                o_bundle = gr.Button("下載紀錄包", size="sm", elem_id="bundle-btn")
            o_doc_md = gr.Markdown(elem_id="doctor-out")
            o_bundle_file = gr.File(label="紀錄包", visible=False, elem_id="bundle-file")
        other = [o_price, o_bx, o_by, o_bz, o_twd, o_smooth]
        o_save.click(save_other, other, idle_html)
        o_test.click(test_notify, None, None)
        o_doc.click(run_doctor, None, o_doc_md, concurrency_id="cpu")
        o_bundle.click(make_bundle, None, o_bundle_file, concurrency_id="cpu")

        demo.load(load_prefs, None, single_pref + other, show_progress="hidden")
        if text_pref:
            demo.load(lambda: text_values(P()["ui"]), None, text_pref, show_progress="hidden")
        demo.load(lambda: multi_values(P()["ui"]), None, [m_size, m_longest, mq["faces"], mq["flat"], mq["repair"]],
                  show_progress="hidden")
        wrap_activity(demo, skip={idle_view, jobs_tick, render_single, render_multi, render_t2i, render_t3d,
                                   render_gallery, history_html, entry_extras, render_single_extra, auto_plan_md})
    return demo


def text_values(ui):
    v = ui_values(ui)
    return [v[0], v[1], v[3], v[4], v[5], v[6], v[7], v[8], v[10]]


def multi_values(ui):
    v = ui_values(ui)
    return [v[3], v[4], v[5], v[6], v[7]]


def entry_extras(gid):
    """目前這件作品的細節圖、「再細一級」鈕、「二次精修（超細）」鈕＋說明、精修前後比較圖
    （單張分頁、作品庫共用；目前的作品一換就更新）。
    第六輪接在後面（round6_outputs 的順序）：臉部修平那一格、正面圖、提示、點的位置、修平結果、修平前後、
    換個種子再精修鈕＋說明、抹平彩繪的勾選、抹平那一區。
    第七輪再接在後面：face_extras（round7_outputs 的順序）；第八輪：head_extras（round8_outputs 的順序）。"""
    d, meta, _ = _detail(gid) if gid else (None, None, None)
    off_img = gr.update(value=None, visible=False)
    off_md = gr.update(value="", visible=False)
    if not meta:
        return (off_img, _hide(), _hide(), off_md, off_img,
                gr.update(visible=False, open=False), gr.update(value=None), "", None, off_md, off_img,
                _hide(), off_md, gr.update(value=False, visible=False), _hide()) + face_extras(None, None) + head_extras(None, None) + engrave_extras(None, None) + tiles_extras(None, None)
    det = meta["files"].get("detail")
    p = os.path.join(d, det) if det else None
    img = gr.update(value=p, visible=True) if p and os.path.exists(p) else gr.update(value=None, visible=False)
    can_u = REFINE_OK and can_ultra(meta, d)[0]
    plan = ultra_plan_md(meta)
    cmp_path = ultra_compare(meta, d)
    # 第六輪：臉部修平（正面圖打開那一格才畫）、換個種子再精修、抹平彩繪
    can_ff = can_facefix(meta, d)[0]
    front = os.path.join(d, "facefix-front.jpg")
    ff_res = facefix_status_md(meta)
    ff_cmp = facefix_compare(meta, d)
    rr = reroll_plan_md(meta)
    return (img, gr.update(visible=can_redecode(meta, d)), gr.update(visible=can_u),
            gr.update(value=plan, visible=bool(plan)),
            gr.update(value=cmp_path, visible=True) if cmp_path else gr.update(value=None, visible=False),
            gr.update(visible=can_ff, open=False), gr.update(value=front if os.path.exists(front) else None),
            "點一下臉的中間。", None,
            gr.update(value=ff_res, visible=bool(ff_res)),
            gr.update(value=ff_cmp, visible=True) if ff_cmp else off_img,
            gr.update(visible=bool(rr)), gr.update(value=rr, visible=bool(rr)),
            gr.update(value=False, visible=bool(FLATTEN_PAINT_ON and can_u)), _hide()) + face_extras(meta, d) + head_extras(meta, d) + engrave_extras(meta, d) + tiles_extras(meta, d)


def engrave_extras(meta, d):
    """entry_extras 最後三個（第十輪）：刻圖案那一格、前後比較的標題、前後比較圖。"""
    f = ((meta or {}).get("files") or {}).get("engrave_compare")
    p = os.path.join(d, f) if f else None
    on = bool(p and os.path.exists(p))
    return (gr.update(visible=bool(meta and can_engrave(meta, d)[0]), open=False),
            gr.update(value="**刻圖案前後**（左：刻之前，右：刻之後）" if on else "", visible=on),
            gr.update(value=p if on else None, visible=on))


def head_extras(meta, d):
    """entry_extras 的第八輪部分：那一格、照片、框、裁出來的頭、提示、換頭前後、並排的標題、並排、改用哪一個、頭髮精修、鈕、說明、換頭前後的標題。"""
    off_img, off_md = gr.update(value=None, visible=False), gr.update(value="", visible=False)
    top = (gr.update(visible=bool(meta and can_head(meta, d)[0]), open=False), gr.update(value=None), None, off_img, "")
    if not meta or not meta.get("head"):
        return top + (off_img, off_md, off_img, gr.update(choices=[], value=None, visible=False),
                      gr.update(value=False, visible=False), _hide(), off_md, off_md)

    def pic(key):
        f = meta["files"].get(key)
        p = os.path.join(d, f) if f else None
        return gr.update(value=p, visible=True) if p and os.path.exists(p) else off_img
    choices, _run = head_choices(meta)
    on, strip = bool(choices), pic("head_cands")
    if on:
        _c, j, f, _k = head_typical()
        md = "接回去約 %d 分鐘，不用顯卡%s。這一件會留著。" % (_min(j), "；勾「頭髮精修」多約 %d 分鐘%s" % (_min(f), _cost_md(f)) if REFINE_OK else "")
    else:
        md = "頭的候選已經清掉了（只留 %d 天）。" % FACE_KEEP_DAYS
    cmp_ = pic("head_compare")
    return top + (cmp_, gr.update(value=HEAD_STRIP_MD, visible=True) if strip.get("value") else off_md, strip,
                  gr.update(choices=choices, value=meta["head"]["index"] if on else None, visible=on),
                  gr.update(value=False, visible=on and REFINE_OK), gr.update(visible=on), gr.update(value=md, visible=True),
                  gr.update(value="**換頭前後**（左：原本，右：現在）", visible=True) if cmp_.get("value") else off_md)


def face_extras(meta, d):
    """entry_extras 的第七輪部分：勾選（自動找到臉才預先勾）、那一區、照片、框、大小、提示、計畫、候選並排、改用哪一個、鈕、說明、
    並排圖的標題。"""
    off_img, off_md = gr.update(value=None, visible=False), gr.update(value="", visible=False)
    can = bool(meta and REFINE_OK and can_ultra(meta, d)[0])
    face = face_of(meta, d) if can else None
    if can and (face or {}).get("by") == "auto":
        opened = face_open(meta["id"], True)
        top = (gr.update(value=True, visible=True),) + opened
    else:
        top = (gr.update(value=False, visible=can), _hide(), gr.update(value=None), None, gr.update(), "", "")
    choices, run, holder = face_choices(meta)
    if holder is None:
        return top + (off_img, gr.update(choices=[], value=None, visible=False), _hide(), off_md, off_md)
    p, on = face_strip_path(holder), bool(choices) and REFINE_OK
    first = next((i for _l, i in choices if _face_ok(run["cands"][i])), choices[0][1] if choices else None)
    return top + (gr.update(value=p, visible=True) if p else off_img,
                  gr.update(choices=choices, value=first, visible=on),
                  gr.update(visible=on), gr.update(value=pick_plan_md(choices, run), visible=True),
                  gr.update(value=FACE_STRIP_MD, visible=True) if p else off_md)

def ultra_compare(meta, d=None):
    """精修前後的比較圖：這筆就是超細的 → 它自己的；這筆精修過 → 最近那次的。沒有 → None。"""
    d = d or store.entry_dir(OUT_DIR, meta["id"])
    f = meta["files"].get("compare")
    if f and d and os.path.exists(os.path.join(d, f)):
        return os.path.join(d, f)
    last = (meta.get("ultra_last") or {}).get("gid")
    if last:
        dd, mm, _ = _detail(last)
        if mm and mm["files"].get("compare") and os.path.exists(os.path.join(dd, mm["files"]["compare"])):
            return os.path.join(dd, mm["files"]["compare"])
    return None


def gallery_mm(gid):
    """點一件作品：尺寸滑桿換成它當初的列印尺寸。"""
    d, meta, _ = _detail(gid) if gid else (None, None, None)
    if not meta:
        return gr.update()
    return gr.update(value=int((meta.get("print_opts") or {}).get("longest_mm") or 80))


def boot_message(user, pw):
    """開機通知：網址、帳號、密碼（prefs telegram.include_password）、fetch.ps1 指令、閒置幾分鐘、有哪些模型。"""
    tg = P()["telegram"]
    info = plat()
    rp = info["kind"] == "runpod"
    ip, sshp = info.get("public_ip"), info.get("ssh_port")
    lines = ["🟢 圖片轉 3D 已開機"]
    fallback = "RunPod 網站 → 這台 Pod → Connect → HTTP %d" % PORT if rp else "這台主機的埠 %d" % PORT
    lines.append("網址：%s" % (NOTE.base_url or fallback))
    lines.append("帳號：%s" % user)
    if pw and tg.get("include_password", True):
        lines.append("密碼：%s" % pw)
    if rp and ip and sshp:
        lines.append('下載作品庫：.\\fetch.ps1 -Ssh "root@%s -p %s"' % (ip, sshp))
    if GUARD is not None and GUARD.state == "armed":
        lines.append("閒置 %s沒有操作會自動停機（Stop）" % _dur(GUARD.idle / 60))
    elif GUARD is not None and GUARD.state == "unavailable":
        lines.append("⚠️ 這台不能自動停機，用完記得自己 Stop")
    lines.append("模型：%s%s" % ("、".join(MODEL_INFO[k]["label"] for k in MODEL_INFO if k in AVAILABLE),
                                "、文字轉 3D" if T2I_OK else ""))
    for n in ARCH_NOTES:
        lines.append("⚠️ " + n)
    return "\n".join(lines)


def main():
    global FAKE, OPENCC, GPU, PORT, HOST
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true", help="不載模型，只測介面")
    ap.add_argument("--fake-seed-gallery", type=int, default=0, metavar="N", help="假模式：先放 N 筆假作品")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default=None, help="預設：RunPod 0.0.0.0；一般主機 127.0.0.1（或 IMG3D_HOST）")
    ap.add_argument("--selftest", choices=["load", "gen"], default=None,
                    help="不開網頁：用網頁同一套程式把每個模型載入（load）或生成（gen）一次，結果寫進 selftest.json")
    ap.add_argument("--selftest-models", default=None, metavar="a,b",
                    help="只測這些：triposg,hunyuan21,hy2mv,trellis2,t2i,refine（gen 用）")
    ap.add_argument("--refine", default=None, metavar="作品編號",
                    help="不開網頁：把作品庫的這一筆做二次精修（超細），印出新的一筆和把關的結論（網頁要先停掉，顯卡才空）")
    ap.add_argument("--tiles", default=None, metavar="作品編號", help="跟 --refine 一樣，但是做分格精修")
    args = ap.parse_args()
    FAKE = args.fake
    PORT = args.port
    info = plat()
    if args.host is None:
        args.host = platform_info.default_host(info)
    HOST = args.host
    log("平台：%s（%s）；網頁聽 %s:%d" % ({"runpod": "RunPod", "generic": "一般 Linux 主機"}[info["kind"]],
                                       info["why"], HOST, PORT))
    user = os.environ.get("IMG3D_USER", "duck")
    pw = os.environ.get("IMG3D_PASSWORD", "")
    # 網址是公開的：正式模式一定要有密碼（假模式為了測試照舊；IMG3D_REQUIRE_PASSWORD=1 可以在假模式測這個檢查）
    need_pw = (not FAKE) or os.environ.get("IMG3D_REQUIRE_PASSWORD") == "1"
    # --selftest 和 --refine 不開網頁，不需要密碼（2026-11-30 實機：--refine 被這個檢查擋在門口）
    if need_pw and not pw and args.host not in ("127.0.0.1", "localhost") and not args.selftest and not (args.refine or args.tiles):
        log("沒有設密碼（IMG3D_PASSWORD），不啟動：網址是公開的。用 start.sh 啟動會自動產生密碼")
        sys.exit(2)

    GPU = gpu_info()
    detect_models()
    pf = P()
    prep.configure(fake=FAKE, weights=WEIGHTS_DIR, triposg=TRIPOSG_DIR, log=log, checks=pf.get("checks"))
    log("顯卡：%s（%s GB，compute capability %s）" % (GPU.get("name") or "?", GPU.get("total_gb") or "?",
                                                 GPU.get("cap") or "?"))
    log("單張模型：%s；文字轉 3D：%s" % (", ".join(AVAILABLE), "有" if T2I_OK else "沒有"))
    for n in ARCH_NOTES:
        log("⚠️ " + n)
    log("去背／放大：%s；修補套件：%s" % (prep.status(), pp.available()))
    try:
        from opencc import OpenCC
        OPENCC = OpenCC("t2s")
    except Exception:   # noqa: BLE001 — 沒裝就不提供「轉簡體」選項
        OPENCC = None
    os.makedirs(OUT_DIR, exist_ok=True)
    store.migrate_flat(OUT_DIR, log=log)
    store.clean_t2i(OUT_DIR, log=log)
    store.clean_tmp(OUT_DIR)
    try:
        autoopt.cleanup(OUT_DIR, days=float((pf.get("auto") or {}).get("keep_days") or autoopt.KEEP_DAYS), log=log)
    except Exception as e:   # noqa: BLE001
        log("自動優化清理失敗：%r" % e)
    try:
        face_cleanup(OUT_DIR, FACE_KEEP_DAYS, log=log)
        face_cleanup(OUT_DIR, FACE_KEEP_DAYS, log=log, folder=HEAD_DIR, ends=(".glb", ".ply", ".tmp"))
    except Exception as e:   # noqa: BLE001
        log("臉的候選清理失敗：%r" % e)
    setup_arbiter()
    if args.selftest:
        # 自我測試：到 setup_arbiter 為止都跟網頁一模一樣；不開網頁、不發通知、不自動停機
        import selftest
        only = [x.strip() for x in (args.selftest_models or "").split(",") if x.strip()]
        rc = selftest.run(sys.modules[__name__], args.selftest, only)
        ARB.shutdown()
        sys.exit(rc)
    if args.refine:
        sys.exit(refine_cli(args.refine))
    if args.tiles:
        sys.exit(refine_cli(args.tiles, tiles_make))
    setup_notifier()
    setup_jobs()
    setup_guard()
    if FAKE and args.fake_seed_gallery:
        seed_fake_gallery(args.fake_seed_gallery)

    demo = build_ui()
    demo.queue(default_concurrency_limit=1, max_size=20)
    log("網頁介面啟動")
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        auth=(user, pw) if pw else None,
        allowed_paths=[OUT_DIR],
        show_api=False,
        prevent_thread_lock=True,
    )
    if NOTE.enabled:     # 網頁真的起來了才傳網址
        NOTE.send(boot_message(user, pw), button=_button())
    demo.block_thread()


if __name__ == "__main__":
    main()
