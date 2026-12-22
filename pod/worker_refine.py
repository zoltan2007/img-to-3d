# -*- coding: utf-8 -*-
"""二次精修（「超細」）背景工作程序：UltraShape 1.0（北大 PKU-YuanGroup；Tencent Hunyuan 3D 2.1 Community License）。

做的事：拿一個已經做好的網格（粗的形狀）＋同一張去背圖，**再跑一次擴散**，在那個形狀附近重新長出細節
（臉、頭髮、毛、鞋帶）。不是模型學會了什麼，是另一個專門補細節的模型、用比較大的圖（1022 px）再看一次照片。

跑在第二套環境 /workspace/img3d-venv2（跟 TRELLIS.2 同一套），由 app.py 開啟，用 workerlib 的 JSON lines 通訊。

  python worker_refine.py          正式模式（要 NVIDIA 顯卡；預設設定要整張 24 GB）
  python worker_refine.py --fake   假模式：不載模型，把輸入網格加上看得出來的細紋（只用來測介面、通訊、後處理）
     IMG3D_FAKE_REFINE_OOM=1   → 預設設定（num_latents > 16384）回報顯示記憶體不足，省記憶體的設定可以
     IMG3D_FAKE_REFINE_OOM=2   → 怎樣都顯示記憶體不足
     IMG3D_FAKE_REFINE_DRIFT=1 → 輸出比輸入寬 25 %（輪廓跑掉：把關要擋下來）
     IMG3D_FAKE_REFINE_CRASH=1 → 執行到一半直接結束（跟 TRELLIS.2 的 IMG3D_FAKE_CRASH 分開）

上游的用法照 scripts/infer_dit_refine.py（固定版本見 setup.sh 的 ULTRASHAPE_COMMIT），差別：
  - 不用 enable_model_cpu_offload（--low_vram）：固定的那一版會出錯
    （"Cannot generate a cpu tensor from a generator of type cuda"：產生器建在 cuda，卸載之後管線說自己在 cpu）
  - 權重用 torch.load(weights_only=True)（不執行權重檔裡的程式）
  - 模型先在 CPU 轉成半精度再搬上顯卡（結果跟官方先搬上去再轉一樣，載入時顯示記憶體高峰比較低）
  - flash_attn：只在只給圖片遮罩時才會用到（我們不給）。這套環境沒有真的 flash_attn 才放一個替身，
    替身寫在紀錄資料夾裡、只加在這個程式的 sys.path 最後面，不會蓋掉任何真的套件
"""
import workerlib  # noqa: I001 — 一定要第一個 import（保護通訊管道）

import argparse
import gc
import os
import sys
import time

WS = os.environ.get("IMG3D_WS", "/workspace")
ULTRASHAPE_DIR = os.environ.get("ULTRASHAPE_DIR", os.path.join(WS, "UltraShape-1.0"))
WEIGHTS_DIR = os.environ.get("WEIGHTS_DIR", os.path.join(WS, "weights"))
CKPT = os.path.join(WEIGHTS_DIR, "UltraShape", "ultrashape_v1.pt")
CONFIG = os.path.join(ULTRASHAPE_DIR, "configs", "infer_dit_refine.yaml")
STUB_DIR = os.environ.get("IMG3D_REFINE_STUBS", os.path.join(WS, "img-to-3d", ".refine-stubs"))

# 跟官方範例一樣：表面取樣 20 萬 4800 個尖角點＋20 萬 4800 個均勻點
SHARP_POINTS = 204800
UNIFORM_POINTS = 204800
DEFAULTS = {"steps": 30, "num_latents": 32768, "octree": 1024, "chunk": 8000, "scale": 0.99, "seed": 42}

FAKE = False
PIPE = None
VOXEL_RES = 128
STUBBED = []

FLASH_STUB = '''"""替身（img-to-3d 的二次精修背景程式自己寫的）：這套環境沒有 flash_attn。
UltraShape 只有在給了圖片遮罩時才會呼叫它，我們不給，所以不會真的用到。"""


def flash_attn_varlen_func(*args, **kwargs):
    raise RuntimeError("flash_attn 沒有安裝（替身）：二次精修不應該走到這裡，把紀錄包傳回來")
'''


# ───────────────────────── 正式模式 ─────────────────────────

def _paths():
    """上游原始碼放到 sys.path 最前面；flash_attn 真的沒有才把替身放在最後面。"""
    import importlib.util
    if ULTRASHAPE_DIR not in sys.path:
        sys.path.insert(0, ULTRASHAPE_DIR)
    if importlib.util.find_spec("flash_attn") is None and "flash_attn" not in STUBBED:
        os.makedirs(STUB_DIR, exist_ok=True)
        with open(os.path.join(STUB_DIR, "flash_attn.py"), "w", encoding="utf-8") as fh:
            fh.write(FLASH_STUB)
        sys.path.append(STUB_DIR)
        STUBBED.append("flash_attn")
        workerlib.log("flash_attn 沒有安裝：用替身（只有圖片遮罩會用到，我們不給）")


def load_real(req, progress):
    global PIPE, VOXEL_RES
    if PIPE is not None:
        return {"load_secs": 0.0}
    t0 = time.time()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if not os.path.exists(CKPT):
        raise FileNotFoundError("找不到二次精修的權重 %s（重跑 start.ps1）" % CKPT)
    _paths()
    progress(0.05, "載入二次精修程式…")
    import torch
    from omegaconf import OmegaConf
    from ultrashape.pipelines import UltraShapePipeline
    from ultrashape.utils.misc import instantiate_from_config   # 合約：upstream_contract.py

    cfg = OmegaConf.load(CONFIG)
    p = cfg.model.params
    VOXEL_RES = int(p.vae_config.params.voxel_query_res)
    progress(0.15, "建立模型（含 DINOv2 圖片編碼器）…")
    vae = instantiate_from_config(p.vae_config)
    dit = instantiate_from_config(p.dit_cfg)
    conditioner = instantiate_from_config(p.conditioner_config)
    scheduler = instantiate_from_config(p.scheduler_cfg)
    image_processor = instantiate_from_config(p.image_processor_cfg)
    progress(0.4, "讀權重（7.4 GB，第一次約 1 分鐘）…")
    weights = torch.load(CKPT, map_location="cpu", weights_only=True)
    vae.load_state_dict(weights["vae"], strict=True)
    dit.load_state_dict(weights["dit"], strict=True)
    conditioner.load_state_dict(weights["conditioner"], strict=True)
    del weights
    gc.collect()
    progress(0.75, "搬上顯卡…")
    for m in (vae, dit, conditioner):
        m.eval()
        m.to(dtype=torch.float16)
        m.to("cuda")
    gc.collect()
    if hasattr(vae, "enable_flashvdm_decoder"):
        vae.enable_flashvdm_decoder()      # 合約：upstream_contract.py
    pipe = UltraShapePipeline(vae=vae, model=dit, scheduler=scheduler, conditioner=conditioner,   # 合約：upstream_contract.py
                              image_processor=image_processor, device="cuda", dtype=torch.float16)
    PIPE = pipe
    return {"load_secs": round(time.time() - t0, 1), "stubbed": list(STUBBED),
            "vram_gb": round(torch.cuda.memory_allocated() / 2**30, 2)}


def _settings(req):
    s = dict(DEFAULTS)
    for k in s:
        if req.get(k) is not None:
            s[k] = type(DEFAULTS[k])(req[k])
    return s


def run_real(req, progress):
    import torch
    import trimesh
    from PIL import Image
    from ultrashape.surface_loaders import SharpEdgeSurfaceLoader
    from ultrashape.utils import voxelize_from_point   # 合約：upstream_contract.py

    if PIPE is None:
        load_real(req, progress)
    s = _settings(req)
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    image = Image.open(req["image"])
    image.load()
    err = workerlib.check_alpha(image)
    if err:
        raise ValueError(err)
    progress(0.05, "在原本的網格上取樣 40 萬個點…")
    loader = SharpEdgeSurfaceLoader(num_sharp_points=SHARP_POINTS, num_uniform_points=UNIFORM_POINTS)
    surface = loader(req["mesh"], normalize_scale=s["scale"]).to("cuda", dtype=torch.float16)   # 合約：upstream_contract.py
    pc = surface[:, :, :3]
    torch.manual_seed(s["seed"])          # 體素抽樣用全域亂數：固定種子才重做得出來
    _, voxel_idx = voxelize_from_point(pc, s["num_latents"], resolution=VOXEL_RES)
    del surface, pc
    generator = torch.Generator("cuda").manual_seed(s["seed"])
    steps = int(s["steps"])

    def cb(step_idx, _t, _out):
        progress(0.1 + 0.7 * (step_idx + 1) / float(max(1, steps)), "精修中（第 %d／%d 步）…" % (step_idx + 1, steps))

    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        meshes, _lat = PIPE(image=image, voxel_cond=voxel_idx, generator=generator, box_v=1.0,   # 合約：upstream_contract.py
                            mc_level=0.0, octree_resolution=int(s["octree"]), num_inference_steps=steps,
                            num_chunks=int(s["chunk"]), enable_pbar=False, callback=cb, callback_steps=1)
    mesh = meshes[0] if isinstance(meshes, list) else meshes
    if mesh is None or len(mesh.faces) == 0:
        raise RuntimeError("二次精修沒有產生出表面")
    progress(0.9, "存檔…")
    tm = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
    wt = bool(tm.is_watertight)
    tm.export(req["out"])
    peak = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    torch.cuda.empty_cache()
    return {"n_faces_raw": int(len(tm.faces)), "watertight_raw": wt, "secs": round(time.time() - t0, 1),
            "vram_peak_gb": peak, "settings": s}


# ───────────────────────── 假模式 ─────────────────────────

def load_fake(req, progress):
    time.sleep(0.2)
    return {"load_secs": 0.2, "fake": True}


def run_fake(req, progress):
    import numpy as np
    import trimesh
    from PIL import Image

    s = _settings(req)
    t0 = time.time()
    image = Image.open(req["image"])
    image.load()
    err = workerlib.check_alpha(image)
    if err:
        raise ValueError(err)
    secs = float(os.environ.get("IMG3D_FAKE_SECS", "1"))
    progress(0.2, "（假）精修中…")
    time.sleep(0.3 * secs)
    if os.environ.get("IMG3D_FAKE_REFINE_CRASH") == "1":
        workerlib.log("IMG3D_FAKE_REFINE_CRASH=1：假裝當掉")
        os._exit(3)
    oom = os.environ.get("IMG3D_FAKE_REFINE_OOM", "")
    if oom == "2" or (oom == "1" and s["num_latents"] > 16384):
        raise MemoryError("CUDA out of memory (fake, num_latents %d)" % s["num_latents"])
    m = trimesh.load(req["mesh"], force="mesh", process=False)
    m = trimesh.Trimesh(np.asarray(m.vertices, dtype=np.float64), np.asarray(m.faces), process=True)
    while len(m.faces) < 60000:
        m = m.subdivide()
    # 跟官方的讀檔一樣先正規化到 ±scale（輸出的位置、大小跟輸入不一樣，後面的流程本來就會重新縮放）
    lo, hi = m.bounds
    m.apply_translation(-(lo + hi) / 2.0)
    m.apply_scale(2.0 * s["scale"] / float(max(hi - lo)))
    # 「細節」：看得出來的細紋（越細的設定紋路越密）
    v = np.asarray(m.vertices)
    k = 60.0 if s["num_latents"] > 16384 else 40.0
    bump = 0.006 * np.sin(k * v[:, 0]) * np.sin(k * v[:, 1]) * np.sin(k * v[:, 2])
    v = v + m.vertex_normals * bump[:, None]
    if os.environ.get("IMG3D_FAKE_REFINE_DRIFT") == "1":
        v = v * np.array([1.25, 1.0, 1.0])
    faces = np.asarray(m.faces)
    if str(req.get("seed")) in os.environ.get("IMG3D_FAKE_REFINE_BLOB_SEEDS", "").split(","):
        b = trimesh.creation.icosphere(3, 0.22)                 # 這幾個種子會「跑掉」：憑空長出一塊
        b.apply_translation(v[int(np.argmax(v[:, 1]))] + np.array([0.0, 0.05, 0.0]))
        faces = np.vstack([faces, np.asarray(b.faces) + len(v)])
        v = np.vstack([v, np.asarray(b.vertices)])
    out = trimesh.Trimesh(v, faces, process=False)
    # 真的輸出不封閉（實驗 R1：386 萬面、不封閉）：挖幾個小洞
    keep = np.ones(len(out.faces), bool)
    keep[:: max(1, len(out.faces) // 6)] = False
    out.update_faces(keep)
    out.remove_unreferenced_vertices()
    progress(0.8, "（假）存檔…")
    time.sleep(0.2 * secs)
    out.export(req["out"])
    return {"n_faces_raw": int(len(out.faces)) * 20, "watertight_raw": bool(out.is_watertight),
            "secs": round(time.time() - t0, 1), "vram_peak_gb": None, "settings": s, "fake": True}


def main():
    global FAKE
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true")
    args = ap.parse_args()
    FAKE = args.fake
    if FAKE:
        workerlib.serve({"load": load_fake, "run": run_fake}, "refine（假）")
    else:
        workerlib.serve({"load": load_real, "run": run_real}, "refine")


if __name__ == "__main__":
    main()
