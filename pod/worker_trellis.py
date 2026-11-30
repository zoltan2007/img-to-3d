# -*- coding: utf-8 -*-
"""TRELLIS.2（微軟開源，MIT）背景工作程序：只算形狀，不做貼圖。

跑在第二套環境 /workspace/img3d-venv2（transformers 4.57、flash-attn、CuMesh、FlexGEMM、o-voxel），
由 app.py 開啟，用 workerlib 的 JSON lines 通訊。

  python worker_trellis.py          正式模式（要 NVIDIA 顯卡）
  python worker_trellis.py --fake   假模式：不載模型，回傳一個方塊（只用來測介面和通訊）
                                     環境變數 IMG3D_FAKE_CRASH=1 → 執行到一半直接結束（測錯誤處理）
                                     環境變數 IMG3D_FAKE_OOM=1   → 回報顯示記憶體不足
"""
import workerlib  # noqa: I001 — 一定要第一個 import（保護通訊管道）

import argparse
import json
import os
import sys
import time

WS = os.environ.get("IMG3D_WS", "/workspace")
TRELLIS2_DIR = os.environ.get("TRELLIS2_DIR", os.path.join(WS, "TRELLIS.2"))
WEIGHTS_DIR = os.environ.get("WEIGHTS_DIR", os.path.join(WS, "weights"))
MODEL_DIR = os.path.join(WEIGHTS_DIR, "TRELLIS.2-4B")

# 只載形狀用的 5 個子模型（貼圖的 3 個不載，省一半記憶體）
SHAPE_MODELS = [
    "sparse_structure_flow_model", "sparse_structure_decoder",
    "shape_slat_flow_model_512", "shape_slat_flow_model_1024", "shape_slat_decoder",
]
RES_OF = {"512": 512, "1024_cascade": 1024, "1536_cascade": 1536}
MAX_FACES = 2_000_000        # 面數上限 = 0 時的保險（官方 to_glb 預設也會簡化到 100 萬）

FAKE = False
PIPE = None


# ───────────────────────── 正式模式 ─────────────────────────

def _attn_backend():
    """setup.sh 把裝成功的注意力後端寫在 venv 裡；沒有就看哪個 import 得到。"""
    f = os.path.join(sys.prefix, "attn_backend")
    if os.path.exists(f):
        with open(f) as fh:
            name = fh.read().strip()
        if name:
            return name
    import importlib.util
    for name in ("flash_attn", "xformers"):
        if importlib.util.find_spec(name):
            return name
    return "flash_attn"


def load_real(req, progress):
    global PIPE
    if PIPE is not None:
        return {"load_secs": 0.0}
    t0 = time.time()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("ATTN_BACKEND", _attn_backend())   # 要在 import trellis2 之前設
    workerlib.log("ATTN_BACKEND =", os.environ["ATTN_BACKEND"])
    sys.path.insert(0, TRELLIS2_DIR)
    progress(0.1, "載入 TRELLIS.2 程式…")
    import torch  # noqa: F401
    from trellis2.pipelines import Trellis2ImageTo3DPipeline
    from trellis2.pipelines import rembg as _rembg

    # 去背由主程式（RMBG-1.4）做好再傳 RGBA 進來；TRELLIS.2 內建的 RMBG-2.0 要授權又是非商業，不載。
    class _NoRembg:
        def __init__(self, *a, **k):
            pass

        def to(self, *a, **k):
            return self

        def cuda(self):
            return self

        def cpu(self):
            return self

        def __call__(self, im):
            raise RuntimeError("worker 只收有透明背景的 RGBA 圖片")

    with open(os.path.join(MODEL_DIR, "pipeline.json"), encoding="utf-8") as fh:
        rembg_name = json.load(fh)["args"].get("rembg_model", {}).get("name", "BiRefNet")
    setattr(_rembg, rembg_name, _NoRembg)

    class Trellis2ShapeOnly(Trellis2ImageTo3DPipeline):
        model_names_to_load = SHAPE_MODELS

    progress(0.3, "載入 TRELLIS.2 權重（第一次約 1–2 分鐘）…")
    pipe = Trellis2ShapeOnly.from_pretrained(MODEL_DIR)
    pipe.cuda()   # low_vram 模式：只記下裝置，每個階段才把子模型搬上顯卡
    PIPE = pipe
    return {"load_secs": round(time.time() - t0, 1), "low_vram": bool(getattr(pipe, "low_vram", True))}


def _run_shape(pipe, rgba, seed, pipeline_type, ss_params, shape_params, max_num_tokens, progress):
    """照 Trellis2ImageTo3DPipeline.run() 一行一行抄，少了貼圖的部分。
    合約：upstream_contract.py（這裡的呼叫都是照位置傳參數，順序也要對）"""
    import torch

    image = pipe.preprocess_image(rgba)          # 用透明通道裁切，主體貼黑底
    torch.manual_seed(seed)
    progress(0.15, "讀圖（DINOv3）…")
    cond_512 = pipe.get_cond([image], 512)
    cond_1024 = pipe.get_cond([image], 1024) if pipeline_type != "512" else None
    ss_res = {"512": 32, "1024": 64, "1024_cascade": 32, "1536_cascade": 32}[pipeline_type]
    progress(0.3, "粗略形狀…")
    coords = pipe.sample_sparse_structure(cond_512, ss_res, 1, ss_params)
    m = pipe.models
    progress(0.5, "細部形狀…")
    if pipeline_type == "512":
        slat = pipe.sample_shape_slat(cond_512, m["shape_slat_flow_model_512"], coords, shape_params)
        res = 512
    elif pipeline_type == "1024":
        slat = pipe.sample_shape_slat(cond_1024, m["shape_slat_flow_model_1024"], coords, shape_params)
        res = 1024
    else:
        target = 1024 if pipeline_type == "1024_cascade" else 1536
        slat, res = pipe.sample_shape_slat_cascade(
            cond_512, cond_1024, m["shape_slat_flow_model_512"], m["shape_slat_flow_model_1024"],
            512, target, coords, shape_params, max_num_tokens)
    torch.cuda.empty_cache()
    progress(0.75, "轉成網格…")
    meshes, _subs = pipe.decode_shape_slat(slat, res)
    mesh = meshes[0]
    mesh.fill_holes()
    return mesh, int(res)


def _goal_faces(target_faces, remesh):
    """GPU 簡化的目標面數。重建外殼會多一張「內層殼」（主程式再刪掉），所以預算加倍；
    面數上限 0（不簡化）也最多留 MAX_FACES 面，不然 1024 會有幾百萬面。"""
    if target_faces and target_faces > 0:
        return 2 * int(target_faces) if remesh else int(target_faces)
    return MAX_FACES


def _postprocess(mesh, res, remesh, target_faces):
    """CuMesh（GPU）補洞 → 窄帶重建外殼（把薄片、破面變成封閉殼，列印用）→ 簡化。照 o_voxel to_glb 的做法。
    回傳 (V, F, capped)；capped = 面數上限是 0、但太多面被保險簡化了。"""
    import cumesh
    import torch

    V = mesh.vertices.cuda().float().contiguous()
    F = mesh.faces.cuda().int().contiguous()
    cm = cumesh.CuMesh()
    cm.init(V, F)
    cm.fill_holes(max_hole_perimeter=3e-2)      # 合約：upstream_contract.py
    V, F = cm.read()
    if remesh:
        bvh = cumesh.cuBVH(V, F)
        band = 1
        V, F = cumesh.remeshing.remesh_narrow_band_dc(   # 合約：upstream_contract.py
            V, F, center=torch.zeros(3, device="cuda"), scale=(res + 3 * band) / res * 1.0,
            resolution=res, band=band, project_back=0, bvh=bvh)
        cm.init(V, F)
    goal = _goal_faces(target_faces, remesh)
    capped = False
    if cm.num_faces > goal:     # 合約：upstream_contract.py（CuMesh.simplify）
        capped = not (target_faces and target_faces > 0)
        cm.simplify(int(goal))
    V, F = cm.read()
    return V, F, capped


def run_real(req, progress):
    import numpy as np
    import torch
    import trimesh
    from PIL import Image

    if PIPE is None:
        load_real(req, progress)
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()      # 量這次生成的顯示記憶體高峰（寫進 meta.json 的 metrics）
    rgba = Image.open(req["image"])
    rgba.load()
    err = workerlib.check_alpha(rgba)
    if err:
        raise ValueError(err)
    pipeline_type = req.get("pipeline_type", "1024_cascade")
    if pipeline_type not in ("512", "1024", "1024_cascade", "1536_cascade"):
        raise ValueError("不認得的解析度 %r" % pipeline_type)
    # 沒露出來的兩個參數用官方 demo 的預設值
    ss_params = {"steps": int(req.get("ss_steps", 12)), "guidance_strength": float(req.get("ss_guidance", 7.5)),
                 "guidance_rescale": 0.7, "rescale_t": 5.0}
    shape_params = {"steps": int(req.get("shape_steps", 12)), "guidance_strength": float(req.get("shape_guidance", 7.5)),
                    "guidance_rescale": 0.5, "rescale_t": 3.0}
    with torch.no_grad():
        mesh, res = _run_shape(PIPE, rgba, int(req.get("seed", 0)), pipeline_type, ss_params, shape_params,
                               int(req.get("max_num_tokens", 49152)), progress)
        n_raw = int(mesh.faces.shape[0])
        progress(0.85, "整理網格（補洞、重建外殼、簡化）…")
        V, F, capped = _postprocess(mesh, res, bool(req.get("remesh", True)), int(req.get("target_faces", 0)))
    v = V.detach().cpu().numpy().astype(np.float32)
    f = F.detach().cpu().numpy().astype(np.int64)
    v = np.stack([v[:, 0], v[:, 2], -v[:, 1]], axis=1)    # Z 朝上 → Y 朝上（跟 o_voxel to_glb 一樣）
    tm = trimesh.Trimesh(v, f, process=False)
    tm.export(req["out"])
    peak = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    torch.cuda.empty_cache()
    return {"res": res, "n_faces_raw": n_raw, "n_faces": int(len(f)), "secs": round(time.time() - t0, 1),
            "vram_peak_gb": peak, "capped": bool(capped)}


# ───────────────────────── 假模式 ─────────────────────────

def load_fake(req, progress):
    time.sleep(0.3)
    return {"load_secs": 0.3, "fake": True}


def run_fake(req, progress):
    import trimesh
    from PIL import Image

    t0 = time.time()
    rgba = Image.open(req["image"])
    rgba.load()
    err = workerlib.check_alpha(rgba)
    if err:
        raise ValueError(err)
    progress(0.3, "（假）粗略形狀…")
    time.sleep(0.4)
    if os.environ.get("IMG3D_FAKE_CRASH") == "1":
        workerlib.log("IMG3D_FAKE_CRASH=1：假裝當掉")
        os._exit(3)
    if os.environ.get("IMG3D_FAKE_OOM") == "1":
        raise MemoryError("CUDA out of memory (fake)")
    progress(0.7, "（假）細部形狀…")
    time.sleep(0.4)
    m = trimesh.creation.box(extents=[0.6, 1.0, 0.45])     # 單位方塊大小、Y 朝上
    m = m.subdivide().subdivide()
    n_raw = len(m.faces) * 10
    if not req.get("remesh", True):
        # 拿掉整個頂面 → 大洞（trimesh 的 fill_holes 補不起來），測「封閉：否」
        m.update_faces(m.triangles_center[:, 1] < m.bounds[1][1] - 1e-6)
        m.remove_unreferenced_vertices()
    else:
        # 跟真的窄帶重建一樣多一張反向的「內層殼」（主程式的 drop_cavities 會刪掉）
        inner = m.copy()
        inner.apply_scale(0.96)
        inner.invert()
        m = trimesh.util.concatenate([m, inner])
    m.export(req["out"])
    pt = req.get("pipeline_type", "1024_cascade")
    return {"res": RES_OF.get(pt, 1024), "n_faces_raw": n_raw, "n_faces": len(m.faces),
            "secs": round(time.time() - t0, 1), "vram_peak_gb": None, "fake": True}


def main():
    global FAKE
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--fake-crash", action="store_true")
    args = ap.parse_args()
    FAKE = args.fake
    if args.fake_crash:
        os.environ["IMG3D_FAKE_CRASH"] = "1"
    if FAKE:
        workerlib.serve({"load": load_fake, "run": run_fake}, "trellis（假）")
    else:
        workerlib.serve({"load": load_real, "run": run_real}, "trellis")


if __name__ == "__main__":
    main()
