#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r5_probe.py — 第五輪規格的上顯卡實驗（E1–E6）。先停掉網頁（顯卡要空著），用主環境的 python 跑：

  WS=/workspace; source $WS/img-to-3d/envlib.sh; img3d_app_env; source $WS/img3d-venv/bin/activate
  python r5_probe.py --entry <作品資料夾> --seed 42 --decode dense512,hier512,flash256,hier768        # E1
  python r5_probe.py --entry <…> --seeds 42-47 --decode flash256 --thumbs                              # E2
  python r5_probe.py --entry <…> --seed 42 --frame square435 --decode hier512                          # E3a
  python r5_probe.py --entry <…> --seed 42 --frame square435 --drop-thin 2 --decode hier512            # E3b
  python r5_probe.py --entry <…> --seed 42 --steps 30 --decode flash256,hier512 --ref /workspace/r5/s42 # E4
  python r5_probe.py --entry <…> --seed 42 --guidance 7.5 --decode flash256,hier512 --ref /workspace/r5/s42  # E5
  python r5_probe.py --budget 400000,800000 --mesh /workspace/r5/s42/dense512.glb                      # E6（只用 CPU）

每一步印一行 JSON（秒數、顯示記憶體高峰、面數、封閉、150 mm 高時的最薄處…），網格存在 --out（預設 /workspace/r5）。
frame_square()、drop_thin() 是規格 §5.3 的參考寫法（專案裡的版本在 pod/preprocess.py，drop_thin 多了「粗的另一塊不算」）。
放在 img-to-3d/tools/r5/，用 scp 傳到 Pod 的 /workspace/r5/（start.ps1 不會傳這個資料夾）。
差距（delta）：有專案的 score.py 就用它的 geom_delta（量到對方的「表面」）；規格原本的點對點最近距離
在 150 mm 時光取樣間距就有 0.2–0.4 mm，量不出 E1 要的 0.02 mm。
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
from PIL import Image

WS = os.environ.get("IMG3D_WS", os.environ.get("WS", "/workspace"))
os.environ.setdefault("HF_HOME", os.path.join(WS, "hf-cache"))
os.environ.setdefault("HY3DGEN_MODELS", os.path.join(WS, "weights", "hy3dgen"))
for _p in (os.environ.get("IMG3D_POD_DIR", ""), os.path.join(WS, "img-to-3d")):
    if _p and os.path.exists(os.path.join(_p, "render.py")):
        sys.path.insert(0, _p)
        break
MM = 150.0     # 量壁厚、量差距時假設的列印高度（最長邊，mm）


def say(**kw):
    print(json.dumps(kw, ensure_ascii=False), flush=True)


# ───────────────────────── §5.3 參考寫法（只用 CPU） ─────────────────────────

def frame_square(rgba, inner=435, size=512):
    """裁到主體外框 → 長邊縮成 inner（預乘透明度＋LANCZOS，有抗鋸齒）→ 放在 size×size 透明畫布正中間。"""
    a = np.asarray(rgba.convert("RGBA")).astype(np.float32) / 255.0
    ys, xs = np.nonzero(a[..., 3] > 0)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    crop = a[y0:y1, x0:x1]
    pre = np.concatenate([crop[..., :3] * crop[..., 3:], crop[..., 3:]], axis=2)
    s = inner / float(max(crop.shape[0], crop.shape[1]))
    w, h = max(1, int(round(crop.shape[1] * s))), max(1, int(round(crop.shape[0] * s)))
    chans = [np.asarray(Image.fromarray(pre[..., c]).resize((w, h), Image.LANCZOS)) for c in range(4)]
    small = np.clip(np.stack(chans, axis=2), 0, 1)
    al = small[..., 3:]
    rgb = np.where(al > 1e-4, small[..., :3] / np.maximum(al, 1e-4), 1.0)
    out = np.zeros((size, size, 4), np.float32)
    out[..., :3] = 1.0
    oy, ox = (size - h) // 2, (size - w) // 2
    out[oy:oy + h, ox:ox + w] = np.concatenate([np.clip(rgb, 0, 1), al], axis=2)
    return Image.fromarray((out * 255 + 0.5).astype(np.uint8), "RGBA")


def drop_thin(mask, strength):
    """去掉「細、而且伸得很遠」的東西（支架、桿子）。mask：uint8 0/255。回傳 (新遮罩, info)。"""
    m = (mask > 127).astype(np.uint8)
    info = {"strength": int(strength), "dropped": 0, "area_frac": 0.0, "bbox_gain": 0.0}
    if not strength or not m.any():
        return m * 255, info
    k = {1: 0.02, 2: 0.035}[int(strength)]
    area = int(m.sum())
    r = max(2, int(round(k * np.sqrt(area))))
    disc = lambda q: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * q + 1, 2 * q + 1))   # noqa: E731
    o = cv2.morphologyEx(m, cv2.MORPH_OPEN, disc(r))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(o, connectivity=8)
    if n < 2:
        return m * 255, info
    core = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    dist = cv2.distanceTransform(1 - core, cv2.DIST_L2, 5)
    rest = m & (1 - cv2.dilate(core, disc(r + 1)))
    n2, lab2 = cv2.connectedComponents(rest, connectivity=8)
    out = m.copy()
    reach = max(4.0 * r, 0.25 * float(np.sqrt(core.sum()))) + r     # 伸出去多遠才算「很遠」：主體大小的四分之一
    for i in range(1, n2):
        piece = lab2 == i
        if float(dist[piece].max()) > reach:
            out[piece] = 0
            info["dropped"] += 1
    if info["dropped"]:
        # 被去掉的東西跟核心之間，還有一圈貼著核心的細邊也屬於它：只留跟核心連在一起的那一塊
        n3, lab3 = cv2.connectedComponents(out, connectivity=8)
        if n3 > 2:
            keep = np.unique(lab3[core.astype(bool)])
            out = np.isin(lab3, keep[keep > 0]).astype(np.uint8)
        def long_side(q):
            ys, xs = np.nonzero(q)
            return max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)
        info["area_frac"] = round(1 - out.sum() / float(area), 4)
        info["bbox_gain"] = round(1 - long_side(out) / float(long_side(m)), 4)
    info["r_px"] = r
    return out * 255, info


# ───────────────────────── 量測（只用 CPU） ─────────────────────────

def facts(mesh):
    import printprep as pp
    f = {"faces": int(len(mesh.faces)), "watertight": bool(mesh.is_watertight),
         "nonfinite_vertices": int((~np.isfinite(mesh.vertices).all(axis=1)).sum())}
    try:
        m = mesh.copy()
        m.apply_scale(MM / float(max(m.extents)))
        t = pp.thickness(m)
        if t:
            f.update(thin_p5_mm=t["p5_mm"], thin_below=t["below_frac"])
    except Exception as e:   # noqa: BLE001
        f["thickness_error"] = repr(e)[:120]
    return f


def delta(a, b, n=20000):
    """兩個網格的表面差多少（mm，假設最長邊 MM）。有專案的 score.geom_delta（點到表面）就用它。"""
    try:
        import score
        return score.geom_delta(a, b, MM, n=n)
    except ImportError:
        pass
    import trimesh
    from scipy.spatial import cKDTree
    s = MM / float(max(a.extents))
    ca, cb = a.bounds.mean(axis=0), b.bounds.mean(axis=0)
    pa = (trimesh.sample.sample_surface(a, n, seed=0)[0] - ca) * s
    pb = (trimesh.sample.sample_surface(b, n, seed=1)[0] - cb) * s
    da = (trimesh.sample.sample_surface(a, 10 * n, seed=2)[0] - ca) * s
    db = (trimesh.sample.sample_surface(b, 10 * n, seed=3)[0] - cb) * s
    d = np.concatenate([cKDTree(db).query(pa)[0], cKDTree(da).query(pb)[0]])
    return {"p50_mm": round(float(np.percentile(d, 50)), 3), "p95_mm": round(float(np.percentile(d, 95)), 3),
            "max_mm": round(float(d.max()), 3), "method": "點對點（沒有 score.py）"}


def budget(mesh_path, sizes):
    import printprep as pp
    import pymeshlab
    import trimesh
    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    say(step="budget-input", faces=int(len(mesh.faces)))
    for n in sizes:
        t = time.time()
        ms = pymeshlab.MeshSet()
        ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.asarray(mesh.vertices, dtype=np.float64),
                                   face_matrix=np.asarray(mesh.faces, dtype=np.int32)))
        ms.meshing_merge_close_vertices()
        ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int(n), preservetopology=True, preservenormal=True,
                                                    preserveboundary=True, boundaryweight=3, qualitythr=1.0)
        c = ms.current_mesh()
        small = trimesh.Trimesh(c.vertex_matrix(), c.face_matrix(), process=False)
        t_simp = time.time() - t
        t = time.time()
        fixed, rinfo = pp.repair(small, faces_cap=int(n), log=lambda *a: None)
        t_rep = time.time() - t
        t = time.time()
        pm = pp.to_printable(fixed, MM)
        out = os.path.splitext(mesh_path)[0] + "-%dk.stl" % (n // 1000)
        pm.export(out)
        say(step="budget", target=int(n), faces=int(len(fixed.faces)), simplify_s=round(t_simp, 1),
            repair_s=round(t_rep, 1), repair_steps=[s["stage"] for s in rinfo["steps"]],
            export_s=round(time.time() - t, 1), stl_mb=round(os.path.getsize(out) / 2**20, 1),
            watertight=bool(pm.is_watertight), delta_vs_input=delta(mesh, fixed))


# ───────────────────────── 顯卡 ─────────────────────────

def load_pipe():
    import torch
    sys.path.insert(0, os.path.join(os.environ.get("HUNYUAN21_DIR", os.path.join(WS, "Hunyuan3D-2.1")), "hy3dshape"))
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
    t = time.time()
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        "tencent/Hunyuan3D-2.1", subfolder="hunyuan3d-dit-v2-1", variant="fp16", device="cuda", dtype=torch.float16)
    say(step="load", secs=round(time.time() - t, 1), latent_shape=list(getattr(pipe.vae, "latent_shape", [])),
        scale_factor=float(getattr(pipe.vae, "scale_factor", 0)))
    return pipe


def timed(fn):
    import torch
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    r = fn()
    torch.cuda.synchronize()
    return r, round(time.time() - t, 1), round(torch.cuda.max_memory_allocated() / 2**30, 2)


def set_decoder(pipe, kind):
    if kind == "dense":
        pipe.vae.enable_flashvdm_decoder(enabled=False)
    elif kind in ("hier", "hierh", "hierf"):
        # 上游的 HierarchicalVolumeDecoding 壞了（座標用整數算），用專案的 hy21.HierDecoder。
        # hier = 專案的預設（超過 512 用 32 位元）；hierh = 一律 16 位元；hierf = 一律 32 位元
        import hy21
        pipe.vae.enable_flashvdm_decoder(enabled=True, adaptive_kv_selection=False, topk_mode="mean", mc_algo="mc")
        pipe.vae.volume_decoder = hy21.HierDecoder(fp32_above={"hier": None, "hierh": 10**9, "hierf": 0}[kind])
    elif kind == "flash":
        pipe.vae.enable_flashvdm_decoder(enabled=True, adaptive_kv_selection=True, topk_mode="mean", mc_algo="mc")
    else:
        raise ValueError(kind)


def decode(pipe, lat, kind, res):
    import torch
    set_decoder(pipe, kind)
    with torch.inference_mode():
        out = pipe._export(lat, output_type="trimesh", box_v=1.01, mc_level=0.0, num_chunks=8000,
                           octree_resolution=int(res), mc_algo=None, enable_pbar=False)
    mesh = out[0] if isinstance(out, (list, tuple)) else out
    if mesh is None:
        raise RuntimeError("沒有取出表面")
    return mesh


def clean(mesh):
    """跟規格 hy21.decode 一樣：刪掉碰到 NaN 頂點的面，再跑官方的 FloaterRemover／DegenerateFaceRemover。"""
    ok = np.isfinite(mesh.vertices).all(axis=1)
    bad = int((~ok[mesh.faces].all(axis=1)).sum())
    if bad:
        mesh.update_faces(ok[mesh.faces].all(axis=1))
        mesh.remove_unreferenced_vertices()
    from hy3dshape import DegenerateFaceRemover, FloaterRemover
    mesh = DegenerateFaceRemover()(FloaterRemover()(mesh))
    return mesh, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entry")
    ap.add_argument("--cutout")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seeds", default="")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--decode", default="flash256")
    ap.add_argument("--frame", default="none", choices=["none", "square435"])
    ap.add_argument("--drop-thin", type=int, default=0)
    ap.add_argument("--ref", default="")
    ap.add_argument("--thumbs", action="store_true")
    ap.add_argument("--budget", default="")
    ap.add_argument("--mesh", default="")
    ap.add_argument("--out", default=os.path.join(WS, "r5"))
    a = ap.parse_args()

    if a.budget:
        budget(a.mesh, [int(x) for x in a.budget.split(",")])
        return
    import torch
    import trimesh
    cut = a.cutout or os.path.join(a.entry, "cutout.png")
    rgba = Image.open(cut).convert("RGBA")
    tag = ""
    if a.drop_thin:
        al, info = drop_thin(np.asarray(rgba)[..., 3], a.drop_thin)
        rgba.putalpha(Image.fromarray(al.astype(np.uint8)))
        say(step="drop_thin", **info)
        tag += "-thin%d" % a.drop_thin
    if a.frame == "square435":
        rgba = frame_square(rgba)
        tag = "-sq" + tag
    if a.steps != 50:
        tag += "-st%d" % a.steps
    if a.guidance != 5.0:
        tag += "-g%g" % a.guidance
    if a.seeds:
        lo, hi = a.seeds.split("-")
        seeds = list(range(int(lo), int(hi) + 1))
    else:
        seeds = [a.seed]
    pipe = load_pipe()
    for seed in seeds:
        d = os.path.join(a.out, "s%d%s" % (seed, tag))
        os.makedirs(d, exist_ok=True)
        rgba.save(os.path.join(d, "model-input.png"))
        lat, secs, vram = timed(lambda: pipe(image=rgba, num_inference_steps=a.steps, guidance_scale=a.guidance,
                                             generator=torch.manual_seed(seed), output_type="latent"))
        np.save(os.path.join(d, "latent.npy"), lat.float().cpu().numpy().astype(np.float16)[0])
        say(step="sample", seed=seed, steps=a.steps, guidance=a.guidance, secs=secs, vram_peak_gb=vram,
            shape=list(lat.shape), dtype=str(lat.dtype))
        meshes = {}
        for mode in [m for m in a.decode.split(",") if m]:
            kind, res = mode.rstrip("0123456789"), int(mode[len(mode.rstrip("0123456789")):])
            try:
                mesh, secs, vram = timed(lambda: decode(pipe, lat, kind, res))
            except Exception as e:   # noqa: BLE001 — 一種失敗（例如記憶體不足）不影響下一種
                say(step="decode", seed=seed, mode=mode, error=repr(e)[:300])
                torch.cuda.empty_cache()
                continue
            raw_faces = int(len(mesh.faces))
            mesh, bad = clean(mesh)
            mesh.export(os.path.join(d, mode + ".glb"))
            meshes[mode] = mesh
            say(step="decode", seed=seed, mode=mode, secs=secs, vram_peak_gb=vram, faces_raw=raw_faces,
                nan_faces=bad, **facts(mesh))
            if a.thumbs:
                import render
                render.model_thumb(mesh, os.path.join(d, mode + ".jpg"), Image.open(cut).convert("RGBA"))
        for x, y in (("hier512", "dense512"), ("hierf512", "dense512"), ("hier768", "hier512"), ("hierh768", "hier768"),
                     ("hier1024", "hier768"), ("hier512", "flash256")):
            if x in meshes and y in meshes:
                say(step="delta", seed=seed, a=x, b=y, **delta(meshes[x], meshes[y]))
        if a.ref:
            for mode, mesh in meshes.items():
                p = os.path.join(a.ref, mode + ".glb")
                if os.path.exists(p):
                    say(step="delta-ref", seed=seed, mode=mode, ref=a.ref,
                        **delta(mesh, trimesh.load(p, force="mesh", process=False)))


if __name__ == "__main__":
    main()
