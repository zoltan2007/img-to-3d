#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Round-6 bake-off driver for Hunyuan3D-2.0 Paint (run on the pod, MAIN venv, page stopped). Never run off the pod: it imports upstream code (img-to-3d/tools/r6/; copy to /workspace/r6/).

  cd /workspace/Hunyuan3D-2 && HY3DGEN_MODELS=/workspace/weights/hy3dgen /workspace/img3d-venv/bin/python \
      /workspace/r6/r6_paint.py --mesh refined.glb --image cutout.png --out /workspace/r6/fig-color [--faces 40000]

Writes <out>-textured.glb (low-poly, UV texture) and <out>-vc.glb (the full mesh with per-vertex colours).
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.environ.get("IMG3D_POD_DIR", "/workspace/img-to-3d"))
import numpy as np
import torch
import trimesh
from PIL import Image
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument("--mesh", required=True); ap.add_argument("--image", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--faces", type=int, default=40000); ap.add_argument("--subfolder", default="hunyuan3d-paint-v2-0-turbo")
a = ap.parse_args()

full = trimesh.load(a.mesh, force="mesh", process=False)
import pymeshlab
ms = pymeshlab.MeshSet()
ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.asarray(full.vertices, np.float64), face_matrix=np.asarray(full.faces, np.int32)))
ms.meshing_decimation_quadric_edge_collapse(targetfacenum=a.faces, preservetopology=True, preservenormal=True)
cm = ms.current_mesh()
low = trimesh.Trimesh(cm.vertex_matrix(), cm.face_matrix(), process=False)

t0 = time.time()
from hy3dgen.texgen import Hunyuan3DPaintPipeline
pipe = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2", subfolder=a.subfolder)
load_s = time.time() - t0
torch.cuda.reset_peak_memory_stats()
t1 = time.time()
tex = pipe(low, image=Image.open(a.image).convert("RGBA"))
run_s = time.time() - t1
tex.export(a.out + "-textured.glb")

# colours → full-detail mesh (per vertex)
pts, fid = trimesh.sample.sample_surface(tex, 1_500_000, seed=0)
tri = np.asarray(tex.vertices)[np.asarray(tex.faces)[fid]]
bary = trimesh.triangles.points_to_barycentric(tri, pts)
uv = (np.asarray(tex.visual.uv)[np.asarray(tex.faces)[fid]] * bary[:, :, None]).sum(1)
img = np.asarray(tex.visual.material.baseColorTexture.convert("RGB")) if hasattr(tex.visual.material, "baseColorTexture") \
    else np.asarray(tex.visual.material.image.convert("RGB"))
h, w = img.shape[:2]
px = np.clip((uv[:, 0] * (w - 1)).round().astype(int), 0, w - 1)
py = np.clip(((1 - uv[:, 1]) * (h - 1)).round().astype(int), 0, h - 1)
rgb = img[py, px].astype(np.float64)
d, idx = cKDTree(pts).query(np.asarray(full.vertices), k=3)
wgt = 1.0 / np.maximum(d, 1e-9)
col = (rgb[idx] * wgt[:, :, None]).sum(1) / wgt.sum(1, keepdims=True)
vc = np.c_[np.clip(col, 0, 255).astype(np.uint8), np.full(len(col), 255, np.uint8)]
trimesh.Trimesh(np.asarray(full.vertices), np.asarray(full.faces), vertex_colors=vc, process=False).export(a.out + "-vc.glb")
print(json.dumps({"load_s": round(load_s, 1), "paint_s": round(run_s, 1), "faces_low": int(len(low.faces)),
                  "vram_peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                  "vram_peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
                  "bbox_in": np.round(low.extents, 4).tolist(), "bbox_out": np.round(tex.extents, 4).tolist()}))
