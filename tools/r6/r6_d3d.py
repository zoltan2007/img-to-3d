#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Round-6 bake-off driver for Direct3D-V3 (run on the pod, in venv B, page stopped). Never run off the pod: it imports upstream code (img-to-3d/tools/r6/; copy to /workspace/r6/).

  cd /workspace/Direct3D-V3 && /workspace/img3d-venv2/bin/python /workspace/r6/r6_d3d.py \
      --model /workspace/weights/Direct3D-V3-1.1 --image cutout.png --mesh coarse.glb --out out.ply \
      [--resolution 1024] [--max-tokens 180000] [--seed 42] [--rot-y 0] [--encoder DIR_OR_ID]

Differences from upstream infer.py: the RGBA cut-out is passed with background_removed=True (no second background
removal, no BiRefNet download), nothing is simplified, only the stages that are needed are kept, and time / VRAM are printed.
--rot-y DEG rotates the coarse mesh about +Y before refining and rotates the result back (to find the frame it expects).
"""
import argparse, json, os, sys, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, os.getcwd())
import numpy as np
import torch
import trimesh
from PIL import Image
from direct3d import Direct3DV3Pipeline

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--image", required=True); ap.add_argument("--mesh", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--resolution", type=int, default=1024)
ap.add_argument("--max-tokens", type=int, default=180000); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--rot-y", type=float, default=0.0); ap.add_argument("--encoder")
a = ap.parse_args()

t0 = time.time()
# The constructor takes `stages`; from_pretrained would also read the 1536 weights (not downloaded for the bake-off).
pipe = Direct3DV3Pipeline(a.model, image_encoder=a.encoder, torch_dtype=None, revision=None,
                          local_files_only=os.path.isdir(a.model), stages=tuple(s for s in (512, 1024, 1536) if s <= a.resolution))
pipe.to("cuda")
load_s = time.time() - t0
print("loaded in %.1f s, %.2f GB allocated" % (load_s, torch.cuda.memory_allocated() / 2**30), flush=True)

image = Image.open(a.image).convert("RGBA")
mesh = trimesh.load(a.mesh, force="mesh", process=False)
th = np.radians(a.rot_y)
R = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
mesh = trimesh.Trimesh(np.asarray(mesh.vertices) @ R.T, np.asarray(mesh.faces), process=False)
torch.cuda.reset_peak_memory_stats()
t1 = time.time()
marks = {}
def step(stage, done, total):
    marks.setdefault(stage, time.time())
    if done == total:
        print("stage %s done at +%.1f s" % (stage, time.time() - t1), flush=True)
out = pipe(image, mesh, resolution=a.resolution, seed=a.seed, max_tokens=a.max_tokens, target_faces=None,
           background_removed=True, on_sampling_step=step)
run_s = time.time() - t1
out = trimesh.Trimesh(np.asarray(out.vertices) @ R, np.asarray(out.faces), process=False)   # rotate back
out.export(a.out)
print(json.dumps({"load_s": round(load_s, 1), "run_s": round(run_s, 1), "faces": int(len(out.faces)),
                  "watertight": bool(out.is_watertight), "vram_peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                  "vram_peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
                  "extents": np.round(out.extents, 4).tolist(), "in_extents": np.round(mesh.extents, 4).tolist(),
                  "resolution": a.resolution, "max_tokens": a.max_tokens, "seed": a.seed, "rot_y": a.rot_y}))
