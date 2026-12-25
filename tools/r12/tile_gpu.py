# -*- coding: utf-8 -*-
"""第十二輪實驗（在 Pod 上跑）：整件精修 → 切格 → 每一格精修 → 拼回。
  tile_gpu.py NAME [NAME…] [--cells 4]
輸入 /workspace/r12/in/NAME.glb（沒精修過的模型）、NAME.png（去背圖）；輸出 /workspace/r12/out/NAME-*.glb"""
import argparse
import json
import os
import subprocess
import sys
import time

APP = os.environ["APP"]
sys.path.insert(0, APP)
import numpy as np                      # noqa: E402
import pymeshlab                        # noqa: E402
import trimesh                          # noqa: E402
from PIL import Image                   # noqa: E402

import tiles                            # noqa: E402

ROOT = "/workspace/r12"


class Worker:
    def __init__(self):
        self.p = subprocess.Popen([os.environ["PYB"], "worker_refine.py"], cwd=APP, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=open(ROOT + "/us.log", "a"), text=True, bufsize=1)
        self.n = 0

    def call(self, **kw):
        self.n += 1
        self.p.stdin.write(json.dumps(dict(kw, id=self.n)) + "\n")
        for line in self.p.stdout:
            r = json.loads(line)
            if r.get("id") == self.n and "ok" in r:
                if not r["ok"]:
                    raise RuntimeError(r.get("error"))
                return r
        raise RuntimeError("worker died")


def simplify(m, n):
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.asarray(m.vertices, np.float64), face_matrix=np.asarray(m.faces, np.int32)))
    ms.meshing_merge_close_vertices()
    if len(m.faces) > n:
        ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int(n), preservetopology=True, preservenormal=True)
    c = ms.current_mesh()
    return trimesh.Trimesh(c.vertex_matrix(), c.face_matrix(), process=False)


def refine(w, mesh, image, tag, faces, seed=42):
    """回傳對回 mesh 位置的精修結果。"""
    a, b, c = (ROOT + "/tmp/%s%s" % (tag, x) for x in (".glb", ".png", ".ply"))
    mesh.export(a)
    image.save(b)
    r = w.call(cmd="run", image=b, mesh=a, out=c, seed=seed, steps=30, num_latents=32768, octree=1024, chunk=8000)
    m = simplify(trimesh.load(c, force="mesh", process=False), faces)
    os.remove(c)
    m.apply_transform(tiles.fit(m, mesh))
    print("STEP", tag, r["secs"], "s voxels", r["voxels"], "faces", len(m.faces), "wt", m.is_watertight, flush=True)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--cells", type=int, default=4)
    a = ap.parse_args()
    for d in ("tmp", "out"):
        os.makedirs(os.path.join(ROOT, d), exist_ok=True)
    import printprep as pp
    w = Worker()
    for name in a.names:
        try:
            raw = trimesh.load(ROOT + "/in/%s.glb" % name, force="mesh", process=True)
            im = Image.open(ROOT + "/in/%s.png" % name).convert("RGBA")
            f = ROOT + "/out/%s-whole.glb" % name
            if not os.path.exists(f):
                whole, _r = pp.repair(refine(w, raw, im, name + "-whole", 900000), faces_cap=900000, log=lambda *_x: None)
                whole.export(f)
            whole = trimesh.load(f, force="mesh", process=True)
            fr, cam = tiles.frame(whole, im)
            parts = tiles.cut(whole, im, fr, cam, a.cells)
            print("STEP", name, "az %.0f el %.0f lens %.1f tiles %d" % (cam.az, cam.el, cam.lens, len(parts)), flush=True)
            json.dump({"cam": [cam.az, cam.el, cam.lens, list(cam.tf), cam.n], "tiles": [[p["cell"], p["box"]] for p in parts]},
                      open(ROOT + "/out/%s-c%d.json" % (name, a.cells), "w"))
            for i, p in enumerate(parts):
                p["fine"] = refine(w, p["mesh"], p["image"], "%s-t%d" % (name, i), 500000)
                p["fine"].export(ROOT + "/out/%s-c%d-t%d.glb" % (name, a.cells, i))
            t0 = time.time()
            out, info = tiles.merge(whole, cam, parts)
            out.export(ROOT + "/out/%s-c%d.glb" % (name, a.cells))
            print("STEP", name, "MERGED", round(time.time() - t0), "s wt", out.is_watertight, json.dumps(info), flush=True)
        except Exception as e:   # noqa: BLE001 — 一件失敗，其他的繼續
            print("STEP", name, "FAILED", repr(e)[:500], flush=True)
    print("DONE", flush=True)


main()
