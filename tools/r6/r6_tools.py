#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Round-6 bake-off helpers (CPU only; spec-round6 §8). Uses this project's own pod/render.py, pod/facefix.py and
pod/preprocess.py — the same code the page runs — plus NumPy, SciPy, trimesh, OpenCV, Pillow. No model code.

  export IMG3D_POD_DIR=/workspace/img-to-3d        # folder with render.py (default; falls back to ../../pod)
  python r6_tools.py front  MESH out.png [--az 0 --el 10]            front render with a 10 % grid (read tap x,y off it)
  python r6_tools.py crop   MESH --tap X,Y --radius 0.14 --out head.glb [--image cutout.png --box x0,y0,x1,y1 --out-image head.png]
                                                   (square prism of half-width RADIUS around the tap, through the whole depth;
                                                    choose the photo box to show the same square)
  python r6_tools.py flatten cutout.png --box x0,y0,x1,y1 --out cutout-flat.png     paint → skin colour inside the box
  python r6_tools.py relax  MESH --tap X,Y --radius 0.07 --out fixed.glb [--mode fill|smooth --strength normal|light|strong]
  python r6_tools.py closeup --tap X,Y --zoom 5 --out strip.jpg MESH1 MESH2 ...     same place on every mesh, side by side
  python r6_tools.py crisp  MESH --out crisp.glb [--normal-thr 40]                  pymeshlab two-step (feature-preserving)
  python r6_tools.py stats  MESH                                                    faces, watertight, bbox

--tap is in pixels of the `front` image (size 1024 unless --size). --radius is a fraction of the mesh's longest side
(the page's 「範圍」 slider is the same number in %: 0.07 = 7 %). Every mesh is first normalised (bbox centre → 0,
longest side → 1), so the same tap means the same place on meshes that came from the same coarse shape
(UltraShape / Direct3D-V3 keep the pose; bounds differ by a few %).
`relax` is pod/facefix.py itself (臉部修平), so what you see here is what the page's button does.
"""
import argparse
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.environ.get("IMG3D_POD_DIR", ""), "/workspace/img-to-3d", os.path.join(_HERE, "..", "..", "pod")):
    if _p and os.path.exists(os.path.join(_p, "facefix.py")):
        sys.path.insert(0, os.path.abspath(_p))
        break
import facefix  # noqa: E402  (臉部修平)
import render  # noqa: E402  (the project's own NumPy rasteriser)
import trimesh  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402


def load(path):
    m = trimesh.load(path, force="mesh", process=False)
    v = np.asarray(m.vertices, dtype=np.float64)
    lo, hi = v.min(0), v.max(0)
    v = (v - (lo + hi) / 2.0) / float((hi - lo).max())
    return trimesh.Trimesh(v, np.asarray(m.faces), process=False)


def pick(mesh, a):
    x, y = (float(t) for t in a.tap.split(","))
    hit = facefix.pick_point(mesh, a.az, a.el, a.size, x, y)
    if hit is None:
        raise SystemExit("nothing under that pixel (tap on the model in the `front` image)")
    return hit


def cmd_front(a):
    m = load(a.mesh)
    im = render.render_view(m, a.az, a.el, a.size, ss=1)
    d = ImageDraw.Draw(im)
    for k in range(1, 10):
        p = a.size * k // 10
        d.line([(p, 0), (p, a.size)], fill=(255, 120, 120), width=1)
        d.line([(0, p), (a.size, p)], fill=(255, 120, 120), width=1)
        d.text((p + 2, 2), str(p), fill=(200, 0, 0))
        d.text((2, p + 2), str(p), fill=(200, 0, 0))
    im.save(a.out)
    print("wrote", a.out)


def cmd_crop(a):
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    m = load(a.mesh)
    c, _vd = pick(m, a)
    v, f = np.asarray(m.vertices), np.asarray(m.faces)
    R = render._rot(a.az, a.el)                          # rows: camera right, up, towards the viewer
    off = v - c
    # a square prism along the view direction (the whole head, back included) — matches a square crop of the photo
    keep = ((np.abs(off @ R[0]) <= a.radius) & (np.abs(off @ R[1]) <= a.radius))[f].all(1)
    fk = f[keep]
    if not len(fk):
        raise SystemExit("no faces inside that radius")
    e = np.r_[fk[:, [0, 1]], fk[:, [1, 2]]]
    g = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(v), len(v)))
    _n, lab = connected_components(g, directed=False)
    used = np.unique(fk)
    seed = used[np.argmin(np.linalg.norm(v[used] - c, axis=1))]       # keep the piece that contains the tapped point
    fk = fk[lab[fk[:, 0]] == lab[seed]]
    sub = trimesh.Trimesh(v, fk, process=False)
    sub.remove_unreferenced_vertices()
    sub.export(a.out)
    print("centre %s radius %.3f → %s (%d faces)" % (np.round(c, 4).tolist(), a.radius, a.out, len(sub.faces)))
    if a.image:
        x0, y0, x1, y1 = (int(t) for t in a.box.split(","))
        Image.open(a.image).convert("RGBA").crop((x0, y0, x1, y1)).save(a.out_image)
        print("image crop %dx%d → %s" % (x1 - x0, y1 - y0, a.out_image))


def cmd_flatten(a):
    import preprocess
    box = tuple(int(t) for t in a.box.split(","))
    im, frac, why = preprocess.flatten_paint(Image.open(a.image), box)
    if why:
        print("NOT flattened: %s (inpainted share %.1f %%); writing the input unchanged" % (why, 100 * frac))
    im.save(a.out)
    print("inpainted %.1f %% of the box → %s" % (100 * frac, a.out))


def cmd_relax(a):
    m = load(a.mesh)
    c, vd = pick(m, a)
    rounds = a.rounds or facefix.ROUNDS[a.strength]
    nv, st = facefix.relax(m, c, a.radius, vd, a.mode, rounds)
    trimesh.Trimesh(nv, m.faces, process=False).export(a.out)
    print(dict(st, centre=np.round(c, 4).tolist(), max_at_150mm=round(st.get("max", 0) * 150, 2)), "→", a.out)


def cmd_closeup(a):
    first = load(a.meshes[0])
    c, _ = pick(first, a)
    view = {"az": a.az, "el": a.el}
    tiles = [render.closeup(load(p), view, c, zoom=a.zoom, size=a.tile) for p in a.meshes]
    sheet = Image.new("RGB", (a.tile * len(tiles), a.tile), (246, 246, 248))
    for i, t in enumerate(tiles):
        sheet.paste(t, (i * a.tile, 0))
    sheet.save(a.out, quality=90)
    print("wrote", a.out, "order:", " | ".join(os.path.basename(p) for p in a.meshes))


def cmd_crisp(a):
    import pymeshlab
    m = trimesh.load(a.mesh, force="mesh", process=False)
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.asarray(m.vertices, np.float64), face_matrix=np.asarray(m.faces, np.int32)))
    ms.apply_coord_two_steps_smoothing(stepsmoothnum=a.steps, normalthr=a.normal_thr, stepnormalnum=20, stepfitnum=20)
    cm = ms.current_mesh()
    trimesh.Trimesh(cm.vertex_matrix(), cm.face_matrix(), process=False).export(a.out)
    print("wrote", a.out)


def cmd_stats(a):
    m = trimesh.load(a.mesh, force="mesh", process=False)
    print("faces %d watertight %s extents %s" % (len(m.faces), m.is_watertight, np.round(m.extents, 4).tolist()))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    def view(p):
        p.add_argument("--az", type=float, default=0.0)
        p.add_argument("--el", type=float, default=10.0)
        p.add_argument("--size", type=int, default=1024)
    p = sub.add_parser("front")
    p.add_argument("mesh")
    p.add_argument("out")
    view(p)
    p.set_defaults(fn=cmd_front)
    p = sub.add_parser("crop")
    p.add_argument("mesh")
    p.add_argument("--tap", required=True)
    p.add_argument("--radius", type=float, default=0.14)
    p.add_argument("--out", required=True)
    p.add_argument("--image")
    p.add_argument("--box")
    p.add_argument("--out-image")
    view(p)
    p.set_defaults(fn=cmd_crop)
    p = sub.add_parser("flatten")
    p.add_argument("image")
    p.add_argument("--box", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_flatten)
    p = sub.add_parser("relax")
    p.add_argument("mesh")
    p.add_argument("--tap", required=True)
    p.add_argument("--radius", type=float, default=0.07)
    p.add_argument("--mode", default="fill", choices=["fill", "smooth"])
    p.add_argument("--strength", default="normal", choices=sorted(facefix.ROUNDS))
    p.add_argument("--rounds", type=int, default=0, help="override the strength's number of rounds")
    p.add_argument("--out", required=True)
    view(p)
    p.set_defaults(fn=cmd_relax)
    p = sub.add_parser("closeup")
    p.add_argument("meshes", nargs="+")
    p.add_argument("--tap", required=True)
    p.add_argument("--zoom", type=float, default=5.0)
    p.add_argument("--tile", type=int, default=640)
    p.add_argument("--out", required=True)
    view(p)
    p.set_defaults(fn=cmd_closeup)
    p = sub.add_parser("crisp")
    p.add_argument("mesh")
    p.add_argument("--out", required=True)
    p.add_argument("--normal-thr", type=float, default=40.0)
    p.add_argument("--steps", type=int, default=3)
    p.set_defaults(fn=cmd_crisp)
    p = sub.add_parser("stats")
    p.add_argument("mesh")
    p.set_defaults(fn=cmd_stats)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
