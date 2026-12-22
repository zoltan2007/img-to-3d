#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Round-7 experiment helpers (docs/spec-round7.md §7, §9). CPU only, except that `lines` prints work for the GPU worker.
Uses this project's own pod/facepick.py, render.py, score.py, printprep.py: the same code the page runs. No model code.

  export IMG3D_POD_DIR=/workspace/img-to-3d        # folder with facepick.py (default; falls back to ../../pod)
  r7.py detect CUTOUT.png ...                      box or `none`, seconds; draws the box in CUTOUT-box.jpg
  r7.py locate --cut C --mesh M --box x,y,w,h [--view V.json] --out F.json          also writes F.jpg (close-up)
  r7.py lines  --face F.json --image C --mesh M --seeds 45,46 --dir D [--steps N] [--guidance G] [--head-fine] [--full] [--tag T]
                                                   JSON lines for `worker_refine.py` (pipe them into it)
  r7.py tiles  --face F.json --mesh M --dir D --tags a45,a46 --out strip.jpg [--quiet]   strip + D/metrics.json
  r7.py post   D/a45-full.ply --src M --cut C --face F.json                            -> D/a45-full-rep.glb + numbers
  r7.py same   A.lat B.lat                         (venv B: needs torch) how far apart two latent files are
  r7.py headcrop --face F.json --mesh M --cut C --out-mesh H.glb --out-image H.png [--half 2.0]
                                                   E4: head only, photo cut the same way

A tag is the --tag letter(s) followed by the seed: a45 = a45.lat, a45-head.ply, a45-prev.ply, a45-full.ply.
`tiles --quiet` prints only which picture is which tag, so the faces can be judged before the numbers are seen.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.environ.get("IMG3D_POD_DIR", ""), "/workspace/img-to-3d", os.path.join(_HERE, "..", "..", "pod")):
    if _p and os.path.exists(os.path.join(_p, "facepick.py")):
        sys.path.insert(0, os.path.abspath(_p))
        break

FULL, PREVIEW = 1024, 256          # octree of the finished piece / of the coarse whole (app.PREVIEW_OCTREE)
DRIFT_MAX = 0.003                  # score.config()["guard_drift"]
HEAD_CUBE = 2.0                    # E4: half side of the cube, in face radii


def load(path):
    import trimesh
    return trimesh.load(path, force="mesh", process=False)


def rgba(path):
    from PIL import Image
    with Image.open(path) as im:
        return im.convert("RGBA")


def read(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def write(path, obj):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1)


def stem(path):
    return os.path.splitext(path)[0]


def cmd_detect(a):
    import facepick
    from PIL import Image, ImageDraw
    for p in a.cutouts:
        im, t = rgba(p), time.time()
        box = facepick.detect(im)
        secs = time.time() - t
        bg = Image.new("RGBA", im.size, (206, 208, 212, 255))
        bg.alpha_composite(im)
        bg = bg.convert("RGB")
        if box:
            x, y, w, h = box
            ImageDraw.Draw(bg).rectangle([x, y, x + w, y + h], outline=(225, 40, 40), width=max(3, im.width // 200))
        bg.save(stem(p) + "-box.jpg", quality=88)
        print("%s  %s  %.1f s" % (p, "none" if box is None else "%d,%d,%d,%d (%.1f %%)" % (
            tuple(box) + (facepick.box_pct(im, box),)), secs), flush=True)


def cmd_locate(a):
    import facepick
    box = [float(t) for t in a.box.split(",")]
    mesh, t = load(a.mesh), time.time()
    face = facepick.locate(mesh, rgba(a.cut), read(a.view) if a.view else None, box)
    if face is None:
        raise SystemExit("cannot place the face on the mesh (outlines do not match)")
    bounds, octree = facepick.head_bounds(mesh, face)
    face.update(box=box, bounds=bounds, octree=octree, head=facepick.head_sphere(mesh, face))
    write(a.out, face)
    facepick.tiles(mesh, face)[0].save(stem(a.out) + ".jpg", quality=90)
    print(json.dumps(face), "%.1f s" % (time.time() - t))


def cmd_lines(a):
    face = read(a.face)
    out = [{"cmd": "load"}]
    for seed in [int(t) for t in a.seeds.split(",")]:
        b = os.path.join(a.dir, "%s%d" % (a.tag, seed))
        r = {"cmd": "sample", "image": a.image, "mesh": a.mesh, "seed": seed, "latents": b + ".lat"}
        if a.steps:
            r["steps"] = a.steps
        if a.guidance is not None:
            r["guidance"] = a.guidance
        if a.head_fine:
            r.update(head=face["head"], head_fine=True)
        out.append(r)
        out.append({"cmd": "decode", "latents": b + ".lat", "out": b + "-head.ply", "octree": face["octree"],
                    "bounds": face["bounds"]})
        out.append({"cmd": "decode", "latents": b + ".lat", "out": b + "-prev.ply", "octree": PREVIEW})
        if a.full:
            out.append({"cmd": "decode", "latents": b + ".lat", "out": b + "-full.ply", "octree": FULL})
    out.append({"cmd": "shutdown"})
    for i, r in enumerate(out):
        print(json.dumps(dict({"id": i + 1}, **r)), flush=True)


def head_tile(d, tag, face, mesh):
    """-> (picture, depth map) of a candidate's head-box decode, or (None, None)."""
    import facepick
    p = os.path.join(d, tag + "-head.ply")
    m = facepick.decoded(p, face["bounds"], face["octree"], mesh) if os.path.exists(p) else None
    return (None, None) if m is None else facepick.tiles(m, face)


def in_box(m, face, mesh):
    """The part of a whole mesh that the head-box decode can contain. Without this, whatever stands behind the head box
    (shoulders, a base) counts as a difference between the preview and the finished piece."""
    import facepick
    import trimesh
    bc, k = facepick.us_frame(mesh)
    lo, hi = np.asarray(face["bounds"][:3]) / k + bc, np.asarray(face["bounds"][3:]) / k + bc
    v, f = np.asarray(m.vertices), np.asarray(m.faces)
    c = v[f].mean(1)
    return trimesh.Trimesh(v, f[((c >= lo) & (c <= hi)).all(1)], process=False)


def cmd_tiles(a):
    import facepick
    import score
    face, mesh, tags = read(a.face), load(a.mesh), a.tags.split(",")
    files, depths, rows = [], [], []
    for tag in tags:
        im, depth = head_tile(a.dir, tag, face, mesh)
        f = None
        if im is not None:
            f = os.path.join(a.dir, tag + "-tile.jpg")
            im.save(f, quality=90)
        prev = os.path.join(a.dir, tag + "-prev.ply")
        m = facepick.decoded(prev, 1.0, PREVIEW, mesh) if os.path.exists(prev) else None
        files.append(f)
        depths.append(depth)
        rows.append({"tag": tag, "drift": score.drift(mesh, m) if m is not None else None, "consensus": None})
    have = [i for i, x in enumerate(depths) if x is not None]
    for i, v in zip(have, facepick.consensus([depths[i] for i in have])):
        rows[i]["consensus"] = round(v, 4)
    dist = {"%s-%s" % (tags[i], tags[j]): round(facepick.dist(depths[i], depths[j]), 4)
            for n, i in enumerate(have) for j in have[n + 1:]}

    def bad(r):
        return r["drift"] is not None and max(r["drift"]["new"], r["drift"]["lost"]) > DRIFT_MAX
    facepick.strip(files, None, a.out, bad=() if a.quiet else [i for i, r in enumerate(rows) if bad(r)])
    mp = os.path.join(a.dir, "metrics.json")
    every = read(mp) if os.path.exists(mp) else {}
    every[os.path.basename(a.out)] = {"candidates": rows, "dist": dist}       # one entry per strip, nothing overwritten
    write(mp, every)
    for i, r in enumerate(rows):
        print("%d = %s%s" % (i + 1, r["tag"], "" if files[i] else "  (no head decode)"),
              "" if a.quiet else " drift %s consensus %s%s" % (r["drift"], r["consensus"], "  DRIFTED" if bad(r) else ""))
    if not a.quiet:
        for k, v in dist.items():
            print("dist %s %.4f" % (k, v))


def cmd_post(a):
    import app                                             # simplify() with the page's own flags
    import facepick
    import printprep
    import score
    face, src, t = read(a.face), load(a.src), time.time()
    m = facepick.decoded(a.ply, 1.0, FULL, src)
    if m is None:
        raise SystemExit("empty mesh")
    raw = len(m.faces)
    if raw > a.faces:
        m = app.simplify(m, a.faces)
    m, info = printprep.repair(m, faces_cap=a.faces, log=lambda *x: None)
    out = stem(a.ply) + "-rep.glb"
    m.export(out)
    d, tag = os.path.split(stem(a.ply))
    tag = tag[:-len("-full")] if tag.endswith("-full") else tag
    im = facepick.tiles(m, face)[0]
    depth = facepick.tiles(in_box(m, face, src), face)[1]
    im.save(os.path.join(d, tag + "-final-tile.jpg"), quality=90)
    ref = head_tile(d, tag, face, src)[1]
    sc = score.score_mesh(m, rgba(a.cut), "hunyuan21")
    print(json.dumps({"tag": tag, "faces_raw": raw, "faces": len(m.faces), "watertight": bool(m.is_watertight),
                      "drift": score.drift(src, m), "sil": sc.get("sil"), "score_error": sc.get("error"),
                      "tile_dist_preview_final": None if ref is None else round(facepick.dist(ref, depth), 4),
                      "secs": round(time.time() - t, 1), "out": out}))


def cmd_same(a):
    import torch
    x, y = (torch.load(p, map_location="cpu", weights_only=True) for p in (a.a, a.b))
    print("same cells:", bool(x["voxel_idx"].shape == y["voxel_idx"].shape and (x["voxel_idx"] == y["voxel_idx"]).all()))
    p, q = x["latents"].float(), y["latents"].float()
    if p.shape != q.shape:
        raise SystemExit("different sizes: %s %s" % (tuple(p.shape), tuple(q.shape)))
    d, sd = (p - q).abs(), float(p.std()) or 1.0
    print("max |difference| %.6f, mean %.6f (in latent standard deviations)" % (float(d.max()) / sd, float(d.mean()) / sd))


def cmd_headcrop(a):
    import cv2
    import facepick
    import render
    import trimesh
    from PIL import Image
    face, mesh, im = read(a.face), load(a.mesh), rgba(a.cut)
    c, r = np.asarray(face["centre"], float), float(face["radius"])
    v, f = np.asarray(mesh.vertices, float), np.asarray(mesh.faces)
    keep = (np.abs(v - c) <= a.half * r).all(1)[f].all(1)
    if not keep.any():
        raise SystemExit("no faces inside the head cube (is this mesh in the coarse mesh's frame? use the output of `post`)")
    head = trimesh.Trimesh(v, f[keep], process=False)
    head.remove_unreferenced_vertices()
    head.export(a.out_mesh)
    # photo: the box is `radius` wide on the model (facepick.locate), so pixels per model unit are known
    x, y, w, h = face["box"]
    half = a.half * 3 ** 0.5 * r                        # a square that holds the turned cube whatever the angle
    px = int(round(half * max(w, h) / r))
    cx, cy = int(round(x + w / 2)), int(round(y + h / 2))
    ex = {}
    render.render_view(head, face["az"], face["el"], 512, ss=1, extra=ex, frame=(c, half))
    mask = np.isfinite(ex["depth"]).astype(np.uint8) * 255
    mask = cv2.resize(mask, (2 * px, 2 * px), interpolation=cv2.INTER_LINEAR)
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))      # 6 px
    crop = np.array(im.crop((cx - px, cy - px, cx + px, cy + px)))      # outside the photo = transparent
    crop[..., 3] = (crop[..., 3].astype(np.uint16) * mask // 255).astype(np.uint8)
    ys, xs = np.nonzero(crop[..., 3] > 0)
    if not len(ys):
        raise SystemExit("the photo is empty at the head")
    crop = crop[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    k = 1024.0 / max(crop.shape[:2])
    out = Image.fromarray(crop).resize((max(1, round(crop.shape[1] * k)), max(1, round(crop.shape[0] * k))), Image.LANCZOS)
    sq = Image.new("RGBA", (1024, 1024), (0, 0, 0, 0))
    sq.paste(out, ((1024 - out.width) // 2, (1024 - out.height) // 2))
    sq.save(a.out_image)
    print("%s: %d faces; %s: head was %d px in the photo" % (a.out_mesh, len(head.faces), a.out_image, max(crop.shape[:2])))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, fn, *args, **opts):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        for x in args:
            p.add_argument("--" + x, required=True)
        return p
    add("detect", cmd_detect).add_argument("cutouts", nargs="+")
    add("locate", cmd_locate, "cut", "mesh", "box", "out").add_argument("--view", default=None)
    p = add("lines", cmd_lines, "face", "image", "mesh", "seeds", "dir")
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--guidance", type=float, default=None)
    p.add_argument("--head-fine", action="store_true")
    p.add_argument("--full", action="store_true")
    p.add_argument("--tag", default="")
    add("tiles", cmd_tiles, "face", "mesh", "dir", "tags", "out").add_argument("--quiet", action="store_true")
    p = add("post", cmd_post, "src", "cut", "face")
    p.add_argument("ply")
    p.add_argument("--faces", type=int, default=800000)
    p = add("same", cmd_same)
    p.add_argument("a")
    p.add_argument("b")
    add("headcrop", cmd_headcrop, "face", "mesh", "cut", "out-mesh", "out-image").add_argument(
        "--half", type=float, default=HEAD_CUBE, help="half side of the cube, in face radii")
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
