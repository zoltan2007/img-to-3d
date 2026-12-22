"""Put a part that was generated from a crop of the photo back at its place. partfit.py BODY_FOR_JOIN NAME PART OUT"""
import sys, json, time
sys.path.insert(0, "/home/user/img-to-3d/pod")
import numpy as np, trimesh, render, score, cv2, os, pickle
from PIL import Image
name, part_p, out = sys.argv[1:4]; ld = lambda p: trimesh.load(p, force="mesh", process=False); full = Image.open("out7/fig-cut.png").convert("RGBA"); crop = Image.open(f"out7/part-{name}.png").convert("RGBA")
r = cv2.matchTemplate(np.array(full)[..., :3], np.array(crop)[..., :3], cv2.TM_SQDIFF, mask=(np.array(crop)[..., 3] > 200).astype(np.uint8)); OFF = np.array(cv2.minMaxLoc(r)[2], float); print("crop at", OFF, crop.size)
def cam(verts, faces, rgba, view):
    fr = score.photo_frame(rgba); v, f = score._light(verts, faces, score.LIGHT_FACES); vs = score.view_search(fr["P"], v, f, view, wide=view is None); n = fr["n"]; ps, px, py = fr["tf"]; k = min(1.0, 1024.0 / max(rgba.size)) * ps
    project, c, rad, R = render._camera(verts, vs["az"], vs["el"], n, margin=.04); s, tx, ty = vs["tf"]; u = n * .92 / 2 / rad * s / k; print("view", vs["az"], vs["el"], "iou %.3f" % vs["iou"], "px/unit %.1f" % u, flush=True)
    b = project(np.zeros((1, 3)))[0]; J = (project(np.eye(3)) - b)[:, :2].T; A = np.zeros((3, 3)); A[:2] = J * s / k; A[2] = R[2] * u; t = np.r_[(b[0] * s + tx - px) / k, (b[1] * s + ty - py) / k, -(R[2] @ c) * u]; return A, t
if os.path.exists("out7/bodycam.pkl"): Ab, tb = pickle.load(open("out7/bodycam.pkl", "rb"))
else: B = ld("out7/a45-full-rep.glb"); Ab, tb = cam(np.asarray(B.vertices, float), np.asarray(B.faces), full, 0.0); pickle.dump((Ab, tb), open("out7/bodycam.pkl", "wb"))
J = ld("out7/joinedZ.glb"); H = ld(part_p); Ah, th = cam(np.asarray(H.vertices, float), np.asarray(H.faces), crop, None); hb = H.vertices @ Ah.T + th; hb[:, :2] += OFF; bb = J.vertices @ Ab.T + tb
n = np.array(crop.size[::-1])
def front(p):
    ij = np.floor(p[:, [1, 0]] - OFF[::-1]).astype(int); ok = ((ij >= 0) & (ij < n)).all(1); d = np.full(n, -np.inf); np.maximum.at(d, (ij[ok, 0], ij[ok, 1]), p[ok, 2]); return d
a, b = front(hb), front(bb); ok = np.isfinite(a) & np.isfinite(b); d = (b - a)[ok]; dz = np.median(d); print("depth shift %.1f px, spread p10/p90 %.1f %.1f" % (dz, *np.percentile(d - dz, [10, 90]))); hb[:, 2] += dz
P = (hb - tb) @ np.linalg.inv(Ab).T; N = trimesh.Trimesh(P, H.faces, process=False)
if N.volume < 0: N.invert(); print("inverted")
N.export(out); print("bounds", N.bounds.round(3).tolist(), "photo box", hb.min(0).round(), hb.max(0).round())
Z = 560; c = N.bounds.mean(0); h = max(N.extents) * .75; o = Image.new("RGB", (Z * 3, Z * 2))
for r, m in enumerate((J, N)):
    for k, (az, el) in enumerate(((0, 10), (90, 5), (-60, 10))): o.paste(render.render_view(m, az=az, el=el, size=Z, ss=1, frame=(c, h)), (k * Z, r * Z))
o.save(f"out7/fit-{name}.jpg", quality=88)
