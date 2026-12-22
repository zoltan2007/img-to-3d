"""Put a head that was generated from a crop of the photo back on the body, using where the crop was in the photo."""
import sys, json, time
sys.path.insert(0, "/workspace/img-to-3d")
import numpy as np, trimesh, render, score
from PIL import Image
body_p, head_p, out = sys.argv[1:4]; OFF = np.array([633.0, 350.0])      # crop's top-left corner in the whole photo
def cam(mesh, rgba, view):
    """-> f(points) = (photo x px, photo y px, depth in photo px), R, px per model unit"""
    fr = score.photo_frame(rgba); full = np.asarray(mesh.vertices, float); v, f = score._light(full, np.asarray(mesh.faces), score.LIGHT_FACES)
    vs = score.view_search(fr["P"], v, f, view); n = fr["n"]; ps, px, py = fr["tf"]; k = min(1.0, 1024.0 / max(rgba.size)) * ps
    project, c, rad, R = render._camera(full, vs["az"], vs["el"], n, margin=.04); s, tx, ty = vs["tf"]; u = n * .92 / 2 / rad * s / k
    print("view", vs["az"], vs["el"], "iou %.3f" % vs["iou"], "px/unit %.1f" % u, flush=True)
    def f_(p):
        q = project(p); return np.c_[(q[:, 0] * s + tx - px) / k, (q[:, 1] * s + ty - py) / k, ((np.asarray(p) - c) @ R.T)[:, 2] * u]
    return f_, R, u, c
def load(p): return trimesh.load(p, force="mesh", process=False)
B, H = load(body_p), load(head_p); t0 = time.time()
fb, Rb, ub, cb = cam(B, Image.open("out7/fig-cut.png").convert("RGBA"), 0.0)
fh, Rh, uh, ch = cam(H, Image.open("out7/figh-in.png").convert("RGBA"), None)
hb, bb = fh(H.vertices), fb(B.vertices); hb[:, :2] += OFF
# depth: front surfaces of old and new head, one value per photo pixel
def front(p, lo, n):
    ij = np.floor(p[:, :2] - lo).astype(int); ok = ((ij >= 0) & (ij < n)).all(1); d = np.full((n, n), -np.inf); np.maximum.at(d, (ij[ok, 1], ij[ok, 0]), p[ok, 2]); return d
lo = OFF; n = 278; a, b = front(hb, lo, n), front(bb, lo, n); ok = np.isfinite(a) & np.isfinite(b); d = (b - a)[ok]
dz = np.median(d); print("depth shift px %.1f  spread p10/p90 %.1f %.1f" % (dz, *np.percentile(d - dz, [10, 90])))
hb[:, 2] += dz
origin = fb(cb[None])[0]
P = np.c_[(hb[:, 0] - origin[0]) / ub, -(hb[:, 1] - origin[1]) / ub, (hb[:, 2] - origin[2]) / ub] @ Rb + cb
N = trimesh.Trimesh(P, H.faces, process=False); N.export(out); chk = fb(N.vertices); print("check px error", np.abs(chk[:, :2] - hb[:, :2]).max(), "secs", round(time.time() - t0))
json.dump({"scale": uh / ub, "bounds": N.bounds.tolist()}, open(out + ".json", "w")); print("head scale", uh / ub, "bounds", N.bounds.round(3).tolist(), "old head face", json.load(open("out7/fig-face.json"))["centre"])
Z = 640; c = np.r_[N.bounds.mean(0)]; h = max(N.extents) * .75; o = Image.new("RGB", (Z * 3, Z * 2))
for r, m in enumerate((B, N)):
    for k, (az, el) in enumerate(((0, 10), (90, 5), (-45, 10))): o.paste(render.render_view(m, az=az, el=el, size=Z, ss=1, frame=(c, h)), (k * Z, r * Z))
o.save("out7/fit.jpg", quality=88)
