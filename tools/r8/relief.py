"""Shallow relief from the photo: what is only PAINT in the photo (iris, pupil, lashes, brows, emblem) becomes a height map that moves the front surface.
relief.py MESH(original head frame) OUT [px multiplier]"""
import sys, time; sys.path.insert(0, "/workspace/img-to-3d")
import numpy as np, trimesh, render, score, cv2
from PIL import Image
from scipy import ndimage as nd
src, out = sys.argv[1:3]; G = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0; t0 = time.time(); FINE = .45; EYE = float(sys.argv[4]) if len(sys.argv) > 4 else .5     # EYE: depth of eyes, lashes and mouth line
K = 4; rgba = Image.open("out7/figh-in.png").convert("RGBA"); W, H = rgba.size; Z = np.load("out7/masks.npz")
a = np.array(rgba.resize((W * K, H * K), Image.LANCZOS))[..., :3]; hsv = cv2.cvtColor(a, cv2.COLOR_RGB2HSV); V = hsv[..., 2].astype(float); S = hsv[..., 1].astype(float)
yy, xx = np.mgrid[:H * K, :W * K].astype(float); hmap = np.zeros(V.shape)
lash = Z["lash"]; ll, ln = nd.label(lash); lz = nd.sum(lash, ll, range(1, ln + 1)); lx = nd.center_of_mass(lash, ll, range(1, ln + 1)); half = [[i for i in range(ln) if (lx[i][1] > 160 * K) == side] for side in (False, True)]
lash = np.isin(ll, [i + 1 for g in half if g for i in [max(g, key=lambda j: lz[j])]]); l, n = nd.label(Z["iris"])
for i in range(1, n + 1):
    q = np.argwhere(l == i)[:, ::-1].astype(np.float32); (cx, cy), rad = cv2.minEnclosingCircle(q); w = q[:, 0].max() - q[:, 0].min(); r = w * .56; rv = r * 1.18; cy = q[:, 1].max() - rv * .97
    e = np.hypot((xx - cx) / r, (yy - cy) / rv); iris = (e < 1) & ~lash; ring = (e < 1) & (e > .86) & ~lash; pupil = np.hypot((xx - cx) / r, (yy - cy) / rv) < .42
    glint = np.hypot((xx - cx + r * .42) / r, (yy - cy + rv * .42) / rv) < .2
    hmap[iris] = -1.3; hmap[ring] = -2.2; hmap[pupil & ~lash] = -2.8; hmap[glint] = .4; print("eye", round(cx / K, 1), round(cy / K, 1), "r", round(r / K, 1))
hmap[lash] = 1.5; hmap[Z["mouth"]] = -.9; hmap[Z["cross"]] = 3.0
hmap = cv2.GaussianBlur(np.where(Z["cross"], 0, hmap * EYE), (0, 0), 1.8) + cv2.GaussianBlur(np.where(Z["cross"], hmap, 0), (0, 0), 1.3)
m = trimesh.load(src, force="mesh", process=False); m = trimesh.Trimesh(m.vertices, m.faces, process=True); v = np.asarray(m.vertices, float); f = np.asarray(m.faces)
if True:                                                                   # photo camera
    A = trimesh.load("out7/figh-hunyuan21-46-1.glb", force="mesh", process=False); fr = score.photo_frame(rgba); av, af = score._light(np.asarray(A.vertices, float), np.asarray(A.faces), score.LIGHT_FACES)
    vs = score.view_search(fr["P"], av, af, None); ps, px, py = fr["tf"]; k = min(1.0, 1024 / max(rgba.size)) * ps; project, c, rd, R = render._camera(np.asarray(A.vertices, float), vs["az"], vs["el"], fr["n"], margin=.04); s, tx, ty = vs["tf"]; u = fr["n"] * .92 / 2 / rd * s / k
def cam(p): q = project(p); return np.c_[(q[:, 0] * s + tx - px) / k, (q[:, 1] * s + ty - py) / k, ((p - c) @ R.T)[:, 2] * u]
def split(v, f, want, longest):
    """cut the long edges near `want` in half, without cracks (every face with a cut edge is divided along it)"""
    E = np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1); U, inv = np.unique(E, axis=0, return_inverse=True); inv = inv.reshape(-1, 3)
    cut = (want[U[:, 0]] | want[U[:, 1]]) & (np.linalg.norm(v[U[:, 0]] - v[U[:, 1]], axis=1) > longest); mid = np.full(len(U), -1); mid[cut] = len(v) + np.arange(cut.sum())
    v = np.vstack([v, (v[U[cut, 0]] + v[U[cut, 1]]) / 2]); m_ = mid[inv]; code = (m_ >= 0) @ [1, 2, 4]; out = [f[code == 0]]
    for sh, one, two in ((0, 1, 3), (1, 2, 6), (2, 4, 5)):
        r = [(sh + j) % 3 for j in range(3)]
        q = f[code == one][:, r]; e = m_[code == one][:, r]; out += [np.c_[q[:, 0], e[:, 0], q[:, 2]], np.c_[e[:, 0], q[:, 1], q[:, 2]]]
        q = f[code == two][:, r]; e = m_[code == two][:, r]; out += [np.c_[e[:, 0], q[:, 1], e[:, 1]], np.c_[q[:, 0], e[:, 0], q[:, 2]], np.c_[e[:, 0], e[:, 1], q[:, 2]]]
    q, e = f[code == 7], m_[code == 7]; out += [np.c_[q[:, 0], e[:, 0], e[:, 2]], np.c_[e[:, 0], q[:, 1], e[:, 1]], np.c_[e[:, 2], e[:, 1], q[:, 2]], e]
    return v, np.vstack(out)
near = cv2.dilate((np.abs(hmap) > .01).astype(np.uint8), np.ones((13, 13), np.uint8)).astype(float); zf = cam(v)[:, 2]
for _ in range(6):
    p = cam(v); want = (nd.map_coordinates(near, [p[:, 1] * K, p[:, 0] * K], order=0, mode="constant") > 0) & (p[:, 2] > np.median(zf)); n0 = len(f); v, f = split(v, f, want, FINE / u)
    if len(f) == n0: break
m = trimesh.Trimesh(v, f, process=False); print("faces", len(f), "watertight", m.is_watertight)
p = cam(v); view = R[2]
N = 3; sv = np.c_[p[:, 0] * N, p[:, 1] * N, p[:, 2]]; fid, depth = render._raster(sv, f, max(W, H) * N, with_depth=True)
ix = np.clip(sv[:, :2].astype(int), 0, max(W, H) * N - 1); dz = depth[ix[:, 1], ix[:, 0]] - p[:, 2]; vis = (dz < 1.5) & (fid[ix[:, 1], ix[:, 0]] >= 0) & ((np.asarray(m.vertex_normals) @ view) > .15)
eyes = (p[:, 0] > 100) & (p[:, 0] < 206) & (p[:, 1] > 138) & (p[:, 1] < 186)          # around the eyes: only the face itself, not hair in front of it
for lo, hi in ((100, 160), (160, 206)):
    g = eyes & vis & (p[:, 0] > lo) & (p[:, 0] <= hi) & (nd.map_coordinates((hmap < -.3 * EYE).astype(float), [p[:, 1] * K, p[:, 0] * K], order=0) > 0)
    if g.any(): vis &= ~(eyes & (p[:, 0] > lo) & (p[:, 0] <= hi) & (p[:, 2] > np.median(p[g, 2]) + 7))
hv = nd.map_coordinates(hmap, [p[:, 1] * K, p[:, 0] * K], order=1, mode="constant") * vis
print("moved", int((np.abs(hv) > .05).sum()), "of", len(v), "px per unit", round(u, 1)); v2 = v + view[None] * (hv * G / u)[:, None]; o = trimesh.Trimesh(v2, f, process=False); o.export(out); print("watertight", o.is_watertight, round(time.time() - t0), "s")
Q = 760; cc = np.array([.05, -.17, .3]); im = Image.new("RGB", (Q * 3, Q)); b = v.mean(0)
for i, (mm, az, fr_) in enumerate(((m, 0, (cc, .5)), (o, 0, (cc, .5)), (o, 12, (o.bounds.mean(0), 1.05)))): im.paste(render.render_view(mm, az=az, el=0, size=Q, ss=2, frame=fr_), (i * Q, 0))
im.save(out + ".jpg", quality=90)
