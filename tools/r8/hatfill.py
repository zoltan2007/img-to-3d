"""Fill the dent of the hat: smooth field towards the hat's convex hull; the outline in the photo's direction stays. hatfill.py IN OUT amount"""
import sys; sys.path.insert(0, "/workspace/img-to-3d")
import numpy as np, trimesh, render
from scipy.spatial import cKDTree
from scipy import ndimage as nd
src, out, HAT = sys.argv[1], sys.argv[2], float(sys.argv[3])
m = trimesh.load(src, force="mesh", process=False); m = trimesh.Trimesh(m.vertices, m.faces, process=True); v0 = np.asarray(m.vertices, float); v = v0.copy(); f = np.asarray(m.faces)
T = np.load("out7/T-A.npy"); pl = trimesh.load("out7/head-placed2.glb", force="mesh", process=False); c = pl.bounds.mean(0); u = max(pl.extents) * .56 / 280
q = ((np.c_[v, np.ones(len(v))] @ T.T)[:, :3] - c) / u; hgt = q[:, 1] - (60.6 + .18 * q[:, 0] + .68 * q[:, 2]); st = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
hat = hgt > 6; G = 700; lo = v[:, :2].min(0) - .05; k = G / (np.ptp(v[:, :2], axis=0).max() + .1); sv = lambda p: np.c_[(p[:, 0] - lo[0]) * k, G - (p[:, 1] - lo[1]) * k, p[:, 2]]
sil = nd.binary_dilation(render._raster(sv(v), f, G) >= 0, iterations=1); rng = np.random.default_rng(0)
for it in range(3):
    nn = trimesh.Trimesh(v, f, process=False).vertex_normals; hull = trimesh.convex.convex_hull(v[hat]); hs = trimesh.sample.sample_surface(hull, 200000, seed=0)[0]
    idx = rng.choice(np.nonzero(hat)[0], 9000, replace=False); d, i = cKDTree(hs).query(v[idx]); up = st(nn[idx] @ np.array([0, .75, -.66]), -.1, .4)
    if it == 0: d0 = d[up > .5].max()
    vec = (hs[i] - v[idx]) * up[:, None]; tr = cKDTree(v[idx]); dd, ii = tr.query(v[hat], k=160); w = np.exp(-(dd / .075) ** 2); fld = np.zeros_like(v); fld[hat] = (vec[ii] * w[..., None]).sum(1) / w.sum(1)[:, None]
    fld *= (HAT * st(hgt, 6, 40))[:, None]
    pr = v[idx]; fi = fld[idx]; a = np.ones(len(idx))                          # keep the outline: shrink where a point would leave it, smoothly
    for _ in range(10):
        p = sv(pr + fi * a[:, None]); ix = np.clip(p[:, :2].astype(int), 0, G - 1); bad = ~sil[ix[:, 1], ix[:, 0]]
        if not bad.any(): break
        a[bad] *= .5; a = np.minimum(a, a[tr.query(pr, k=12)[1]].mean(1))
    aa = np.zeros(len(v)); aa[hat] = (a[ii] * w).sum(1) / w.sum(1); v = v + fld * aa[:, None]
dn = cKDTree(trimesh.sample.sample_surface(trimesh.convex.convex_hull(v[hat]), 200000, seed=0)[0]).query(v[idx])[0][up > .5].max()
o = trimesh.Trimesh(v, f, process=False); o.export(out); print("hat dent %.1f %% -> %.1f %% of head height" % (100 * d0 / np.ptp(v[:, 1]), 100 * dn / np.ptp(v[:, 1])), o.is_watertight)
