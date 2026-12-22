"""Smooth band over the back of the neck: one even curve from the body's collar up to the neck (low-order outline per height). neckband.py JOINED HEAD OUT"""
import sys, time; sys.path.insert(0, "/home/user/img-to-3d/pod")
import numpy as np, trimesh, render, manifold3d as mf
from PIL import Image
t0 = time.time(); ld = lambda p: trimesh.load(p, force="mesh", process=False); J, H = ld(sys.argv[1]), ld(sys.argv[2]); Rt = render._rot(0, 10); hv = H.vertices @ Rt.T; lo, hi = hv.min(0), hv.max(0); s = hi - lo; nh = hv[hv[:, 1] < lo[1] + .06 * s[1]]; nc = (nh.min(0) + nh.max(0)) / 2; W = np.ptp(nh[:, 0])
def man(v, f): q = mf.Mesh(np.asarray(v, np.float32), np.asarray(f, np.uint32)); q.merge(); return mf.Manifold(q)
v = J.vertices @ Rt.T; M = man(v, J.faces); k = (np.abs(v - nc) < [1.2 * W, .3 * s[1], 1.2 * W]).all(1); loc = trimesh.Trimesh(v, J.faces[k[J.faces].all(1)], process=False); n = 180; th = np.arange(n) * 2 * np.pi / n          # th = 0: back
def outline(y, lim=.72):                                                                                     # outer radius per angle, limited to the neck itself
    seg = trimesh.intersections.mesh_plane(loc, [0, 1, 0], [0, y, 0])[:, :, [0, 2]] - nc[[0, 2]]; p = (seg[:, None, 0] + (seg[:, 1] - seg[:, 0])[:, None] * np.linspace(0, 1, 6)[None, :, None]).reshape(-1, 2); r = np.hypot(*p.T); a = np.mod(np.arctan2(p[:, 0], -p[:, 1]), 2 * np.pi); i = (a / (2 * np.pi) * n).astype(int) % n; R = np.full(n, np.nan); ok = r < lim * W; o = np.zeros(n); np.maximum.at(o, i[ok], r[ok]); R[o > 0] = o[o > 0]; return R / W
F = np.c_[np.ones(n), np.cos(th), np.sin(th), np.cos(2 * th), np.sin(2 * th)]; back = np.minimum(th, 2 * np.pi - th) < np.radians(125)
def fit(y0, y1, m=5, lim=.72):
    R = np.stack([outline(lo[1] + y * s[1], lim) for y in np.linspace(y0, y1, m)]); A = np.tile(F, (m, 1)); b = R.ravel(); g = np.isfinite(b) & np.tile(back, m); w = np.ones(g.sum())
    for _ in range(40): c = np.linalg.lstsq(A[g] * w[:, None], b[g] * w, rcond=None)[0]; e = b[g] - A[g] @ c; w = np.where(e > 0, 3.0, 1.0)                 # lies on the outer side of the bumps
    return F @ c
R1, R0 = fit(.036, .046, lim=1.05), fit(.105, .125); print("radius/W at the back: collar %.2f neck %.2f; sides collar %.2f/%.2f" % (R1[0], R0[0], R1[n // 4], R1[3 * n // 4])); R0 = np.minimum(R0, .50); R1 = np.clip(R1 - .07, R0 + .05, .95)
a = np.minimum(th, 2 * np.pi - th); fr = np.clip((np.radians(112) - a) / np.radians(50), 0, 1); fr = fr * fr * (3 - 2 * fr); rings = []; Y = np.linspace(.008, .30, 90)
for y in Y:
    t = np.clip((y - .036) / .10, 0, 1); R = R0 + (R1 - R0) * (1 - t) ** 2.6 + .012 - np.clip(.044 - y, 0, 1) * 9 - np.clip(y - .20, 0, 1) * 1.5; R = .30 + (R - .30) * fr; rings.append(np.c_[nc[0] + W * R * np.sin(th), np.full(n, lo[1] + y * s[1]), nc[2] - W * R * np.cos(th)])
V = np.vstack(rings + [[[nc[0], lo[1] + Y[0] * s[1], nc[2]], [nc[0], lo[1] + Y[-1] * s[1], nc[2]]]]); f = []; m = len(Y); i = np.arange(n); j = (i + 1) % n
for q in range(m - 1): f += [np.c_[q * n + i, q * n + j, (q + 1) * n + j], np.c_[q * n + i, (q + 1) * n + j, (q + 1) * n + i]]
f += [np.c_[np.full(n, m * n), j, i], np.c_[np.full(n, m * n + 1), (m - 1) * n + i, (m - 1) * n + j]]; f = np.vstack(f); B = man(V, f); B = B if B.volume() > 0 else man(V, f[:, ::-1]); print(B.status(), B.volume()); O = M + B
g = O.to_mesh(); q = trimesh.Trimesh(np.asarray(g.vert_properties)[:, :3], g.tri_verts, process=False)
import scipy.sparse as sp                                                                           # the body's saw-tooth collar edge: relax the back just below the rim
vv = np.asarray(q.vertices, float); yy_ = (vv[:, 1] - lo[1]) / s[1]; st = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1)); wt = st((.047 - yy_) / .012) * st((yy_ + .30) / .06) * st((nc[2] - vv[:, 2]) / (.25 * W)) * st((1.35 * W - np.abs(vv[:, 0] - nc[0])) / (.3 * W)); E = q.edges_unique; E = E[(wt[E] > 0).any(1)]; A_ = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (len(vv), len(vv))).tocsr(); dg = np.maximum(1, np.asarray(A_.sum(1))); v0 = vv.copy()
for i_ in range(24):
    for f_ in (.55, -.57): vv += f_ * wt[:, None] * ((A_ @ vv) / dg - vv)
print("relaxed", int((wt > 0).sum()), "largest shift / W %.3f" % (np.linalg.norm(vv - v0, axis=1).max() / W)); o = trimesh.Trimesh(vv @ Rt, q.faces, process=False); o.export(sys.argv[3]); print(len(o.faces), "watertight", o.is_watertight, round(time.time() - t0), "s")
Z = 600; im = Image.new("RGB", (Z * 4, Z * 2)); vv = o.vertices @ Rt.T; kk = (np.abs(vv - nc) < [3 * W, 1.0 * s[1], 3 * W]).all(1); o2 = trimesh.Trimesh(o.vertices, o.faces[kk[o.faces].all(1)], process=False); c0 = (nc + [0, .04 * s[1], 0]) @ Rt; J2 = trimesh.Trimesh(J.vertices, J.faces[k[J.faces].all(1)], process=False)
for q, (az, el) in enumerate(((180, 5), (140, 15), (220, 15), (180, -20), (0, 10), (45, 10), (-45, 10), (90, 5))): im.paste(render.render_view(o2, az=az, el=el, size=Z, ss=2, frame=(c0, W * (.95 if q < 4 else 1.4))), (q % 4 * Z, q // 4 * Z))
im.save("out7/neckband.jpg", quality=90)
