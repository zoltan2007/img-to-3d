"""Fill the flat ledge where the new neck stands on the body's collar: morphological closing of a small box (back half only). collar.py JOINED HEAD OUT [radius share]"""
import sys, time; sys.path.insert(0, "/workspace/img-to-3d")
import numpy as np, trimesh, render, manifold3d as m3
from scipy import ndimage as nd
from skimage import measure
from PIL import Image
t0 = time.time(); ld = lambda p: trimesh.load(p, force="mesh", process=False); J, H = ld(sys.argv[1]), ld(sys.argv[2]); rad = float(sys.argv[4]) if len(sys.argv) > 4 else .06
Rt = render._rot(0, 10); h = H.vertices @ Rt.T; lo, hi = h.min(0), h.max(0); s = hi - lo; nh = h[h[:, 1] < lo[1] + .06 * s[1]]; nc = (nh.min(0) + nh.max(0)) / 2; W = np.ptp(nh[:, 0])
b0 = np.array([nc[0] - .75 * W, lo[1] - .10 * s[1], nc[2] - 1.0 * W]); b1 = np.array([nc[0] + .75 * W, lo[1] + .16 * s[1], nc[2] + .1 * W])
def man(m): m = trimesh.Trimesh(m.vertices, m.faces, process=True); q = m3.Mesh(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32)); q.merge(); return m3.Manifold(q)
v = J.vertices @ Rt.T; M = man(trimesh.Trimesh(v, J.faces, process=False)); print(M.status()); n = 150; p = (b1 - b0).max() / n; r = rad * s[1] / p; pad = int(r) + 3
g0 = b0 - pad * p; dim = np.ceil((b1 - b0) / p).astype(int) + 2 * pad; 
box = m3.Manifold.cube((dim * p).tolist()).translate(g0.tolist()); part = M ^ box; pm = part.to_mesh(); pv, pf = np.asarray(pm.vert_properties[:, :3], float), np.asarray(pm.tri_verts)
# parity fill along y: rasterise crossings
xs = g0[0] + (np.arange(dim[0]) + .5) * p + 1e-7; zs = g0[2] + (np.arange(dim[2]) + .5) * p + 1e-7; T = pv[pf]; cnt = np.zeros((dim[0], dim[1] + 1, dim[2]), np.int32)
mn, mx = T.min(1), T.max(1)
for t, a, b in zip(T, mn, mx):
    i0, i1 = np.searchsorted(xs, a[0]), np.searchsorted(xs, b[0]); k0, k1 = np.searchsorted(zs, a[2]), np.searchsorted(zs, b[2])
    if i0 == i1 or k0 == k1: continue
    X, Z_ = np.meshgrid(xs[i0:i1], zs[k0:k1], indexing="ij"); e1, e2 = t[1] - t[0], t[2] - t[0]; det = e1[0] * e2[2] - e1[2] * e2[0]
    if abs(det) < 1e-14: continue
    dx, dz = X - t[0, 0], Z_ - t[0, 2]; U = (dx * e2[2] - dz * e2[0]) / det; V = (e1[0] * dz - e1[2] * dx) / det; q = (U >= 0) & (V >= 0) & (U + V < 1)
    if q.any():
        y = t[0, 1] + U[q] * e1[1] + V[q] * e2[1]; ky = np.clip(np.ceil((y - g0[1]) / p - .5).astype(int), 0, dim[1]); I, Kk = np.nonzero(q); np.add.at(cnt, (I + i0, ky, Kk + k0), 1)
occ = (np.cumsum(cnt, axis=1)[:, :-1] % 2).astype(bool); print("filled", occ.mean().round(3), "radius vox", round(r, 1), dim)
d = nd.distance_transform_edt(~occ); dil = d <= r; cl = nd.distance_transform_edt(dil) > r                      # closing by a ball
keep = np.zeros_like(cl); q = pad; keep[q:-q, q:-q, q:-q] = True; zz = g0[2] + (np.arange(dim[2]) + .5) * p; tz = np.clip((nc[2] - .05 * W - zz) / (.45 * W), 0, 1); add = cl & keep & (d <= (r * tz)[None, None, :]);        # thins out to nothing towards the front
yy = g0[1] + (np.arange(dim[1]) + .5) * p; ty = np.clip((yy - b0[1]) / (.05 * s[1]), 0, 1) * np.clip((b1[1] - yy) / (.04 * s[1]), 0, 1); add &= d <= (r * ty)[None, :, None]; f = nd.gaussian_filter(add.astype(float), 1.2)
vv, ff, _, _ = measure.marching_cubes(np.pad(f, 1), .5); vv = (vv - 1 + .5) * p + g0; A = man(trimesh.Trimesh(vv, ff[:, ::-1], process=False)); 

o = M + A; cs = sorted(o.decompose(), key=lambda x: -x.volume()); o = m3.Manifold.batch_boolean([c for c in cs if c.volume() > 2e-6], m3.OpType.Add); m = o.to_mesh(); m = trimesh.Trimesh(m.vert_properties[:, :3] @ Rt, m.tri_verts, process=False); m.export(sys.argv[3])
print("added", round(o.volume() - M.volume(), 7), "watertight", m.is_watertight, len(m.faces), round(time.time() - t0), "s"); Z = 640; c = H.bounds.mean(0); hh = max(H.extents); im = Image.new("RGB", (Z * 4, Z))
for i, (x, az) in enumerate(((J, 180), (m, 180), (m, -120), (m, 0))): im.paste(render.render_view(x, az=az, el=10, size=Z, ss=2, frame=(c - [0, hh * .42, 0], hh * .42)), (i * Z, 0))
im.save("out7/collar.jpg", quality=90)
