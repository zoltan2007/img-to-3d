"""Hair from the refined head, face and hat from the source head. The two surfaces nearly coincide, so the cut is almost invisible.
patchwork.py SOURCE REFINED T.npy OUT"""
import sys, time; sys.path.insert(0, "/home/user/img-to-3d/pod")
import numpy as np, trimesh, render, score, manifold3d as mf
from PIL import Image
t0 = time.time(); ld = lambda p: trimesh.load(p, force="mesh", process=False)
def man(m): m = trimesh.Trimesh(m.vertices, m.faces, process=True); return mf.Manifold(mf.Mesh(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32)))
Sm, Rf = ld(sys.argv[1]), ld(sys.argv[2]); Rf.apply_transform(np.load(sys.argv[3])); S = man(Sm); print(S.status())
rgba = Image.open("out7/figh-in.png").convert("RGBA"); A = ld("out7/figh-hunyuan21-46-1.glb"); fr = score.photo_frame(rgba); av, af = score._light(np.asarray(A.vertices, float), np.asarray(A.faces), score.LIGHT_FACES)
vs = score.view_search(fr["P"], av, af, None); ps, px, py = fr["tf"]; k = min(1.0, 1024 / max(rgba.size)) * ps; project, c, rd, Rm = render._camera(np.asarray(A.vertices, float), vs["az"], vs["el"], fr["n"], margin=.04); s, tx, ty = vs["tf"]; u = fr["n"] * .92 / 2 / rd * s / k
def cam(p): q = project(p); return np.c_[(q[:, 0] * s + tx - px) / k, (q[:, 1] * s + ty - py) / k, ((p - c) @ Rm.T)[:, 2] * u]
P0 = np.eye(4); base = cam(np.zeros((1, 3)))[0]; J = (cam(np.eye(3)) - base).T; inv = np.linalg.inv(J)          # the camera is orthographic: affine
def cyl(cx, cy, rx, ry, z0, z1, n=96):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False); q = np.r_[np.c_[cx + rx * np.cos(t), cy + ry * np.sin(t), np.full(n, z0)], np.c_[cx + rx * np.cos(t), cy + ry * np.sin(t), np.full(n, z1)]]
    return man(trimesh.convex.convex_hull((q - base) @ inv.T))
zf = cam(np.asarray(Sm.vertices, float)); sel = (abs(zf[:, 0] - 150) < 6) & (abs(zf[:, 1] - 185) < 6); z = zf[sel, 2].max(); print("face depth", z.round(1), "px/unit", round(u, 1))
ELL = [(153, 180, 60, 60, z - 62), (110, 117, 36, 38, z - 45), (50, 101, 34, 24, -75), (216, 84, 27, 22, -75)]          # face, hair clips, the two torn corners of the hat; back limit
face = mf.Manifold.batch_boolean([cyl(*e_, z + 90) for e_ in ELL], mf.OpType.Add)
T = np.load("out7/T-A.npy"); pl = ld("out7/head-placed2.glb"); cc = pl.bounds.mean(0); uu = max(pl.extents) * .56 / 280                 # brim plane y = 60.6 + .18x + .68z (px units) in this frame
g = np.array([-.18, 1, -.68]); nv = g @ T[:3, :3] / uu; off = 60.6 - g @ ((T[:3, 3] - cc) / uu); L = np.linalg.norm(nv); nv, off = nv / L, off / L - 3 / L
from scipy.spatial import cKDTree                                        # near the cut, lay the refined surface onto the source: no visible step
Rf = trimesh.Trimesh(Rf.vertices, Rf.faces, process=True); v = np.asarray(Rf.vertices, float); q = cam(v); el = np.min([np.where(q[:, 2] > z0, np.abs((np.hypot((q[:, 0] - a) / rx, (q[:, 1] - b) / ry) - 1) * min(rx, ry)), 99) for a, b, rx, ry, z0 in ELL], axis=0)
gap = np.minimum(el, np.abs(v @ nv - off) * u); wg = np.clip(1 - (gap - 1.5) / 11, 0, 1); wg = wg * wg * (3 - 2 * wg); near = np.nonzero(wg > 0)[0]; Sn = np.asarray(Sm.vertices, float); tri = Sn[np.asarray(Sm.faces)]
sp_, fi = trimesh.sample.sample_surface(Sm, 1500000, seed=0); fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); fn /= np.maximum(1e-12, np.linalg.norm(fn, axis=1))[:, None]
d, i = cKDTree(sp_).query(v[near], workers=-1); n_ = fn[fi[i]]; along = ((sp_[i] - v[near]) * n_).sum(1); same = (n_ * np.asarray(Rf.vertex_normals)[near]).sum(1) > .3; good = (d < .035) & same
import scipy.sparse as sp
E = Rf.edges_unique; N_ = len(v); A_ = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (N_, N_)).tocsr(); dl = np.zeros((N_, 4)); dl[near[good], :3] = (n_ * along[:, None])[good]; dl[near[good], 3] = 1; dl = np.c_[dl[:, :3], dl[:, 3]]
for _ in range(14): dl = .5 * dl + .5 * (A_ @ dl) / np.maximum(1, np.asarray(A_.sum(1)))             # one smooth shift for the whole neighbourhood: no torn faces
v2 = v + dl[:, :3] / np.maximum(dl[:, 3:], .15) * np.clip(dl[:, 3:] * 1.5, 0, 1) * wg[:, None]; R = man(trimesh.Trimesh(v2, Rf.faces, process=False)); print("laid on", int(good.sum()), "of", len(near), R.status())
low = lambda M, e=0.0: M.trim_by_plane(-nv, -(off + e))
zone = lambda M, e: low(M, e) - (face if e == 0 else face)
out = (S - (low(S) - face)) + (low(R, .003) - face); parts = out.decompose(); vol = [p.volume() for p in parts]; out = parts[int(np.argmax(vol))]; print("pieces", len(parts), "dropped volume %.5f" % (1 - max(vol) / sum(vol)))
m = out.to_mesh(); o = trimesh.Trimesh(m.vert_properties[:, :3], m.tri_verts, process=False); o.export(sys.argv[4]); print(len(o.faces), "watertight", o.is_watertight, round(time.time() - t0), "s")
