"""Exact meshes outside the transition, the blended field only inside it. fuse2.py FRONT BACK_ALIGNED BLEND OUT cutz band"""
import sys, numpy as np, trimesh, manifold3d as m3
ld = lambda p: trimesh.load(p, force="mesh", process=False)
def man(m): m = trimesh.Trimesh(m.vertices, m.faces, process=True); q = m3.Mesh(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32)); q.merge(); return m3.Manifold(q)
F, B, V = [ld(p) for p in sys.argv[1:4]]; cz, bd = float(sys.argv[5]), float(sys.argv[6]); y0 = F.bounds[0][1] + .22; V = trimesh.Trimesh(V.vertices, V.faces, process=True); trimesh.smoothing.filter_taubin(V, lamb=.5, nu=.53, iterations=8)
f, b, v = man(F), man(B), man(V); print(f.status(), b.status(), v.status()); L = 6.0; e = .001
def box(y=None, z=None): lo, hi = [-L] * 3, [L] * 3; 
def bx(y0_, y1_, z0_, z1_): return m3.Manifold.cube([2 * L, y1_ - y0_, z1_ - z0_]).translate([-L, y0_, z0_])
Fz = bx(-L, L, cz + bd / 2 - e, L) + bx(-L, y0 + e, -L, cz + bd / 2); Bz = bx(y0 + .12 - e, L, -L, cz - bd / 2 + e); Vz = bx(-L, L, -L, L) - bx(-L, L, cz + bd / 2, L) - bx(-L, y0, -L, L) - bx(y0 + .12, L, -L, cz - bd / 2)
o = (f ^ Fz) + (b ^ Bz) + (v ^ Vz); cs = sorted(o.decompose(), key=lambda x: -x.volume()); print("pieces", [round(c.volume(), 6) for c in cs[:5]], len(cs)); m = cs[0].to_mesh(); t = trimesh.Trimesh(m.vert_properties[:, :3], m.tri_verts, process=False); t.export(sys.argv[4]); print(len(t.faces), t.is_watertight)
