"""Swap the lamp: cut the old one off its pole, slide the new one onto the pole, carve the honeycomb grid. lampjoin.py BODY LAMP(placed) OUT"""
import sys, pickle, time; sys.path.insert(0, "/home/user/img-to-3d/pod")
import numpy as np, trimesh, render, manifold3d as mf
from PIL import Image
t0 = time.time(); Ab, tb = pickle.load(open("out7/bodycam.pkl", "rb")); iA = np.linalg.inv(Ab); ld = lambda p: trimesh.load(p, force="mesh", process=False)
def man(v, f): m = trimesh.Trimesh(v, f, process=True); q = mf.Mesh(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32)); q.merge(); return mf.Manifold(q)
def tri(M): q = M.to_mesh(); return trimesh.Trimesh(q.vert_properties[:, :3], q.tri_verts, process=False)
flip = np.sign(np.linalg.det(Ab)); fx = lambda f: f if flip > 0 else np.asarray(f)[:, ::-1]                    # work in photo pixels: x right, y down, z towards the viewer
B = ld(sys.argv[1]); L = ld(sys.argv[2]); Bp = man(B.vertices @ Ab.T + tb, fx(B.faces)); Lp = man(L.vertices @ Ab.T + tb, fx(L.faces)); print("solids", Bp.status(), Lp.status(), flip)
def ring(M, x, z0=-1e9):                                                    # centre of the rod's section at x
    cs = M.rotate([0, 90, 0]) if 0 else None; s = trimesh.intersections.mesh_plane(tri(M), [1, 0, 0], [x, 0, 0]).reshape(-1, 3); s = s[(s[:, 1] > 200) & (s[:, 1] < 330) & (s[:, 2] > z0)]; return s
ps = sorted(Bp.decompose(), key=lambda s: -s.volume()); [print("  body piece vol %.0f" % q.volume(), np.round(q.bounding_box()).tolist()) for q in ps[:6]]
R, old = ps[0], [q for q in ps[1:] if q.volume() > 1e6]; print("old lamp pieces", len(old))
for x in (940, 960, 975, 985, 995): g = ring(R, x); print("  boom at", x, (g.min(0).round(), g.max(0).round()) if len(g) else None)
CUT = 962.0; stub = ring(Lp, 985); stub = stub[stub[:, 1] < 300]; pole = ring(R, CUT); cs, cp = (stub.min(0) + stub.max(0)) / 2, (pole.min(0) + pole.max(0)) / 2; print("stub", cs.round(1), "boom", cp.round(1))
R = R - mf.Manifold.cube([200, 130, 400]).translate([CUT, 200, float(cp[2]) - 60]).trim_by_plane([0, -1, 0], -330.0); ps2 = sorted(R.decompose(), key=lambda s: -s.volume()); R = ps2[0]; print("after boom cut", [round(p.volume()) for p in ps2[:4]])
sh = cp - cs; sh[0] = 0; sh[1] += 5; Lp = Lp.translate(sh.tolist()); print("shift px", sh.round(1), "lamp box", np.round(Lp.bounding_box()).tolist())
# honeycomb
lens_c = np.array([1134.0, 468.0 + sh[1]]); t = tri(Lp); fid, dep = render._raster(np.c_[(t.vertices[:, 0] - 900) * 2, (t.vertices[:, 1] - 230) * 2, t.vertices[:, 2]], np.asarray(t.faces), 1000, with_depth=True)
yy, xx = np.mgrid[:1000, :1000]; X, Y = xx / 2 + 900, yy / 2 + 230; m = (np.hypot((X - lens_c[0]) / 50, (Y - lens_c[1]) / 46) < 1) & (fid >= 0); A = np.c_[X[m], Y[m], np.ones(m.sum())]; w = np.ones(m.sum(), bool)
for _ in range(6): co = np.linalg.lstsq(A[w], dep[m][w], rcond=None)[0]; w = np.abs(A @ co - dep[m]) < 4
n = np.array([-co[0], -co[1], 1]); n /= np.linalg.norm(n); print("lens plane", co.round(3), "fit share %.2f" % w.mean(), "normal", n.round(2))
D = X * co[0] + Y * co[1] + co[2]; on = (fid >= 0) & (np.abs(dep - D) < 5) & (np.hypot(X - lens_c[0], Y - lens_c[1]) < 110); from scipy import ndimage as nd; lab, k = nd.label(on); on = lab == lab[int((lens_c[1] - 230) * 2), int((lens_c[0] - 900) * 2)]
e1 = np.cross([0, 1, 0], n); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1); q = np.c_[X[on], Y[on], D[on]]; uv = np.c_[q @ e1, q @ e2]; lo, hi = np.percentile(uv, [1, 99], axis=0); c2 = (lo + hi) / 2; rad = (hi - lo).min() / 2; c3 = c2[0] * e1 + c2[1] * e2 + n * (n @ np.array([0, 0, co[2]])); print("lens centre", c3.round(1), "radius px", rad.round(1), (hi - lo).round(1))
pitch = 2 * rad / 12.5; wall = 3.0; hr = (pitch - wall) / np.sqrt(3); holes = []; M4 = np.c_[e1, e2, n, c3]; pr = mf.Manifold.cylinder(24, hr, hr, 6).translate([0, 0, -7])
for i in range(-9, 10):
    for j in range(-9, 10):
        a, b = j * pitch * np.sqrt(3) / 2, (i + (j % 2) / 2) * pitch
        if np.hypot(a, b) < rad - pitch * .62: holes.append(pr.translate([a, b, 0]))
V = mf.Manifold.batch_boolean(holes, mf.OpType.Add).transform(M4[:3]); v0 = Lp.volume(); Lp = Lp - V; print("cells", len(holes), "pitch px %.1f" % pitch, "carved", round(v0 - Lp.volume()))
e0 = ring(R, CUT - 22); e0 = (e0.min(0) + e0.max(0)) / 2; e1_ = ring(R, CUT - 4); e1_ = (e1_.min(0) + e1_.max(0)) / 2; rod = [(CUT - 22, e0[1], e0[2], 16.0), (CUT - 2, (e1_[1] + cp[1]) / 2, (e1_[2] + cp[2]) / 2, 16.5)]                                    # thicker rod up to the first knob: the lamp's own is only 1.2 mm at 150 mm
for x in (985, 1005, 1025, 1045): g = ring(Lp, x); g = g[g[:, 1] < 300]; g = (g.min(0) + g.max(0)) / 2; rod.append((x, g[1], g[2], float(np.interp(x, [950, 1045], [17, 14.6]))))
balls = [mf.Manifold.sphere(q[3], 64).translate([float(c) for c in q[:3]]) for q in rod]; sleeve = mf.Manifold.batch_boolean([mf.Manifold.batch_hull([p_, q_]) for p_, q_ in zip(balls, balls[1:])], mf.OpType.Add); print("rod", np.round(rod, 1).tolist())
ov = (R ^ Lp); print("lamp inside the body px3", [(round(o.volume()), np.round(o.bounding_box()).tolist()) for o in ov.decompose() if o.volume() > 50][:8])
O = mf.Manifold.batch_boolean([R, Lp, sleeve], mf.OpType.Add); ps = sorted(O.decompose(), key=lambda s: -s.volume()); print("result pieces", [round(p.volume()) for p in ps[:5]]); O = ps[0]
o = tri(O); o = trimesh.Trimesh((o.vertices - tb) @ iA.T, fx(o.faces), process=False); o.export(sys.argv[3]); print(len(o.faces), "watertight", o.is_watertight, "vol", round(o.volume, 4), round(time.time() - t0), "s")
c = (np.array([1090, 480, cp[2]]) - tb) @ iA.T; h = 300 / np.linalg.norm(Ab[0]); Z = 640; im = Image.new("RGB", (Z * 3, Z * 2))
for i, (az, el, k) in enumerate(((0, 10, 1), (60, 10, 1), (-60, 10, 1), (180, 10, 1), (0, 10, .42), (0, 10, 4))): im.paste(render.render_view(o, az=az, el=el, size=Z, ss=2, frame=(c, h * k)), (i % 3 * Z, i // 3 * Z))
im.save("out7/lampjoin.jpg", quality=90)
