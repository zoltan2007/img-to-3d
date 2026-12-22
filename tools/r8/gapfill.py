"""Fill the see-through sliver between the cheek and the hair beside the right eye, from behind: nothing in front changes. gapfill.py MESH OUT"""
import sys; sys.path.insert(0, "/home/user/img-to-3d/pod")
import numpy as np, trimesh, render, cv2, manifold3d as mf
from PIL import Image
from scipy import ndimage as nd
c_ = np.load("out7/headcam.npz"); J, b, u = c_["J"], c_["b"], float(c_["u"]); iJ = np.linalg.inv(J); m = trimesh.load(sys.argv[1], force="mesh", process=False); P = m.vertices @ J.T + b; S = 6; ox, oy, w, h = 184, 158, 38, 42
r = render._raster(np.c_[(P[:, 0] - ox) * S, (P[:, 1] - oy) * S, P[:, 2]], np.asarray(m.faces), h * S, with_depth=True); D = np.where(r[0] >= 0, r[1], 0)[:h * S, :w * S]; yy, xx = np.mgrid[:h * S, :w * S]; X, Y = (xx + .5) / S + ox, (yy + .5) / S + oy
lo = nd.gaussian_filter(nd.minimum_filter(D, 5 * S), 1.2 * S); top = np.minimum(lo, nd.minimum_filter(D, 5) - .7); poly = [(195, 166), (204, 164), (213, 164), (212, 176), (208, 186), (200, 191), (192, 190), (194, 180)]
def man(v, f): q = mf.Mesh(np.asarray(v, np.float32), np.asarray(f, np.uint32)); q.merge(); return mf.Manifold(q)
vi = np.arange(X.size).reshape(X.shape); q0, q1, q2, q3 = vi[:-1, :-1].ravel(), vi[:-1, 1:].ravel(), vi[1:, 1:].ravel(), vi[1:, :-1].ravel(); t = np.r_[np.c_[q0, q1, q2], np.c_[q0, q2, q3]]; N = vi.size; rim = np.r_[vi[0, :-1], vi[:-1, -1], vi[-1, :0:-1], vi[:0:-1, 0]]; rn = np.roll(rim, -1)
v = np.r_[np.c_[X.ravel(), Y.ravel(), top.ravel()], np.c_[X.ravel(), Y.ravel(), top.ravel() - 24]]; f = np.r_[t, t[:, ::-1] + N, np.c_[rn, rim, rim + N], np.c_[rn, rim + N, rn + N]]; s = man(v, f); s = s if s.volume() > 0 else man(v, f[:, ::-1]); s = s ^ mf.Manifold.extrude(mf.CrossSection([poly], mf.FillRule.EvenOdd), 600).translate([0, 0, -300])
M = man(P, np.asarray(m.faces)[:, ::-1]); O = M + s; ps = sorted(O.decompose(), key=lambda q: -q.volume()); print("added", round(O.volume() - M.volume()), "pieces", len(ps)); g = ps[0].to_mesh(); o = trimesh.Trimesh((np.asarray(g.vert_properties)[:, :3] - b) @ iJ.T, np.asarray(g.tri_verts)[:, ::-1], process=False); o.export(sys.argv[2]); print("watertight", o.is_watertight)
k = lambda q: trimesh.Trimesh(q.vertices, q.faces[(np.abs(q.vertices @ J.T + b - [202, 178, 45]) < 50)[q.faces].all((1, 2))], process=False); a_, b_ = k(m), k(o); c = (np.array([202, 178, 45]) - b) @ iJ.T; Z = 480; im = Image.new("RGB", (Z * 4, Z * 2))
for i, (az, el) in enumerate(((0, 0), (30, 5), (50, 10), (-30, 0))):
    for j, q in enumerate((a_, b_)): im.paste(render.render_view(q, az=az, el=el, size=Z, ss=2, frame=(c, 24 / u)), (i * Z, j * Z))
im.save("out7/gapfill.jpg", quality=90)
