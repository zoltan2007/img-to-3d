"""The two torn spots of the hat: old lumps cut away, hat surface continued smoothly (thin plate), then hole, laces, frayed rim and badge drawn on it from curves read off the photo.
hatpatch.py MESH OUT"""
import sys, time; sys.path.insert(0, "/home/user/img-to-3d/pod")
import numpy as np, trimesh, render, cv2, manifold3d as mf, scipy.sparse as sp, scipy.sparse.linalg as sl
from PIL import Image
from scipy import ndimage as nd
from scipy.interpolate import CubicSpline, RectBivariateSpline
t0 = time.time(); c_ = np.load("out7/headcam.npz"); J, b, u = c_["J"], c_["b"], float(c_["u"]); iJ = np.linalg.inv(J); S = 6; rng = np.random.default_rng(3)
m = trimesh.load(sys.argv[1], force="mesh", process=False); P = m.vertices @ J.T + b; flip = lambda f: np.asarray(f)[:, ::-1]
def man(v, f): q = mf.Mesh(np.asarray(v, np.float32), np.asarray(f, np.uint32)); q.merge(); return mf.Manifold(q)
def curve(p, n=160): p = np.array(p, float); t = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; return CubicSpline(t, p)(np.linspace(0, t[-1], n))
# patch / known: in the frame turned by th degrees about the vertical axis (so the hat side faces the viewer); hole / laces / fray: photo px, carried over to that frame
SPOTS = [dict(th=55, o=(34, 44), wh=(100, 88), edge=[(48, 101.5), (58, 98), (100, 82), (126, 76)], known=[[(48, 56), (70, 48), (128, 48), (130, 74), (122, 77), (108, 73), (97, 71.5), (80, 72.5), (68, 73), (62, 76), (60, 86), (57, 95), (57, 101), (50, 102), (48, 90)]],
              patch=[(58.5, 98), (55, 89), (54, 80), (57, 67), (68, 57), (98, 57), (112, 64), (127, 73), (122, 81), (107, 90), (95, 100), (85, 108.5), (76, 113), (68, 113.5), (62, 107)], soften=((60.5, 105, -10), 13, 2.4),
              hole=[(55, 76), (62, 69.5), (72, 66), (73, 75), (71.5, 85), (72, 94), (62, 100.5), (54, 107), (49.5, 109.5), (48.5, 105), (52.5, 99), (53, 90), (52.5, 82)],
              laces=[([(53.5, 83.5), (60, 78), (71, 70)], 3.0), ([(53, 91.5), (61, 85.5), (72.5, 78.5)], 4.4), ([(52, 101), (61, 97), (72, 92)], 3.8), ([(50, 108), (58, 102.5), (71, 94)], 2.8)],
              fray=[([(77, 60), (68, 64), (59, 69), (53.5, 75), (50.5, 82), (50.5, 90), (50, 97), (47.8, 103), (47.8, 107), (49.5, 111)], 4.6), ([(76, 62), (75.5, 68), (75, 77), (73.5, 86), (74, 93)], 3.8)]),
         dict(th=-55, o=(56, 34), wh=(112, 74), known=[[(62, 40), (110, 40), (150, 56), (166, 72), (166, 90), (151, 94), (138, 94), (136, 91), (147, 86), (149, 80), (142, 67), (130, 60), (112, 58), (98, 59), (88, 66), (82, 73), (62, 74)]],
              edge=[(56, 78), (78, 79), (104, 86), (122, 91.5), (170, 95)], patch=[(77, 76), (86, 64), (98, 56), (114, 55), (132, 57), (146, 65), (152, 77), (149, 86), (138, 90), (126, 94.5), (118, 95.5), (104, 92), (92, 87), (78, 81.5)], turned=True,
              hole=[(84, 78.5), (92, 72), (102, 67), (113, 66), (121, 72), (122, 80), (116, 87), (106, 88), (95, 84)],
              laces=[([(90, 75), (97, 80), (105, 87)], 3.0), ([(94, 72), (105, 77), (116, 85)], 4.0), ([(101, 68.5), (111, 73.5), (120, 80)], 3.6), ([(110, 67), (116, 70), (121, 74)], 2.8)],
              fray=[([(80, 79), (88, 73.5), (97, 68), (106, 64), (115, 63), (122, 67)], 3.6), ([(123, 68), (125.5, 75), (123, 83), (116, 89.5), (106, 90.5)], 4.0)])]
P0 = P
def soften(M, c, rad, sg, h=.22):
    """Round every sharp edge inside a small ball: voxels, blur, surface again; the ball's outside is untouched."""
    from skimage import measure
    n_ = int(2 * (rad + 4) / h); c = np.array(c, float); o0 = c - (rad + 4); L = M ^ mf.Manifold.cube([n_ * h] * 3).translate(o0.tolist()); V = np.zeros((n_, n_, n_), np.float32)
    for k_ in range(n_):
        im_ = np.zeros((n_, n_), np.uint8); q_ = [np.round((np.asarray(a_) - o0[:2]) / h * 16 - 8).astype(np.int32) for a_ in L.slice(o0[2] + (k_ + .5) * h).to_polygons()]
        if q_: cv2.fillPoly(im_, q_, 1, shift=4)
        V[k_] = im_
    ax_ = (np.arange(n_) + .5) * h - (rad + 4); rr_ = np.sqrt(ax_[:, None, None] ** 2 + ax_[None, :, None] ** 2 + ax_[None, None, :] ** 2) / rad; G_ = nd.gaussian_filter(V, .4 / h, mode="nearest")
    for s_, a_ in ((sg * .4, .92), (sg * .7, .78), (sg, .62)): w_ = np.clip((a_ - rr_) / .16, 0, 1); G_ = G_ * (1 - w_) + nd.gaussian_filter(V, s_ / h, mode="nearest") * w_                     # fades out towards the ball's surface
    G_ = np.pad(G_, 1); v_, f_, _, _ = measure.marching_cubes(G_, .5); v_ = (v_[:, ::-1] - .5) * h + o0; B_ = man(v_, f_); B_ = B_ if B_.volume() > 0 else man(v_, f_[:, ::-1]); ball = mf.Manifold.sphere(rad, 96).translate(c.tolist()); print("soften", B_.status(), "volume", round((M ^ ball).volume()), "->", round((B_ ^ ball).volume())); return (M - ball) + (B_ ^ ball)
out = man(P, flip(m.faces))
for e in SPOTS:
    t_ = np.radians(e["th"]); Rt = np.array([[np.cos(t_), 0, np.sin(t_)], [0, 1, 0], [-np.sin(t_), 0, np.cos(t_)]]); P = P0 @ Rt.T; out = out.transform(np.c_[Rt, np.zeros(3)])
    ox, oy = e["o"]; w, h = e["wh"]; yy, xx = np.mgrid[:h * S, :w * S]; X, Y = (xx + .5) / S + ox, (yy + .5) / S + oy; loc = lambda p: (np.asarray(p, float) - (ox, oy)) * S; g = lambda x, s: nd.gaussian_filter(np.asarray(x, float), s * S)
    def poly(p): q = np.zeros(X.shape, np.uint8); cv2.fillPoly(q, [np.round(loc(p) * 16).astype(np.int32)], 1, shift=4); return q > 0
    def dist(p): p = curve(p, 240); from scipy.spatial import cKDTree; d, i = cKDTree(p).query(np.c_[X.ravel(), Y.ravel()], workers=-1); return d.reshape(X.shape), i.reshape(X.shape) / 239
    r = render._raster(np.c_[(P[:, 0] - ox) * S, (P[:, 1] - oy) * S, P[:, 2]], np.asarray(m.faces), max(w, h) * S, with_depth=True); D = np.where(r[0] >= 0, r[1], np.nan)[:h * S, :w * S]; val = nd.binary_erosion(np.isfinite(D), iterations=2)
    known = np.any([poly(k) for k in e["known"]], axis=0) & val; patch = poly(e["patch"]); q = np.stack([np.ones_like(X), X - ox - w / 2, Y - oy - h / 2], -1); co = np.linalg.lstsq(q[known][::11], D[known][::11], rcond=None)[0]; fit = q @ co
    k = 4; sm = lambda M: M[k // 2::k, k // 2::k]; Kn, Dn = sm(known), np.nan_to_num(sm(D - fit)); a, c = Kn.shape
    def second(n_): Q = sp.diags([np.ones(n_ - 1), -2 * np.ones(n_), np.ones(n_ - 1)], [-1, 0, 1]).tolil(); Q[0] = 0; Q[-1] = 0; return Q.tocsr()
    g1 = lambda n_: sp.diags([-np.ones(n_ - 1), np.ones(n_ - 1)], [0, 1], shape=(n_ - 1, n_)); Lx, Ly, Lxy = sp.kron(sp.eye(a), second(c)), sp.kron(second(a), sp.eye(c)), sp.kron(g1(a), g1(c)); W = sp.diags(np.where(Kn, 1.0, 1e-9).ravel())
    T = sl.spsolve((W + 40.0 * (Lx.T @ Lx + Ly.T @ Ly + 2 * Lxy.T @ Lxy)).tocsc(), W @ Dn.ravel()).reshape(a, c); T = RectBivariateSpline(np.arange(a) * k + k // 2, np.arange(c) * k + k // 2, T)(np.arange(h * S), np.arange(w * S)) + fit
    Xp = X * np.cos(t_) - T * np.sin(t_)                                    # photo x of every point of the new surface
    def carry(p):
        if e.get("turned"): return p
        r_ = []
        for px, py in p: row = int(np.clip((py - oy) * S, 0, h * S - 1)); r_.append((X[row, int(np.argmin(np.abs(Xp[row] - px)))], py))
        return r_
    hole = g(poly(curve(carry(e["hole"]) + carry(e["hole"])[:1])), .35); rel = -3.0 * hole
    for p, wd in e["laces"]: d, t = dist(carry(p)); hw = wd / 2 * (.75 + .25 * np.sin(np.pi * t)); rel = np.maximum(rel, np.where(d < hw, -1.6 + 2.0 * np.sqrt(np.clip(1 - (d / hw) ** 2, 0, 1)), -9))                     # rounded cords across the hole
    rel = g(rel, .22)
    for p, wd in e["fray"]:                                                 # a soft uneven roll with short tufts on both sides
        p = carry(p); pc = curve(p, 240); d, t = dist(p); L = np.hypot(*np.diff(pc, axis=0).T).sum(); wob = np.interp(t, np.linspace(0, 1, int(L / 2.2) + 2), rng.uniform(.8, 1.25, int(L / 2.2) + 2)); hw = wd / 2 * .85 * wob; H_ = np.where(d < hw, 1.5 * wob * np.sqrt(np.clip(1 - (d / hw) ** 2, 0, 1)), 0); tn = np.gradient(pc, axis=0); tn /= np.hypot(*tn.T)[:, None]
        for n_t, s_ in enumerate(np.linspace(.01, .99, int(L / .8))):
            i = int(s_ * 239); nn = np.array([-tn[i, 1], tn[i, 0]]) * (1 if n_t % 2 else -1); dr = nn + tn[i] * rng.uniform(-.9, .9); dr /= np.hypot(*dr); ln = wd * rng.uniform(.5, .8); A_ = pc[i]; pr = np.clip(((X - A_[0]) * dr[0] + (Y - A_[1]) * dr[1]) / ln, 0, 1); dd = np.hypot(X - A_[0] - pr * ln * dr[0], Y - A_[1] - pr * ln * dr[1]); r0 = rng.uniform(.75, 1.1); hh = r0 * (1 - .3 * pr); H_ = np.maximum(H_, np.where(dd < hh, 1.25 * hh * np.sqrt(np.clip(1 - (dd / hh) ** 2, 0, 1)), 0))
        rel = np.where(H_ > 0, np.maximum(rel, H_), rel)
    rel = g(rel, .2)
    kd = nd.distance_transform_edt(patch) / S; ww = np.clip(kd / 4, 0, 1); ww = ww * ww * (3 - 2 * ww); ix = nd.distance_transform_edt(~known, return_distances=False, return_indices=True); df = np.where(np.isfinite(D), D - T, 1e3); line = np.array(e["edge"], float); above = Y < np.interp(X, line[:, 0], line[:, 1]); close = (np.abs(df) < 5) & above; cw = g(close, .5); cor = g(np.where(close, df, 0), .25) / np.maximum(g(close, .25), .05) * np.clip(cw * 2 - .6, 0, 1); Tb = T + (1 - ww) * cor; Ht = Tb + rel
    vi = np.arange(X.size).reshape(X.shape); q0, q1, q2, q3 = vi[:-1, :-1].ravel(), vi[:-1, 1:].ravel(), vi[1:, 1:].ravel(), vi[1:, :-1].ravel(); top = np.r_[np.c_[q0, q1, q2], np.c_[q0, q2, q3]]; N = vi.size; rim = np.r_[vi[0, :-1], vi[:-1, -1], vi[-1, :0:-1], vi[:0:-1, 0]]; rn = np.roll(rim, -1)
    def slab(z0, z1): v = np.r_[np.c_[X.ravel(), Y.ravel(), z1.ravel()], np.c_[X.ravel(), Y.ravel(), z0.ravel()]]; f = np.r_[top, top[:, ::-1] + N, np.c_[rn, rim, rim + N], np.c_[rn, rim + N, rn + N]]; s = man(v, f); return s if s.volume() > 0 else man(v, f[:, ::-1])
    def prism(mask): cs = [cv2.approxPolyDP(q_, .1 * S, True)[:, 0] for q_ in cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0]]; return mf.Manifold.extrude(mf.CrossSection([((q_ + .5) / S + (ox, oy)).tolist() for q_ in cs if len(q_) > 2], mf.FillRule.EvenOdd), 600).translate([0, 0, -300])
    pr = prism(patch); out = (out - (slab(Ht, np.maximum(Ht, Tb) + 45) ^ pr)) + (slab(Ht - 26, Ht) ^ pr)
    if e.get("soften"): out = soften(out, *e["soften"])
    out = out.transform(np.c_[Rt.T, np.zeros(3)]); print("spot", e["o"], "surface z", np.percentile(Ht[patch], [2, 50, 98]).round(), out.status(), round(time.time() - t0), "s")
ps = sorted(out.decompose(), key=lambda s: -s.volume()); print("pieces", [round(p.volume(), 1) for p in ps[:4]]); G = ps[0].to_mesh(); o = trimesh.Trimesh((np.asarray(G.vert_properties)[:, :3] - b) @ iJ.T, flip(G.tri_verts), process=False); o.export(sys.argv[2]); C = lambda x, y, z: (np.array([x, y, z]) - b) @ iJ.T; print(len(o.faces), "watertight", o.is_watertight, round(time.time() - t0), "s")
if len(sys.argv) > 3:                                                                               # quick look at the corner only
    k_ = (np.abs((o.vertices @ J.T + b) - [50, 105, 20]) < 45).all(1); o2 = trimesh.Trimesh(o.vertices, o.faces[k_[o.faces].all(1)], process=False); im = Image.new("RGB", (1500, 500))
    for i, (az, el) in enumerate(((0, 0), (-35, 0), (-60, -15))): im.paste(render.render_view(o2, az=az, el=el, size=500, ss=2, frame=(C(52, 104, 20), 20 / u)), (i * 500, 0))
    im.save("out7/hatcorner.jpg"); sys.exit()
Z = 640; im = Image.new("RGB", (Z * 3, Z * 2))
near = (P0[:, 1] < 0) ; o2 = trimesh.Trimesh(o.vertices, o.faces[((o.vertices @ J.T + b)[:, 1] < 150)[o.faces].all(1)], process=False)
for i, (az, el, x, y, z, hh) in enumerate(((0, 0, 60, 92, 40, 44), (-45, 10, 50, 92, 40, 50), (-90, 0, 50, 92, 10, 70), (0, 0, 212, 76, 40, 42), (45, 10, 220, 76, 20, 50), (90, 0, 220, 80, 0, 70))): im.paste(render.render_view(o2, az=az, el=el, size=Z, ss=2, frame=(C(x, y, z), hh / u)), (i % 3 * Z, i // 3 * Z))
im.save("out7/hatpatch.jpg", quality=90); print(round(time.time() - t0), "s")
