"""Replace the surface around each eye by a new smooth patch with the eye drawn on it (a height field, joined as a solid). Hair stays in front of it untouched.
eyepatch.py MESH OUT [depth gain]"""
import sys, time; sys.path.insert(0, "/home/user/img-to-3d/pod")
import numpy as np, trimesh, render, cv2, manifold3d as mf, scipy.sparse as sp, scipy.sparse.linalg as sl
from PIL import Image
from scipy import ndimage as nd
from scipy.interpolate import CubicSpline, RectBivariateSpline
t0 = time.time(); G = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0; STYLE = sys.argv[4] if len(sys.argv) > 4 else "line"; c_ = np.load("out7/headcam.npz"); J, b, u = c_["J"], c_["b"], float(c_["u"]); iJ = np.linalg.inv(J); S = 6; w, h = 72, 62
m = trimesh.load(sys.argv[1], force="mesh", process=False); P = m.vertices @ J.T + b
def man(v, f): q = mf.Mesh(np.asarray(v, np.float32), np.asarray(f, np.uint32)); q.merge(); return mf.Manifold(q)
flip = lambda f: np.asarray(f)[:, ::-1]; body = man(P, flip(m.faces)); print(body.status(), "vol", body.volume() > 0)
def curve(p, n=120): p = np.array(p, float); t = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; return CubicSpline(t, p)(np.linspace(0, t[-1], n))
EYES = [dict(o=(90, 124), hair=160, iris=(125.1, 155.4, 8.8, 10.2, 0), pupil=(125.8, 155.6, 2.7, 4.2, 0), glint=(120.0, 152.8, 1.9, 2.2),
             top=[(104.5, 156), (109, 151.8), (114, 148.6), (120, 146.4), (128, 145.7), (136, 146.5), (141.5, 149), (146.5, 154.4)], bot=[(104.5, 156), (110, 153.6), (114.5, 151.6), (120, 150.1), (128, 149.5), (136, 150.0), (141, 151.5), (146.5, 154.4)],
             low=[(112, 160.2), (116.5, 164), (121.5, 166.3), (127, 166.7), (133, 165), (139, 161)], crease=[(122, 142.1), (130, 141.6), (138, 142.4), (145, 144), (152, 146.8)],
             bad=[(105.5, 152), (110, 145.5), (118, 144.5), (146, 146.5), (149, 153), (145, 163), (130, 170), (113, 174), (105, 168)], patch=[(100, 152), (106, 143), (114, 138), (124, 136), (146, 136), (156, 144), (156, 160), (148, 171), (131, 178), (112, 182), (101, 175), (99, 163)]),
        dict(o=(148, 136), hair=182, iris=(184.6, 169.9, 7.4, 9.6, -8), pupil=(184.9, 169.6, 2.2, 4.1, -8), glint=(181.0, 165.2, 1.6, 2.0),
             top=[(174.6, 162.8), (178.6, 158.0), (184, 157.9), (189.5, 160.7), (194.4, 164.9), (198.0, 170), (199.4, 175), (198.6, 179)], bot=[(174.6, 162.8), (179, 161.1), (184, 161.5), (188.8, 163.9), (192.6, 167.6), (195.2, 172), (196.6, 176), (198.6, 179)],
             low=[(178, 176.6), (182, 179.2), (187, 181), (192, 181.4), (196.5, 180.2)], crease=[(177, 152.6), (183.5, 153.7), (189.5, 156.4), (195, 160.6), (198.5, 165)],
             bad=[(175.5, 160), (180, 156), (188, 157), (196, 161), (203, 170), (204.5, 180), (199, 186), (186, 184), (177, 179)], patch=[(171, 160), (176, 148), (190, 148), (201, 154), (208, 166), (208, 184), (201, 193), (185, 192), (172, 186)])]
LASH = [[(116, 147.2), (121, 146.1), (128, 145.6), (135, 146.3), (140, 147.9), (147.2, 152.2), (143.4, 152.0), (147.6, 156.8), (141.5, 153.2), (137, 151.0), (131, 150.0), (122, 150.1), (117.2, 151.4), (114.2, 153.7), (112.2, 156.3), (112.9, 160.8), (109.4, 157.0), (104.6, 155.5), (109.2, 153), (106.8, 150.3), (111.8, 150.4), (113.5, 148.4)],
        [(174.4, 163.9), (175.8, 159.6), (178.5, 157.0), (184, 157.9), (190, 160.9), (195, 165.3), (197.9, 169.8), (201.0, 172.6), (198.6, 173.6), (200.2, 178.2), (196.8, 177.0), (194.2, 179.4), (195.6, 174), (194.2, 169.6), (190.8, 165.6), (186, 162.4), (181, 161.2), (177.4, 161.9)]]     # outline with the spikes, read off the photo
LOW = [[(115.2, 162.6), (117.6, 164.7), (121.4, 166.2)], [(183, 179.2), (187, 180.9), (191, 181.8)]]
out = body
for n_eye, e in enumerate(EYES):
    ox, oy = e["o"]; loc = lambda p: (np.asarray(p, float) - (ox, oy)) * S; yy, xx = np.mgrid[:h * S, :w * S]; X, Y = (xx + .5) / S + ox, (yy + .5) / S + oy
    def poly(p): q = np.zeros((h * S, w * S), np.uint8); cv2.fillPoly(q, [np.round(loc(p) * 16).astype(np.int32)], 1, shift=4); return q > 0
    def ell(cx, cy, rx, ry, a, grow=0.): t = np.radians(a); dx, dy = X - cx, Y - cy; return np.hypot((dx * np.cos(t) + dy * np.sin(t)) / (rx + grow), (-dx * np.sin(t) + dy * np.cos(t)) / (ry + grow)) < 1
    def stroke(p, wd): p = curve(p); d = np.gradient(p, axis=0); n = np.c_[-d[:, 1], d[:, 0]] / np.hypot(*d.T)[:, None]; k = np.sin(np.linspace(0, np.pi, len(p)))[:, None] ** .6 * wd / 2; return poly(np.r_[p + n * k, (p - n * k)[::-1]])
    r = render._raster(np.c_[(P[:, 0] - ox) * S, (P[:, 1] - oy) * S, P[:, 2]], np.asarray(m.faces), w * S, with_depth=True); D = np.where(r[0] >= 0, r[1], np.nan)[:h * S]
    bad, patch = poly(e["bad"]), poly(e["patch"]); near = nd.binary_dilation(patch, iterations=5 * S); cx, cy = e["iris"][:2]; q = np.stack([np.ones_like(X), X - cx, Y - cy, (X - cx) ** 2, (Y - cy) ** 2, (X - cx) * (Y - cy)], -1)
    ok = near & np.isfinite(D); mid = np.median(D[ok & (np.hypot(X - cx, Y - cy) < 9)]); use = ok & (np.abs(D - mid) < 26)
    for i in range(8): co = np.linalg.lstsq(q[use][::7], D[use][::7], rcond=None)[0]; fit = q @ co; use = ok & (D - fit < (6, 4, 3, 2.5, 2.2, 2, 2, 2)[i]) & (D - fit > -9)
    Dq = np.nan_to_num(D, nan=float(np.nanmin(D)))[::2, ::2]; th = Dq - nd.grey_opening(Dq, size=(int(7.5 * S), int(7.5 * S))); th = np.repeat(np.repeat(th, 2, 0), 2, 1)[:h * S, :w * S]      # strands: narrow and standing out
    hair = near & np.isfinite(D) & (((th > 1.2) & ~bad & (Y < e["hair"])) | (D - fit > 7)); hair = nd.binary_dilation(nd.binary_opening(hair, iterations=2), iterations=1); hairw = nd.binary_dilation(hair, iterations=int(1.2 * S))
    known = near & np.isfinite(D) & ~bad & ~hairw & (np.abs(D - fit) < 9)
    k = 3; sm = lambda M: M[k // 2::k, k // 2::k]; Kn, Dn = sm(known), np.nan_to_num(sm(D)); a, c = Kn.shape; n = a * c; L1 = lambda n_: sp.diags([np.ones(n_ - 1), -2 * np.ones(n_), np.ones(n_ - 1)], [-1, 0, 1]).tolil()
    def second(n_): Q = L1(n_); Q[0] = 0; Q[-1] = 0; return Q.tocsr()
    Lx, Ly = sp.kron(sp.eye(a), second(c)), sp.kron(second(a), sp.eye(c)); g1 = lambda n_: sp.diags([-np.ones(n_ - 1), np.ones(n_ - 1)], [0, 1], shape=(n_ - 1, n_)); Lxy = sp.kron(g1(a), g1(c)); W = sp.diags(np.where(Kn, 1.0, 1e-9).ravel())
    A = W + 30.0 * (Lx.T @ Lx + Ly.T @ Ly + 2 * Lxy.T @ Lxy); T = sl.spsolve(A.tocsc(), W @ (Dn - sm(fit)).ravel()).reshape(a, c); T = RectBivariateSpline(np.arange(a) * k + k // 2, np.arange(c) * k + k // 2, T)(np.arange(h * S), np.arange(w * S)) + fit   # thin-plate surface through the clean skin only
    print("eye", cx, "fit on skin: residual p95 %.2f px" % np.percentile(np.abs(T - D)[known & patch], 95), "hair share %.2f" % hair[patch].mean())
    lash = poly(np.r_[curve(e["top"]), curve(e["bot"])[::-1]]); opening = poly(np.r_[curve(e["bot"]), curve(e["low"])[::-1]]); I = ell(*e["iris"]) & ~poly(np.r_[curve(e["bot"]), [(400, -50), (-50, -50)]]) if 0 else ell(*e["iris"])
    lb = curve(e["bot"], 400); o_ = np.argsort(lb[:, 0]); under = Y > np.interp(X, lb[o_, 0], lb[o_, 1]) - .2; I &= under & ~lash; gb = lambda x, s: nd.gaussian_filter(np.asarray(x, float), s * S)
    g64 = lambda x, s_: nd.gaussian_filter(np.asarray(x, float), s_ * S)
    base = -.55 * gb(opening | I, 1.1); H_ = np.zeros_like(X); H_[I] = -.45; H_[I & ~ell(*e["iris"], -1.2)] = -1.15; H_[ell(*e["pupil"]) & I] = -1.35; H_[ell(*e["glint"], 0) & I] = .45
    H_[stroke(e["crease"], 1.3) ] = -.75; H_[stroke(e["low"], 1.3) & ~I] = -.45; H_[lash] = 0; rel = base * (1 - gb(lash, .5)) + gb(H_, .38) + 1.35 * gb(lash, .5)
    if STYLE != "line":
        spiky = poly(LASH[n_eye]); cx, cy, rx, ry, a_ = e["iris"]; I = ell(cx, cy, rx, ry + .3, a_) & under & ~spiky; v_ = np.clip((Y - (cy - ry * .55)) / (ry * 1.5), 0, 1); H_ = np.zeros_like(X); rim = I & ~ell(cx, cy, rx, ry + .3, a_, -1.25); pu = ell(*e["pupil"]) & I; gl = ell(*e["glint"], 0) & I; lo = stroke(LOW[n_eye], 1.2) & ~I; cr = stroke(e["crease"], 1.2)
        if STYLE == "photo": H_[I] = (-1.5 + 1.25 * v_)[I]; H_[rim] = -1.7; H_[pu] = -2.1; H_[gl] = -.1; base = -.35 * gb(opening | I, 1.4); L_, ls = spiky, 1.5                 # dark at the top, light at the bottom, as painted
        elif STYLE == "smooth": r_ = np.hypot((X - cx) / rx, (Y - cy) / ry); H_[I] = (-.9 + .9 * np.sqrt(np.clip(1 - r_ ** 2, 0, 1)))[I]; H_[rim] = -1.1; base = -.5 * gb(opening | I, 1.2); L_, ls = spiky, 1.5                      # a plain dome, for painting
        else: H_[I] = (-2.6 + 1.5 * v_)[I]; H_[rim] = -2.9; H_[pu] = -3.8; H_[gl] = .2; base = -1.0 * gb(opening | I, 1.2); L_, ls = spiky, 2.1                      # deep: reads through shadow without paint
        H_[cr] = -.7; H_[lo] = -.8; H_[L_] = 0; rel = base * (1 - gb(L_, .4)) + gb(H_, .32) + ls * gb(L_, .4)
    kd = nd.distance_transform_edt(patch) / S; ww = np.clip((kd - .6) / 3.5, 0, 1); ww = ww * ww * (3 - 2 * ww); ix = nd.distance_transform_edt(~known, return_distances=False, return_indices=True); cor = (np.nan_to_num(D) - T)[ix[0], ix[1]]; cor = np.where(known, cor, g64(cor, 1.5)); Tb = T + (1 - ww) * cor; Ht = Tb + G * rel * np.clip(kd / 1.5, 0, 1) - .02
    vi = np.arange(h * S * w * S).reshape(h * S, w * S); q0, q1, q2, q3 = vi[:-1, :-1].ravel(), vi[:-1, 1:].ravel(), vi[1:, 1:].ravel(), vi[1:, :-1].ravel(); top = np.r_[np.c_[q0, q1, q2], np.c_[q0, q2, q3]]; N = vi.size; rim = np.r_[vi[0, :-1], vi[:-1, -1], vi[-1, :0:-1], vi[:0:-1, 0]]; rn = np.roll(rim, -1)
    def slab(z0, z1): v = np.r_[np.c_[X.ravel(), Y.ravel(), z1.ravel()], np.c_[X.ravel(), Y.ravel(), z0.ravel()]]; f = np.r_[top, top[:, ::-1] + N, np.c_[rn, rim, rim + N], np.c_[rn, rim + N, rn + N]]; s = man(v, f); return s if s.volume() > 0 else man(v, f[:, ::-1])
    def prism(mask, eps=.12):
        cs = [cv2.approxPolyDP(c_, eps * S, True)[:, 0] for c_ in cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0]]; cs = [((c_ + .5) / S + (ox, oy)).tolist() for c_ in cs if len(c_) > 2]; return mf.Manifold.extrude(mf.CrossSection(cs, mf.FillRule.EvenOdd), 400).translate([0, 0, float(mid) - 200])
    F, U = slab(Ht - 7, Ht), slab(Ht, np.maximum(Ht, Tb) + 16); free = patch & ~nd.binary_dilation(hair, iterations=1); out = (out - (U ^ prism(free))) + (F ^ prism(patch)); print("  ", out.status(), round(time.time() - t0), "s")
ps = sorted(out.decompose(), key=lambda s: -s.volume()); print("pieces", [round(p.volume(), 1) for p in ps[:4]]); g = ps[0].to_mesh(); o = trimesh.Trimesh((np.asarray(g.vert_properties)[:, :3] - b) @ iJ.T, flip(g.tri_verts), process=False); o.export(sys.argv[2]); print(len(o.faces), "watertight", o.is_watertight, round(time.time() - t0), "s")
C = lambda x, y, z: (np.array([x, y, z]) - b) @ iJ.T; Q = 900; im = Image.new("RGB", (Q * 2, Q * 2)); zc = float(mid)
for i, (az, x, y, z, hh) in enumerate(((0, 126, 156, zc, 32), (0, 186, 168, zc, 30), (25, 150, 165, zc, 62), (0, 155, 178, zc, 72))): im.paste(render.render_view(o, az=az, el=0, size=Q, ss=2, frame=(C(x, y, z), hh / u)), (i % 2 * Q, i // 2 * Q))
im.save("out7/eyepatch-%s.jpg" % STYLE, quality=92)
