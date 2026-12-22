"""Eyes drawn as smooth curves over the photo (not traced pixels), on a surface that is first smoothed around the eyes.
eyes2.py MESH OUT [depth]"""
import sys, time; sys.path.insert(0, "/home/user/img-to-3d/pod")
import numpy as np, trimesh, render, score, cv2
from PIL import Image
from scipy import ndimage as nd
from scipy.interpolate import CubicSpline
src, out = sys.argv[1:3]; G = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0; t0 = time.time(); K = 12; s_ = open("relief.py").read()
rgba = Image.open("out7/figh-in.png").convert("RGBA"); W, H = rgba.size; Z = np.load("out7/masks.npz")
def curve(p, n=80): p = np.array(p, float); t = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; return CubicSpline(t, p)(np.linspace(0, t[-1], n))
def poly(pts): m = np.zeros((H * K, W * K), np.uint8); cv2.fillPoly(m, [np.round(np.array(pts) * K * 16).astype(np.int32)], 1, shift=4); return m.astype(bool)
def ell(cx, cy, rx, ry, a=0): t = np.linspace(0, 2 * np.pi, 160); c, s = np.cos(np.radians(a)), np.sin(np.radians(a)); x, y = rx * np.cos(t), ry * np.sin(t); return poly(np.c_[cx + x * c - y * s, cy + x * s + y * c])
def stroke(p, w): p = curve(p); d = np.gradient(p, axis=0); n = np.c_[-d[:, 1], d[:, 0]] / np.hypot(*d.T)[:, None]; k = np.sin(np.linspace(0, np.pi, len(p)))[:, None] ** .6 * w / 2; return poly(np.r_[p + n * k, (p - n * k)[::-1]])
E = [dict(bump=[(101, 147), (112, 145), (118, 150), (117.5, 158), (117, 170), (110, 170), (101, 164)], iris=(125.1, 155.6, 9.0, 9.7, 0), pupil=(126.0, 155.6, 2.6, 3.9, 0), glint=(119.8, 153.0, 1.9, 2.1), top=[(105, 155.4), (109.5, 151.6), (114, 148.4), (120, 146.4), (128, 145.8), (136, 146.5), (141.5, 149), (146, 154)],
          bot=[(105, 155.4), (110, 154), (114, 151.7), (120, 150.1), (128, 149.5), (136, 149.9), (141, 151.4), (146, 154)], crease=[(124, 141.9), (133, 142.2), (143, 143.7), (152, 146.4)], low=[(114.5, 162.6), (120, 165.5), (126, 166.1), (133, 164.4)]),
     dict(iris=(184.4, 169.9, 7.3, 9.2, -8), pupil=(184.7, 168.6, 2.1, 3.9, -8), glint=(180.9, 164.6, 1.6, 1.9), top=[(174.8, 162.6), (178.6, 157.8), (184, 157.9), (189.5, 160.7), (194.4, 164.9), (198.2, 170), (199.6, 175.5), (198, 179)],
          bump=[(179.5, 155.5), (185, 155), (191, 158), (196.5, 163), (199.5, 170), (200, 177), (194, 180), (180, 172)], bot=[(174.8, 162.6), (179, 160.9), (184, 161.4), (188.8, 163.9), (192.6, 167.6), (195.3, 172), (196.4, 176), (198, 179)], crease=[(177, 152.4), (183.5, 153.7), (189.5, 156.4), (195, 160.6)], low=[(177.5, 176), (182, 178.4), (187, 180.6), (191.5, 181.4)])]
hm = np.zeros((H * K, W * K)); area = np.zeros_like(hm, bool); yy = np.arange(H * K)[:, None] / K; xx = np.arange(W * K)[None] / K
for e in E:
    lash = poly(np.r_[curve(e["top"]), curve(e["bot"])[::-1]]); up = curve(e["bot"], 400); yl = np.interp(xx[0], up[:, 0], up[:, 1], left=1e3, right=1e3); below = yy > yl[None] - .3
    cx, cy, rx, ry, a = e["iris"]; I = ell(cx, cy, rx, ry, a) & below & ~lash; core = ell(cx, cy, rx - 1.1, ry - 1.1, a); hm[I] = -.75; hm[I & ~core] = -1.5; hm[ell(*e["pupil"]) & I] = -1.7; hm[ell(*e["glint"]) & I] = .15
    hm[stroke(e["crease"], 1.1)] = -.7; hm[stroke(e["low"], 1.0) & ~I] = -.6; hm[lash] = 1.15; b = np.array(e["top"] + e["bot"] + [(cx - rx, cy + ry), (cx + rx, cy + ry)]); hull = cv2.convexHull(b.astype(np.float32))[:, 0]; area |= nd.binary_dilation(poly(hull)[::K, ::K], iterations=4).repeat(K, 0).repeat(K, 1)
hm[Z["mouth"].repeat(K // 4, 0).repeat(K // 4, 1)] = -.5; hm = cv2.GaussianBlur(hm * G, (0, 0), .42 * K); cr = cv2.GaussianBlur(np.where(Z["cross"].repeat(K // 4, 0).repeat(K // 4, 1), 3.0, 0), (0, 0), .35 * K)
A = trimesh.load("out7/figh-hunyuan21-46-1.glb", force="mesh", process=False); fr = score.photo_frame(rgba); av, af = score._light(np.asarray(A.vertices, float), np.asarray(A.faces), score.LIGHT_FACES); vs = score.view_search(fr["P"], av, af, None); ps, px, py = fr["tf"]; k = min(1.0, 1024 / max(rgba.size)) * ps
project, c, rd, R = render._camera(np.asarray(A.vertices, float), vs["az"], vs["el"], fr["n"], margin=.04); s, tx, ty = vs["tf"]; u = fr["n"] * .92 / 2 / rd * s / k
def cam(p): q = project(p); return np.c_[(q[:, 0] * s + tx - px) / k, (q[:, 1] * s + ty - py) / k, ((p - c) @ R.T)[:, 2] * u]
i, j = s_.index("def split("), s_.index("near = cv2.dilate("); exec(s_[i:j])
m = trimesh.load(src, force="mesh", process=False); m = trimesh.Trimesh(m.vertices, m.faces, process=True); v, f = np.asarray(m.vertices, float), np.asarray(m.faces); at = lambda M, p, sc, o=1: nd.map_coordinates(M.astype(float), [p[:, 1] * sc, p[:, 0] * sc], order=o, mode="constant")
near = nd.binary_dilation(((np.abs(hm) + cr) > .01)[::4, ::4], iterations=5); zm = np.median(cam(v)[:, 2])
for _ in range(7):
    p = cam(v); n0 = len(f); v, f = split(v, f, (at(near, p, K / 4, 0) > 0) & (p[:, 2] > zm), .3 / u)
    if len(f) == n0: break
D_ = 4
def depth(v): p = cam(v); fid, d = render._raster(np.c_[p[:, 0] * D_, p[:, 1] * D_, p[:, 2]], f, max(W, H) * D_, with_depth=True); return p, np.where(fid >= 0, d, np.nan)[:H * D_, :W * D_]
big = np.array(rgba.resize((W * D_, H * D_), Image.LANCZOS))[..., :3]; hv_ = cv2.cvtColor(big, cv2.COLOR_RGB2HSV).astype(int); blue = nd.binary_opening((hv_[..., 0] > 88) & (hv_[..., 0] < 135) & (hv_[..., 1] > 45) & (hv_[..., 2] > 90), iterations=2); blue = nd.binary_dilation(blue, iterations=4)
p, D = depth(v); S_ = np.zeros_like(D, bool); T_ = D.copy(); HA = np.zeros_like(S_)
for e in E:                                                              # the face's own surface around each eye, without the bumps
    cx, cy = e["iris"][:2]; yg, xg = np.mgrid[:H * D_, :W * D_] / D_; loc = np.hypot(xg - cx, yg - cy) < 34; a_ = area[::K // D_, ::K // D_] & loc; ref = np.nanmedian(D[a_ & (np.hypot(xg - cx, yg - cy - 4) < 8)])
    ok = loc & np.isfinite(D)
    for _ in range(4):                                                   # smooth fit, dropping hair that stands in front
        q = np.c_[xg[ok] - cx, yg[ok] - cy]; near_ = np.hypot(*q.T) < 26; X = np.c_[np.ones(near_.sum()), q[near_], q[near_] ** 2, q[near_].prod(1)]; dv = D[ok][near_]; w = np.abs(dv - (np.median(dv) if _ == 0 else X @ co)) < (14 if _ == 0 else 5); co = np.linalg.lstsq(X[w], dv[w], rcond=None)[0]
        fit = co[0] + co[1] * (xg - cx) + co[2] * (yg - cy) + co[3] * (xg - cx) ** 2 + co[4] * (yg - cy) ** 2 + co[5] * (xg - cx) * (yg - cy); ok = loc & np.isfinite(D) & (np.abs(D - fit) < 5)
    hair = nd.binary_dilation(blue & (D - fit > .8) & (D - fit < 60), iterations=3); skin = ok & (D - fit < 2.2) & ~hair; g = lambda x: nd.gaussian_filter(x.astype(float), 3.2 * D_); wt = g(skin); sm = g(np.where(skin, D, 0)) / np.maximum(wt, 1e-6)
    HA |= loc & hair
    use = a_ & ok & (D - fit < 3.2) & ~hair & (wt > .1)
    if "bump" in e: use |= poly(e["bump"])[::K // D_, ::K // D_] & (np.abs(D - fit) < 14) & ~hair; sm = np.where(wt > .12, sm, fit)
    T_[use] = sm[use]; S_ |= use; print("eye", cx, "surface px", int(use.sum()), "max lowered %.1f" % np.nanmax((D - sm)[use]))
soft = np.clip(nd.distance_transform_edt(nd.binary_closing(S_, iterations=6)) / (3.0 * D_), 0, 1); soft = nd.gaussian_filter(soft * soft * (3 - 2 * soft), .5 * D_); ix = np.clip((p[:, :2] * D_).astype(int), 0, [W * D_ - 1, H * D_ - 1]); vis = np.abs(np.nan_to_num(D[ix[:, 1], ix[:, 0]], nan=1e9) - p[:, 2]) < 1.6
skinw = np.clip(nd.distance_transform_edt(~HA) / (.8 * D_), 0, 1)
inS = at(S_, p, D_, 0) > 0; T3 = at(np.nan_to_num(T_), p, D_); so = at(soft, p, D_); hid = inS & ~vis & (p[:, 2] > T3 - 9) & (p[:, 2] < T3 + np.where((p[:, 0] < 122) | ((p[:, 0] > 179.5) & (p[:, 0] < 199) & (p[:, 1] > 155)), 16, 3))          # flaps hidden under the old lashes go flat too, just below the surface
mv = np.where(inS & vis, np.clip(so * (T3 - p[:, 2]), -16, 9), 0); mv = np.where(hid, so * (T3 - .5 - p[:, 2]), mv)
nn = np.asarray(trimesh.Trimesh(v, f, process=False).vertex_normals) @ R[2]; top = vis | hid; mv = mv + np.where(top & ((nn > .1) | inS), at(hm, p, K) * at(skinw, p, D_), 0) + np.where(vis & (nn > .1), at(cr, p, K), 0); v2 = v + R[2][None] * (mv / u)[:, None]; 
import scipy.sparse as sp                                                 # specks: a few smoothing steps, only on the worked skin
ed = np.unique(np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0); n_ = len(v2); Wm = sp.coo_matrix((np.ones(2 * len(ed)), (np.r_[ed[:, 0], ed[:, 1]], np.r_[ed[:, 1], ed[:, 0]])), (n_, n_)).tocsr(); Wm = sp.diags(1 / np.maximum(1, np.asarray(Wm.sum(1)).ravel())) @ Wm
sw = (np.where(top & inS, so, 0) * at(skinw, p, D_))[:, None] * .6
for _ in range(3): v2 = v2 + sw * (Wm @ v2 - v2)
o = trimesh.Trimesh(v2, f, process=False); o.export(out); print(len(f), "watertight", o.is_watertight, round(time.time() - t0), "s")
Q = 900; im = Image.new("RGB", (Q * 3, Q)); im.paste(render.render_view(o, az=20, el=0, size=Q, ss=2, frame=(np.array([.3, -.15, .3]), .36)), (2 * Q, 0)); im.paste(render.render_view(o, az=0, el=0, size=Q, ss=2, frame=(np.array([.08, -.1, .3]), .36)), (0, 0)); im.paste(render.render_view(o, az=0, el=0, size=Q, ss=2, frame=(o.bounds.mean(0), 1.05)), (Q, 0)); im.save("out7/eyes2.jpg", quality=92)
