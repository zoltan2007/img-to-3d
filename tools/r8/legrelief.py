"""Trouser leg: folds from the separately generated part, rip threads / frayed hem / seams from the photo, all as displacement of the present front surface.
legrelief.py BODY PART(placed) OUT [fold gain] [photo gain]"""
import sys, pickle, time; sys.path.insert(0, "/home/user/img-to-3d/pod")
import numpy as np, trimesh, render, cv2
from PIL import Image
from scipy import ndimage as nd
t0 = time.time(); Ab, tb = pickle.load(open("out7/bodycam.pkl", "rb")); iA = np.linalg.inv(Ab); ld = lambda p: trimesh.load(p, force="mesh", process=False)
GF = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0; GP = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0; OFF = np.array([584.0, 1330.0]); S = 4
s_ = open("relief.py").read(); exec(s_[s_.index("def split("):s_.index("near = cv2.dilate(")])
c = Image.open("out7/part-leg.png").convert("RGBA"); a = np.array(c); H, W = a.shape[:2]; al = a[..., 3] > 200; den = nd.binary_dilation(np.load("out7/leg-den.npy"), iterations=2) & al
yg, xg = np.mgrid[:H, :W]; den &= (yg > 64) & ~((xg > 276) & (yg < 235)); panel = cv2.fillPoly(np.zeros((H, W), np.uint8), [np.round(np.array([(300, 440), (400, 440), (505, 420), (500, 560), (505, 700), (518, 830), (535, 985), (455, 1100), (330, 1070), (150, 960), (70, 850), (170, 640), (255, 520)]) / 2).astype(np.int32)], 1) > 0
big = lambda im, o=cv2.INTER_CUBIC: cv2.resize(im.astype(np.float32), (W * S, H * S), interpolation=o)
lum = a[..., :3].astype(np.float32) @ np.array([.3, .59, .11], np.float32); g = lambda x, s: cv2.GaussianBlur(x, (0, 0), s); w = g(al.astype(np.float32), 5) + 1e-3; d = np.where(al, lum - g(np.where(al, lum, 0), 5) / w, 0); sd = np.sqrt(g(d * d, 9)) + 4; d = np.clip(d / sd / 1.4, -1, 1); d = g(big(d), .55 * S)
line = lambda pts, wd: cv2.GaussianBlur(cv2.polylines(np.zeros((H * S, W * S), np.float32), [np.round(np.array(pts) / 2 * S).astype(np.int32)], False, 1.0, int(wd * S), cv2.LINE_AA), (0, 0), .7 * S)
rip = cv2.GaussianBlur(cv2.fillPoly(np.zeros((H * S, W * S), np.float32), [np.round(np.array([(487, 415), (499, 480), (497, 545), (470, 705), (425, 590), (398, 482)]) / 2 * S).astype(np.int32)], 1.0), (0, 0), .8 * S)
hem = np.maximum(line([(20, 838), (60, 905), (130, 985), (235, 1057), (330, 1097), (455, 1128)], 17), line([(478, 1112), (545, 1045), (588, 992)], 16)); seam = line([(556, 285), (522, 420), (511, 560), (516, 700), (531, 830), (549, 995)], 3.2)
rib = line([(330, 400), (350, 432), (425, 398), (505, 303), (560, 225)], 6); D8 = cv2.GaussianBlur(big(den.astype(np.float32), cv2.INTER_LINEAR), (0, 0), 1.2 * S)
hm = GP * (rip * (-1.5 + 1.7 * d) + (1 - rip) * (hem * (.5 + 1.7 * d) + np.maximum(seam * 1.3, rib * (.2 + .6 * d)) * (1 - hem) + .3 * d * D8 * (1 - hem) * (1 - rib)))
B = ld(sys.argv[1]); v0 = np.asarray(B.vertices, float); f0 = np.asarray(B.faces); L = ld(sys.argv[2]); n = max(W, H) * 2
def depth(p, f): return (lambda r: np.where(r[0] >= 0, r[1], np.nan)[:H * 2, :W * 2])(render._raster(np.c_[(p[:, 0] - OFF[0]) * 2, (p[:, 1] - OFF[1]) * 2, p[:, 2]], f, n, with_depth=True))
m = trimesh.Trimesh(v0 @ Ab.T + tb, f0, process=False); print("input watertight", m.is_watertight); v, f = np.asarray(m.vertices, float), np.asarray(m.faces); D = depth(v, f); E = depth(L.vertices @ Ab.T + tb, np.asarray(L.faces))
ok = np.isfinite(D) & np.isfinite(E) & cv2.resize(den.astype(np.uint8), (W * 2, H * 2), interpolation=0).astype(bool)
smooth = lambda Q: np.hypot(nd.sobel(np.nan_to_num(Q, nan=-1e4), 0), nd.sobel(np.nan_to_num(Q, nan=-1e4), 1)) / 8 * 2 < 3.0                 # not at depth jumps
ok &= cv2.resize(panel.astype(np.uint8), (W * 2, H * 2), interpolation=0) > 0; jump = nd.binary_dilation(~(smooth(D) & smooth(E)) & ok, iterations=2); fine_ok = ok & ~jump     # depth jumps are bridged, not cut out
q = np.where(fine_ok, E - D, 0).astype(np.float32); med = np.median(q[fine_ok]); fine_ok &= np.abs(q - med) < 60; q = np.where(fine_ok, q, 0); ws = lambda s: g(q, s) / np.maximum(g(fine_ok.astype(np.float32), s), .05)
fold = np.where(ok, np.clip(ws(7.0) - ws(48.0), -9, 9), 0); edge = np.clip(nd.distance_transform_edt(ok) / 44, 0, 1); edge = edge * edge * (3 - 2 * edge); fold = g((fold * edge).astype(np.float32), 4.0) * GF; print("fold p5/p95 px", np.percentile(fold[ok], [5, 95]).round(1), "share usable %.2f" % (ok.sum() / max(1, den.sum() * 4)))
at = lambda M, p, k, o=1: nd.map_coordinates(M.astype(np.float32), [(p[:, 1] - OFF[1]) * k, (p[:, 0] - OFF[0]) * k], order=o, mode="constant")
want = nd.binary_dilation(cv2.resize((den | (cv2.resize(hem, (W, H)) > .05)).astype(np.uint8), (W, H)), iterations=3); fine = nd.binary_dilation(cv2.resize(np.maximum.reduce([rip, hem, seam, rib]), (W, H)) > .05, iterations=3)
def visible(p, D): i = np.clip(((p[:, :2] - OFF) * 2).astype(int), 0, [W * 2 - 1, H * 2 - 1]); ins = ((p[:, :2] >= OFF) & (p[:, :2] < OFF + [W, H])).all(1); return ins & (np.abs(np.nan_to_num(D[i[:, 1], i[:, 0]], nan=1e9) - p[:, 2]) < 4)
inb = ((v[:, :2] > OFF - 6) & (v[:, :2] < OFF + [W + 6, H + 6])).all(1) & (v[:, 2] > np.nanmin(D) - 5); fr = inb[f].any(1); ids, loc = np.unique(f[fr], return_inverse=True); Vs, Fs = v[ids], loc.reshape(-1, 3); rest = f[~fr]
lock = np.zeros(len(v), bool); lock[rest.ravel()] = True; lock = lock[ids]; nb = len(ids); print("region faces", len(Fs), round(time.time() - t0), "s")   # only the leg's own faces are cut; its border stays as it is
for M, size in ((want, 1.7),) * 5 + ((want, 1.1),) * 2 + ((fine, .6),) * 3:
    q = (at(M, Vs, 1, 0) > 0) & visible(Vs, D); q[:nb] &= ~lock; k = len(Fs); Vs, Fs = split(Vs, Fs, q, size)
mp = np.r_[ids, len(v) + np.arange(len(Vs) - nb)]; v = np.vstack([v, Vs[nb:]]); f = np.vstack([rest, mp[Fs]])
print("faces", len(f), round(time.time() - t0), "s"); vis = visible(v, D); nz = np.asarray(trimesh.Trimesh(v, f, process=False).vertex_normals); nz = nz[:, 2] * np.sign(np.linalg.det(Ab)); face_w = np.clip((nz - .12) / .3, 0, 1)
mv = np.where(vis, at(fold, v, 2) * np.clip((nz - .02) / .2, 0, 1) + at(hm, v, S) * face_w, 0); v[:, 2] += mv; o = trimesh.Trimesh((v - tb) @ iA.T, f, process=False); o.export(sys.argv[3]); print("moved", int((np.abs(mv) > .05).sum()), "watertight", o.is_watertight, round(time.time() - t0), "s")
def near(mm): p = mm.vertices @ Ab.T + tb; k = ((p[:, 0] > 400) & (p[:, 0] < 1100) & (p[:, 1] > 1270))[mm.faces].all(1); return trimesh.Trimesh(mm.vertices, mm.faces[k], process=False)
B, o = near(B), near(o)
C = lambda x, y, z=0: (np.array([x, y, z]) - tb) @ iA.T; Z = 640; u = np.linalg.norm(Ab[0]); im = Image.new("RGB", (Z * 4, Z * 2), "white"); k = Z / 620; cc = c.resize((int(W * k), int(H * k)), 3); im.paste(cc, ((Z - cc.width) // 2, 20), cc); c0 = C(745, 1620)
for i, (mm, az, el, ce, h) in enumerate(((B, 0, 10, c0, 310), (o, 0, 10, c0, 310), (o, 0, 10, C(810, 1610), 100), (B, -50, 10, c0, 310), (o, -50, 10, c0, 310), (o, 40, 10, c0, 310), (o, 0, 10, C(700, 1840), 130))): i += 1; im.paste(render.render_view(mm, az=az, el=el, size=Z, ss=2, frame=(ce, h / u)), (i % 4 * Z, i // 4 * Z))
im.save("out7/legrelief.jpg", quality=90); print(round(time.time() - t0), "s")
