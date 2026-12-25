# -*- coding: utf-8 -*-
"""第十輪：把照片上「畫上去」的圖案、字、花紋淺淺刻到表面。只用 CPU。

生成的模型只有形狀：豹紋、商標、衣服上的圖案在照片裡只是顏色，做出來是光的。這裡從照片拿「比旁邊深／淺」的地方當高度圖：
先扣掉慢慢變化的明暗（那是光影），剩下的深色往裡刻、淺色不動；再沿著照片的方向移動照片看得到的那一面。
- 照片的方向用評分那一套（score.view_search）找；輪廓對不上（MIN_IOU）就不做，不然圖案會刻歪。
- 側過去的面（跟照片方向夾角大）慢慢變淺，照片看不到的背面不動。
- 每一點最深不超過那裡厚度的 THICK：不會刻穿。
- 要刻的地方先把三角形切細；切法不會留裂縫，所以原本封閉的刻完還是封閉。
"""
import time

import cv2
import numpy as np
import trimesh

import render
import score as scoring

LEVELS = {"off": None, "light": 0.0025, "normal": 0.004, "deep": 0.006}   # 最深：最長邊的幾分之幾（100 mm → 0.25／0.4／0.6 mm）
LEVEL_ZH = {"off": "不刻", "light": "淺", "normal": "中", "deep": "深"}
MIN_IOU = 0.90          # 照片和模型的輪廓至少要疊合這麼多
SIZE = 1024             # 照片對位用的格子
EDGE = 1.0 / 420        # 要刻的地方，三角形的邊最長：最長邊的幾分之幾
MAX_FACES = 1_600_000
WIDE = 0.045            # 比這個寬的明暗變化算光影（主體大小的幾分之幾）
DARK = 0.25             # 很暗的地方，亮度差一點點不算圖案（不然深色褲子會刻出雜訊）
QUIET, FULL = 0.06, 0.28    # 亮度差（log）小於 QUIET 不刻、到 FULL 刻到最深
FACING = (0.25, 0.60)   # 面朝照片的程度（cos）：小於前面的不刻，大於後面的全刻
THICK = 0.25
ALIGN = SHADE = True


INSIDE = 1.0            # 選角度和透視時，裡面線條的份量（跟輪廓疊合比）
LENS = (0.0, 0.1, 0.2, 0.3, 0.4)    # 試這幾種透視（1／相機距離，以模型半徑計；0 = 沒有透視）


class EngraveError(Exception):
    """不能刻，字直接給人看。"""


class Camera:
    """有透視的相機：畫面 n×n，跟 score 的照片同一個格子。近拍的照片近大遠小，只用正交投影裡面會差好幾個百分點。"""

    def __init__(self, ref, az, el, lens, tf, n):
        self.ref, self.az, self.el, self.lens, self.tf, self.n = ref, az, el, lens, tf, n
        self.project, self.c, self.rad, self.R = render._camera(ref, az, el, n, margin=0.04)

    def raw(self, p):
        q = self.project(p)
        w = 1.0 / (1.0 - self.lens * np.minimum(q[:, 2], 1.0))
        q[:, 0], q[:, 1] = (q[:, 0] - self.n / 2) * w + self.n / 2, (q[:, 1] - self.n / 2) * w + self.n / 2
        return q

    def __call__(self, p):
        q, (s, tx, ty) = self.raw(p), self.tf
        q[:, 0], q[:, 1] = q[:, 0] * s + tx, q[:, 1] * s + ty
        return q

    def scaled(self, n):
        k = n / float(self.n)
        return Camera(self.ref, self.az, self.el, self.lens, (self.tf[0], self.tf[1] * k, self.tf[2] * k), n)

    def toward(self, p):
        """每個點往相機的方向（單位向量）。"""
        if not self.lens:
            return np.broadcast_to(self.R[2], p.shape)
        d = self.c + self.R[2] * self.rad / self.lens - p
        return d / np.linalg.norm(d, axis=1, keepdims=True)


def find_camera(P, lum, v, f, az, el):
    """從評分找到的方向開始，一起找方向和透視。P、lum：照片的遮罩、亮度。回傳 Camera（.iou：疊合多少）。"""
    n = len(P)
    ys, xs = np.nonzero(P)

    def fit(az, el, lens):
        cam = Camera(v, az, el, lens, (1.0, 0.0, 0.0), n)
        q = cam.raw(v)
        lo, hi = q[:, :2].min(0), q[:, :2].max(0)
        s = float((np.ptp(xs) + np.ptp(ys) + 2) / max(float((hi - lo).sum()), 1e-6))
        cam.tf = (s, float((xs.min() + xs.max() + 1) / 2 - s * (lo[0] + hi[0]) / 2),
                  float((ys.min() + ys.max() + 1) / 2 - s * (lo[1] + hi[1]) / 2))
        r = render._raster(cam(v), f, n) >= 0
        cam.iou = float((P & r).sum()) / max(float((P | r).sum()), 1.0)
        return cam
    mask8 = cv2.erode(P.astype(np.uint8), np.ones((5, 5), np.uint8))
    lines = _edges(np.log(0.08 + lum), mask8, 3.0)

    def inside(cam):
        """模型的稜線跟照片的線條像不像（-1…1）：輪廓一樣好的時候，裡面對得起來的才是對的角度。"""
        hit, nm = _normal_map(cam, v, f)
        m = (hit & (mask8 > 0))
        a = sum(_edges(nm[..., j], cv2.erode(hit.astype(np.uint8), np.ones((5, 5), np.uint8)), 3.0) for j in range(3))
        return float(np.corrcoef(a[m], lines[m])[0, 1]) if m.sum() > 100 and a[m].std() > 1e-6 and lines[m].std() > 1e-6 else 0.0
    best, top = None, 0.0
    for lens in LENS:
        cur = fit(az, el, lens)
        tries = [cur]
        for step in (4.0, 2.0, 1.0):
            moved = True
            while moved:
                moved = False
                for da, de in ((step, 0), (-step, 0), (0, step), (0, -step)):
                    if abs(cur.az + da - az) > 12 or abs(cur.el + de - el) > 12:
                        continue
                    t = fit(cur.az + da, cur.el + de, lens)
                    if t.iou > cur.iou + 1e-4:
                        cur, moved = t, True
                        tries.append(t)
        for t in tries:
            t.lines = inside(t)
            t.good = t.iou + INSIDE * t.lines - 0.01 * lens / 0.1
            if best is None or t.good > best.good:
                best = t
        if cur.iou < top - 0.03:
            break
        top = max(top, cur.iou)
    return best


def _normal_map(cam, v, f):
    fid = render._raster(cam(v), f, cam.n)
    t = v[f] @ cam.R.T
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    return fid >= 0, np.where((fid >= 0)[..., None], n[np.maximum(fid, 0)], 0).astype(np.float32)


def log_lum(rgba):
    """去背圖 → (亮度的 log（去掉雜訊）, 遮罩)。"""
    a = np.asarray(rgba.convert("RGBA")).astype(np.float32) / 255
    mask = a[..., 3] > 0.5
    if not mask.any():
        raise EngraveError("去背圖是空的。")
    lum = a[..., :3] @ np.array([0.299, 0.587, 0.114], np.float32)
    return np.log(DARK + cv2.bilateralFilter(lum, 5, 0.06, 2.0)), mask      # 照片的雜訊不要刻進去


def shading(g, mask, nm):
    """照形狀推出來的光影：同一種朝向的面應該差不多亮。用 9 個球諧函數（任何方向的柔和燈光）去湊照片的亮度，
    差很多的點（＝畫上去的圖案）份量越來越小。回傳跟 g 一樣大的 log 亮度。"""
    n = cv2.GaussianBlur(nm, (0, 0), 1.5)
    n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-6)
    x, y, z = n[..., 0], n[..., 1], n[..., 2]
    b = np.stack([np.ones_like(x), x, y, z, x * y, y * z, x * z, x * x - y * y, 3 * z * z - 1], axis=-1)
    ok = mask & (np.abs(nm).sum(2) > 0)
    A, t = b[ok][::7].astype(np.float64), g[ok][::7].astype(np.float64)
    if len(t) < 200:
        return np.zeros_like(g)
    w = np.ones(len(t))
    for _ in range(12):
        c = np.linalg.lstsq((A.T * w) @ A + 1e-3 * len(t) * np.eye(9), (A.T * w) @ t, rcond=None)[0]
        r = t - A @ c
        w = 1.0 / (1.0 + (r / max(1.5 * float(np.median(np.abs(r))), 0.02)) ** 2)
    return (b @ c).astype(np.float32) * ok


def height_map(g, mask, shade=None):
    """log 亮度 → 0（不刻）…1（刻到最深）。shade：形狀造成的光影（shading），先扣掉。"""
    ys, xs = np.nonzero(mask)
    big = float(max(np.ptp(ys), np.ptp(xs)) + 1)
    m = mask.astype(np.float32)

    def blur(x, s):
        return cv2.GaussianBlur(x * m, (0, 0), s) / np.maximum(cv2.GaussianBlur(m, (0, 0), s), 1e-3)

    def dark(x):
        return blur(x, WIDE * big) - blur(x, max(0.6, big / 900))
    d = dark(g)
    if shade is not None:
        d = d - np.maximum(dark(shade), 0)
    h = np.clip((d - QUIET) / (FULL - QUIET), 0, 1)
    inner = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)       # 去背的邊緣常有一圈深色：不刻
    return h * np.clip(inner / (0.012 * big) - 0.4, 0, 1) * mask


def split(v, f, want, longest):
    """want（點）附近比 longest 長的邊從中間切開；旁邊的面跟著切，不留裂縫。"""
    e = np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    u, inv = np.unique(e[:, 0].astype(np.int64) * len(v) + e[:, 1], return_inverse=True)
    u = np.c_[u // len(v), u % len(v)]
    cut = (want[u[:, 0]] | want[u[:, 1]]) & (np.linalg.norm(v[u[:, 0]] - v[u[:, 1]], axis=1) > longest)
    if not cut.any():
        return v, f
    mid = np.full(len(u), -1, np.int64)
    mid[cut] = len(v) + np.arange(int(cut.sum()))
    v = np.vstack([v, (v[u[cut, 0]] + v[u[cut, 1]]) / 2])
    m = mid[inv.reshape(-1, 3)]
    code = (m >= 0) @ np.array([1, 2, 4])
    out = [f[code == 0]]
    for sh, one, two in ((0, 1, 3), (1, 2, 6), (2, 4, 5)):
        r = [(sh + j) % 3 for j in range(3)]
        q, k = f[code == one][:, r], m[code == one][:, r]
        out += [np.c_[q[:, 0], k[:, 0], q[:, 2]], np.c_[k[:, 0], q[:, 1], q[:, 2]]]
        q, k = f[code == two][:, r], m[code == two][:, r]
        out += [np.c_[k[:, 0], q[:, 1], k[:, 1]], np.c_[q[:, 0], k[:, 0], q[:, 2]], np.c_[k[:, 0], k[:, 1], q[:, 2]]]
    q, k = f[code == 7], m[code == 7]
    out += [np.c_[q[:, 0], k[:, 0], k[:, 2]], np.c_[k[:, 0], q[:, 1], k[:, 1]], np.c_[k[:, 2], k[:, 1], q[:, 2]], k]
    return v, np.vstack(out)


def _edges(x, mask, sig):
    """線條圖：梯度大小、壓掉太強的、稍微糊開（對位用）。"""
    x = cv2.GaussianBlur(x.astype(np.float32), (0, 0), 1.5)
    g = np.hypot(cv2.Sobel(x, cv2.CV_32F, 1, 0), cv2.Sobel(x, cv2.CV_32F, 0, 1)) * mask
    top = np.percentile(g[mask > 0], 95) if mask.any() else 0
    return cv2.GaussianBlur(np.minimum(g / max(float(top), 1e-6), 1.0), (0, 0), sig)


def align(model_nm, model_hit, lum, photo_mask):
    """輪廓對上了、裡面還是會差一點（照片有透視、模型比例不完全一樣）。一小塊一小塊比「模型的稜線」和「照片的線條」，
    找每一塊要推多少；對不出來的地方跟著鄰居。回傳 (dx, dy)：模型的 (x, y) 對到照片的 (x+dx, y+dy)，格子跟輸入一樣。"""
    n = len(lum)
    both = (model_hit & photo_mask).astype(np.uint8)
    inner = cv2.erode(both, np.ones((9, 9), np.uint8))
    a = sum(_edges(model_nm[..., j], inner, 2.5) for j in range(3))
    b = _edges(lum, inner, 2.5)
    step, half, reach = n // 24, n // 14, n // 24
    num, den = np.zeros((25, 25, 2), np.float32), np.zeros((25, 25), np.float32)
    for r in range(25):
        for c in range(25):
            y, x = r * step, c * step
            y0, y1, x0, x1 = y - half, y + half, x - half, x + half
            if y0 - reach < 0 or x0 - reach < 0 or y1 + reach > n or x1 + reach > n or inner[y0:y1, x0:x1].mean() < 0.5:
                continue
            t = a[y0:y1, x0:x1]
            if t.std() < 0.03:
                continue
            m = cv2.matchTemplate(b[y0 - reach:y1 + reach, x0 - reach:x1 + reach], t, cv2.TM_CCOEFF_NORMED)
            yy, xx = np.mgrid[-reach:reach + 1, -reach:reach + 1]
            m2 = m - 0.15 * (xx ** 2 + yy ** 2) / reach ** 2            # 差不多好的時候選推得少的
            i = np.unravel_index(int(m2.argmax()), m2.shape)
            if m[i] < 0.35 or max(abs(i[0] - reach), abs(i[1] - reach)) >= reach:
                continue
            w = float(m[i]) ** 2
            num[r, c] = (w * (i[1] - reach), w * (i[0] - reach))
            den[r, c] = w
    if not den.any():
        return np.zeros((n, n), np.float32), np.zeros((n, n), np.float32), 0
    # 跟鄰居差太多的不可信；再平滑
    k = lambda x, s: cv2.GaussianBlur(x, (0, 0), s, borderType=cv2.BORDER_CONSTANT)   # noqa: E731
    f = k(num, 1.5) / np.maximum(k(den, 1.5), 1e-6)[..., None]
    own = num / np.maximum(den, 1e-6)[..., None]
    good = (den > 0) & (np.linalg.norm(own - f, axis=2) < 0.4 * reach)
    num, den = num * good[..., None], den * good
    prior = 0.02                                                       # 附近都沒有線索 → 慢慢回到不推
    f = k(num, 1.2) / (k(den, 1.2) + prior)[..., None]
    f = cv2.warpAffine(f, np.float32([[step, 0, 0], [0, step, 0]]), (n, n), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return f[..., 0], f[..., 1], int(good.sum())


def _sample(img, xy, order=cv2.INTER_LINEAR):
    p = xy.astype(np.float32).reshape(-1, 1, 2)
    out = np.empty(len(p), np.float32)
    for i in range(0, len(p), 30000):                  # cv2.remap 一邊最多 32767
        q = p[i:i + 30000]
        out[i:i + 30000] = cv2.remap(img.astype(np.float32), q[..., 0], q[..., 1], order, borderMode=cv2.BORDER_CONSTANT)[:, 0]
    return out


def engrave(mesh, rgba, level="normal", prior=0.0, log=print):
    """回傳 (新網格, info)。做不到 → EngraveError。"""
    t0 = time.time()
    depth = LEVELS.get(level) or LEVELS["normal"]
    v0, f0 = np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int64)
    fr = scoring.photo_frame(rgba)
    lv, lf = scoring._light(v0, f0, scoring.LIGHT_FACES)
    vs = scoring.view_search(fr["P"], lv, lf, prior)
    if vs["tf"] is None or vs["iou"] < MIN_IOU:
        raise EngraveError("模型的輪廓跟照片只疊合 %.0f %%，圖案會刻歪，所以沒有刻。" % (100 * vs["iou"]))
    # 照片 → SIZE 格的高度圖；模型的點也投影到同一張
    n, k = fr["n"], SIZE / float(fr["n"])
    small = min(1.0, 1024.0 / max(rgba.size))
    s, tx, ty = fr["tf"]
    A = np.float32([[s * small * k, 0, tx * k], [0, s * small * k, ty * k]])
    g, mask = log_lum(rgba)
    g = cv2.warpAffine(np.where(mask, g, float(np.median(g[mask]))).astype(np.float32), A, (SIZE, SIZE), flags=cv2.INTER_AREA,
                       borderMode=cv2.BORDER_REPLICATE)
    mask = cv2.warpAffine(mask.astype(np.float32), A, (SIZE, SIZE), flags=cv2.INTER_AREA) > 0.5
    camera = find_camera(fr["P"], fr["gray"], lv, lf, vs["az"], vs["el"])
    cam, rad = camera.scaled(SIZE), camera.rad
    longest = float((v0.max(0) - v0.min(0)).max())
    hit, nm = _normal_map(cam, lv, lf)
    lum = cv2.resize(fr["gray"].astype(np.float32), (SIZE, SIZE))
    dx, dy, blocks = align(nm, hit, np.log(0.08 + lum), cv2.resize(fr["P"].astype(np.uint8), (SIZE, SIZE)) > 0) if ALIGN else (0, 0, 0)
    gx, gy = np.meshgrid(np.arange(SIZE, dtype=np.float32), np.arange(SIZE, dtype=np.float32))
    g = cv2.remap(g, gx + np.float32(dx), gy + np.float32(dy), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    mask = cv2.remap(mask.astype(np.float32), gx + np.float32(dx), gy + np.float32(dy), cv2.INTER_LINEAR) > 0.5
    H = height_map(g, mask, shading(g, mask & hit, nm) if SHADE else None)
    if H.max() < 0.05:
        raise EngraveError("照片上沒有明顯的圖案可以刻。")

    def seen(v, f):
        """每個點：照片看不看得到、那裡有多厚（沿著照片方向）、朝向。"""
        q = cam(v)
        t = v[f]
        nn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        front = (nn * camera.toward(t.mean(1))).sum(1) > 0
        _i, near = render._raster(q, f[front], SIZE, with_depth=True)
        _i, back = render._raster(q, f[~front], SIZE, with_depth=True)
        ix = np.clip(q[:, :2].astype(int), 0, SIZE - 1)
        near, back = near[ix[:, 1], ix[:, 0]], back[ix[:, 1], ix[:, 0]]
        vn = np.zeros_like(v)
        for j in range(3):
            np.add.at(vn, f[:, j], nn)
        face = (vn * camera.toward(v)).sum(1) / np.maximum(np.linalg.norm(vn, axis=1), 1e-30)
        vis = np.isfinite(near) & (near - q[:, 2] < 0.012) & (face > FACING[0])
        thick = np.where(np.isfinite(back) & np.isfinite(near), near, 0) - np.where(np.isfinite(back) & np.isfinite(near), back, 0)
        thick = np.maximum(thick, 0) * rad
        return q, vis, thick, np.clip((face - FACING[0]) / (FACING[1] - FACING[0]), 0, 1)
    v, f = v0, f0
    near = cv2.dilate((H > 0.03).astype(np.uint8), np.ones((5, 5), np.uint8))
    for _ in range(5):
        q, vis, _t, _w = seen(v, f)
        n0 = len(f)
        v, f = split(v, f, vis & (_sample(near, q[:, :2], cv2.INTER_NEAREST) > 0), EDGE * longest)
        if len(f) == n0 or len(f) > MAX_FACES:
            break
    q, vis, thick, w = seen(v, f)
    move = depth * longest * _sample(H, q[:, :2] - 0.5) * vis * w
    move = np.minimum(move, THICK * thick)
    # 看得到／看不到的交界、厚度跳動：把深度跟鄰居平均兩次
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    cnt = np.bincount(e.ravel(), minlength=len(v))
    for _ in range(2):
        near_v = np.bincount(e[:, 0], move[e[:, 1]], len(v)) + np.bincount(e[:, 1], move[e[:, 0]], len(v))
        move = 0.5 * move + 0.5 * near_v / np.maximum(cnt, 1)
    out = trimesh.Trimesh(v - camera.toward(v) * move[:, None], f, process=False)
    if mesh.is_watertight and (not out.is_watertight or out.volume * mesh.volume <= 0):
        raise EngraveError("刻完會破掉，所以沒有刻。")
    info = {"level": level, "az": round(camera.az, 1), "el": round(camera.el, 1), "iou": round(vs["iou"], 3),
            "lens": camera.lens, "fit": round(camera.iou, 3), "lines": round(camera.lines, 3), "align": [blocks, round(float(np.hypot(dx, dy).max()), 1)],
            "max_pct": round(100 * float(move.max()) / longest, 3),
            "moved": int((move > 0.1 * depth * longest).sum()), "faces": len(f), "secs": round(time.time() - t0, 1)}
    log("刻上圖案：%s" % info)
    return out, info
