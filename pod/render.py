# -*- coding: utf-8 -*-
"""很小的軟體算圖（只用 numpy＋Pillow，不用顯卡、不用 OpenGL）：給作品庫和「一次產生幾個」的縮圖用。

  render_view(mesh, az, el, size)  一個角度（正交投影、z-buffer、依面法線打光）
  model_thumb(mesh, path, photo)   384px 縮圖：斜前方 3/4 大圖＋右上角斜後方小圖＋左下角原圖小圖
  cut_preview(mesh_mm, axis, frac) 「切成兩半」的側視圖，切的位置畫一條紅線
  thin_overlay(mesh_mm, pts, path) 列印分析：斜前方 3/4 圖上，太薄的地方畫紅點（被擋住的不畫）
  detail_sheet(mesh, path, view)   第五輪：細節圖（左：正面；右：上面 45 % 放大 2.2 倍），用完整的網格
  compare_strip(paths, out)        第五輪：幾張細節圖的放大那一半排成一排（越做越細的比較）
  closeup(mesh, view, centre)      第六輪：以模型上的一點為中心放大（臉部修平前後）

模型座標跟 GLB 一樣是 Y 朝上、正面朝 +Z（哪邊是「正面」各模型不一定，縮圖只是方便認）。
三角形依螢幕上的大小分組，一組一組用 numpy 算重心座標，所以 5 萬面大約 0.2–0.5 秒。
"""
import numpy as np
from PIL import Image, ImageDraw, ImageOps

BG = (246, 246, 248)
BASE = np.array([0.62, 0.70, 0.84])      # 模型顏色（灰藍）
LIGHT = np.array([-0.45, 0.65, 0.62])
LIGHT = LIGHT / np.linalg.norm(LIGHT)


def _rot(az_deg, el_deg):
    """先繞 Y 轉 -az（相機往右繞），再繞 X 轉 el（相機往上抬）。相機看 -Z 方向。"""
    a, e = np.radians(az_deg), np.radians(el_deg)
    ry = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    return rx @ ry


def _raster(sv, faces, size, with_depth=False):
    """sv：(N,3) 螢幕座標（x 右、y 下、z 越大越靠近相機）。回傳每個像素的面編號（-1 = 背景）；
    with_depth=True 時回傳 (面編號, 深度)。"""
    tri = sv[faces]                                     # (F,3,3)
    x, y = tri[:, :, 0], tri[:, :, 1]
    x0 = np.clip(np.floor(x.min(1)).astype(np.int64), 0, size - 1)
    x1 = np.clip(np.ceil(x.max(1)).astype(np.int64), 0, size - 1)
    y0 = np.clip(np.floor(y.min(1)).astype(np.int64), 0, size - 1)
    y1 = np.clip(np.ceil(y.max(1)).astype(np.int64), 0, size - 1)
    # 邊函數（像素中心 = 整數 + 0.5）
    ax, ay = x[:, 0], y[:, 0]
    bx, by = x[:, 1], y[:, 1]
    cx, cy = x[:, 2], y[:, 2]
    area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    ok = (np.abs(area) > 1e-9) & (x1 >= x0) & (y1 >= y0)
    # 整個在畫面外的三角形不畫（放大的細節圖／臉部修平的前後圖：不然被夾到邊上的那些要白算好幾秒；結果完全一樣）
    ok &= (x.max(1) >= 0) & (x.min(1) <= size) & (y.max(1) >= 0) & (y.min(1) <= size)
    span = np.maximum(x1 - x0, y1 - y0) + 1
    depth = np.full(size * size, -np.inf)
    fid = np.full(size * size, -1, dtype=np.int64)
    lo = 0
    for k in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 4096):
        sel = np.nonzero(ok & (span > lo) & (span <= k))[0]
        lo = k
        if len(sel) == 0:
            continue
        oy, ox = np.mgrid[0:k, 0:k]
        ox, oy = ox.ravel(), oy.ravel()
        step = max(1, 2_000_000 // (k * k))
        for s in range(0, len(sel), step):
            f = sel[s:s + step]
            px = x0[f, None] + ox[None]
            py = y0[f, None] + oy[None]
            inb = (px <= x1[f, None]) & (py <= y1[f, None])
            qx, qy = px + 0.5, py + 0.5
            w0 = (bx[f, None] - qx) * (cy[f, None] - qy) - (by[f, None] - qy) * (cx[f, None] - qx)
            w1 = (cx[f, None] - qx) * (ay[f, None] - qy) - (cy[f, None] - qy) * (ax[f, None] - qx)
            w2 = (ax[f, None] - qx) * (by[f, None] - qy) - (ay[f, None] - qy) * (bx[f, None] - qx)
            ar = area[f, None]
            l0, l1, l2 = w0 / ar, w1 / ar, w2 / ar
            inside = inb & (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
            if not inside.any():
                continue
            z = l0 * tri[f, 0, 2][:, None] + l1 * tri[f, 1, 2][:, None] + l2 * tri[f, 2, 2][:, None]
            r, c = np.nonzero(inside)
            idx = py[r, c] * size + px[r, c]
            zz = z[r, c]
            ff = f[r]
            order = np.lexsort((zz, idx))              # 同一像素依深度排，最後一個最靠近
            idx, zz, ff = idx[order], zz[order], ff[order]
            last = np.r_[idx[1:] != idx[:-1], True]
            idx, zz, ff = idx[last], zz[last], ff[last]
            better = zz > depth[idx]
            depth[idx[better]] = zz[better]
            fid[idx[better]] = ff[better]
    if with_depth:
        return fid.reshape(size, size), depth.reshape(size, size)
    return fid.reshape(size, size)


def _camera(v, az, el, big, margin=0.06, frame=None):
    """跟 render_view 一樣的投影：回傳 project(points) → 螢幕座標 (x, y, 深度)。
    frame=(中心, 半邊)：第七輪，畫面剛好是以那一點為中心、半邊那麼大的正方形（跟網格本身的大小無關）。"""
    if frame is not None:
        c = np.asarray(frame[0], dtype=np.float64)
        r = (float(frame[1]) or 1.0) * (1 - 2 * margin)
    else:
        lo, hi = v.min(0), v.max(0)
        c = (lo + hi) / 2
        r = float(np.linalg.norm(v - c, axis=1).max()) or 1.0
    R = _rot(az, el)
    scale = big * (1 - 2 * margin) / 2

    def project(p):
        cam = (np.asarray(p, dtype=np.float64) - c) @ R.T / r
        out = np.empty_like(cam)
        out[:, 0] = big / 2 + cam[:, 0] * scale
        out[:, 1] = big / 2 - cam[:, 1] * scale
        out[:, 2] = cam[:, 2]
        return out
    return project, c, r, R


CREASE = 40.0       # 第九輪：相鄰兩面的夾角比這個大 = 真的稜角，不混在一起


def corner_normals(v, f, sel=None, crease=CREASE):
    """每個三角形三個角的法線 (len(sel), 3, 3)：同一個點旁邊、朝向差不到 crease 度的面平均（面積加權）。
    平滑的地方看起來就是平滑的，稜角還是稜角。sel = 只算這幾個面。"""
    import scipy.sparse as sp
    raw = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    unit = raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-30)
    sel = np.arange(len(f)) if sel is None else np.asarray(sel)
    nf = len(f)
    inc = sp.csr_matrix((np.ones(3 * nf, dtype=np.int8), (f.ravel(), np.repeat(np.arange(nf), 3))), shape=(len(v), nf))
    cos, out = np.cos(np.radians(crease)), np.empty((len(sel) * 3, 3))
    vert, own = f[sel].ravel(), np.repeat(sel, 3)
    count = np.diff(inc.indptr)[vert]
    step = 400_000
    for s in range(0, len(vert), step):
        n = count[s:s + step]
        corner = np.repeat(np.arange(len(n)), n)
        first = np.r_[0, np.cumsum(n)[:-1]]
        other = inc.indices[np.repeat(inc.indptr[vert[s:s + step]] - first, n) + np.arange(len(corner))]
        ok = np.einsum("ij,ij->i", unit[other], unit[own[s:s + step]][corner]) >= cos
        for k in range(3):
            out[s:s + step, k] = np.bincount(corner[ok], raw[other[ok], k], minlength=len(n))
    ln = np.linalg.norm(out, axis=1, keepdims=True)
    out = np.where(ln > 1e-30, out / np.maximum(ln, 1e-30), unit[own])
    return out.reshape(-1, 3, 3)


def shaded(mesh, crease=CREASE):
    """給網頁預覽用的網格：帶平滑法線（稜角的點拆開）。沒有法線的 GLB，瀏覽器會把每個三角形畫成平的一塊，
    看起來一格一格的。只用來看：點拆開了，不能拿去列印或再加工。"""
    import trimesh
    v, f = np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64)
    n = corner_normals(v, f, crease=crease).reshape(-1, 3)
    key = np.column_stack([f.ravel(), np.round(n * 64).astype(np.int64)])
    order = np.lexsort(key.T[::-1])
    ks = key[order]
    new = np.r_[True, (ks[1:] != ks[:-1]).any(1)]
    idx = np.empty(len(key), dtype=np.int64)
    idx[order] = np.cumsum(new) - 1
    pick = order[new]
    return trimesh.Trimesh(vertices=v[f.ravel()[pick]], faces=idx.reshape(-1, 3), vertex_normals=n[pick], process=False)


def render_view(mesh, az=35.0, el=20.0, size=384, ss=2, color=None, extra=None, zoom=None, frame=None):
    """回傳 RGB 的 PIL 圖。ss = 超取樣倍數（先畫大再縮小，邊緣比較平滑）。
    extra（dict）會填入 project（投影函式）和 depth（超取樣後的深度圖），給畫線、畫點用。
    zoom=(cx, cy, 倍數)：以畫面上 (cx, cy)（0–1，左上 = 0）為中心放大（第五輪細節圖）；None = 跟以前一樣。
    frame=(中心, 半邊)：第七輪，用固定的相機看模型上的一塊（見 _camera）；extra["unit"] = 深度 1 是模型的多長。"""
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    big = size * ss
    img = np.empty((big, big, 3))
    img[:] = np.array(BG) / 255.0
    if len(f) == 0 or len(v) == 0:
        return Image.fromarray((img * 255).astype(np.uint8)).resize((size, size), Image.LANCZOS)
    project, c, r, R = _camera(v, az, el, big, frame=frame)
    cam = (v - c) @ R.T / r                             # 單位球裡
    sv = project(v)
    if zoom is not None:
        zx, zy, zf = float(zoom[0]) * big, float(zoom[1]) * big, float(zoom[2])
        sv = sv.copy()
        sv[:, 0] = (sv[:, 0] - zx) * zf + big / 2.0
        sv[:, 1] = (sv[:, 1] - zy) * zf + big / 2.0
    fid, depth = _raster(sv, f, big, with_depth=True)
    if extra is not None:
        extra.update(project=project, depth=depth, big=big, ss=ss, unit=r)
    hit = fid >= 0
    if hit.any():
        ff = fid[hit]
        seen, at = np.unique(ff, return_inverse=True)
        py, px = np.nonzero(hit)
        cn = corner_normals(cam, f, seen)[at]            # 第九輪：平滑著色（以前每個三角形一種顏色，看起來一格一格）
        t = sv[f[ff]]
        qx, qy = px + 0.5, py + 0.5
        w = np.stack([(t[:, (k + 1) % 3, 0] - qx) * (t[:, (k + 2) % 3, 1] - qy)
                      - (t[:, (k + 1) % 3, 1] - qy) * (t[:, (k + 2) % 3, 0] - qx) for k in range(3)], axis=1)
        w = np.clip(w / w.sum(1, keepdims=True), 0, 1)
        n = np.einsum("ij,ijk->ik", w, cn)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        tri = cam[f[ff]]
        flat_z = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 2]
        n[flat_z < 0] *= -1                              # 雙面打光：法線亂掉的網格也看得清楚
        diff = np.clip(n @ LIGHT, 0, 1)
        rim = np.clip(1 - n[:, 2], 0, 1) ** 2 * 0.15
        spec = np.clip(n @ ((LIGHT + [0, 0, 1]) / np.linalg.norm(LIGHT + [0, 0, 1])), 0, 1) ** 24 * 0.25
        base = np.asarray(color if color is not None else BASE)
        shade = base[None] * (0.32 + 0.68 * diff[:, None]) + (rim + spec)[:, None]
        img[hit] = np.clip(shade, 0, 1)
    im = Image.fromarray((img * 255).astype(np.uint8))
    return im.resize((size, size), Image.LANCZOS) if ss > 1 else im


def _inset(canvas, im, box, border=(205, 205, 210)):
    x, y, w, h = box
    im = ImageOps.contain(im.convert("RGB"), (w, h))
    tile = Image.new("RGB", (w, h), (255, 255, 255))
    tile.paste(im, ((w - im.width) // 2, (h - im.height) // 2))
    canvas.paste(tile, (x, y))
    ImageDraw.Draw(canvas).rectangle([x - 1, y - 1, x + w, y + h], outline=border, width=2)


def model_thumb(mesh, path, photo=None, size=384, back=True):
    """作品縮圖：斜前方大圖、右上角斜後方小圖、左下角原圖（去背圖貼白底）。存成 JPEG，回傳檔名。"""
    import os
    canvas = render_view(mesh, 35, 20, size)
    s = size // 3
    if back:
        _inset(canvas, render_view(mesh, 215, 20, s, ss=2), (size - s - 6, 6, s, s))
    if photo is not None:
        p = photo
        if p.mode == "RGBA":
            bg = Image.new("RGBA", p.size, (255, 255, 255, 255))
            bg.alpha_composite(p)
            p = bg
        _inset(canvas, p.convert("RGB"), (6, size - int(s * 0.85) - 6, int(s * 0.85), int(s * 0.85)))
    canvas.save(path, "JPEG", quality=86)
    return os.path.basename(path)


def _yup(mesh_mm):
    """列印用（Z 朝上）轉回 GLB 的 Y 朝上，算圖的相機才會是「站著看」。"""
    import trimesh
    m = trimesh.Trimesh(vertices=np.asarray(mesh_mm.vertices, dtype=np.float64)[:, [0, 2, 1]] * [1, 1, -1],
                        faces=np.asarray(mesh_mm.faces), process=False)
    return m


def _to_yup_pts(p):
    p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
    return p[:, [0, 2, 1]] * [1, 1, -1]


# 切哪一軸 → 從哪個方向看（水平看，切面會變成一條線）
_CUT_VIEW = {"z": (35.0, 0.0), "x": (0.0, 0.0), "y": (90.0, 0.0)}


def cut_preview(mesh_mm, axis="z", frac=0.5, size=256):
    """側視圖＋紅線（切的位置）。mesh_mm 是列印用的網格（Z 朝上、mm）。回傳 RGB 的 PIL 圖。"""
    m = _yup(mesh_mm)
    az, el = _CUT_VIEW.get(axis, _CUT_VIEW["z"])
    ex = {}
    im = render_view(m, az, el, size, ss=2, extra=ex)
    lo, hi = np.asarray(mesh_mm.bounds[0], dtype=float), np.asarray(mesh_mm.bounds[1], dtype=float)
    k = "xyz".index(axis)
    frac = float(min(0.9, max(0.1, frac)))
    p0 = (lo + hi) / 2
    p0[k] = lo[k] + frac * (hi[k] - lo[k])
    p1 = p0.copy()
    j = 2 if k != 2 else 0                                         # 平面上、而且看得到的方向（直切 → 上下）
    p1[j] += (hi[j] - lo[j]) + 1.0                                 # 平面上的另一點，決定線的方向
    a, b = ex["project"](_to_yup_pts([p0, p1]))[:, :2] / ex["ss"]
    d = b - a
    n = float(np.hypot(*d)) or 1.0
    d = d / n
    if abs(d[0]) < 1e-6 and abs(d[1]) < 1e-6:
        d = np.array([1.0, 0.0])
    ends = [tuple(a - d * size * 2), tuple(a + d * size * 2)]
    draw = ImageDraw.Draw(im)
    draw.line(ends, fill=(220, 30, 30), width=3)
    return im


def thin_overlay(mesh_mm, points, path, size=384):
    """斜前方 3/4 圖，太薄的取樣點畫紅點（深度比對 z-buffer，被擋住的不畫）。存成 JPEG，回傳畫了幾個點。"""
    m = _yup(mesh_mm)
    ex = {}
    im = render_view(m, 35, 20, size, ss=2, extra=ex)
    pts = _to_yup_pts(points)
    drawn = 0
    if len(pts):
        sp = ex["project"](pts)
        big, depth = ex["big"], ex["depth"]
        xi = np.clip(sp[:, 0].astype(int), 0, big - 1)
        yi = np.clip(sp[:, 1].astype(int), 0, big - 1)
        zbuf = depth[yi, xi]
        # 在表面上的點深度約等於 z-buffer；被擋住的會差很多
        vis = np.isfinite(zbuf) & (sp[:, 2] >= zbuf - 0.03)
        draw = ImageDraw.Draw(im)
        rad = max(2, size // 128)
        for x, y in sp[vis, :2] / ex["ss"]:
            draw.ellipse([x - rad, y - rad, x + rad, y + rad], fill=(230, 20, 20))
            drawn += 1
    im.save(path, "JPEG", quality=86)
    return drawn


# ───────────────────────── 第五輪：細節圖（用完整的網格，不是手機預覽） ─────────────────────────

DETAIL_ZOOM = 2.2         # 右半邊放大幾倍
DETAIL_TOP = 0.45         # 放大外框最上面的幾成（頭通常在上面）


def _view_angles(view):
    view = view or {}
    return float(view.get("az", 0.0) or 0.0), float(view.get("el", 10.0) if view.get("el") is not None else 10.0)


def closeup(mesh, view, centre, zoom=5.0, size=640):
    """第六輪：以模型上的 centre（模型座標）為中心放大 zoom 倍的正面圖（方向 = view 的 az／el）。回傳 PIL 圖。"""
    az, el = _view_angles(view)
    v = np.asarray(mesh.vertices, dtype=np.float64)
    project, _c, _r, _R = _camera(v, az, el, size)
    sx, sy = project(np.asarray(centre, dtype=np.float64).reshape(1, 3))[0][:2]
    ss = 1 if len(mesh.faces) > 300000 else 2
    return render_view(mesh, az, el, size, ss=ss, zoom=(sx / size, sy / size, float(zoom)))


def detail_sheet(mesh, path, view=None, size=768, centre=None):
    """JPEG，寬 2×size、高 size：左 = 正面（方向用評分找到的 az／el，沒有就 0／10），
    右 = 外框上面 45 % 放大 2.2 倍（頭在上面）；給了 centre（第六輪：臉部修平點的地方，模型座標）→ 右邊改成以那一點為中心放大。
    圖裡不寫字（Pillow 內建字型沒有中文）。回傳檔名。"""
    import os
    az, el = _view_angles(view)
    big = len(mesh.faces) > 300000
    ss = 1 if big else 2                        # 很大的網格不超取樣（不然要十幾秒）
    left = render_view(mesh, az, el, size, ss=ss)
    v = np.asarray(mesh.vertices, dtype=np.float64)
    project, _c, _r, _R = _camera(v, az, el, size)
    if centre is not None:
        sp = project(np.asarray(centre, dtype=np.float64).reshape(1, 3))
    else:
        lo, hi = v.min(0), v.max(0)
        top = v[v[:, 1] >= hi[1] - DETAIL_TOP * (hi[1] - lo[1])]
        sp = project(top if len(top) else v)
    cx = (sp[:, 0].min() + sp[:, 0].max()) / 2.0 / size
    cy = (sp[:, 1].min() + sp[:, 1].max()) / 2.0 / size
    right = render_view(mesh, az, el, size, ss=ss, zoom=(cx, cy, DETAIL_ZOOM))
    sheet = Image.new("RGB", (2 * size, size), BG)
    sheet.paste(left, (0, 0))
    sheet.paste(right, (size, 0))
    ImageDraw.Draw(sheet).line([(size, 0), (size, size)], fill=(205, 205, 210), width=2)
    sheet.save(path, "JPEG", quality=88)
    return os.path.basename(path)


def compare_strip(paths, out, size=512):
    """幾張細節圖的右半邊（放大的那一半）左右排在一起，存成 JPEG。圖裡不寫字。回傳路徑；一張都讀不到 → None。"""
    tiles = []
    for p in paths:
        try:
            im = Image.open(p).convert("RGB")
        except (OSError, TypeError, AttributeError):
            continue
        w, h = im.size
        half = im.crop((w // 2, 0, w, h)) if w >= 2 * h - 2 else im
        tiles.append(ImageOps.contain(half, (size, size)))
    if not tiles:
        return None
    strip = Image.new("RGB", (size * len(tiles) + 4 * (len(tiles) - 1), size), (255, 255, 255))
    for i, t in enumerate(tiles):
        strip.paste(t, (i * (size + 4) + (size - t.width) // 2, (size - t.height) // 2))
    strip.save(out, "JPEG", quality=86)
    return out
