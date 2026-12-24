# -*- coding: utf-8 -*-
"""第七輪「臉多試幾次」：在照片上找臉、對到模型上的位置、只看頭的那一塊、把幾個候選的臉並排（只用 CPU：numpy、OpenCV、render.py、score.py）。

  detect(rgba)                    去背圖 → 臉的框 (x, y, w, h) 或 None（動漫／公仔的臉；真人臉通常找不到 → 使用者自己點）
  box_from_tap(rgba, x, y, pct)   使用者點的地方 → 正方形的框；點到背景 → None
  locate(mesh, rgba, view, box)   照片上的框 → 模型上的位置和大小；對不上 → None
  head_bounds(mesh, face)         只解頭的那個方塊（精修模型的座標）和要用的格數
  fix_frame / to_model            解碼器的輸出 → 原本那個網格的座標
  tiles(mesh, face)               頭的正面圖＋深度圖（每個候選同一個相機，所以可以直接比）
  consensus(depths)               每個候選跟其他候選差多少（中位數）；只記錄，預設不拿來選（spec-round7 §1.5）
  head_drift(head, mesh, face)    頭跟原本的形狀比，憑空長出來／不見的表面有多少（壞掉的臉靠這個擋）
  strip(paths, chosen, out, bad)  候選並排：左上角編號、藍框 = 用的那個、紅線 = 量到跑掉的

它不會判斷哪張臉好看：沒有一個數字能跟眼睛一致（spec-round7 §1.5），所以是把候選並排，由使用者挑。

資料檔 data/lbpcascade_animeface.xml：nagadomi/lbpcascade_animeface，MIT 授權（寫在檔案開頭）。
"""
import hashlib
import math
import os

import numpy as np

import render

CASCADE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "lbpcascade_animeface.xml")
CASCADE_SHA256 = "9376d30ac38db6bda2a68b88b3b76bbd7e6aa33af47f7f5c76bc88ca75f1ce30"
DETECT_SIZES = (768, 1024, 1536)     # 整張圖縮放成這幾種大小各找一次
DETECT_SCALE = 1.05                  # 不要改大：1.1 就找不到了（原型 p2）
DETECT_NEIGHBOURS = 5
DETECT_AGREE = 2                     # 至少幾種大小都找到才算（擋掉物品的誤判）
DETECT_IOU = 0.4
HEAD_BOX = 1.6                       # 只解頭的那個方塊：半邊長 = 1.6 × 臉的半徑（瀏海、帽子在裡面）
TILE = 384                           # 候選圖的邊長
TILE_WIN = 1.25                      # 候選圖的半邊 = 1.25 × 臉的半徑
DEPTH_TILE = 160
DEPTH_CLIP = 0.35                    # 深度差最多算 0.35 個頭的半徑
US_SCALE = 0.99                      # worker_refine.DEFAULTS["scale"]
VIEW_MARGIN = 0.04                   # score.silhouette 的相機留邊
LOCATE_IOU = 0.5                     # 輪廓對不上到這種程度就不要猜
LOCATE_PX = (1.0, 2.0, 4.0, 8.0)     # 找頂點的範圍（score 的畫面，像素）
GAP = 4                              # 並排圖的間隔
DRIFT_BALL = 1.4                     # 頭有沒有壞掉：量臉的中心多大的範圍（× 臉的半徑）
DRIFT_FAR = 0.25                     # 離原本的表面超過這麼遠算「跑掉」（× 臉的半徑）
BLUE, RED = (30, 110, 235), (225, 40, 40)

_CASCADE = {"path": None, "obj": None}


def _log(text):
    print("facepick: " + text, flush=True)


# ───────────────────────── 照片上的臉 ─────────────────────────

def _cascade():
    """分類器；檔案不見、內容不對、讀不進去 → None（每個檔案只印一次）。"""
    if _CASCADE["path"] == CASCADE:
        return _CASCADE["obj"]
    obj = None
    try:
        with open(CASCADE, "rb") as fh:
            sha = hashlib.sha256(fh.read()).hexdigest()
        if sha != CASCADE_SHA256:
            _log("%s 的內容不對，不自動找臉（還是可以自己點）" % CASCADE)
        else:
            import cv2
            obj = cv2.CascadeClassifier(CASCADE)
            if obj.empty():
                obj = None
                _log("OpenCV 讀不進 %s，不自動找臉" % CASCADE)
    except Exception as e:   # noqa: BLE001 — 找不到臉不影響其他功能
        obj = None
        _log("不能自動找臉：%r" % e)
    _CASCADE.update(path=CASCADE, obj=obj)
    return obj


def _iou(a, b):
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / float(a[2] * a[3] + b[2] * b[3] - w * h)


def _agree(found, alpha):
    """[(哪一種大小, x, y, w, h)] → 至少 DETECT_AGREE 種大小都找到、中心在主體上、最大的那個框。"""
    groups = []
    for size, box in found:
        for g in groups:
            if _iou(np.mean([b for _s, b in g], axis=0), box) >= DETECT_IOU:
                g.append((size, box))
                break
        else:
            groups.append([(size, box)])
    best = None
    for g in groups:
        if len({s for s, _b in g}) < DETECT_AGREE:
            continue
        x, y, w, h = np.mean([b for _s, b in g], axis=0)
        cx, cy = int(x + w / 2), int(y + h / 2)
        if not (0 <= cy < alpha.shape[0] and 0 <= cx < alpha.shape[1]) or alpha[cy, cx] <= 127:
            continue
        if best is None or w * h > best[2] * best[3]:
            best = (x, y, w, h)
    return None if best is None else tuple(int(round(t)) for t in best)


_REAL = {"obj": None, "tried": False}
REAL_CASCADE = "haarcascade_frontalface_alt.xml"       # OpenCV 自己帶的；真人、貓、豹都找得到（第九輪，12 張圖試的）


def _real_cascade():
    if not _REAL["tried"]:
        _REAL["tried"] = True
        try:
            import cv2
            c = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, REAL_CASCADE))
            _REAL["obj"] = None if c.empty() else c
        except Exception as e:   # noqa: BLE001 — 這版 OpenCV 沒帶就只找動漫臉
            _log("沒有找真人臉的分類器：%r" % e)
    return _REAL["obj"]


def detect(rgba):
    """去背圖上的臉 (x, y, w, h)（原圖的像素）；找不到、沒有分類器、出錯 → None。約 1 秒。
    動漫臉和真人臉各找一次；兩個都找到、位置不一樣 → 用比較上面的（身上的花紋、皺褶常被當成臉）。"""
    both = [b for b in (_detect(rgba, _cascade()), _detect(rgba, _real_cascade())) if b]
    return min(both, key=lambda b: b[1]) if both else None


def _detect(rgba, clf):
    if clf is None:
        return None
    try:
        import cv2
        a = np.asarray(rgba.convert("RGBA")).astype(np.float32)
        al = a[..., 3:4] / 255.0
        gray = cv2.cvtColor((a[..., :3] * al + 255 * (1 - al)).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        found = []
        for size in DETECT_SIZES:                       # 縮放整張圖，不是主體的外框
            k = size / float(max(gray.shape))
            g = cv2.resize(gray, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
            for b in clf.detectMultiScale(cv2.equalizeHist(g), DETECT_SCALE, DETECT_NEIGHBOURS, minSize=(24, 24)):
                found.append((size, tuple(float(t) / k for t in b)))
        return _agree(found, a[..., 3])
    except Exception as e:   # noqa: BLE001
        _log("找臉失敗：%r" % e)
        return None


def _subject(alpha):
    ys, xs = np.nonzero(alpha > 127)
    return (max(xs.max() - xs.min(), ys.max() - ys.min()) + 1) if len(xs) else 0


def box_from_tap(rgba, x, y, pct):
    """點的地方當中心、邊長 = 主體長邊 × pct % 的正方形。點到透明的地方（背景）→ None。"""
    alpha = np.asarray(rgba.convert("RGBA"))[..., 3]
    x, y = float(x), float(y)
    if not (0 <= x < alpha.shape[1] and 0 <= y < alpha.shape[0]) or alpha[int(y), int(x)] <= 127:
        return None
    side = max(8.0, _subject(alpha) * float(pct) / 100.0)
    return (int(round(x - side / 2)), int(round(y - side / 2)), int(round(side)), int(round(side)))


def box_pct(rgba, box):
    """框的邊長是主體長邊的幾 %（自動找到的框 → 滑桿的位置）。"""
    s = _subject(np.asarray(rgba.convert("RGBA"))[..., 3])
    return 100.0 * max(box[2], box[3]) / s if s else None


# ───────────────────────── 照片 → 模型 ─────────────────────────

def locate(mesh, rgba, view, box):
    """照片上的框 → {"centre", "radius"（模型座標）, "centre_n", "radius_n"（佔最長邊）, "az", "el", "iou"}；對不上 → None。
    用評分的那一套把照片跟模型的輪廓對齊（80 萬面約 10–17 秒），再取那個位置最前面的頂點。
    centre_n 跟 facefix.normalise_centre 同一種寫法。"""
    import facefix
    import score
    x, y, w, h = [float(t) for t in box]
    try:
        fr = score.photo_frame(rgba)
    except ValueError:
        return None
    full = np.asarray(mesh.vertices, dtype=np.float64)
    if not len(full) or max(w, h) <= 0:
        return None
    v, f = score._light(full, np.asarray(mesh.faces, dtype=np.int64), score.LIGHT_FACES)
    prior = (view or {}).get("az")
    vs = score.view_search(fr["P"], v, f, None if prior is None else float(prior))
    if vs["tf"] is None or vs["iou"] < LOCATE_IOU:
        return None
    n = fr["n"]
    ps, ptx, pty = fr["tf"]
    k = min(1.0, 1024.0 / max(rgba.size)) * ps               # 照片像素 → 評分的畫面（大圖先縮到 1024）
    fx, fy = (x + w / 2) * k + ptx, (y + h / 2) * k + pty
    project, _c, rad, _R = render._camera(full, vs["az"], vs["el"], n, margin=VIEW_MARGIN)
    vscale, vtx, vty = vs["tf"]
    sv = project(full)
    sx, sy = sv[:, 0] * vscale + vtx, sv[:, 1] * vscale + vty
    for win in LOCATE_PX:
        near = np.nonzero((np.abs(sx - fx) <= win) & (np.abs(sy - fy) <= win))[0]
        if len(near):
            i = near[np.argmax(sv[near, 2])]                 # z 越大越靠近相機
            radius = max(w, h) * k * rad / (n * (1 - 2 * VIEW_MARGIN) / 2.0 * vscale)
            return {"centre": [float(t) for t in full[i]], "radius": float(radius),
                    "centre_n": facefix.normalise_centre(mesh, full[i]),
                    "radius_n": float(radius / (float(max(mesh.extents)) or 1.0)),
                    "az": float(vs["az"]), "el": float(vs["el"]), "iou": round(float(vs["iou"]), 3)}
    return None


# ───────────────────────── 精修模型的座標 ─────────────────────────

def us_frame(mesh):
    """精修模型自己的座標：x_us = (x − 外框中心) · k（最長邊 = 2 × 0.99）。回傳 (外框中心, k)。"""
    lo, hi = np.asarray(mesh.bounds, dtype=np.float64)
    return (lo + hi) / 2.0, 2.0 * US_SCALE / (float(max(hi - lo)) or 1.0)


def head_bounds(mesh, face):
    """只解頭的方塊：([最小 xyz, 最大 xyz], 格數)。每一格跟整件用 1024 解的一樣大。超出去就整個移進來，不切掉。"""
    bc, k = us_frame(mesh)
    c = (np.asarray(face["centre"], dtype=np.float64) - bc) * k
    h = min(0.5, HEAD_BOX * float(face["radius"]) * k)
    c = np.clip(c, -1.0 + h, 1.0 - h)
    octree = int(min(512, max(192, 64 * math.ceil(1024 * h / 64.0 - 1e-9))))
    return [float(t) for t in np.r_[c - h, c + h]], octree


def head_sphere(mesh, face):
    """實驗 E3：頭的球（精修模型的座標）{"c": [x, y, z], "r": 半徑}。"""
    bc, k = us_frame(mesh)
    return {"c": [float(t) for t in (np.asarray(face["centre"], dtype=np.float64) - bc) * k],
            "r": float(face["radius"]) * k}


def actual_res(octree):
    """解碼器實際用的最細格數：1024 → 1008、512 → 504、256 → 252（worker_refine._actual_res 是同一個算法）。"""
    r = [int(octree)]
    while r[-1] // 2 >= 63:
        r.append(r[-1] // 2)
    return (round(r[-1] / 4) * 4 - 1) * 2 ** (len(r) - 1)


def fix_frame(vertices, bounds, octree):
    """上游的表面擷取用 octree + 1 去除，可是實際只有 actual_res 格，所以輸出往方塊的角落縮了一點：還原。
    bounds：一個數字 b（整個，±b）或六個數字。"""
    v = np.asarray(vertices, dtype=np.float64)
    bmin = np.full(3, -float(bounds)) if np.isscalar(bounds) else np.asarray(bounds[:3], dtype=np.float64)
    return bmin + (v - bmin) * ((int(octree) + 1) / float(actual_res(octree)))


def to_model(vertices_us, mesh):
    """精修模型的座標 → 原本那個網格的座標。"""
    bc, k = us_frame(mesh)
    return np.asarray(vertices_us, dtype=np.float64) / k + bc


def decoded(path, bounds, octree, mesh):
    """decode 的輸出檔 → 放回原本那個網格座標的網格；空的 → None。"""
    import trimesh
    m = trimesh.load(path, force="mesh", process=False)
    if m is None or not len(m.faces):
        return None
    return trimesh.Trimesh(to_model(fix_frame(m.vertices, bounds, octree), mesh), np.asarray(m.faces), process=False)


def head_drift(head, mesh, face, n=120000):
    """只解出來的頭（decoded 的結果）跟精修前的形狀比：{"new": 憑空長出來的, "lost": 不見的, "max": 最遠}。
    new、lost 是比例，max 的單位是臉的半徑。整件一起量（score.drift）的話，眼睛前面多一條帶子只佔 0.3 %，跟沒事分不開；
    只量頭：正常的 0 %、帶子 6.8 %、頭上長一大塊 23.5 %（docs/gpu-results-round7.md）。"""
    import trimesh
    from scipy.spatial import cKDTree
    r, c = float(face["radius"]), np.asarray(face["centre"], dtype=np.float64)
    bc, k = us_frame(mesh)
    b = np.asarray(head_bounds(mesh, face)[0]) / k
    lo, hi = b[:3] + bc, b[3:] + bc                       # 解出來的方塊；外面本來就沒有東西，不能算「不見」
    f = np.asarray(mesh.triangles)
    near = ((f.max(1) >= lo - r) & (f.min(1) <= hi + r)).all(1)      # 原本的形狀只取頭附近的面，點才夠密
    if not near.any():
        return None
    src = trimesh.Trimesh(np.asarray(mesh.vertices), np.asarray(mesh.faces)[near], process=False)
    a = np.asarray(trimesh.sample.sample_surface(head, n, seed=1)[0])
    s = np.asarray(trimesh.sample.sample_surface(src, n, seed=0)[0])
    ball = DRIFT_BALL * r
    qa = a[np.linalg.norm(a - c, axis=1) < ball]
    m = DRIFT_FAR * r
    qs = s[(np.linalg.norm(s - c, axis=1) < ball) & ((s >= lo + m) & (s <= hi - m)).all(1)]
    da = cKDTree(s).query(qa)[0] / r if len(qa) else np.zeros(1)
    ds = cKDTree(a).query(qs)[0] / r if len(qs) else np.zeros(1)
    return {"new": round(float((da > DRIFT_FAR).mean()), 4), "lost": round(float((ds > DRIFT_FAR).mean()), 4),
            "max": round(float(max(da.max(), ds.max())), 3)}


# ───────────────────────── 候選的圖 ─────────────────────────

def tiles(mesh, face):
    """頭的正面圖（TILE²）和深度圖（DEPTH_TILE²，單位 = 頭的半徑，沒有表面 = NaN）。相機只看 face，所以每個候選都對得齊。"""
    half = TILE_WIN * float(face["radius"])
    ex = {}
    im = render.render_view(mesh, face["az"], face["el"], TILE, ss=1, extra=ex, frame=(face["centre"], half))
    if "depth" not in ex:                                    # 空的網格
        return im, np.full((DEPTH_TILE, DEPTH_TILE), np.nan)
    i = ((np.arange(DEPTH_TILE) + 0.5) * ex["big"] / float(DEPTH_TILE)).astype(int)
    z = ex["depth"][np.ix_(i, i)]
    return im, np.where(np.isfinite(z), z * ex["unit"] / float(face["radius"]), np.nan)


def dist(a, b):
    """兩張深度圖差多少（均方根，單位 = 頭的半徑）；只有一邊有表面的像素算最大值。"""
    ha, hb = np.isfinite(a), np.isfinite(b)
    u = ha | hb
    if not u.any():
        return 0.0
    d = np.where(ha & hb, np.minimum(np.abs(np.where(ha, a, 0.0) - np.where(hb, b, 0.0)), DEPTH_CLIP), DEPTH_CLIP)[u]
    return float(np.sqrt((d ** 2).mean()))


def consensus(depths):
    """每個候選到其他候選的距離的中位數（越小 = 跟大家越像）。只有一個 → [0.0]。"""
    n = len(depths)
    if n < 2:
        return [0.0] * n
    m = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            m[i, j] = m[j, i] = dist(depths[i], depths[j])
    return [float(np.median(np.delete(m[i], i))) for i in range(n)]


def strip(tile_paths, chosen, out, bad=()):
    """候選並排存成 JPEG。tile_paths 裡的 None／讀不到的 → 灰色的格子。chosen：用的是第幾個（0 開始；None = 不畫框）。
    圖裡只有數字（Pillow 內建的字型沒有中文）。回傳路徑。"""
    from PIL import Image, ImageDraw, ImageFont
    n = max(1, len(tile_paths))
    sheet = Image.new("RGB", (n * TILE + (n - 1) * GAP, TILE), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.load_default(34)
    except TypeError:                                        # 舊的 Pillow 沒有大小
        font = ImageFont.load_default()
    for i, p in enumerate(tile_paths):
        x = i * (TILE + GAP)
        try:
            with Image.open(p) as im:
                sheet.paste(im.convert("RGB").resize((TILE, TILE)), (x, 0))
        except (OSError, AttributeError, TypeError, ValueError):
            draw.rectangle([x, 0, x + TILE - 1, TILE - 1], fill=(200, 200, 204))
        if i in bad:
            draw.line([(x + 8, TILE - 8), (x + TILE - 8, 8)], fill=RED, width=6)
        if i == chosen:
            draw.rectangle([x, 0, x + TILE - 1, TILE - 1], outline=BLUE, width=6)
        draw.rectangle([x + 10, 10, x + 50, 54], fill=(255, 255, 255), outline=(120, 120, 126))
        draw.text((x + 21, 11), str(i + 1), fill=(20, 20, 24), font=font)
    sheet.save(out, "JPEG", quality=88)
    return out
