# -*- coding: utf-8 -*-
"""自動評分（第五輪，只用 CPU：NumPy、OpenCV、SciPy、render.py、printprep.py；不用 torch）。

分數 = 輪廓像不像（主要）＋細的東西有沒有做出來＋（細節，權重 0）− 列印上的扣分。
**它只看輪廓**：看不出臉細不細、背面對不對。所以它是「篩掉明顯做壞的、平手時幫忙挑」，不是裁判。

  score_mesh(mesh, rgba, model, longest_mm)  → {"v", "total", "sil", "missing", "extra", "thin_keep", "detail",
                                                 "pen", "pen_why", "view", "facts", "weights", "secs"} 或 {"error"}
  rescore(score, cfg)                         權重改了：用存好的各項重算總分（不重畫）
  better(a, b, cfg)                           +1／0（差不多）／-1
  geom_delta(a, b, longest_mm)                兩個網格的表面差幾 mm（更細那一級用）

輪廓分數的做法（規格 §5.4，原型在 tools/r5/r5_score.py）：
  1. 去背圖的遮罩縮放到 N×N：「核心」（開運算去掉細的東西、留最大塊）的重心放正中間、面積佔 20 %
  2. 模型從照片的方向（VIEW_PRIOR，左右 ±15°、仰角 0／10／20°）正交投影，每個姿勢再試幾個 2D 縮放／位移
  3. 最好的那個直接在照片的座標裡重畫一次，算「容許邊界 2 px 誤差的 IoU」
  4. 分數太低（< 0.55）或不知道方向 → 360° 粗找一圈再細找
輪廓分不出正面和背面（從後面看的輪廓 = 從前面看的鏡像），所以不找鏡像。
"""
import time

import numpy as np

V = 1
N = 256                       # 遮罩的工作大小
FILL = 0.20                   # 核心佔畫面的比例
CORE_FRAC = 0.035             # 核心：開運算半徑 = 0.035 × sqrt(面積)
TOL_PX = 2                    # 容許邊界誤差（px）
# 照片是從模型的哪個方位角拍的（None = 不知道，每次都 360° 找）。
# 實驗 E0（2026-11-30，真的公仔照片）：Hunyuan3D-2.1 在 az 0、el 10 最好（IoU 0.895，明顯的最大值）→ 輸出跟照片同一個方向，0 對。
# TripoSG 在 az 15、el 20（它把燈架丟了，所以輪廓本來就不像）→ 維持 0。TRELLIS.2 還沒量 → None。
VIEW_PRIOR = {"hunyuan21": 0.0, "hunyuan2mv": 0.0, "triposg": 0.0, "trellis2": None}
ELEVATIONS = (0, 10, 20)
# 照方向找的最好結果低於這個 → 360° 再找一次。第九輪從 0.55 改成 0.92：斜拍的椅子，模型是轉正的、形狀也對，
# 只在正面 ±15° 找卻停在 0.57（多 3 秒，但自動挑模型、換頭都靠這個方向）
WIDE_BELOW = 0.92
WIDE_ELEVATIONS = (0, 10, 20, 30, 45, 60)      # 從上面往下拍的（杯子、桌上的鞋子）
BACK_BELOW = 0.55
FRONT_HALF = 80               # 前面這半邊：離正面最多幾度
WIDE_TOP = 4                  # 粗找的前幾名各自細找
REFINE_STEPS = (8, 4, 2)      # 細找：方位角、仰角每次移幾度
LIGHT_FACES = 60000           # 算分用的網格最多幾面（先簡化）
WIDE_FACES = 8000             # 粗找用的網格
WIDE_SIZE = 128
EDGE_SIZE = 384
# 權重／門檻：prefs.json 的 "score" 可以改。w_detail（邊緣吻合）0：實驗 E2 證明它跟眼睛一致才打開；
# tie（差多少分以內算「差不多」）1.5：E2 量到評分本身的雜訊後再調（雜訊的 2 倍）
DEFAULTS = {"w_sil": 0.85, "w_thin": 0.15, "w_detail": 0.0, "tie": 1.5, "min_gain": 1.5,
            "guard_drop": 3.0, "same_mm": 0.10, "guard_drift": 0.003, "view": {}}
# guard_drift：二次精修有多少比例的表面可以離原本很遠（drift）。實機（2026-12-22，修補後）：正常的 0.00 %、
# 臉上多一條帶子的 0.46 %、頭上長出一大塊的 2.83 % → 0.3 %
# same_mm：兩級之間 95 % 的表面相差不到這麼多 mm 就算「一樣」。實機（2026-11-30）512 對 768 是 0.05–0.06 mm，
# 近看完全一樣，也比一般列印的層厚（0.1–0.2 mm）小 → 0.10
EXPLAIN = "（分數只比輪廓，看不出臉細不細、背面對不對）"


def config(over=None):
    """DEFAULTS 蓋上 prefs["score"]（壞掉的值不理）。"""
    c = dict(DEFAULTS)
    for k, v in (over or {}).items():
        if k == "view" and isinstance(v, dict):
            c["view"] = dict(v)
        elif k in c:
            try:
                c[k] = float(v)
            except (TypeError, ValueError):
                pass
    return c


def prior_for(model, cfg=None):
    """這個模型的照片方位角（prefs score.view 可以蓋過）。沒有這個模型 → 0。"""
    view = (cfg or {}).get("view") or {}
    if model in view:
        v = view[model]
        return None if v is None else float(v)
    return VIEW_PRIOR.get(model, 0.0)


# ───────────────────────── 遮罩 ─────────────────────────

def _cv2():
    import cv2
    return cv2


def _disc(r):
    cv2 = _cv2()
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def core(mask, frac=CORE_FRAC):
    """開運算（半徑跟 sqrt(面積) 成比例）去掉細的東西，只留最大塊。回傳 (核心, 半徑)。"""
    cv2 = _cv2()
    m = mask.astype(np.uint8)
    r = max(1, int(round(frac * np.sqrt(max(1, int(m.sum()))))))
    o = cv2.morphologyEx(m, cv2.MORPH_OPEN, _disc(r))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(o, connectivity=8)
    if n > 2:
        o = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    return o.astype(bool), r


def norm_tf(mask, n=N):
    """(s, tx, ty)：核心的重心移到正中間、核心面積變成 FILL·n²。"""
    c, _ = core(mask)
    if not c.any():
        c = mask
    ys, xs = np.nonzero(c)
    s = float(np.sqrt(FILL * n * n / float(len(xs))))
    return s, n / 2.0 - s * xs.mean(), n / 2.0 - s * ys.mean()


def warp(mask, tf, n=N):
    cv2 = _cv2()
    s, tx, ty = tf
    M = np.array([[s, 0, tx], [0, s, ty]], dtype=np.float64)
    flag = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    return cv2.warpAffine(mask.astype(np.uint8) * 255, M, (n, n), flags=flag) > 127


def _warp_f(img, tf, n):
    cv2 = _cv2()
    s, tx, ty = tf
    M = np.array([[s, 0, tx], [0, s, ty]], dtype=np.float64)
    return cv2.warpAffine(img.astype(np.float32), M, (n, n), flags=cv2.INTER_LINEAR, borderValue=1.0)


def photo_frame(rgba, n=N):
    """去背圖 → {"P": 照片遮罩 n×n, "M": 2×3, "thin": 細的部分 | None, "gray": 亮度 n×n, ...}。"""
    a = np.asarray(rgba.convert("RGBA"))
    k = 1.0
    if max(a.shape[:2]) > 1024:            # 大圖先縮（只影響速度）
        from PIL import Image
        k = 1024.0 / max(a.shape[:2])
        im = rgba.convert("RGBA").resize((max(1, int(a.shape[1] * k)), max(1, int(a.shape[0] * k))), Image.LANCZOS)
        a = np.asarray(im)
    mask = a[..., 3] > 127
    if not mask.any():
        raise ValueError("去背圖是空的")
    tf = norm_tf(mask, n)
    P = warp(mask, tf, n)
    al = a[..., 3:4].astype(np.float32) / 255.0
    rgb = a[..., :3].astype(np.float32) / 255.0 * al + (1 - al)
    lum = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
    Pc, r = core(P)
    cv2 = _cv2()
    thin = P & ~cv2.dilate(Pc.astype(np.uint8), _disc(r)).astype(bool)
    if thin.sum() < 0.01 * P.sum():
        thin = None
    s, tx, ty = tf
    return {"P": P, "M": [[s, 0.0, tx], [0.0, s, ty]], "thin": thin, "gray": _warp_f(lum, tf, n), "n": n,
            "src_mask": mask, "src_lum": lum, "tf": tf}


# ───────────────────────── 模型的輪廓 ─────────────────────────

def silhouette(v, f, az, el, tf=None, size=N, maps=False):
    """模型從 (az, el) 看過去的輪廓（正交投影，跟 render.py 同一個相機）。tf=(s, tx, ty) 直接套在投影後的頂點上。
    maps=True → (遮罩, 深度, 法線圖)。"""
    import render
    project, c, rad, R = render._camera(v, az, el, size, margin=0.04)
    sv = project(v)
    if tf is not None:
        s, tx, ty = tf
        sv = sv.copy()
        sv[:, 0] = sv[:, 0] * s + tx
        sv[:, 1] = sv[:, 1] * s + ty
    if not maps:
        return render._raster(sv, f, size) >= 0
    fid, depth = render._raster(sv, f, size, with_depth=True)
    hit = fid >= 0
    cam = (v - c) @ R.T / rad
    tri = cam[f]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    nrm[nrm[:, 2] < 0] *= -1
    nm = np.zeros(fid.shape + (3,), np.float32)
    nm[hit] = nrm[fid[hit]]
    return hit, np.where(hit, depth, 0.0).astype(np.float32), nm


def tol_iou(P, R, t=TOL_PX):
    """離對方 t 個像素以內的不算錯。回傳 (iou, 照片有、模型沒有的比例, 模型多出來的比例)。"""
    cv2 = _cv2()
    k = np.ones((2 * t + 1, 2 * t + 1), np.uint8)
    inter = int((P & R).sum())
    p_only = int((P & ~cv2.dilate(R.astype(np.uint8), k).astype(bool)).sum())
    r_only = int((R & ~cv2.dilate(P.astype(np.uint8), k).astype(bool)).sum())
    d = inter + p_only + r_only
    return (inter / float(d) if d else 0.0, p_only / float(max(1, P.sum())), r_only / float(max(1, R.sum())))


def _pose(P, v, f, az, el, n, scales=(0.95, 1.0, 1.05), shifts=(-3, 0, 3), raw=None, base=None):
    """一個姿勢：畫一次原始輪廓，用 warp 試幾個 2D 縮放／位移（便宜），回傳 (iou, tf, raw)。"""
    if raw is None:
        raw = silhouette(v, f, az, el, size=n)
    if not raw.any():
        return 0.0, None, raw
    s0, tx0, ty0 = base if base is not None else norm_tf(raw, n)
    best = (-1.0, None)
    for ds in scales:
        for dx in shifts:
            for dy in shifts:
                tf = (s0 * ds, n / 2.0 - ds * (n / 2.0 - tx0) + dx, n / 2.0 - ds * (n / 2.0 - ty0) + dy)
                q = tol_iou(P, warp(raw, tf, n))[0]
                if q > best[0]:
                    best = (q, tf)
    return best[0], best[1], raw


def _local(P, v, f, az0, n):
    best = None
    for el in ELEVATIONS:
        for az in (az0 - 15, az0, az0 + 15):
            q, tf, raw = _pose(P, v, f, az, el, n)
            if best is None or q > best[0]:
                best = (q, az % 360, el, tf, raw)
    return best


def _climb(P, v, f, az, el, n, steps, ok=lambda a, e: True):
    """從 (az, el) 開始，往四個方向試、好就移過去，步子越來越小；ok(az, el) 不准的方向不去。回傳跟 _local 一樣的東西。"""
    q, tf, raw = _pose(P, v, f, az, el, n)
    best, seen = (q, az % 360, el, tf, raw), {(az % 360, el)}
    for st in steps:
        for _ in range(6):
            was = best
            for da, de in ((st, 0), (-st, 0), (0, st), (0, -st)):
                a, e = (was[1] + da) % 360, min(85, max(-30, was[2] + de))
                if (a, e) in seen or not ok(a, e):
                    continue
                seen.add((a, e))
                q, tf, raw = _pose(P, v, f, a, e, n)
                if q > best[0]:
                    best = (q, a, e, tf, raw)
            if best is was:
                break
    return best


def _light(v, f, faces):
    if len(f) <= faces:
        return v, f
    try:
        import pymeshlab
        ms = pymeshlab.MeshSet()
        ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.asarray(v, dtype=np.float64),
                                   face_matrix=np.asarray(f, dtype=np.int32)))
        ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int(faces), preservetopology=True)
        c = ms.current_mesh()
        return np.asarray(c.vertex_matrix(), dtype=np.float64), np.asarray(c.face_matrix(), dtype=np.int64)
    except Exception:   # noqa: BLE001 — 沒有 pymeshlab 就照原樣（比較慢）
        return v, f


def view_search(P, v, f, prior, wide=False, reach=None):
    """找最像照片的方向。reach=(方位角離 prior 最多幾度, 仰角最多幾度)：知道不可能轉太多的時候（換頭）用。回傳 {"az", "el", "tf", "iou", "missing", "extra", "searched", "R"}。"""
    import cv2
    n = P.shape[0]
    searched = False
    best = None if (prior is None or wide) else _local(P, v, f, float(prior), n)
    if best is None or best[0] < WIDE_BELOW:
        searched = True
        vw, fw = _light(v, f, WIDE_FACES)
        Pw = cv2.resize(P.astype(np.uint8) * 255, (WIDE_SIZE, WIDE_SIZE), interpolation=cv2.INTER_AREA) > 127
        # 從正後方看，輪廓剛好左右相反，光看輪廓會前後搞混 → 知道正面在哪就只找前面這半邊；真的很不像才 360°
        half = prior is not None and not wide and best is not None and best[0] >= BACK_BELOW
        span = reach[0] if reach and prior is not None else FRONT_HALF if half else 180
        high = reach[1] if reach else 90

        def ok(a, e):
            return (span >= 180 or abs((a - float(prior) + 180) % 360 - 180) <= span) and abs(e) <= high
        tops = []
        for el in WIDE_ELEVATIONS:
            for az in range(0, 360, 15):
                if not ok(az, el):
                    continue
                q = _pose(Pw, vw, fw, az, el, WIDE_SIZE, scales=(1.0,), shifts=(0,))[0]
                tops.append((q, float(az), float(el)))
        tops.sort(key=lambda t: -t[0])
        picked = []
        for t in tops:                                       # 前幾名，彼此隔 30° 以上
            if all(min(abs(t[1] - o[1]), 360 - abs(t[1] - o[1])) >= 30 or abs(t[2] - o[2]) >= 20 for o in picked):
                picked.append(t)
            if len(picked) == WIDE_TOP:
                break
        cands = [_climb(Pw, vw, fw, az, el, WIDE_SIZE, REFINE_STEPS[:-1], ok) for _q, az, el in picked]
        az, el = max(cands, key=lambda c: c[0])[1:3]
        cand = _climb(P, v, f, az, el, n, REFINE_STEPS[-1:], ok)     # 原本的網格只走最後幾步（畫一次很慢）
        if best is None or cand[0] > best[0]:
            best = cand
    else:
        # 一格 15° 太粗：往旁邊細找（第九輪：從上面往下拍的馬克杯，角度差 15° 就少 5 分，害「自動」換掉比較好的那個）
        vw, fw = _light(v, f, WIDE_FACES)
        Pw = cv2.resize(P.astype(np.uint8) * 255, (WIDE_SIZE, WIDE_SIZE), interpolation=cv2.INTER_AREA) > 127
        a0 = best[1]                       # 左右只准再轉一點點：轉太多，變寬的模型也會剛好對上
        az, el = _climb(Pw, vw, fw, a0, best[2], WIDE_SIZE, REFINE_STEPS,
                        lambda a, e: abs((a - a0 + 180) % 360 - 180) <= 4 and abs(e) <= (reach or (0, 60))[1])[1:3]
        q, tf, raw = _pose(P, v, f, az, el, n)
        if q > best[0]:
            best = (q, az, el, tf, raw)
    q, az, el, tf, raw = best
    if tf is None:
        return {"az": az, "el": el, "tf": None, "iou": 0.0, "missing": 1.0, "extra": 0.0, "searched": searched,
                "R": np.zeros_like(P)}
    # 細調一步（縮放 ±2 %、位移 ±1 px），最後直接在照片的座標裡畫（不重新取樣，沒有縮放的雜訊）
    q2, tf2, _ = _pose(P, v, f, az, el, n, scales=(0.98, 1.0, 1.02), shifts=(-1, 0, 1), raw=raw, base=tf)
    R = silhouette(v, f, az, el, tf2, n)
    iou, miss, extra = tol_iou(P, R)
    return {"az": int(round(az)) % 360, "el": int(round(el)), "tf": [float(x) for x in tf2], "iou": iou, "missing": miss,
            "extra": extra, "searched": searched, "R": R}


def thin_keep(frame, R):
    """照片上細的部分，有多少在模型輪廓 2 px 以內。照片沒什麼細的 → None。"""
    thin = frame.get("thin")
    if thin is None:
        return None
    cv2 = _cv2()
    Rd = cv2.dilate(R.astype(np.uint8), np.ones((2 * TOL_PX + 1, 2 * TOL_PX + 1), np.uint8)).astype(bool)
    return float((thin & Rd).sum()) / float(max(1, thin.sum()))


# ───────────────────────── 細節（邊緣吻合；權重 0） ─────────────────────────

def edge_agreement(frame, depth, normals, R):
    """照片的邊（Canny）跟模型的幾何邊（深度、法線的跳動）對不對得上：2 px 容許的 F1。
    畫的、陰影、反光也是邊 → 在公仔上不可靠，所以預設權重 0。邊太少（< 20 px）→ None。"""
    cv2 = _cv2()
    n = R.shape[0]
    k = n / float(frame["n"])
    s, tx, ty = frame["tf"]
    tfn = (s * k, tx * k, ty * k)
    P = warp(frame["src_mask"], tfn, n)
    gray = _warp_f(frame["src_lum"], tfn, n)
    g = cv2.GaussianBlur((gray * 255).astype(np.uint8), (0, 0), 1.2)
    ep = (cv2.Canny(g, 30, 80) > 0) & cv2.erode(P.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    d = cv2.GaussianBlur(depth, (0, 0), 0.8)
    gd = np.hypot(cv2.Sobel(d, cv2.CV_32F, 1, 0), cv2.Sobel(d, cv2.CV_32F, 0, 1))
    gn = np.zeros_like(gd)
    for c in range(3):
        ch = cv2.GaussianBlur(normals[..., c], (0, 0), 0.8)
        gn += np.hypot(cv2.Sobel(ch, cv2.CV_32F, 1, 0), cv2.Sobel(ch, cv2.CV_32F, 0, 1))
    eg = ((gd > 0.08) | (gn > 1.2)) & cv2.erode(R.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    if ep.sum() < 20 or eg.sum() < 20:
        return None
    kk = np.ones((2 * TOL_PX + 1, 2 * TOL_PX + 1), np.uint8)
    prec = float((eg & cv2.dilate(ep.astype(np.uint8), kk).astype(bool)).sum()) / float(eg.sum())
    rec = float((ep & cv2.dilate(eg.astype(np.uint8), kk).astype(bool)).sum()) / float(ep.sum())
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3)}


# ───────────────────────── 列印上的事實、扣分、總分 ─────────────────────────

def mesh_facts(mesh, longest_mm, az=0.0, el=0.0, watertight=None, thin=None):
    """{"watertight", "shells", "thin_p5_mm", "thin_below", "depth_ratio"}（尺寸照 longest_mm）。
    thin：已經量好的壁厚（printprep.thickness 的結果，列印報告裡那份）就不再量一次。"""
    import printprep as pp
    import render
    m = mesh.copy()
    ext = float(max(m.extents)) or 1.0
    m.apply_scale(float(longest_mm) / ext)
    out = {"watertight": bool(mesh.is_watertight if watertight is None else watertight)}
    try:
        parts = m.split(only_watertight=False)
        areas = sorted((float(p.area) for p in parts), reverse=True) or [0.0]
        out["shells"] = int(sum(1 for a in areas if a >= 0.0005 * areas[0]))
    except Exception:   # noqa: BLE001
        out["shells"] = 1
    t = thin if (thin and thin.get("p5_mm") is not None) else None
    if t is None:
        try:
            t = pp.thickness(m)
        except Exception:   # noqa: BLE001
            t = None
    out["thin_p5_mm"] = t["p5_mm"] if t else None
    out["thin_below"] = t["below_frac"] if t else None
    R = render._rot(az, el)
    v = np.asarray(m.vertices, dtype=np.float64) @ R.T
    e = v.max(axis=0) - v.min(axis=0)
    out["depth_ratio"] = round(float(e[2] / max(e[0], e[1], 1e-9)), 3)
    return out


def penalties(facts):
    """扣分（最多 25）：不封閉 3；每多一個殼 2（最多 6）；薄於 1 mm 的比例超過 10 % → 最多 6；像浮雕一樣扁 → 10。"""
    pts, why = 0.0, []
    if facts.get("watertight") is False:
        pts += 3
        why.append("open")
    extra = max(0, int(facts.get("shells") or 1) - 1)
    if extra:
        pts += min(6, 2 * extra)
        why.append("shells:%d" % (extra + 1))
    tb = facts.get("thin_below")
    if tb is not None and tb > 0.10:
        pts += min(6.0, 20.0 * (float(tb) - 0.10))
        why.append("thin:%.2f" % tb)
    dr = facts.get("depth_ratio")
    if dr is not None and dr < 0.12:
        pts += 10
        why.append("flat:%.2f" % dr)
    return round(min(25.0, pts), 1), why


def total(parts, cfg):
    """w_sil·sil + w_thin·100·thin_keep + w_detail·detail − pen；沒有的那一項，權重加到 sil。"""
    w_sil, w_thin, w_det = float(cfg["w_sil"]), float(cfg["w_thin"]), float(cfg["w_detail"])
    t = 0.0
    if parts.get("thin_keep") is None:
        w_sil += w_thin
    else:
        t += w_thin * 100.0 * float(parts["thin_keep"])
    if parts.get("detail") is None:
        w_sil += w_det
    else:
        t += w_det * float(parts["detail"])
    t += w_sil * float(parts.get("sil") or 0.0) - float(parts.get("pen") or 0.0)
    return round(t, 1)


def score_mesh(mesh, rgba, model, longest_mm=80.0, cfg=None, watertight=None, thin=None):
    """網格跟去背圖比。回傳 dict（規格 §5.4）；出錯 → {"error": "..."}（不丟例外）。"""
    t0 = time.time()
    cfg = config(cfg) if cfg is None or "w_sil" not in cfg else cfg
    try:
        frame = photo_frame(rgba)
        v, f = _light(np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64),
                      LIGHT_FACES)
        vs = view_search(frame["P"], v, f, prior_for(model, cfg))
        sil = 100.0 * vs["iou"]
        tk = thin_keep(frame, vs["R"])
        detail = None
        if vs["tf"] is not None:
            try:
                s, tx, ty = vs["tf"]
                k = EDGE_SIZE / float(frame["n"])
                mask, depth, nm = silhouette(v, f, vs["az"], vs["el"], (s, tx * k, ty * k), EDGE_SIZE, maps=True)
                ea = edge_agreement(frame, depth, nm, mask)
                detail = None if ea is None else round(100.0 * ea["f1"], 1)
            except Exception:   # noqa: BLE001 — 細節只是參考
                detail = None
        import trimesh
        light = trimesh.Trimesh(v, f, process=False) if len(f) < len(mesh.faces) else mesh
        facts = mesh_facts(light, longest_mm, vs["az"], vs["el"],
                           watertight=mesh.is_watertight if watertight is None else watertight, thin=thin)
        pen, why = penalties(facts)
        parts = {"sil": round(sil, 1), "thin_keep": None if tk is None else round(tk, 3), "detail": detail, "pen": pen}
        out = {"v": V, "total": total(parts, cfg), "sil": parts["sil"], "missing": round(vs["missing"], 3),
               "extra": round(vs["extra"], 3), "thin_keep": parts["thin_keep"], "detail": detail, "pen": pen,
               "pen_why": why, "view": {"az": vs["az"], "el": vs["el"], "searched": bool(vs["searched"])},
               "facts": facts, "weights": {k: cfg[k] for k in ("w_sil", "w_thin", "w_detail")},
               "secs": round(time.time() - t0, 1)}
        return out
    except Exception as e:   # noqa: BLE001
        return {"error": ("%s: %s" % (type(e).__name__, e))[:200], "secs": round(time.time() - t0, 1)}


def rescore(score, cfg):
    """權重改了：用存好的各項重算（不用再畫）。"""
    if not score or score.get("error"):
        return score
    cfg = config(cfg) if "w_sil" not in (cfg or {}) else cfg
    out = dict(score)
    out["total"] = total(score, cfg)
    out["weights"] = {k: cfg[k] for k in ("w_sil", "w_thin", "w_detail")}
    return out


def ok(score):
    return bool(score) and not score.get("error") and score.get("total") is not None


def better(a, b, cfg=None):
    """a 比 b 好 → +1；差不到 tie 分 → 0；比較差 → -1。沒有分數的永遠比較差。"""
    tie = float((cfg or DEFAULTS).get("tie", DEFAULTS["tie"]))
    if not ok(a) or not ok(b):
        return 0 if ok(a) == ok(b) else (1 if ok(a) else -1)
    d = float(a["total"]) - float(b["total"])
    return 0 if abs(d) <= tie else (1 if d > 0 else -1)


PEN_ZH = {"open": "不封閉", "shells": "分成 %s 塊", "thin": "太薄的地方 %s", "flat": "太扁（像浮雕）"}


def pen_text(why):
    """["shells:2", "thin:0.18"] → 「分成 2 塊、太薄的地方 18 %」。"""
    out = []
    for w in why or []:
        k, _, v = str(w).partition(":")
        if k == "shells":
            out.append("分成 %s 塊" % v)
        elif k == "thin":
            try:
                out.append("太薄的地方 %.0f %%" % (float(v) * 100))
            except ValueError:
                out.append("太薄的地方")
        elif k in PEN_ZH:
            out.append(PEN_ZH[k] if "%" not in PEN_ZH[k] else PEN_ZH[k] % v)
    return "、".join(out)


def line(score):
    """「自動評分：83（輪廓 91、細的地方保留 74 %、扣分 2：分成 2 塊）」"""
    if not ok(score):
        return ""
    bits = ["輪廓 %.0f" % score["sil"]]
    if score.get("thin_keep") is not None:
        bits.append("細的地方保留 %.0f %%" % (100 * score["thin_keep"]))
    if score.get("pen"):
        bits.append("扣分 %g：%s" % (score["pen"], pen_text(score.get("pen_why"))))
    return "自動評分：%.0f（%s）" % (score["total"], "、".join(bits))


# ───────────────────────── 更細那一級：表面差多少 ─────────────────────────

def _to_surface(points, mesh, k=8):
    """每個點到 mesh 表面的最短距離（不用 rtree）：先用 KD 樹找最近的 k 個頂點，
    再對這些頂點相鄰的三角形算精確的點到三角形距離，取最小。"""
    import trimesh
    from scipy.spatial import cKDTree
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    k = int(min(k, len(v)))
    _d, nn = cKDTree(v).query(points, k=k)
    nn = np.asarray(nn).reshape(len(points), k)
    vf = np.asarray(mesh.vertex_faces)                     # (V, 最多幾個面)，不夠的補 -1
    cand = vf[nn].reshape(len(points), -1)                 # (N, k × 最多幾個面)
    rows, cols = np.nonzero(cand >= 0)
    fid = cand[rows, cols]
    best = np.full(len(points), np.inf)
    step = 400000
    for s in range(0, len(rows), step):
        r, ff = rows[s:s + step], fid[s:s + step]
        cp = trimesh.triangles.closest_point(v[f[ff]], points[r])
        dist = np.linalg.norm(cp - points[r], axis=1)
        np.minimum.at(best, r, dist)
    return best


DRIFT_FAR = 0.03       # 離對方的表面超過最長邊的 3 % 算「跑掉」


def drift(a, b, n=40000, seed=0):
    """二次精修有沒有跑掉：b（精修後）跟 a（原本）的表面離多遠。只看輪廓抓不到（2026-12-22 實機：頭上長出一大塊、
    大腿斷開，輪廓分數反而變高）。精修的輸出位置、大小會差一點點，所以先對齊（截尾 ICP，只有平移和等比縮放）。
    回傳 {"new": 精修後離原本很遠的表面比例（憑空長出來的）, "lost": 原本有、精修後不見的比例, "max": 最遠（佔最長邊）}。"""
    import trimesh
    from scipy.spatial import cKDTree
    size = float(max(a.extents)) or 1.0
    pa = np.asarray(trimesh.sample.sample_surface(a, n, seed=seed)[0])
    pb = np.asarray(trimesh.sample.sample_surface(b, n, seed=seed + 1)[0])
    pb = pb - pb.mean(axis=0) + pa.mean(axis=0)
    ta = cKDTree(pa)
    for _ in range(15):
        d, i = ta.query(pb)
        k = d <= np.percentile(d, 70)
        x, y = pb[k], pa[i[k]]
        mx, my = x.mean(axis=0), y.mean(axis=0)
        den = float(((x - mx) ** 2).sum())
        sc = float(((x - mx) * (y - my)).sum()) / den if den > 0 else 1.0
        pb = (pb - mx) * min(1.2, max(0.8, sc)) + my
    new = ta.query(pb)[0] / size
    lost = cKDTree(pb).query(pa)[0] / size
    return {"new": round(float((new > DRIFT_FAR).mean()), 4), "lost": round(float((lost > DRIFT_FAR).mean()), 4),
            "max": round(float(max(new.max(), lost.max())), 4)}


def geom_delta(a, b, longest_mm, n=20000, seed=0):
    """兩個網格的表面差多少（mm）：外框中心對齊、兩個都用 a 的最長邊縮放成 longest_mm，
    兩邊各取 n 個表面點，量到對方「表面」（不是對方的取樣點）的最短距離，回傳對稱的 p50／p95／最大值。
    （規格原本寫點對點的最近距離；那樣在 150 mm、20 萬點時光是取樣的間距就有 0.2–0.4 mm，量不出 0.05 mm 的差別。）"""
    import trimesh
    ext = float(max(a.extents)) or 1.0
    s = float(longest_mm) / ext
    A, B = a.copy(), b.copy()
    A.apply_translation(-a.bounds.mean(axis=0))
    B.apply_translation(-b.bounds.mean(axis=0))
    A.apply_scale(s)
    B.apply_scale(s)
    pa = trimesh.sample.sample_surface(A, n, seed=seed)[0]
    pb = trimesh.sample.sample_surface(B, n, seed=seed + 1)[0]
    d = np.concatenate([_to_surface(pa, B), _to_surface(pb, A)])
    d = d[np.isfinite(d)]
    if not len(d):
        return {"p50_mm": None, "p95_mm": None, "max_mm": None}
    return {"p50_mm": round(float(np.percentile(d, 50)), 3), "p95_mm": round(float(np.percentile(d, 95)), 3),
            "max_mm": round(float(d.max()), 3)}
