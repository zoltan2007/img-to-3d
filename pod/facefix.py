# -*- coding: utf-8 -*-
"""第六輪：臉部修平（只用 NumPy、SciPy、trimesh、render.py；不用顯卡、不用 torch）。

二次精修有時會把「畫」在臉上的眼睛、嘴巴刻成凹痕（看起來像面具）。這裡做的事很單純：
使用者在正面圖上點一下臉 → 以那一點為中心、一個半徑的範圍裡，把**凹下去的地方往外推、填平**；
凸出來的（鼻子、嘴唇、眼皮）不動，範圍外的點一個都不動。不是模型學會了什麼，只是把一塊表面整平。

  pick_point(mesh, az, el, size, x, y, ref=None) → (點, 看的方向) 或 None（點到背景）
  region(mesh, centre, radius, view_dir)          → (範圍裡的點, 權重 0..1)
  relax(mesh, centre, radius, view_dir, mode, rounds) → (新的頂點, 統計)
  ring_overlay(front_img, mesh, az, el, centre, radius, ref=None) → 正面圖上畫一個圈（會處理的範圍）
  closeup_zoom(mesh, radius)                       → 前後比較的放大倍數（圈大約佔畫面 7 成）

做法（spec-round6 §5.1，合成的頭實測：眼睛的溝 −0.40 → −0.09 mm、嘴巴的洞 −0.77 → −0.01 mm、鼻子 1.50 mm 不變）：
每一輪先把範圍裡的表面「低通」（均勻拉普拉斯平均 k 次，k 讓平滑的尺度 = 半徑的 9 %），
每個點沿著法線算「低通後的表面在外面多少」，**只留正的**（只填），乘上從中心到邊緣漸弱的權重再加回去。
溝的低通表面在外面 → 被填；鼻子的低通表面在裡面 → 0，不動。mode="smooth" 是對照組（正負都留 → 整個磨平）。
"""
import time

import numpy as np

import render

SIGMA_FRAC = 0.09        # 低通的尺度 = 範圍半徑的 9 %
FALLOFF = 0.4            # 權重在半徑最外面 40 % 從 1 漸弱到 0
ROUNDS = {"light": 8, "normal": 20, "strong": 40}
K_MAX = 60               # 每一輪低通最多幾次
BACK_DOT = -0.2          # 法線背對看的人超過這個的點不動（後腦勺）
RADIUS_PCT = (3, 15, 7)  # 滑桿：範圍半徑佔模型最長邊的 %（最小、最大、預設）
ROI_MAX = 150_000        # 範圍裡的點超過這麼多 → 請使用者縮小範圍
ACTIVE_FRAC = 1.15       # 低通用到半徑 1.15 倍以內的點（外圈固定不動，當邊界）
PICK_WINDOWS = (3.0, 6.0, 12.0, 24.0)   # 點的位置找不到頂點時，依序放寬到幾個像素


class FacefixError(ValueError):
    """給使用者看的一句中文（點到背景、範圍太大）。"""


def _cam(ref_vertices, az, el, size):
    return render._camera(np.asarray(ref_vertices, dtype=np.float64), az, el, size)


def pick_point(mesh, az, el, size, x, y, ref=None):
    """正面圖（render.render_view(…, az, el, size)）上的 (x, y) → 那裡最前面的頂點。
    ref：決定相機的那組頂點（正面圖是用手機預覽畫的 → 傳預覽的頂點，同一個相機才對得準）；None = mesh 自己。
    3 px 內找不到頂點就放寬到 6、12、24 px；還是沒有 → None（點到背景）。回傳 (點, 看的方向)。"""
    v = np.asarray(mesh.vertices, dtype=np.float64)
    if not len(v):
        return None
    project, _c, _r, R = _cam(v if ref is None else ref, az, el, size)
    sv = project(v)
    for w in PICK_WINDOWS:
        near = np.nonzero((np.abs(sv[:, 0] - x) <= w) & (np.abs(sv[:, 1] - y) <= w))[0]
        if len(near):
            i = near[np.argmax(sv[near, 2])]           # z 越大越靠近相機（render._raster）
            return v[i].copy(), R[2].copy()            # 相機座標的第三軸 = 指向看的人
    return None


def _vertex_normals(V, F, n):
    """頂點法線，跟 trimesh 一樣用角度加權（實測：面積加權在窄的深洞裡會把點往旁邊推，嘴巴的洞只填一半）。"""
    import trimesh
    return np.asarray(trimesh.Trimesh(V, F, process=False).vertex_normals, dtype=np.float64)[:n]


def _submesh(mesh, centre, radius):
    """半徑 1.15 倍以內、而且跟點的那一點連在一起的那一塊（手拿在臉前面不會被動到）。
    回傳 (act 頂點編號, 子網格的面（用子網格自己的編號）, 到中心的距離)；沒有 → None。"""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    dist = np.linalg.norm(v - centre, axis=1)
    inside = dist <= radius * ACTIVE_FRAC
    if not inside.any():
        return None
    ff = f[inside[f].all(1)]
    if not len(ff):
        return None
    e = np.r_[ff[:, [0, 1]], ff[:, [1, 2]], ff[:, [2, 0]]]
    g = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(v), len(v)))
    _n, lab = connected_components(g, directed=False)
    used = np.unique(ff)
    seed = used[np.argmin(dist[used])]                 # 離點的位置最近的那個頂點所在的那一塊
    ff = ff[lab[ff[:, 0]] == lab[seed]]
    act = np.unique(ff)
    idx = -np.ones(len(v), np.int64)
    idx[act] = np.arange(len(act))
    return act, idx[ff], dist


def _weights(dist_act, radius):
    t = np.clip((radius - dist_act) / (FALLOFF * radius), 0, 1)
    return t * t * (3 - 2 * t)


def _oriented_normals(Va, Fa, view_dir):
    """子網格的法線；整塊的平均法線背對看的人 → 這個網格的面是反的，翻過來（不然「填」會變成「削」）。"""
    nn = _vertex_normals(Va, Fa, len(Va))
    flip = float((nn.sum(0) @ view_dir)) < 0
    return (-nn if flip else nn), flip


def region(mesh, centre, radius, view_dir):
    """會被處理的點和權重：(頂點編號, 權重 0..1)。權重 0 的點不會動（外圈、背對看的人的點）。"""
    sub = _submesh(mesh, np.asarray(centre, float), float(radius))
    if sub is None:
        return np.zeros(0, np.int64), np.zeros(0)
    act, Fa, dist = sub
    Va = np.asarray(mesh.vertices, dtype=np.float64)[act]
    w = _weights(dist[act], radius)
    nn, _flip = _oriented_normals(Va, Fa, np.asarray(view_dir, float))
    w[(nn @ np.asarray(view_dir, float)) < BACK_DOT] = 0.0
    return act, w


def relax(mesh, centre, radius, view_dir, mode="fill", rounds=20):
    """範圍裡填凹痕（mode="fill"）或整個磨平（"smooth"）。回傳 (新的頂點 (N,3), 統計)。
    統計：moved（動了幾個點）、max（最多動多少，模型單位；換成 mm 由呼叫的人算）、k、rounds、roi_verts、secs、flipped。
    範圍裡的點太多 → FacefixError（請縮小）。沒有要填的 → moved 0，頂點原封不動。"""
    import scipy.sparse as sp
    t0 = time.time()
    centre = np.asarray(centre, dtype=np.float64)
    view_dir = np.asarray(view_dir, dtype=np.float64)
    radius = float(radius)
    v = np.asarray(mesh.vertices, dtype=np.float64)
    stats = {"moved": 0, "max": 0.0, "k": 0, "rounds": int(rounds), "roi_verts": 0, "secs": 0.0, "mode": mode}
    sub = _submesh(mesh, centre, radius)
    if sub is None:
        stats["secs"] = round(time.time() - t0, 2)
        return v.copy(), stats
    act, Fa, dist = sub
    n = len(act)
    stats["roi_verts"] = int(n)
    if n > ROI_MAX:
        raise FacefixError("範圍太大，縮小一點（範圍裡有 %s 個點，最多 %s）" % (format(n, ","), format(ROI_MAX, ",")))
    V = v[act].copy()
    e = np.unique(np.sort(np.r_[Fa[:, [0, 1]], Fa[:, [1, 2]], Fa[:, [2, 0]]], axis=1), axis=0)
    A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
    W = sp.diags(1.0 / deg) @ A
    edge = float(np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1).mean()) if len(e) else 0.0
    if edge <= 0:
        stats["secs"] = round(time.time() - t0, 2)
        return v.copy(), stats
    k = int(np.clip(np.ceil((SIGMA_FRAC * radius / edge) ** 2), 2, K_MAX))
    stats["k"] = k
    w = _weights(dist[act], radius)
    nn, flip = _oriented_normals(V, Fa, view_dir)
    stats["flipped"] = bool(flip)
    w[(nn @ view_dir) < BACK_DOT] = 0.0
    fixed = dist[act] > radius                         # 外圈固定（當邊界）
    w[fixed] = 0.0
    if not (w > 0).any():
        stats["secs"] = round(time.time() - t0, 2)
        return v.copy(), stats
    sgn = -1.0 if flip else 1.0
    for _ in range(int(rounds)):
        S = V.copy()
        for _j in range(k):
            S = W @ S
            S[fixed] = V[fixed]
        # 法線用「低通後的表面」的：窄而深的洞，洞底那一點自己的法線幾乎是橫的（推一下就翻面、卡住），
        # 平滑過的表面的法線穩定，而且就是「要填回去」的方向
        nn = sgn * _vertex_normals(S, Fa, n)
        d = np.einsum("ij,ij->i", S - V, nn)
        if mode == "fill":
            d = np.maximum(d, 0.0)
        V = V + (w * d)[:, None] * nn
    out = v.copy()
    out[act] = V
    mv = np.linalg.norm(out - v, axis=1)
    moved = mv > 1e-9 * max(1.0, float(np.abs(v).max()))
    stats.update(moved=int(moved.sum()), max=float(mv.max()) if len(mv) else 0.0, edge=edge,
                 secs=round(time.time() - t0, 2))
    if not stats["moved"]:
        return v.copy(), stats
    return out, stats


def ring_overlay(front_img, mesh, az, el, centre, radius, ref=None):
    """正面圖上畫出會處理的範圍：外圈 = 範圍（外面一點都不動）、細的內圈 = 全力處理（內圈到外圈越來越輕）、中心點。
    ref 跟 pick_point 一樣（決定相機的頂點）。回傳新的 PIL 圖。"""
    from PIL import ImageDraw
    im = front_img.convert("RGB").copy()
    size = im.width
    v = np.asarray(mesh.vertices if ref is None else ref, dtype=np.float64)
    project, _c, r, _R = _cam(v, az, el, size)
    sx, sy = project(np.asarray(centre, dtype=np.float64)[None])[0][:2]
    scale = size * (1 - 2 * 0.06) / 2
    pr = float(radius) / r * scale
    d = ImageDraw.Draw(im)
    wd = max(2, size // 256)
    d.ellipse([sx - pr, sy - pr, sx + pr, sy + pr], outline=(220, 30, 30), width=wd)
    pi = pr * (1 - FALLOFF)                            # 內圈：全力處理；內圈到外圈越來越輕
    d.ellipse([sx - pi, sy - pi, sx + pi, sy + pi], outline=(220, 30, 30), width=max(1, wd // 2))
    pin = max(3, size // 160)
    d.ellipse([sx - pin, sy - pin, sx + pin, sy + pin], fill=(220, 30, 30))
    return im


def closeup_zoom(mesh, radius, lo=2.0, hi=8.0):
    """前後比較的放大倍數：範圍的圓圈大約佔畫面的 7 成（跟 render.render_view 的相機一樣算）。"""
    v = np.asarray(mesh.vertices, dtype=np.float64)
    c = (v.min(0) + v.max(0)) / 2
    r = float(np.linalg.norm(v - c, axis=1).max()) or 1.0
    # 半徑在放大前佔畫面的比例 = radius / r × 0.44；要它變成 0.35
    z = 0.35 / max(1e-9, float(radius) / r * (1 - 2 * 0.06) / 2)
    return float(np.clip(z, lo, hi))


def normalise_centre(mesh, centre):
    """存進 meta 用：中心點換成「外框中心 = 0、最長邊 = 1」的座標（精修過的網格大小、位置不一樣，這樣才對得上）。"""
    v = np.asarray(mesh.vertices, dtype=np.float64)
    lo, hi = v.min(0), v.max(0)
    return ((np.asarray(centre, float) - (lo + hi) / 2) / float((hi - lo).max() or 1.0)).tolist()


def denormalise_centre(mesh, cn):
    v = np.asarray(mesh.vertices, dtype=np.float64)
    lo, hi = v.min(0), v.max(0)
    return np.asarray(cn, float) * float((hi - lo).max() or 1.0) + (lo + hi) / 2
