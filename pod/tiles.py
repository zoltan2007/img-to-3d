# -*- coding: utf-8 -*-
"""第十二輪：分格精修。照片放大切成幾格，每一格跟模型上對應的那一塊一起再精修一次，最後拼回一整件。

二次精修一次只能用固定數量的格子描述整件（128 格），所以東西越大、每個細節分到的越少。切成幾塊各做一次，每一塊都用得到全部的格子。
- 每一格不是從零生成：把整件模型的那一塊當底，所以位置、厚度本來就對得起來。
- 切線挑照片上線條少的地方，盡量不要切過臉。
- 拼回去：格子中間直接用那一格做出來的表面；靠近切線的地方慢慢推回整件原本的表面。兩邊在切線上都等於原本那件，
  所以接起來沒有階梯。（試過「把整件的表面移到格子的表面上」：細節變糊，鞋帶這種地方會扯破。）
- 不能再整件精修一次：整件的格子比較粗，會把分格做出來的細節洗掉。
"""
import cv2
import numpy as np
import scipy.sparse as sp
import trimesh
from PIL import Image

import engrave
import headswap
import score as scoring

CELLS = 4               # 大約切成幾格
OVER = 0.18             # 每一格往外多拿多少（格子邊長的幾分之幾），重疊的地方用來過渡
BAND = 0.16             # 離切線這麼近（格子邊長的幾分之幾）開始推回原本的表面
SNAP = 0.03             # 這麼近就完全貼上去
MIN_COVER = 0.002       # 格子裡的主體不到整件的這麼多就不切
TINY = 1e-5               # 小於最長邊的這個比例就當成沒有（100 mm 的模型：0.001 mm）
LAP = 0.1                 # 相鄰兩格重疊幾個畫面格子：剛好切齊的話，中間會留一道零厚度的牆（切片會多印一道內壁）
IRON = 60               # 切線旁邊撫平幾次
REACH = 0.02            # 表面最多推多少（整件最長邊的幾分之幾）
LOSS = 0.01             # 拼完掉下來的碎塊最多這麼多


class TileError(Exception):
    """不能分格，字直接給人看。"""


def frame(mesh, rgba, prior=0.0):
    """照片的角度和透視 → (photo_frame, Camera)。輪廓對不上 → TileError。"""
    fr = scoring.photo_frame(rgba)
    v, f = scoring._light(np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int64), scoring.LIGHT_FACES)
    vs = scoring.view_search(fr["P"], v, f, prior)
    if vs["tf"] is None or vs["iou"] < engrave.MIN_IOU:
        raise TileError("模型的輪廓跟照片只疊合 %.0f %%，分格會對不起來。" % (100 * vs["iou"]))
    return fr, engrave.find_camera(fr["P"], fr["gray"], v, f, vs["az"], vs["el"])


def layout(P, gray, cells=CELLS):
    """照片的遮罩、亮度 → [{"cell": 這一格的範圍（外側是無限遠）, "box": 主體在裡面的框}]，(x0, y0, x1, y1)。
    每次把最大的一格從長的那邊切開；切在線條最少的地方。"""
    g = cv2.GaussianBlur(np.log(0.08 + gray.astype(np.float32)), (0, 0), 1.5)
    busy = (np.minimum(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)), 1.0) + 0.08) * P

    def make(c):
        x0, y0 = (int(max(0, t)) for t in c[:2])
        x1, y1 = (int(min(P.shape[0], t)) for t in c[2:])
        ys, xs = np.nonzero(P[y0:y1, x0:x1])
        if len(xs) < MIN_COVER * P.sum():
            return None
        return {"cell": c, "box": (float(x0 + xs.min()), float(y0 + ys.min()), float(x0 + xs.max() + 1), float(y0 + ys.max() + 1))}
    big = float("inf")
    out = [make((-big, -big, big, big))]
    while len(out) < cells:
        out.sort(key=lambda t: -(t["box"][2] - t["box"][0]) * (t["box"][3] - t["box"][1]))
        x0, y0, x1, y1 = b = out[0]["box"]
        ax = 0 if x1 - x0 >= y1 - y0 else 1
        lo, hi = b[ax], b[ax + 2]
        line = busy[int(y0):int(y1), int(x0):int(x1)].sum(ax)
        line = cv2.GaussianBlur(line.reshape(1, -1).astype(np.float32), (0, 0), 0.02 * (hi - lo))[0]
        t = np.arange(len(line)) / float(len(line))
        ok = (t > 0.3) & (t < 0.7)
        k = lo + int(np.argmin(np.where(ok, line * (1 + 2 * np.abs(t - 0.5)), np.inf)))
        a, c = list(out[0]["cell"]), list(out[0]["cell"])
        a[ax + 2], c[ax] = k, k
        two = [make(tuple(a)), make(tuple(c))]
        if None in two:
            break
        out[0:1] = two
    return out


def _unproject(cam, xy, z):
    """畫面上的點 (k, 2)、深度 z → 模型座標。"""
    n, (s, tx, ty) = cam.n, cam.tf
    raw = (np.asarray(xy, np.float64) - [tx, ty]) / s
    q = np.c_[(raw - n / 2.0) * (1.0 - cam.lens * z) + n / 2.0, np.full(len(raw), float(z))]
    o = cam.project(np.zeros((1, 3)))[0]
    A = (cam.project(np.eye(3)) - o).T
    return np.linalg.solve(A, (q - o).T).T


def side(b):
    return max(b[2] - b[0], b[3] - b[1])


def grow(b):
    p = OVER * side(b)
    return b[0] - p, b[1] - p, b[2] + p, b[3] + p


def prism(cam, r, z):
    """畫面上的長方形 r、深度 z=(近, 遠) → 模型上的那一條柱子（manifold）。"""
    xy = [(r[0], r[1]), (r[2], r[1]), (r[2], r[3]), (r[0], r[3])]
    hull = trimesh.convex.convex_hull(np.vstack([_unproject(cam, xy, z[0] - 0.02), _unproject(cam, xy, z[1] + 0.02)]))
    return headswap.solid(hull.vertices, hull.faces, "格子")


def cut(mesh, rgba, fr, cam, cells=CELLS):
    """→ [{"cell", "box", "image": 那一格的照片（正方形、原圖的解析度）, "mesh": 模型的那一塊}]"""
    body = headswap.solid(mesh.vertices, mesh.faces)
    z = cam.raw(np.asarray(mesh.vertices))[:, 2]
    small = min(1.0, 1024.0 / max(rgba.size))
    s, tx, ty = fr["tf"]
    tiles = layout(fr["P"], fr["gray"], cells)
    if len(tiles) < 2:
        raise TileError("這件東西太小，不用分格。")
    for t in tiles:
        r = grow(t["box"])
        g = (body ^ prism(cam, r, (z.min(), z.max()))).to_mesh()
        crop = rgba.convert("RGBA").crop([int(round((r[i] - (tx, ty)[i % 2]) / (s * small))) for i in range(4)])
        w = max(crop.size)
        im = Image.new("RGBA", (w, w), (0, 0, 0, 0))
        im.paste(crop, ((w - crop.width) // 2, (w - crop.height) // 2))
        t["image"] = im.resize((1024, 1024), Image.LANCZOS) if w < 1024 else im
        t["mesh"] = trimesh.Trimesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts), process=True)
    return tiles


def fit(fine, base, n=60000):
    """精修模型的輸出整體縮放、偏一點 → 對回那一塊原本的位置（縮放＋旋轉＋平移，比的是到表面的距離）。回傳 4×4。"""
    from scipy.spatial import cKDTree
    pts, fi = trimesh.sample.sample_surface(base, 600000, seed=0)
    pts, nrm = np.asarray(pts), np.asarray(base.face_normals)[fi]
    tree = cKDTree(pts)
    s = float((base.extents / np.maximum(fine.extents, 1e-9)).mean())
    T = np.eye(4) * s
    T[3, 3] = 1
    T[:3, 3] = base.bounds.mean(0) - s * fine.bounds.mean(0)
    src = np.asarray(trimesh.sample.sample_surface(fine, n, seed=1)[0])
    c, size = base.bounds.mean(0), float(base.extents.max())
    for _ in range(40):
        p = trimesh.transform_points(src, T)
        d, i = tree.query(p, workers=-1)
        k = d < np.quantile(d, 0.85)
        x, m = (p[k] - c) / size, nrm[i[k]]
        r = ((pts[i[k]] - p[k]) * m).sum(1) / size
        w = 1.0 / (1.0 + (r / max(2 * float(np.median(np.abs(r))), 1e-6)) ** 2)
        A = np.c_[np.cross(x, m), m, (x * m).sum(1)]         # 轉、移、縮放
        B = (A.T * w) @ A
        u = np.linalg.solve(B + 1e-4 * np.trace(B) / 7 * np.eye(7), (A.T * w) @ r)
        M = trimesh.transformations.rotation_matrix(np.linalg.norm(u[:3]), u[:3]) if np.linalg.norm(u[:3]) > 1e-12 else np.eye(4)
        M[:3, :3] *= 1 + u[6]
        M[:3, 3] = c + u[3:6] * size - M[:3, :3] @ c
        T = M @ T
        if np.abs(u).max() < 1e-7:
            break
    return T


def drift(part, fine, cam, cell, n=60000):
    """這一格有沒有跑掉（跟 score.drift 同一種數字），只看格子自己的範圍：外圍重疊的地方拼的時候會切掉，長出東西也沒關係。"""
    from scipy.spatial import cKDTree
    size = float(part.extents.max())
    a, b = (np.asarray(trimesh.sample.sample_surface(m, n, seed=k)[0]) for k, m in enumerate((part, fine)))
    out, top = {}, 0.0
    for name, x, y in (("new", b, a), ("lost", a, b)):
        q = cam(x)
        d = cKDTree(y).query(x[(q[:, 0] > cell[0]) & (q[:, 0] < cell[2]) & (q[:, 1] > cell[1]) & (q[:, 1] < cell[3])])[0] / size
        out[name] = round(float((d > scoring.DRIFT_FAR).mean()), 4) if len(d) else 1.0
        top = max(top, float(d.max())) if len(d) else top
    return dict(out, max=round(top, 4))


def _to_cut(v, pts, spots, c, unit):
    """每個點離「真的被切到的表面」多遠（畫面的格子）。只看切線的話，切線延長過去、旁邊其實是空的地方也會被撫平。"""
    from scipy.spatial import cKDTree
    x, y = spots[:, 0], spots[:, 1]
    inx, iny = (x > c[0] - 1) & (x < c[2] + 1), (y > c[1] - 1) & (y < c[3] + 1)
    on = (inx & iny) & ((np.abs(x - c[0]) < 0.7) | (np.abs(x - c[2]) < 0.7) | (np.abs(y - c[1]) < 0.7) | (np.abs(y - c[3]) < 0.7))
    if not on.any():
        return np.full(len(v), np.inf)
    return cKDTree(pts[on]).query(v, workers=-1)[0] * unit


def _tame(m, whole, w_wide, w_near, reach):
    """那一格的網格 m：靠近切線的地方推到整件的表面 whole=(tree, 點, 法線) 上。w_wide、w_near：每個點的份量。"""
    v, f = np.asarray(m.vertices, np.float64).copy(), np.asarray(m.faces)
    tree, pts, nrm = whole
    e = np.asarray(m.edges_unique)
    A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (len(v), len(v))).tocsr()
    cnt = np.maximum(np.asarray(A.sum(1)), 1)
    for _ in range(IRON):                                   # 兩邊的皺褶常常不一樣：先撫平，不然接線上會留一道疤
        v = v + 0.5 * w_wide[:, None] * (A @ v / cnt - v)
    for w, rounds in ((w_wide, 14), (w_near, 3), (w_near, 0)):
        idx = np.nonzero(w > 0)[0]
        if not len(idx):
            return v
        n = trimesh.Trimesh(v, f, process=False).vertex_normals
        dist, j = tree.query(v[idx], distance_upper_bound=reach, workers=-1)
        ok = np.isfinite(dist)
        j = np.where(ok, j, 0)
        ok &= (nrm[j] * n[idx]).sum(1) > 0.3
        d = np.zeros((len(v), 4))
        d[idx[ok]] = np.c_[((pts[j] - v[idx]) * nrm[j]).sum(1, keepdims=True) * nrm[j], np.ones(len(idx))][ok]
        for _ in range(rounds):                             # 整片一起慢慢移，不會把面扯破
            d = 0.5 * d + 0.5 * (A @ d) / cnt
        v = v + d[:, :3] / np.maximum(d[:, 3:], 0.15) * np.clip(d[:, 3:] * 1.5, 0, 1) * w[:, None]
    return v


def _sweep(solid, small=1e-3):
    """清掉切線附近的碎屑（體積不到最大那塊的 small）。原本就分開的大塊、裡面的空洞留著。回傳 (網格, 丟掉的體積比例, 幾塊)。
    （manifold 的 decompose 在碎屑很多的時候要跑好幾分鐘，所以自己算。）"""
    from scipy.sparse.csgraph import connected_components
    g = solid.to_mesh()
    v, f = np.asarray(g.vert_properties, np.float64)[:, :3], np.asarray(g.tri_verts, np.int64)
    n, lab = connected_components(sp.coo_matrix((np.ones(2 * len(f)), (f[:, [0, 1]].ravel(), f[:, [1, 2]].ravel())), (len(v), len(v))), directed=False)
    t = v[f]
    vol = np.bincount(lab[f[:, 0]], np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6.0, n)
    keep = np.abs(vol) >= small * np.abs(vol).max()
    m = trimesh.Trimesh(v, f[keep[lab[f[:, 0]]]], process=False)
    m.remove_unreferenced_vertices()
    return m, float(np.abs(vol[~keep]).sum() / np.abs(vol).sum()), int((~keep).sum())


def neat(solid, longest, cap=None):
    """拼好的模型整理成存檔、讀檔、修補之後還是封閉的：先收掉布林運算留下的極細三角形（面數超過 cap 就再收多一點，
    用 manifold 自己的簡化，不會破），清碎屑，再把剛好疊在一起的點沿著表面往裡面推開一點點（不然讀檔時會被黏起來）。"""
    from scipy.spatial import cKDTree
    tol = TINY * longest
    s = solid.simplify(tol)
    while cap and s.num_tri() > cap and tol < 1e-3 * longest:
        tol *= 2
        s = solid.simplify(tol)
    m, lost, crumbs = _sweep(s)
    v = np.asarray(m.vertices)
    for _ in range(4):
        _u, inv, cnt = np.unique(v.astype(np.float32), axis=0, return_inverse=True, return_counts=True)
        near = cnt[np.ravel(inv)] > 1
        near[cKDTree(v).query_pairs(0.1 * tol, output_type="ndarray").ravel()] = True
        if not near.any():
            break
        v = v - near[:, None] * tol * np.asarray(trimesh.Trimesh(v, m.faces, process=False).vertex_normals)
    return trimesh.Trimesh(v, m.faces, process=False), lost, crumbs


def prune(part, fine):
    """刪掉憑空長出來、跟身體沒有連在一起的碎塊（整塊大多離原本的表面很遠）。回傳 (網格, 刪掉幾塊)。"""
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    m = trimesh.Trimesh(fine.vertices, fine.faces, process=True)
    e = np.asarray(m.edges_unique)
    n, lab = connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(m.vertices),) * 2), directed=False)
    if n < 2:
        return m, 0
    d = cKDTree(trimesh.sample.sample_surface(part, 200_000, seed=0)[0]).query(m.vertices, workers=-1)[0] / float(part.extents.max())
    far = np.bincount(lab, d > scoring.DRIFT_FAR, n) / np.maximum(np.bincount(lab, minlength=n), 1)
    bad = far > 0.3
    bad[np.argmax(np.bincount(lab, minlength=n))] = False           # 最大的那塊一定留
    m.update_faces(~bad[lab[m.faces[:, 0]]])
    m.remove_unreferenced_vertices()
    return m, int(bad.sum())


def merge(mesh, cam, tiles, log=print, cap=None):
    """tiles：cut() 的結果，每一格多一個 "fine"：精修過、對回模型座標、封閉的網格（沒有 → 那一格用原本的）。回傳 (新網格, info)。"""
    from scipy.spatial import cKDTree
    longest = float(mesh.extents.max())
    pts, fi = trimesh.sample.sample_surface(mesh, 1_500_000, seed=0)
    whole = (cKDTree(pts), np.asarray(pts), np.asarray(mesh.face_normals)[fi])
    body = headswap.solid(mesh.vertices, mesh.faces)
    z = cam.raw(np.asarray(mesh.vertices))[:, 2]
    z = (z.min() - 0.1, z.max() + 0.1)
    far, spots = 4.0 * cam.n, cam(whole[1])
    unit = float(np.linalg.norm(cam(cam.c[None] + cam.R[0] * cam.rad)[0, :2] - cam(cam.c[None])[0, :2])) / cam.rad     # 模型的 1 是畫面上的幾格
    out, used = None, 0
    for t in tiles:
        c = [float(np.clip(x, -far, far)) for x in t["cell"]]
        lap = [c[0] - LAP, c[1] - LAP, c[2] + LAP, c[3] + LAP]
        solid = body
        if t.get("fine") is not None:
            m = trimesh.Trimesh(t["fine"].vertices, t["fine"].faces, process=True)
            d = _to_cut(np.asarray(m.vertices), whole[1], spots, c, unit) / side(t["box"])
            ramp = [np.clip((hi - d) / (hi - lo), 0, 1) for lo, hi in ((SNAP, BAND), (0.4 * SNAP, 2 * SNAP))]
            try:
                solid = headswap.solid(_tame(m, whole, *[r * r * (3 - 2 * r) for r in ramp], REACH * longest), m.faces, "這一格")
                used += 1
            except headswap.SwapError as e:
                log("分格精修：有一格拼不回去（%s），用原本的" % e)
        part = solid ^ prism(cam, lap, z)
        out = part if out is None else out + part
    if not used:
        raise TileError("每一格都拼不回去。")
    new, lost, crumbs = neat(out, longest, cap)
    if lost > LOSS:
        raise TileError("拼回去之後散成好幾塊，所以沒有用分格的結果。")
    info = {"tiles": len(tiles), "used": used, "faces": len(new.faces), "crumbs": crumbs, "lost_pct": round(100 * lost, 3),
            "volume": round(out.volume() / body.volume(), 4)}
    log("分格精修：%s" % info)
    return new, info
