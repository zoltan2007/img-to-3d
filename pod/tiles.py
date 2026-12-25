# -*- coding: utf-8 -*-
"""第十二輪：分格精修。照片放大切成幾格，每一格跟模型上對應的那一塊一起再精修一次，最後把細節搬回整件。

二次精修一次只能用固定數量的格子描述整件（128 格），所以東西越大、每個細節分到的越少。切成幾塊各做一次，每一塊都用得到全部的格子。
- 每一格不是從零生成：把整件模型的那一塊當底，所以位置、厚度本來就對得起來。
- 拼回去不切也不黏：整件的表面切細，每個點移到那一格做出來的表面上；格子重疊的地方兩邊慢慢過渡。
  所以沒有接縫，原本封閉的還是封閉。
- 不能再整件精修一次：整件的格子比較粗，會把分格做出來的細節洗掉。
"""
import numpy as np
import trimesh
from PIL import Image

import engrave
import headswap
import score as scoring

CELLS = 4               # 大約切成幾格
OVER = 0.18             # 每一格往外多拿多少（格子邊長的幾分之幾），重疊的地方用來過渡
FULL = 0.05             # 離自己的格子這麼遠以內完全用這一格的結果
MIN_COVER = 0.03        # 格子裡主體不到這麼多就不做
REACH = 0.015           # 表面最多移動多少（整件最長邊的幾分之幾）
EDGE = 1.0 / 560
MAX_FACES = 1_500_000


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


def layout(P, cells=CELLS):
    """照片的遮罩 → [(x0, y0, x1, y1)]：把主體的框切成接近正方形的格子（不含重疊）。"""
    ys, xs = np.nonzero(P)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1.0, ys.min(), ys.max() + 1.0
    side = np.sqrt((x1 - x0) * (y1 - y0) / cells)
    nx, ny = max(1, int(round((x1 - x0) / side))), max(1, int(round((y1 - y0) / side)))
    out = []
    for r in range(ny):
        for c in range(nx):
            b = (x0 + (x1 - x0) * c / nx, y0 + (y1 - y0) * r / ny, x0 + (x1 - x0) * (c + 1) / nx, y0 + (y1 - y0) * (r + 1) / ny)
            if P[int(b[1]):int(np.ceil(b[3])), int(b[0]):int(np.ceil(b[2]))].mean() > MIN_COVER:
                out.append(b)
    return out


def _unproject(cam, xy, z):
    """畫面上的點 (k, 2)、深度 z → 模型座標。"""
    n, (s, tx, ty) = cam.n, cam.tf
    raw = (np.asarray(xy, np.float64) - [tx, ty]) / s
    q = np.c_[(raw - n / 2.0) * (1.0 - cam.lens * z) + n / 2.0, np.full(len(raw), float(z))]
    o = cam.project(np.zeros((1, 3)))[0]
    A = (cam.project(np.eye(3)) - o).T
    return np.linalg.solve(A, (q - o).T).T


def grow(b):
    p = OVER * max(b[2] - b[0], b[3] - b[1])
    return b[0] - p, b[1] - p, b[2] + p, b[3] + p


def cut(mesh, rgba, fr, cam, cells=CELLS):
    """→ [{"box", "image": 那一格的照片（正方形、原圖的解析度）, "mesh": 模型的那一塊}]"""
    body = headswap.solid(mesh.vertices, mesh.faces)
    z = cam.raw(np.asarray(mesh.vertices))[:, 2]
    small = min(1.0, 1024.0 / max(rgba.size))
    s, tx, ty = fr["tf"]
    boxes = layout(fr["P"], cells)
    if len(boxes) < 2:
        raise TileError("這件東西太小，不用分格。")
    out = []
    for b in boxes:
        x0, y0, x1, y1 = grow(b)
        xy = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        hull = trimesh.convex.convex_hull(np.vstack([_unproject(cam, xy, z.min() - 0.02), _unproject(cam, xy, z.max() + 0.02)]))
        part = body ^ headswap.solid(hull.vertices, hull.faces, "格子")
        if part.volume() < 1e-4 * body.volume():
            continue
        g = part.to_mesh()
        px = [(x0 - tx) / (s * small), (y0 - ty) / (s * small), (x1 - tx) / (s * small), (y1 - ty) / (s * small)]
        crop = rgba.convert("RGBA").crop([int(round(t)) for t in px])
        side = max(crop.size)
        im = Image.new("RGBA", (side, side), (0, 0, 0, 0))
        im.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
        if side < 1024:
            im = im.resize((1024, 1024), Image.LANCZOS)
        out.append({"box": b, "image": im,
                    "mesh": trimesh.Trimesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts), process=True)})
    return out


def weight(q, b):
    """畫面上的點在這一格的份量：格子裡面 1，到重疊的外緣變 0。"""
    side = max(b[2] - b[0], b[3] - b[1])
    d = np.max(np.c_[b[0] - q[:, 0], q[:, 0] - b[2], b[1] - q[:, 1], q[:, 1] - b[3], np.zeros(len(q))], axis=1) / side
    t = np.clip((0.85 * OVER - d) / (0.85 * OVER - FULL * OVER), 0, 1)
    return t * t * (3 - 2 * t)


def _normals(v, f):
    t = v[f]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    out = np.stack([np.bincount(f.ravel(), np.repeat(n[:, j], 3), len(v)) for j in range(3)], axis=1)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-30)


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


def merge(mesh, cam, parts, log=print):
    """parts：[{"box", "fine": 那一格精修過的網格（已經對回模型座標）}]。回傳 (新網格, info)。"""
    from scipy.spatial import cKDTree
    v, f = np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int64)
    longest = float(np.ptp(v, axis=0).max())
    for _ in range(4):
        v2, f2 = engrave.split(v, f, np.ones(len(v), bool), EDGE * longest)
        if len(f2) == len(f) or len(f2) > MAX_FACES:
            break
        v, f = v2, f2
    q = cam(v)
    W = np.stack([weight(q, p["box"]) for p in parts], axis=1)
    W /= np.maximum(W.sum(1, keepdims=True), 1.0)
    surf = []
    for p in parts:
        pts, fi = trimesh.sample.sample_surface(p["fine"], 1_200_000, seed=0)
        surf.append((cKDTree(pts), np.asarray(pts), np.asarray(p["fine"].face_normals)[fi]))
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    cnt = np.maximum(np.bincount(e.ravel(), minlength=len(v)), 1)

    def spread(x):
        return np.stack([np.bincount(e[:, 0], x[e[:, 1], j], len(v)) + np.bincount(e[:, 1], x[e[:, 0], j], len(v))
                         for j in range(x.shape[1])], axis=1) / cnt[:, None]
    start, hit = v, 0.0
    for step in range(4):                                   # 先整片一起慢慢移，最後才放手讓每個點各自貼上去
        n, d = _normals(v, f), np.zeros((len(v), 4))
        for i, (tree, pts, nrm) in enumerate(surf):
            idx = np.nonzero(W[:, i] > 0)[0]
            dist, j = tree.query(v[idx], distance_upper_bound=REACH * longest, workers=-1)
            ok = np.isfinite(dist)
            j = np.where(ok, j, 0)
            ok &= (nrm[j] * n[idx]).sum(1) > 0.3
            along = ((pts[j] - v[idx]) * nrm[j]).sum(1, keepdims=True) * nrm[j]
            d[idx] += np.c_[along, np.ones(len(idx))] * (ok * W[idx, i])[:, None]
        own, m = d[:, 3:] > 0, d.copy()
        for _ in range((12, 5, 2, 1)[step]):
            m = 0.5 * m + 0.5 * spread(m)
        mv = m[:, :3] / np.maximum(m[:, 3:], 0.15)
        if step >= 2:
            mv = np.where(own, d[:, :3], mv * W.sum(1, keepdims=True))
        else:
            mv = mv * W.sum(1, keepdims=True)
        hit = float(own.mean())
        v = v + mv
    out = trimesh.Trimesh(v, f, process=False)
    if mesh.is_watertight and (not out.is_watertight or out.volume * mesh.volume <= 0):
        raise TileError("拼回去之後會破掉，所以沒有用分格的結果。")
    far = np.linalg.norm(v - start, axis=1) / longest
    info = {"tiles": len(parts), "faces": len(f), "hit": round(hit, 3), "moved_pct": [round(100 * float(np.quantile(far, t)), 3) for t in (.5, .95, 1)]}
    log("分格精修：%s" % info)
    return out, info
