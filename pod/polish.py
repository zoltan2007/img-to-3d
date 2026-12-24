# -*- coding: utf-8 -*-
"""第九輪：表面磨順。把網格取樣留下的細波紋、斜邊的鋸齒磨掉，真的邊角留著。只用 numpy／scipy，不用顯卡。

做法：先把每一面的「朝向」跟鄰居平均，但朝向差很多的鄰居（＝真的邊角）不算（bilateral normal filtering，
權重看的是先平均過兩次的朝向，不然鋸齒本身會被當成邊角）；再移動點，讓每一面照平均後的朝向擺（Sun et al. 2007）。
點和面的數量、連接方式都不變，所以原本封閉的磨完還是封閉；每個點最多移動 CAP × 最長邊（100 mm 的模型 0.3 mm）。
"""
import time

import numpy as np
import scipy.sparse as sp
import trimesh

LEVELS = {"off": None, "light": (4, 0.25), "normal": (8, 0.35), "strong": (16, 0.45)}    # (平均幾次, 差多少算邊角)
LEVEL_ZH = {"off": "不磨", "light": "輕", "normal": "中", "strong": "強"}
DEFAULT = "normal"
TEXTURE_DROP = 0.23      # 第九輪 23 件實測：貓的毛會少掉 28–30 % 的起伏，其他東西（含鎧甲、衣服、鞋子）都在 18 % 以下
TEXTURE_MIN = 3.0        # 本來就很平的東西（馬克杯 1.4 度）不算有紋路
CAP = 0.003            # 每個點最多移動：最長邊的 0.3 %
VERTEX_ROUNDS = 12
UNDO_ROUNDS = 10
MAX_FACES = 2_500_000  # 太大就跳過（記憶體和時間）


def _normals(v, f):
    c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.linalg.norm(c, axis=1)
    return c / np.maximum(n, 1e-30)[:, None], n / 2


def roughness(mesh):
    """相鄰兩面夾角的平均（度）：波紋、鋸齒越多越大。只拿來比同一個模型磨之前和之後。"""
    a = mesh.face_adjacency_angles
    return float(np.degrees(a.mean())) if len(a) else 0.0


def polish(mesh, level=DEFAULT, keep_texture=False):
    """keep_texture：磨掉太多起伏（TEXTURE_DROP）= 那是毛、紋路，不是波紋 → 不磨。
    回傳 (新網格, info)。不磨、太大、算出來不對 → 原本的網格和原因。"""
    opt = LEVELS.get(level, LEVELS[DEFAULT])
    info = {"level": level if level in LEVELS else DEFAULT}
    if opt is None or not len(mesh.faces):
        return mesh, info
    if len(mesh.faces) > MAX_FACES:
        return mesh, dict(info, skipped="面數太多")
    t0, (rounds, sigma) = time.time(), opt
    v0 = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    longest = float((v0.max(0) - v0.min(0)).max())
    adj = np.asarray(mesh.face_adjacency)
    if not len(adj) or not longest > 0:
        return mesh, dict(info, skipped="沒有相鄰的面")
    i, j, nf, nv = adj[:, 0], adj[:, 1], len(f), len(v0)
    n, area = _normals(v0, f)
    mid = v0[f].mean(1)
    dist = np.linalg.norm(mid[i] - mid[j], axis=1)
    near = np.exp(-dist ** 2 / (8 * max(float(dist.mean()), 1e-30) ** 2))

    def average(x, w):
        m = sp.csr_matrix((np.r_[w * area[j], w * area[i]], (np.r_[i, j], np.r_[j, i])), shape=(nf, nf))
        y = m @ x + x * area[:, None]
        return y / np.maximum(np.linalg.norm(y, axis=1), 1e-30)[:, None]

    guide = average(average(n, near), near)
    for _ in range(rounds):
        w = near * np.exp(-((guide[i] - guide[j]) ** 2).sum(1) / (2 * sigma ** 2))
        n, guide = average(n, w), average(n, w)

    inc = sp.csr_matrix((np.ones(3 * nf), (f.T.ravel(), np.tile(np.arange(nf), 3))), shape=(nv, nf))
    deg = np.maximum(np.asarray(inc.sum(1)).ravel(), 1)[:, None]
    nn = (inc @ (n[:, :, None] * n[:, None, :]).reshape(nf, 9)).reshape(nv, 3, 3)
    v = v0.copy()
    for _ in range(VERTEX_ROUNDS):
        off = (n * v[f].mean(1)).sum(1)
        v += (inc @ (n * off[:, None]) - np.einsum("vij,vj->vi", nn, v)) / deg
    move = np.linalg.norm(v - v0, axis=1)
    cap = CAP * longest
    v = v0 + (v - v0) * np.minimum(1.0, cap / np.maximum(move, 1e-30))[:, None]
    if not np.isfinite(v).all():
        return mesh, dict(info, skipped="算出來的位置不對")
    # 有些小三角形會被推到翻面、折起來：把那幾個點退回去一半，再檢查；最後還是折的就回原位
    n0, _a = _normals(v0, f)
    c0, step = (n0[i] * n0[j]).sum(1), v - v0
    keep = np.ones(nv)
    for k in range(UNDO_ROUNDS):
        n1, _a = _normals(v, f)
        c1 = (n1[i] * n1[j]).sum(1)
        fold = (c1 < 0) & (c1 < c0 - 0.1)
        bad = (n0 * n1).sum(1) < 0
        bad[i[fold]] = bad[j[fold]] = True
        if not bad.any():
            break
        at = np.unique(f[bad])
        keep[at] = 0.0 if k >= UNDO_ROUNDS - 4 else keep[at] / 2
        v = v0 + step * keep[:, None]
    out = trimesh.Trimesh(v, f, process=False)
    if mesh.is_watertight and (not out.is_watertight or out.volume * mesh.volume <= 0):
        return mesh, dict(info, skipped="磨完會破掉")
    move = np.linalg.norm(v - v0, axis=1)
    info.update(before=round(roughness(mesh), 2), after=round(roughness(out), 2), max_pct=round(100 * float(move.max()) / longest, 3),
                p95_pct=round(100 * float(np.percentile(move, 95)) / longest, 3), secs=round(time.time() - t0, 1))
    if keep_texture and info["before"] >= TEXTURE_MIN and info["after"] < (1 - TEXTURE_DROP) * info["before"]:
        return mesh, dict(info, skipped="看起來是毛或紋路，保留原樣")
    return out, info
