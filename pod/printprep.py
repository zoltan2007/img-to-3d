# -*- coding: utf-8 -*-
"""列印前整理（只用 CPU）：修補網格 → 轉列印方向（＋底部削平）→ 列印報告。

  repair(mesh)                  清理、刪碎塊、修法線、補洞、MeshFix、合併重疊的殼、（最後手段）體素重建外殼
  to_printable(mesh, mm, pct)   Y 朝上 → Z 朝上、底部削平 pct %、最長邊 = mm、底部貼平台、置中
  report(mesh_mm, build=…)      封閉、殼數、體積 cm³、外框、最薄處估計、面數、放不放得進印表機
  split(mesh_mm, axis, frac)    切成兩半（切面朝下放）＋定位孔＋定位銷
  analyse(mesh_mm)              列印分析：挖空能省多少（三種壁厚）、太薄的點（只量，不挖）

每一步都記在 steps（寫進 meta.json）。任何一步出錯都只記錄、沿用上一步的結果，不會讓整個生成失敗。
必要：numpy、trimesh。選用（沒有就跳過那一步）：
  pymeshfix   補大洞、修自交（MeshFix）
  manifold3d  合併重疊的殼、檢查「真的可以列印」（manifold）、底部削平
  pymeshlab   體素重建後簡化；量厚度前先簡化
  scikit-image（trimesh 的 marching cubes 要用）最後手段的體素重建外殼
  igl（libigl）  最後手段改用「繞數」重建（大開口也補得起來）；沒有就用體素
  scipy        切兩半找定位孔位置、列印分析的距離場
"""
import time

import numpy as np
import trimesh

HEAVY_FACES = 800_000      # 超過這個面數，慢的步驟（MeshFix、合併、體素重建）先跳過
THIN_MM = 1.0              # 低於這個厚度就提醒（代印的最小壁厚大多是 0.8–1.2 mm）
FLOATER_TINY = 0.0005      # 面積 < 最大塊的 0.05%：不管在哪都當碎屑
FLOATER_SMALL = 0.01       # 面積 < 最大塊的 1%，而且不碰到主體的外框：當漂浮碎塊
CAVITY_MAX_DROP = 0.6      # 內層殼：會刪掉超過六成面積 → 方向資訊不可靠，不做

_LIBS = {}


def _lib(name):
    """選用套件：import 不到（或壞掉）就回傳 None，結果快取起來。"""
    if name not in _LIBS:
        try:
            _LIBS[name] = __import__(name)
        except Exception:   # noqa: BLE001 — 沒裝、版本不合都一樣當作沒有
            _LIBS[name] = None
    return _LIBS[name]


def available():
    return {k: _lib(k) is not None for k in ("pymeshfix", "manifold3d", "pymeshlab", "igl")}


def _winding_fn():
    """libigl 的 fast winding number（不同版本名字不一樣）；沒有就 None。"""
    igl = _lib("igl")
    if igl is None:
        return None
    return getattr(igl, "fast_winding_number", None) or getattr(igl, "fast_winding_number_for_meshes", None)


def _tm(v, f):
    return trimesh.Trimesh(vertices=np.asarray(v, dtype=np.float64), faces=np.asarray(f, dtype=np.int64),
                           process=False)


def _manifold(m):
    """trimesh → manifold3d.Manifold；不是有方向的封閉曲面（或沒裝）回傳 None。"""
    m3 = _lib("manifold3d")
    if m3 is None or len(m.faces) == 0:
        return None
    mesh = m3.Mesh(vert_properties=np.ascontiguousarray(m.vertices, dtype=np.float32),
                   tri_verts=np.ascontiguousarray(m.faces, dtype=np.uint32))
    man = m3.Manifold(mesh)
    if man.status() != m3.Error.NoError or man.is_empty():
        return None
    return man


def _from_manifold(man):
    out = man.to_mesh()
    v = np.asarray(out.vert_properties)[:, :3]
    return _tm(v, np.asarray(out.tri_verts))


def is_manifold(m):
    """manifold3d 認可的封閉、有方向曲面（切片軟體最喜歡的那種）。沒裝 manifold3d 就回傳 None（不知道）。"""
    if _lib("manifold3d") is None:
        return None
    try:
        return _manifold(m) is not None
    except Exception:   # noqa: BLE001
        return None


# ───────────────────────── 修補 ─────────────────────────

def _clean(m):
    n0, v0 = len(m.faces), len(m.vertices)
    m.merge_vertices()
    whole = m.copy() if m.is_watertight else None
    m.update_faces(m.nondegenerate_faces())
    m.update_faces(m.unique_faces())
    m.remove_unreferenced_vertices()
    if whole is not None and not m.is_watertight:           # 本來是封閉的，刪掉太細的三角形反而開洞 → 不要刪
        m = whole
    return m, {"faces_removed": n0 - len(m.faces), "vertices_merged": v0 - len(m.vertices)}


def _floaters(m):
    parts = m.split(only_watertight=False)
    if len(parts) <= 1:
        return m, {"shells": len(parts), "dropped": 0}
    areas = np.array([p.area for p in parts])
    big = int(np.argmax(areas))
    lo, hi = parts[big].bounds
    pad = 0.01 * float(np.linalg.norm(hi - lo))
    lo, hi = lo - pad, hi + pad
    keep, dropped = [], 0
    for i, p in enumerate(parts):
        rel = areas[i] / max(areas[big], 1e-12)
        plo, phi = p.bounds
        touches = bool(np.all(phi >= lo) and np.all(plo <= hi))
        if i != big and (rel < FLOATER_TINY or (rel < FLOATER_SMALL and not touches)):
            dropped += 1
        else:
            keep.append(p)
    if dropped:
        m = trimesh.util.concatenate(keep)
    return m, {"shells": len(parts), "dropped": dropped}


def _components(m):
    """共用頂點就算同一塊（比 face_adjacency 寬鬆：非流形邊不會把一張殼拆成好幾片）。回傳 (每個面的塊編號, 塊數)。"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = m.edges_unique
    nv = len(m.vertices)
    g = coo_matrix((np.ones(len(e), dtype=bool), (e[:, 0], e[:, 1])), shape=(nv, nv))
    n, vlab = connected_components(g, directed=False)
    flab = vlab[m.faces[:, 0]]
    # 沒有面的孤立點也算一塊：重新編號，只留有面的
    used, flab = np.unique(flab, return_inverse=True)
    return flab.reshape(-1), int(len(used))


def _cavities(m):
    """刪掉「內層殼」：方向跟最外層相反、而且整個在最外層外框裡面的殼（封死的內部空腔，列印用不到）。
    TRELLIS.2 的窄帶重建一定會產生一張（UDF − eps 的等值面有內外兩張）。
    要在 normals 之前做：fix_normals 會把反向的殼翻過來，方向資訊就沒了。"""
    if len(m.faces) == 0:
        return m, {"shells": 0, "dropped": 0}
    flab, n = _components(m)
    if n <= 1:
        return m, {"shells": n, "dropped": 0}
    tri = m.triangles
    lo = np.full((n, 3), np.inf)
    hi = np.full((n, 3), -np.inf)
    np.minimum.at(lo, flab, tri.min(axis=1))
    np.maximum.at(hi, flab, tri.max(axis=1))
    ref = int(np.argmax(np.linalg.norm(hi - lo, axis=1)))          # 外框最大 = 最外層
    scale = float(np.linalg.norm(hi[ref] - lo[ref])) or 1.0
    t = tri - (lo[ref] + hi[ref]) / 2.0                             # 以最外層中心為原點（不封閉時誤差較小）
    sv = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6.0
    vol = np.bincount(flab, weights=sv, minlength=n)
    area = np.bincount(flab, weights=m.area_faces, minlength=n)
    if abs(vol[ref]) < 1e-6 * scale ** 3:
        return m, {"shells": n, "dropped": 0, "skipped": "最外層不是實心"}
    tol = 1e-3 * scale
    drop = [c for c in range(n) if c != ref and np.sign(vol[c]) == -np.sign(vol[ref])
            and abs(vol[c]) > 1e-9 * scale ** 3
            and np.all(lo[c] >= lo[ref] - tol) and np.all(hi[c] <= hi[ref] + tol)]
    if not drop:
        return m, {"shells": n, "dropped": 0}
    frac = float(area[drop].sum() / max(area.sum(), 1e-12))
    if frac > CAVITY_MAX_DROP:
        return m, {"shells": n, "dropped": 0, "rejected": "要刪的面積佔 %.0f%%，太多" % (frac * 100)}
    out = m.copy()
    out.update_faces(~np.isin(flab, drop))
    out.remove_unreferenced_vertices()
    return out, {"shells": n, "dropped": len(drop), "area_frac": round(frac, 3)}


def drop_cavities(m):
    """公開版：app.run_model 的 TRELLIS.2 分支直接用（重建外殼的副產品，跟「自動修補」開不開無關）。
    回傳 (網格, info)；出錯就原樣回傳，info 有 error。"""
    try:
        return _cavities(m)
    except Exception as e:   # noqa: BLE001 — 這一步壞掉不能讓生成失敗
        return m, {"error": str(e)[:200] or type(e).__name__}


def _normals(m):
    trimesh.repair.fix_normals(m, multibody=True)
    return m, {}


def _holes(m):
    trimesh.repair.fill_holes(m)
    return m, {"watertight": bool(m.is_watertight)}


def _meshfix_one(m, pmf):
    mf = pmf.MeshFix(np.asarray(m.vertices, dtype=np.float64), np.asarray(m.faces, dtype=np.int32))
    mf.repair(joincomp=False, remove_smallest_components=False)
    v = getattr(mf, "points", None)
    f = getattr(mf, "faces", None)
    if v is None:            # 舊版 pymeshfix 叫 v／f
        v, f = mf.v, mf.f
    out = _tm(v, f)
    if len(out.faces) == 0:
        raise RuntimeError("MeshFix 傳回空的網格")
    return out


def _meshfix(m):
    """一塊一塊修：本來就封閉的不動，只修有破洞的。
    整個一起丟給 MeshFix 的話，就算 remove_smallest_components=False，遇到自己穿過自己的面它還是只留最大的一塊
    （2026-12-22 實機：公仔旁邊沒連在一起的燈，佔主體 18 % 的表面積、本身完好，整個不見而且沒有任何提示）。"""
    pmf = _lib("pymeshfix")
    if pmf is None:
        return m, {"skipped": "沒有安裝 pymeshfix"}
    parts = m.split(only_watertight=False)
    if len(parts) <= 1:
        out = _meshfix_one(m, pmf)
        return out, {"faces_after": int(len(out.faces))}
    done, fixed = [], 0
    for p in parts:
        if not p.is_watertight:
            p = _meshfix_one(p, pmf)
            fixed += 1
        done.append(p)
    out = trimesh.util.concatenate(done)
    return out, {"faces_after": int(len(out.faces)), "parts": len(parts), "parts_fixed": fixed}


def _union(m):
    m3 = _lib("manifold3d")
    if m3 is None:
        return m, {"skipped": "沒有安裝 manifold3d"}
    parts = m.split(only_watertight=False)
    if len(parts) <= 1:
        return m, {"skipped": "只有一個殼"}
    mans = [_manifold(p) for p in parts]
    if any(x is None for x in mans):
        return m, {"skipped": "有殼不是封閉的，不能合併"}
    u = m3.Manifold.batch_boolean(mans, m3.OpType.Add)
    out = _from_manifold(u)
    if len(out.faces) == 0:
        raise RuntimeError("合併後是空的")
    return out, {"shells_before": len(parts), "shells_after": len(u.decompose())}


def _reduce(out, faces_cap):
    """面太多就用 pymeshlab 簡化（簡化後不封閉、或外框差超過 3% 就不簡化）。回傳 (網格, 有沒有簡化)。"""
    pml = _lib("pymeshlab")
    if not (faces_cap and len(out.faces) > faces_cap and pml is not None):
        return out, False
    ms = pml.MeshSet()
    ms.add_mesh(pml.Mesh(vertex_matrix=out.vertices, face_matrix=out.faces.astype(np.int32)))
    ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int(faces_cap), preservetopology=True)
    c = ms.current_mesh()
    small = _tm(c.vertex_matrix(), c.face_matrix())
    e0, e1 = np.asarray(out.extents, dtype=float), np.asarray(small.extents, dtype=float)
    # 薄殼簡化時內外兩層會黏在一起、外框跑掉：那就不簡化
    if small.is_watertight and float(np.max(np.abs(e1 - e0))) <= 0.03 * float(e0.max()):
        return small, True
    return out, False


def _winding_solid(m, n=192):
    """廣義繞數（generalized winding number）取樣在格子上，0.5 等值面就是外殼。
    不封閉的網格也有定義：開口處「大部分被表面包住」的地方算裡面，真的空腔還是空的，不會變胖。"""
    from skimage import measure
    fn = _winding_fn()
    lo, hi = m.bounds
    ext = hi - lo
    step = float(max(ext)) / (n - 1)
    pad = 3 * step
    lo = lo - pad
    dims = np.ceil((ext + 2 * pad) / step).astype(int) + 1
    axes = [lo[i] + step * np.arange(dims[i]) for i in range(3)]
    q = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    v = np.ascontiguousarray(m.vertices, dtype=np.float64)
    f = np.ascontiguousarray(m.faces, dtype=np.int64)
    w = np.empty(len(q))
    for s in range(0, len(q), 2_000_000):
        w[s:s + 2_000_000] = fn(v, f, np.ascontiguousarray(q[s:s + 2_000_000]))
    field = w.reshape(dims)
    verts, faces, _n, _v = measure.marching_cubes(field, level=0.5)
    return _tm(verts * step + lo, faces[:, ::-1]), {"grid": [int(x) for x in dims], "pitch": round(step, 5)}


def _voxel_solid(m):
    """舊做法：體素化 → 填滿內部 → marching cubes。開口很大時 fill() 填不到裡面，只會得到一層薄殼。"""
    diag = float(np.linalg.norm(m.extents))
    pitch = diag / 256.0
    vs = m.voxelized(pitch)
    surface = int(vs.filled_count)
    vg = vs.fill()
    filled = int(vg.filled_count)
    out = vg.marching_cubes
    out.apply_transform(vg.transform)
    out = _tm(out.vertices, out.faces)
    det = {"pitch": round(pitch, 5), "surface_voxels": surface, "filled_voxels": filled}
    if filled <= 1.3 * surface:
        det["thin_shell"] = True
    return out, det


def _solidify(m, faces_cap):
    """最後手段：重建一個一定封閉的外殼（階段名稱還是 voxel，舊的 meta.json 照樣看得懂）。
    有 libigl → 繞數（method = winding）；沒有或失敗 → 體素（method = voxel）。
    結果不封閉、或外框差超過 3% → 不採用，沿用原本的網格（rejected）。"""
    detail = {}
    out = None
    if _winding_fn() is not None:
        try:
            out, d = _winding_solid(m)
            detail.update(d, method="winding")
        except Exception as e:   # noqa: BLE001 — libigl 出問題就退回體素
            detail["winding_error"] = str(e)[:200] or type(e).__name__
            out = None
    if out is None:
        out, d = _voxel_solid(m)
        detail.update(d, method="voxel")
    out, _ = _floaters(out)
    out, reduced = _reduce(out, faces_cap)
    trimesh.repair.fix_normals(out)
    detail.update(faces_after=int(len(out.faces)), reduced=reduced)
    ext0 = np.asarray(m.extents, dtype=float)
    ext1 = np.asarray(out.extents, dtype=float) if len(out.faces) else np.zeros(3)
    off = float(np.max(np.abs(ext1 - ext0)) / max(float(ext0.max()), 1e-12))
    if not out.is_watertight or off > 0.03:
        detail["rejected"] = "結果%s，外框差 %.1f%%" % ("不封閉" if not out.is_watertight else "封閉", off * 100)
        detail["faces_after"] = int(len(m.faces))
        return m, detail
    return out, detail


def _voxel(m, faces_cap):
    """舊名字（測試、舊程式用）：等於 _solidify。"""
    return _solidify(m, faces_cap)


def repair(mesh, voxel_fallback=True, faces_cap=None, log=print):
    """修補成可以列印的網格。回傳 (新網格, info)。info 寫進 meta.json 的 repair。

    步驟（每一步失敗都只記錄）：
      clean     合併重複的點、刪退化／重複的面
      floaters  刪掉漂浮的小碎塊（不碰主體、面積 < 1%）和碎屑（< 0.05%）
      cavities  刪掉方向相反、包在最外層裡面的「內層殼」（封死的空腔；TRELLIS.2 重建外殼一定有一張）
      normals   法線統一朝外
      holes     trimesh 補小洞
      meshfix   還沒封閉 → MeshFix 補大洞、修自交
      union     有好幾個重疊的殼 → manifold3d 合併成一個實心（裡面多餘的面會消失）
      voxel     還是沒封閉 → 重建外殼（libigl 繞數，沒有就體素；會損失一點細節，最後手段）
    """
    t0 = time.time()
    m = mesh.copy() if isinstance(mesh, trimesh.Trimesh) else _tm(mesh.vertices, mesh.faces)
    wt0 = bool(m.is_watertight)
    faces0 = int(len(m.faces))
    steps = []

    def run(name, fn, *a):
        nonlocal m
        t = time.time()
        before = int(len(m.faces))
        try:
            out, detail = fn(m, *a)
        except Exception as e:   # noqa: BLE001 — 修補失敗不能拖垮生成
            log("修補 %s 失敗：%r" % (name, e))
            steps.append({"stage": name, "error": str(e)[:200] or type(e).__name__})
            return
        rec = {"stage": name, "secs": round(time.time() - t, 2), "faces_before": before,
               "faces_after": int(len(out.faces))}
        rec.update(detail or {})
        steps.append(rec)
        m = out

    def heavy(name):
        if len(m.faces) > HEAVY_FACES:
            steps.append({"stage": name, "skipped": "面數太多（> %d），先把面數上限調低" % HEAVY_FACES})
            return True
        return False

    run("clean", _clean)
    run("floaters", _floaters)
    run("cavities", _cavities)
    run("normals", _normals)
    if not m.is_watertight:
        run("holes", _holes)
    if not m.is_watertight and not heavy("meshfix"):
        run("meshfix", _meshfix)
    if len(m.split(only_watertight=False)) > 1 and not heavy("union"):
        run("union", _union)
    if not m.is_watertight and voxel_fallback and not heavy("voxel"):
        run("voxel", _solidify, faces_cap)
    run("normals", _normals)
    info = {
        "watertight_before": wt0,
        "watertight_after": bool(m.is_watertight),
        "faces_before": faces0,
        "faces_after": int(len(m.faces)),
        "steps": steps,
        "changed": any(s.get("faces_before") != s.get("faces_after") or s.get("dropped") for s in steps
                       if "error" not in s and "skipped" not in s and "rejected" not in s),
        "secs": round(time.time() - t0, 2),
        "libs": available(),
    }
    return m, info


# ───────────────────────── 列印方向、削平底部 ─────────────────────────

def _trim_bottom(m, z):
    """只留 z 以上的部分，切口補成平面。先用 manifold3d（保證封閉），不行再用 trimesh。"""
    man = None
    try:
        man = _manifold(m)
    except Exception:   # noqa: BLE001
        man = None
    if man is not None:
        out = _from_manifold(man.trim_by_plane((0.0, 0.0, 1.0), float(z)))
        if len(out.faces):
            return out, "manifold3d"
    out = trimesh.intersections.slice_mesh_plane(m, plane_normal=[0, 0, 1], plane_origin=[0, 0, z], cap=True)
    if len(out.faces) == 0:
        raise RuntimeError("切完是空的")
    if m.is_watertight and not out.is_watertight:
        raise RuntimeError("切口補不起來")
    return out, "trimesh"


def to_printable(mesh, longest_mm, flat_pct=0.0, info=None):
    """轉成 3D 列印用：Z 朝上、（削平底部）、最長邊 = longest_mm 毫米、底部貼平台、置中。
    info（dict）會填入削平的結果。"""
    m = mesh.copy()
    # GLB 慣例 Y 朝上；切片軟體是 Z 朝上 → 繞 X 軸轉 +90 度
    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    pct = float(flat_pct or 0)
    if pct > 0:
        lo, hi = m.bounds
        z = lo[2] + (hi[2] - lo[2]) * pct / 100.0
        try:
            cut, how = _trim_bottom(m, z)
            m = cut
            if info is not None:
                info["flat"] = {"pct": pct, "how": how}
        except Exception as e:   # noqa: BLE001 — 削不了就照原樣，報告裡會寫
            if info is not None:
                info["flat"] = {"pct": pct, "error": str(e)[:200] or type(e).__name__}
    ext = float(max(m.extents))
    if ext > 0:
        m.apply_scale(float(longest_mm) / ext)
    lo, hi = m.bounds
    m.apply_translation([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
    if not m.is_watertight:
        trimesh.repair.fill_holes(m)
    trimesh.repair.fix_normals(m)
    if info is not None and "flat" in info and "error" not in info["flat"]:
        info["flat"]["base_mm2"] = round(base_area(m), 1)
    return m


def base_area(m, tol=1e-3):
    """貼在平台上（z ≈ 0、朝下）的面積，mm²。"""
    if len(m.faces) == 0:
        return 0.0
    tri_z = m.triangles[:, :, 2]
    down = (m.face_normals[:, 2] < -0.99) & (np.abs(tri_z).max(axis=1) < tol * max(1.0, float(max(m.extents))))
    return float(m.area_faces[down].sum())


# ───────────────────────── 列印報告 ─────────────────────────

def _ray_hits(origins, dirs, tri, eps):
    """每條射線最近的交點距離（Möller–Trumbore，全部用 numpy 算）。沒打到 = inf。"""
    v0 = tri[:, 0].astype(np.float32)
    e1 = (tri[:, 1] - tri[:, 0]).astype(np.float32)
    e2 = (tri[:, 2] - tri[:, 0]).astype(np.float32)
    out = np.full(len(origins), np.inf, dtype=np.float64)
    chunk = max(1, int(1_000_000 // max(1, len(tri))))
    for s in range(0, len(origins), chunk):
        o = origins[s:s + chunk, None, :].astype(np.float32)
        d = dirs[s:s + chunk, None, :].astype(np.float32)
        p = np.cross(d, e2[None])
        det = (e1[None] * p).sum(-1)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tv = o - v0[None]
        u = (tv * p).sum(-1) * inv
        q = np.cross(tv, e1[None])
        v = (d * q).sum(-1) * inv
        t = (e2[None] * q).sum(-1) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > eps)
        t = np.where(hit, t, np.inf)
        out[s:s + chunk] = t.min(axis=1)
    return out


def thickness(m, n=400, seed=0, return_points=False):
    """抽樣估計壁厚（mm）：從表面的點往內打一條射線，量到對面的距離。
    回傳 dict：samples、min_mm、p5_mm（第 5 百分位）、median_mm、below_frac（低於 THIN_MM 的比例）。
    return_points=True → 回傳 (dict, 薄於 THIN_MM 的取樣點 (K,3))，給列印分析畫紅點（不存進 meta.json）。
    網格太大先簡化到 3 萬面（有 pymeshlab 才會）；只是估計，不封閉時參考就好。"""
    if len(m.faces) == 0:
        return (None, np.zeros((0, 3))) if return_points else None
    mm = m
    if len(mm.faces) > 30000 and _lib("pymeshlab") is not None:
        try:
            pml = _lib("pymeshlab")
            ms = pml.MeshSet()
            ms.add_mesh(pml.Mesh(vertex_matrix=np.asarray(mm.vertices, dtype=np.float64),
                                 face_matrix=np.asarray(mm.faces, dtype=np.int32)))
            ms.meshing_decimation_quadric_edge_collapse(targetfacenum=30000, preservenormal=True)
            c = ms.current_mesh()
            mm = _tm(c.vertex_matrix(), c.face_matrix())
            trimesh.repair.fix_normals(mm)
        except Exception:   # noqa: BLE001
            mm = m
    n = int(min(n, max(64, 20_000_000 // max(1, len(mm.faces)))))
    pts, fid = trimesh.sample.sample_surface(mm, n, seed=seed)
    nrm = mm.face_normals[fid]
    eps = 1e-4 * float(max(mm.extents))
    d = _ray_hits(pts - nrm * eps, -nrm, mm.triangles, eps)
    fin = np.isfinite(d)
    thin_pts = pts[fin & (d < THIN_MM)]
    d = d[fin]
    if len(d) < 8:
        return (None, np.zeros((0, 3))) if return_points else None
    out = {"samples": int(len(d)), "min_mm": round(float(d.min()), 2),
           "p5_mm": round(float(np.percentile(d, 5)), 2), "median_mm": round(float(np.median(d)), 2),
           "below_frac": round(float((d < THIN_MM).mean()), 3), "limit_mm": THIN_MM}
    return (out, thin_pts) if return_points else out


def fits(extents, build):
    """放不放得進列印範圍 build（寬、深、高 mm）。可以在平台上轉 90 度（寬深對調），不考慮斜放。"""
    x, y, z = (float(v) for v in extents)
    bx, by, bz = (float(v) for v in build)
    best = None
    for rotated, (a, b) in ((False, (x, y)), (True, (y, x))):
        over = [max(0.0, a - bx), max(0.0, b - by), max(0.0, z - bz)]
        if best is None or max(over) < max(best[1]):
            best = (rotated, over)
    rotated, over = best
    return {"ok": max(over) <= 1e-6, "build_mm": [round(bx), round(by), round(bz)],
            "over_mm": [round(v, 1) for v in over], "rotated": bool(rotated)}


def report(m, thin=True, build=None):
    """列印報告（m 是已經轉好方向、單位 mm 的網格）。build = 列印範圍（mm × 3）就多一項 fits。"""
    t0 = time.time()
    x, y, z = (float(v) for v in m.extents)
    wt = bool(m.is_watertight)
    rep = {
        "watertight": wt,
        "manifold": is_manifold(m),
        "shells": int(len(m.split(only_watertight=False))) if len(m.faces) else 0,
        "volume_cm3": round(abs(float(m.volume)) / 1000.0, 2) if wt else None,
        "bbox_mm": [round(x, 1), round(y, 1), round(z, 1)],
        "faces": int(len(m.faces)),
        "area_cm2": round(float(m.area) / 100.0, 1),
    }
    if build:
        rep["fits"] = fits(m.extents, build)
    if thin:
        try:
            rep["thin"] = thickness(m)
        except Exception as e:   # noqa: BLE001
            rep["thin"] = {"error": str(e)[:200]}
    rep["secs"] = round(time.time() - t0, 2)
    return rep


STAGE_ZH = {"clean": "清理重複點／面", "floaters": "刪漂浮碎塊", "cavities": "刪掉內層殼", "normals": "統一法線", "holes": "補小洞",
            "meshfix": "MeshFix 補洞", "union": "合併重疊的殼", "voxel": "體素重建外殼"}


def repair_summary(info):
    """修補做了什麼（給人看的一行）。"""
    if not info:
        return ""
    out = []
    for s in info.get("steps", []):
        name = STAGE_ZH.get(s["stage"], s["stage"])
        if "error" in s:
            out.append("%s失敗" % name)
        elif "skipped" in s:
            continue
        elif s["stage"] == "clean" and s.get("faces_removed"):
            out.append("清掉 %d 個重複／壞掉的面" % s["faces_removed"])
        elif s["stage"] == "floaters" and s.get("dropped"):
            out.append("刪掉 %d 個漂浮碎塊" % s["dropped"])
        elif s["stage"] == "cavities" and s.get("dropped"):
            out.append("刪掉 %d 個內層殼" % s["dropped"])
        elif s["stage"] == "holes" and s.get("faces_after") != s.get("faces_before"):
            out.append("補小洞")
        elif s["stage"] == "voxel" and s.get("rejected"):
            out.append("最後手段重建沒採用（%s）" % s["rejected"])
        elif s["stage"] == "voxel":
            out.append("重建外殼（%s）" % ("繞數" if s.get("method") == "winding" else "體素"))
        elif s["stage"] == "meshfix":
            out.append(name)
        elif s["stage"] == "union":
            out.append("%d 個殼合併成 %d 個" % (s.get("shells_before", 0), s.get("shells_after", 0)))
    seen = []
    for o in out:
        if o not in seen:
            seen.append(o)
    return "、".join(seen) or "不用修"


def report_lines(rep, repair_info=None, flat=None):
    """列印報告的 Markdown 行（中文）。"""
    if not rep:
        return []
    lines = []
    wt = rep.get("watertight")
    s = "- 封閉（可直接切片）：%s" % ("是" if wt else "否（切片軟體或 Meshmixer 先修補再送印）")
    if repair_info and repair_info.get("watertight_before") is False and wt:
        s += "（修補後）"
    lines.append(s)
    if rep.get("shells") is not None:
        s = "- 殼數：%d" % rep["shells"]
        if rep["shells"] > 1:
            s += "（分開的零件；印的時候會分開或要支撐）"
        lines.append(s)
    lines.append("- 體積：%s" % ("%.1f cm³（估價用）" % rep["volume_cm3"] if rep.get("volume_cm3") is not None
                                else "算不準（不封閉）"))
    if rep.get("bbox_mm"):
        x, y, z = rep["bbox_mm"]
        lines.append("- 外框：寬 %.1f × 深 %.1f × 高 %.1f mm" % (x, y, z))
    ft = rep.get("fits")
    if ft and not ft.get("ok"):
        bx, by, bz = ft["build_mm"]
        lines.append("- ⚠️ 超過可列印範圍 %d × %d × %d mm（超出 %.0f mm）：縮小尺寸，或到作品庫「切成兩半」"
                     % (bx, by, bz, max(ft["over_mm"])))
    th = rep.get("thin")
    if th and "min_mm" in th:
        s = "- 最薄處（估計）：約 %.1f mm" % th["p5_mm"]
        if th["below_frac"] > 0:
            s += "，約 %.0f%% 的地方薄於 %.0f mm ⚠️（放大或用精細模式）" % (th["below_frac"] * 100, th["limit_mm"])
        lines.append(s)
    if flat:
        if "error" in flat:
            lines.append("- 底部削平：沒做（%s）" % flat["error"])
        else:
            lines.append("- 底部削平 %.0f%%，底面約 %.0f mm²" % (flat["pct"], flat.get("base_mm2", 0)))
    if repair_info:
        lines.append("- 修補：%s" % repair_summary(repair_info))
        vox = [s for s in repair_info.get("steps", []) if s.get("stage") == "voxel"
               and "error" not in s and "skipped" not in s and "rejected" not in s]
        if vox:
            s = "- ⚠️ 用了最後手段重建外殼，細節會少一些；可以的話換種子或用精細模式重做"
            if vox[-1].get("thin_shell"):
                s += "。而且只重建出一層薄殼，這個不建議直接印"
            lines.append(s)
    return lines


# ───────────────────────── 切成兩半（太大印不下時） ─────────────────────────

_PERM = {"z": [0, 1, 2], "x": [1, 2, 0], "y": [2, 0, 1]}   # 循環換座標軸（是旋轉，不是鏡射）：切的那一軸變成 z


def _section_mask(man, z, res):
    """man 在高度 z 的切面，畫成 res mm 一格的格子（True = 實心）。回傳 (mask, 左下角 xy, 面積 mm²)。"""
    from PIL import Image, ImageDraw
    cs = man.slice(float(z))
    polys = [np.asarray(p, dtype=float) for p in cs.to_polygons() if len(p) >= 3]
    if not polys:
        return None, None, 0.0
    allp = np.vstack(polys)
    lo = allp.min(0) - 2 * res
    hi = allp.max(0) + 2 * res
    w, h = (np.ceil((hi - lo) / res).astype(int) + 1)
    acc = np.zeros((h, w), dtype=bool)
    for p in polys:                                   # 偶奇規則：每個多邊形 XOR 上去，洞自然是空的
        im = Image.new("1", (int(w), int(h)), 0)
        q = (p - lo) / res
        ImageDraw.Draw(im).polygon([(float(a), float(b)) for a, b in q], fill=1)
        acc ^= np.asarray(im, dtype=bool)
    return acc, lo, float(cs.area())


def _pin_spots(mask, origin, res, pin_d, n=2):
    """在切面上找放定位孔的位置：離邊緣最遠的地方；第二個避開第一個（3 × 直徑以內），切面有好幾塊時優先放另一塊。
    每個孔四周至少要有 pin_d/2 + 2 mm 的材料。回傳 [(x, y, 離邊緣 mm)]。"""
    from scipy import ndimage
    dist = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1] * res
    need = pin_d / 2 + 2.0
    lab, nlab = ndimage.label(mask)
    spots = []
    avail = dist.copy()
    yy, xx = np.mgrid[0:mask.shape[0], 0:mask.shape[1]]
    for _ in range(n):
        cand = avail
        if spots and nlab > 1:
            used = {int(lab[int(round((sy - origin[1]) / res)), int(round((sx - origin[0]) / res))])
                    for sx, sy, _ in spots}
            other = np.where(np.isin(lab, list(used)), 0, avail)
            if other.max() >= need:
                cand = other
        k = int(np.argmax(cand))
        r, c = divmod(k, cand.shape[1])
        if cand[r, c] < need:
            break
        x, y = origin[0] + c * res, origin[1] + r * res
        spots.append((float(x), float(y), float(cand[r, c])))
        avail = np.where((xx - c) ** 2 + (yy - r) ** 2 <= (3 * pin_d / res) ** 2, 0, avail)
    return spots


def _seat(m):
    """底部貼平台、XY 置中。"""
    lo, hi = m.bounds
    m.apply_translation([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
    return m


def split(mesh_mm, axis="z", frac=0.5, pins=True, pin_d=4.0, pin_len=10.0, clearance=0.25, build=None):
    """mesh_mm：可以列印的網格（Z 朝上、mm、在平台上）。沿 axis（x／y／z）在 frac（0.1–0.9）的位置切一刀。
    兩半都是「切面朝下」放（切面最平、不用支撐），所以切面上不能有凸出來的銷：兩半都挖定位孔
    （直徑 pin_d + clearance、每邊深 pin_len/2 + 0.5），另外附定位銷（直徑 pin_d、長 pin_len - 0.5，橫躺）。
    回傳 (A 半, B 半, 定位銷或 None, info)。A = 座標比較小的那半（z 就是下半）。"""
    m3 = _lib("manifold3d")
    if m3 is None:
        raise RuntimeError("這台沒有安裝 manifold3d，不能切")
    if axis not in _PERM:
        raise ValueError("axis 要是 x、y 或 z")
    perm = _PERM[axis]
    mp = _tm(np.asarray(mesh_mm.vertices)[:, perm], mesh_mm.faces)
    man = _manifold(mp)
    if man is None:
        raise ValueError("這個模型不是封閉的，先用自動修補")
    frac = float(min(0.9, max(0.1, frac)))
    lo, hi = mp.bounds
    offset = float(lo[2] + frac * (hi[2] - lo[2]))
    info = {"axis": axis, "frac": round(frac, 3), "offset_mm": round(offset - float(lo[2]), 1), "pins": 0}
    mask, origin, area = _section_mask(man, offset, 0.5)
    info["section_mm2"] = round(area, 1)
    holes = []
    depth = pin_len / 2 + 0.5
    if pins and mask is not None:
        spots = _pin_spots(mask, origin, 0.5, pin_d)
        tri = mp.triangles
        for x, y, _d in spots:
            o = np.array([[x, y, offset], [x, y, offset]], dtype=float)
            dirs = np.array([[0, 0, 1.0], [0, 0, -1.0]])
            reach = _ray_hits(o, dirs, tri, 1e-6)          # 從切面往上、往下到表面的距離
            if np.all(reach >= depth + 0.8):
                holes.append((x, y))
        if not holes:
            info["note"] = "切面太小，沒加定位孔"
    elif pins:
        info["note"] = "切面太小，沒加定位孔"
    cut = man
    if holes:
        r = (pin_d + clearance) / 2
        cyls = [m3.Manifold.cylinder(2 * depth, r, r, 48, True).translate((x, y, offset)) for x, y in holes]
        cut = man - m3.Manifold.batch_boolean(cyls, m3.OpType.Add)
    upper, lower = cut.split_by_plane((0.0, 0.0, 1.0), offset)
    if upper.is_empty() or lower.is_empty():
        raise ValueError("切的位置不對，有一半是空的")
    a = _from_manifold(lower)
    b = _from_manifold(upper)
    a.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))   # 下半翻過來，切面朝下
    a, b = _seat(a), _seat(b)
    for part in (a, b):
        trimesh.repair.fix_normals(part)
    pins_mesh = None
    if holes:
        L = pin_len - 0.5
        rods = []
        for i in range(len(holes)):
            c = trimesh.creation.cylinder(radius=pin_d / 2, height=L, sections=48)
            c.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))   # 橫躺（沿 X）
            c.apply_translation([0, i * (pin_d + 3), pin_d / 2])
            rods.append(c)
        pins_mesh = _seat(trimesh.util.concatenate(rods))
        info["pins"] = len(holes)
        info["pin"] = {"d_mm": pin_d, "len_mm": round(L, 2), "hole_d_mm": round(pin_d + clearance, 2),
                       "hole_depth_mm": round(depth, 2)}
    info["parts"] = [report(a, thin=False, build=build), report(b, thin=False, build=build)]
    return a, b, pins_mesh, info


def split_lines(info):
    """切兩半結果的 Markdown 行。"""
    ax = {"z": "上下", "x": "左右", "y": "前後"}.get(info.get("axis"), info.get("axis"))
    lines = ["- 切法：%s，從%s算起 %.0f%%（%.1f mm）的地方，切面約 %.0f mm²"
             % (ax, "底部" if info.get("axis") == "z" else "一側", info["frac"] * 100, info["offset_mm"],
                info.get("section_mm2", 0))]
    if info.get("pins"):
        pn = info["pin"]
        lines.append("- 定位孔 %d 個（直徑 %.2f mm、每邊深 %.1f mm）＋定位銷 %d 根（直徑 %.0f mm、長 %.1f mm）；"
                     "也可以用 %.0f mm 的圓棒或線材剪一段" % (info["pins"], pn["hole_d_mm"], pn["hole_depth_mm"],
                                                 info["pins"], pn["d_mm"], pn["len_mm"], pn["d_mm"]))
    elif info.get("note"):
        lines.append("- " + info["note"] + "（黏的時候自己對齊）")
    for name, rp in zip(("A", "B"), info.get("parts", [])):
        x, y, z = rp["bbox_mm"]
        s = "- %s 半：寬 %.1f × 深 %.1f × 高 %.1f mm" % (name, x, y, z)
        if rp.get("volume_cm3") is not None:
            s += "，%.1f cm³" % rp["volume_cm3"]
        ft = rp.get("fits")
        if ft:
            s += "，" + ("放得進 %d × %d × %d" % tuple(ft["build_mm"]) if ft["ok"]
                        else "⚠️ 還是超出 %.0f mm（再縮小一點）" % max(ft["over_mm"]))
        lines.append(s)
    lines.append("- 兩半都是**切面朝下**放（已經轉好），切面最平、不用支撐")
    return lines


# ───────────────────────── 列印分析（挖空能省多少、哪裡太薄；只量，不挖） ─────────────────────────

def analyse(mesh_mm, walls=(1.5, 2.0, 3.0), return_points=False):
    """mesh_mm：可以列印的網格（mm）。體素化 → 裡面每一格到表面的距離 → 壁厚 t 時「挖得掉」的體積。
    體素體積用網格的真實體積校正。回傳 dict（return_points=True 時回傳 (dict, 太薄的點)）。"""
    from scipy import ndimage
    t0 = time.time()
    if len(mesh_mm.faces) == 0 or not mesh_mm.is_watertight:
        out = {"error": "不是封閉的，算不準"}
        return (out, np.zeros((0, 3))) if return_points else out
    longest = float(max(mesh_mm.extents))
    pitch = max(0.4, longest / 200.0)
    vg = mesh_mm.voxelized(pitch).fill()
    mat = np.pad(np.asarray(vg.matrix, dtype=bool), 1)
    dist = (ndimage.distance_transform_edt(mat) - 0.5) * pitch      # 格子中心到表面（大約）
    exact = abs(float(mesh_mm.volume))
    vox = float(mat.sum()) * pitch ** 3
    k = exact / vox if vox > 0 else 1.0
    hollow = []
    for t in walls:
        inner = float((dist > t).sum()) * pitch ** 3 * k
        inner = min(inner, exact)
        hollow.append({"wall_mm": float(t), "material_cm3": round((exact - inner) / 1000.0, 2),
                       "saved_pct": round(100.0 * inner / exact, 1) if exact > 0 else 0.0})
    th, pts = thickness(mesh_mm, n=1500, seed=1, return_points=True)
    out = {"mm": int(round(longest)), "solid_cm3": round(exact / 1000.0, 2), "hollow": hollow,
           "pitch_mm": round(pitch, 3), "thin_points": int(len(pts)), "thin": th,
           "secs": round(time.time() - t0, 2)}
    return (out, pts) if return_points else out


def analysis_lines(a, price_twd_cm3=0):
    """列印分析的 Markdown。價錢只有在 price_twd_cm3 > 0 時才顯示（元）。"""
    if a.get("error"):
        return ["**列印分析**：%s（先用自動修補，或換一個封閉的作品）" % a["error"]]

    def money(cm3):
        return "，約 NT$ {:,.0f}".format(cm3 * price_twd_cm3) if price_twd_cm3 > 0 else ""

    lines = ["**列印分析（%d mm）**" % a["mm"], "- 實心：%.1f cm³%s" % (a["solid_cm3"], money(a["solid_cm3"]))]
    for h in a["hollow"]:
        lines.append("- 挖空、壁厚 %g mm：約 %.1f cm³（省 %.0f%%%s）"
                     % (h["wall_mm"], h["material_cm3"], h["saved_pct"], money(h["material_cm3"])))
    if a.get("thin_points"):
        lines.append("- 太薄（< %g mm）的地方：下面圖上的紅點（耳朵、尾巴常見）。放大尺寸或換精細模式。" % THIN_MM)
    else:
        lines.append("- 沒有找到薄於 %g mm 的地方。" % THIN_MM)
    lines.append("- FDM（線材）不用挖空，填充率就夠；光固化／尼龍粉末（SLA／SLS／MJF）依體積計價才值得。"
                 "多數代印和切片軟體可以幫你挖空並開排料孔，下單時問一下。")
    lines.append("- （體素估計，格子 %.2f mm，只是「約」）" % a["pitch_mm"])
    return lines
