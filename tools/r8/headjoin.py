"""Cut the old head off the body (only the piece that holds the face, only at the neck) and join the new one."""
import sys, json, time
sys.path.insert(0, "/workspace/img-to-3d")
import numpy as np, trimesh, render, manifold3d as m3
from PIL import Image
from scipy.spatial import cKDTree
body_p, head_p, out = sys.argv[1:4]; NECK = float(sys.argv[4]) if len(sys.argv) > 4 else 0.10     # cut height above the new head's flat bottom, share of its height
SLAB = float(sys.argv[5]) if len(sys.argv) > 5 else 0.13; t0 = time.time(); ld = lambda p: trimesh.load(p, force="mesh", process=False)
def M(m):
    m = m.copy(); m.merge_vertices(merge_tex=True, merge_norm=True); q = m3.Mesh(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32)); q.merge(); r = m3.Manifold(q); print("  solid", r.status(), len(m.faces), "vol %.5f" % r.volume(), flush=True); return r
def T(s): q = s.to_mesh(); return trimesh.Trimesh(q.vert_properties[:, :3], q.tri_verts, process=False)
B, H = ld(body_p), ld(head_p); mb, mh = M(B), M(H); face = json.load(open("out7/fig-face.json"))
mh = max(mh.decompose(), key=lambda s: s.volume())
R = render._rot(0, 10); hc = H.vertices @ R.T; lo, hi = hc.min(0), hc.max(0); s = hi - lo; e = s * np.array([.22, .22, .5])
lo2, hi2 = lo - e, hi + e; lo2[1] = lo[1] + NECK * s[1]
box = m3.Manifold.cube((hi2 - lo2).tolist()).translate(lo2.tolist()); Ri = np.eye(4)[:3]; Ri[:, :3] = R.T; box = box.transform(Ri)
inside, rest = mb.split(box); parts = inside.decompose(); ct = np.array(face["centre"])
pm = [T(p) for p in parts]; dist = [np.linalg.norm(p.vertices - ct, axis=1).min() for p in pm]; k = int(np.argmin(dist))
for i in np.argsort([-p.volume() for p in parts])[:8]: print("  part", i, "vol %.6f" % parts[i].volume(), "dist %.4f" % dist[i], "bounds", pm[i].bounds.round(3).tolist(), "<- old head" if i == k else "")
keep = [p for i, p in enumerate(parts) if i != k and p.volume() > 1e-7]
# tips of the old hair that hang below the cut: inside a slab under the cut and outside the neck, whatever does not reach the slab's bottom
nh = hc[(hc[:, 1] < lo[1] + .06 * s[1])]; nc = (nh.min(0) + nh.max(0)) / 2; nr = float(np.percentile(np.linalg.norm((nh - nc)[:, [0, 2]], axis=1), 95)) * 0.6
sl, sh = lo2.copy(), hi2.copy(); sh[1] = lo2[1]; sl[1] = lo2[1] - SLAB * s[1]
slab = m3.Manifold.cube((sh - sl).tolist()).translate(sl.tolist())
cyl = m3.Manifold.cylinder(float(sh[1] - sl[1]) + 2e-3, nr, nr, 64).rotate([-90, 0, 0]).translate([float(nc[0]), float(sl[1]) - 1e-3, float(nc[2])])
zone = (slab - cyl).transform(Ri); part, rest = rest.split(zone); back, gone = [], 0; ov = pm[k].vertices @ R.T; old = cKDTree(ov[ov[:, 1] < lo2[1] + 1e-4])
for p in part.decompose():
    pv = T(p).vertices @ R.T; top = pv[pv[:, 1] > sh[1] - 1e-4]
    if pv[:, 1].min() <= sl[1] + 1e-4 or not len(top) or old.query(top)[0].min() > 2e-3: back.append(p)
    else: gone += 1
print("neck radius %.4f" % nr, "old hair tips removed", gone, "kept", len(back)); rest = m3.Manifold.batch_boolean([rest] + back, m3.OpType.Add)
J = m3.Manifold.batch_boolean([rest, mh] + keep, m3.OpType.Add); cs = J.decompose(); J = m3.Manifold.batch_boolean([c for c in cs if c.volume() > 2e-6], m3.OpType.Add); cs = J.decompose(); cs.sort(key=lambda s: -s.volume()); print("pieces", [round(c.volume(), 6) for c in cs[:6]], len(cs))
o = T(J); o.export(out); print("faces", len(o.faces), "watertight", o.is_watertight, "secs", round(time.time() - t0))
Z = 640; c = H.bounds.mean(0); h = max(H.extents); im = Image.new("RGB", (Z * 3, Z * 2))
for i, (az, el, f) in enumerate(((0, 10, (c, h * .85)), (-40, 10, (c, h * .85)), (180, 10, (c, h * .85)), (40, 10, (c, h * .85)), (0, 10, (c - [0, h * .55, 0], h * .5)), (0, 10, None))): im.paste(render.render_view(o, az=az, el=el, size=Z, ss=1, frame=f), (i % 3 * Z, i // 3 * Z))
im.save("out7/join.jpg", quality=88)
