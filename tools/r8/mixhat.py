"""Face and hair of one head + the hat of another (both already placed on the body). mixhat.py FACEHEAD HATHEAD OUT back_shift lower"""
import sys; sys.path.insert(0, "/workspace/img-to-3d")
import numpy as np, trimesh, render, manifold3d as m3
fa, ha, out, back, low = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5])
ld = lambda p: trimesh.load(p, force="mesh", process=False); A, C = ld(fa), ld(ha)
def M(m): m = m.copy(); m.merge_vertices(merge_tex=True, merge_norm=True); q = m3.Mesh(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32)); q.merge(); return m3.Manifold(q)
c = A.bounds.mean(0); u = max(A.extents) * .56 / 280                          # 1 px of the 560 px pictures
n = np.array([-.18, 1.0, -.68]); L = np.linalg.norm(n); n = n / L             # brim plane: y = 60.6 + .18 x + .68 z (px)
off = lambda h: float(n @ c + (60.6 + h) / L * u)
R = render._rot(0, 10); view = np.array([0, 0, 1.0]) @ R                      # towards the camera
hat = M(C).trim_by_plane(n.tolist(), off(low)); ps = sorted(hat.decompose(), key=lambda s: -s.volume()); print("hat pieces", [round(p.volume(), 7) for p in ps[:5]], len(ps))
hat = ps[0].translate((-view * back * u).tolist())
base = max(M(A).decompose(), key=lambda s: s.volume())
if len(sys.argv) > 6: base = base.trim_by_plane((-n).tolist(), -off(float(sys.argv[6])))
J = m3.Manifold.batch_boolean([base, hat], m3.OpType.Add); J = max(J.decompose(), key=lambda s: s.volume())
q = J.to_mesh(); t = trimesh.Trimesh(q.vert_properties[:, :3], q.tri_verts, process=False); t.export(out); print(len(t.faces), t.is_watertight)
