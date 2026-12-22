import sys, time; sys.path.insert(0, "/workspace/img-to-3d")
import numpy as np, trimesh, pymeshlab
t0 = time.time(); src, dst, n = sys.argv[1:4]; ms = pymeshlab.MeshSet(); ms.load_new_mesh(src)
ms.meshing_merge_close_vertices(threshold=pymeshlab.PercentageValue(1e-4)); ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int(n), preservetopology=True, planarquadric=True)
m = ms.current_mesh(); t = trimesh.Trimesh(m.vertex_matrix(), m.face_matrix(), process=False); t.export(dst); print("simplified", len(t.faces), t.is_watertight, round(time.time() - t0), "s", flush=True)
