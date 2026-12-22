"""similarity transform between two copies of the same mesh; saves 4x4 (original -> placed), writes the mix in the original frame"""
import sys, numpy as np, trimesh
ld = lambda p: trimesh.load(p, force="mesh", process=False); a, b, mix, out, mat = sys.argv[1:6]
X, Y = np.asarray(ld(a).vertices, float), np.asarray(ld(b).vertices, float); mx, my = X.mean(0), Y.mean(0); x, y = X - mx, Y - my
U, S, V = np.linalg.svd(y.T @ x); D = np.diag([1, 1, np.sign(np.linalg.det(U @ V))]); R = U @ D @ V; s = (S * np.diag(D)).sum() / (x ** 2).sum()
T = np.eye(4); T[:3, :3] = s * R; T[:3, 3] = my - s * R @ mx; print("scale", s, "max err", np.abs(X @ (s * R).T + T[:3, 3] - Y).max())
np.save(mat, T); m = ld(mix); m.apply_transform(np.linalg.inv(T)); m.export(out); print(m.bounds.round(3).tolist())
