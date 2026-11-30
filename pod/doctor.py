# -*- coding: utf-8 -*-
"""圖片轉 3D 自我檢查（doctor）：一次跑完，每一項一行中文，有問題的最後再列一次（手機截最後一段就夠）。

  doctor.sh pre      還沒安裝也能跑（幾秒）：這台機器夠不夠、缺什麼。setup.sh 第一步就是這個
  doctor.sh          ＝ quick：再加上「安裝得對不對」（不到 1 分鐘，顯卡只用一點點）
  doctor.sh load     ＋真的把每個模型載入一次（3–6 分鐘，要顯卡空著）
  doctor.sh gen      ＋每個模型真的生成一次，結果存進作品庫（標題「自我測試」）（5–12 分鐘）
  doctor.sh all      全部
  doctor.sh bundle   打包紀錄（自動去掉權杖、金鑰、密碼），印出檔案位置

選項：--strict（有 ✘ 就結束代碼 1）、--only-blocking（只跑會擋住安裝的那幾項）、--force（網頁開著也跑 load／gen）、
     --out DIR（bundle 放哪）、--fake FIXTURE.json（測試：不執行任何指令，用假資料）。
  doctor.py probe NAME [--py PYTHON]   在指定的 Python 跑一個功能檢查（setup.sh 也用這些）

每一項的代碼固定不變（新的檢查用新號碼）：E = 環境、I = 安裝、L = 載入、G = 生成。
結果同時寫進 <安裝位置>/img-to-3d/doctor.log（細節縮排寫在那一行下面，最多 15 行）。
只用標準函式庫：還沒有任何 venv 時也能跑；任何一項出錯都只會變成一行 ✘，不會讓整個檢查停掉。
"""
import argparse
import getpass
import glob
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import platform_info       # noqa: E402
import upstream_contract   # noqa: E402

MARK = {"ok": "✔", "warn": "⚠", "fail": "✘", "skip": "–"}
BLOCKING = ("E03", "E06", "E07", "E09", "E10", "E11", "E12")
# 每個模型官方說要多少顯示記憶體（GB）。上游 README；t2i 是 diffusers 文件（開 CPU offload）
VRAM_NEED_GB = {"triposg": 8, "hunyuan2mv": 8, "hunyuan21": 12, "t2i": 16, "trellis2": 24}
MODEL_ZH = {"triposg": "TripoSG", "hunyuan2mv": "Hunyuan3D-2mv", "hunyuan21": "Hunyuan3D-2.1",
            "t2i": "文字轉圖片", "trellis2": "TRELLIS.2", "ultrashape": "二次精修（超細）"}
# 二次精修不是官方數字：實驗 R1 在 24 GB 的卡上用預設設定量到 23.9 GB。不夠就自動用省記憶體的設定（還沒實測過）
# 二次精修：2026-11-30 在 RTX 3090 上、用 app 自己的流程實測，高峰 17.1 GB（nvidia-smi；torch 自己算的是 15.0）。
# 官方腳本單獨跑是 23.9 GB（它先用 32 位元載到顯卡上；我們先在 CPU 轉成 16 位元再搬）
VRAM_MEASURED_GB = {"ultrashape": 18}
REACH_HOSTS = ("github.com", "huggingface.co", "pypi.org", "gitlab.com")
DINOV3_DEFAULT = "facebook/dinov3-vitl16-pretrain-lvd1689m"
NEVER_BUNDLE = ("hf_token.txt", "telegram.json", "runpod_key.txt", "password.txt")


class Row(object):
    __slots__ = ("code", "status", "text", "hint", "detail")

    def __init__(self, code, status, text, hint="", detail=""):
        self.code, self.status, self.text, self.hint, self.detail = code, status, text, hint, detail

    def line(self):
        s = "%s [%s] %s" % (MARK.get(self.status, "?"), self.code, self.text)
        if self.status in ("fail", "warn") and self.hint:
            s += " → " + self.hint
        return s

    def as_dict(self):
        return {"code": self.code, "status": self.status, "text": self.text, "hint": self.hint}


def first_line(s, n=200):
    s = str(s or "").strip()
    return (s.splitlines() or [""])[0][:n]


# ───────────────────────── 功能檢查的小程式（在各個 venv 裡跑；setup.sh 也用） ─────────────────────────

PROBES = {
    # 系統的 torch（兩套 venv 都是用它）
    "torch": r'''
import json, sys
try:
    import torch
except Exception as e:
    print(json.dumps({"error": str(e)[:200]})); sys.exit(0)
d = {"version": torch.__version__, "cuda": torch.version.cuda, "available": bool(torch.cuda.is_available()),
     "python": "%d.%d.%d" % sys.version_info[:3]}
try:
    d["arch"] = torch.cuda.get_arch_list()
except Exception:
    d["arch"] = []
print(json.dumps(d))
''',
    "imports_a": r'''
import importlib, json
out = {}
for m in ["torch", "numpy", "diffusers", "transformers", "gradio", "trimesh", "scipy", "skimage", "cv2",
          "pymeshlab", "timm", "yaml"]:
    try:
        x = importlib.import_module(m)
        out[m] = str(getattr(x, "__version__", "?"))
    except Exception as e:
        out[m] = "ERR " + ((str(e).splitlines() or [type(e).__name__])[0])[:120]
print(json.dumps(out))
''',
    # diso 真的在顯卡上算出一個球（跟 TripoSG 的呼叫一樣）。沒有 CUDA 的 diso 也 import 得到，所以要真的跑
    "diso": r'''
import torch
from diso import DiffDMC
g = torch.linspace(-1, 1, 24, device="cuda")
x, y, z = torch.meshgrid(g, g, g, indexing="ij")
sdf = ((x * x + y * y + z * z).sqrt() - 0.6).contiguous()
v, f = DiffDMC(dtype=torch.float32).to("cuda")(sdf, deform=None, return_quads=False, normalize=False)
assert len(f) > 100, "diso 沒有產生網格"
print("OK diso CUDA：%d 點 %d 面" % (len(v), len(f)))
''',
    # pymeshlab 的簡化（要 libOpenGL.so.0）
    "pymeshlab": r'''
import numpy as np, trimesh, pymeshlab
m = trimesh.creation.icosphere(4)
ms = pymeshlab.MeshSet()
ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.asarray(m.vertices, dtype=np.float64),
                           face_matrix=np.asarray(m.faces, dtype=np.int32)))
ms.meshing_decimation_quadric_edge_collapse(targetfacenum=1000)
n = ms.current_mesh().face_number()
assert n <= 1100, "簡化後還有 %d 面" % n
print("OK pymeshlab 簡化：%d → %d 面" % (len(m.faces), n))
''',
    "printprep": r'''
import numpy as np, trimesh, pymeshfix, manifold3d
m = trimesh.creation.icosphere(2)
m.update_faces(m.triangles_center[:, 2] < 0.5)
mf = pymeshfix.MeshFix(np.asarray(m.vertices, dtype=np.float64), np.asarray(m.faces, dtype=np.int32))
mf.repair(joincomp=False, remove_smallest_components=False)
assert trimesh.Trimesh(mf.points, mf.faces).is_watertight, "MeshFix 沒補起來"
c = manifold3d.Manifold.cube((1.0, 1.0, 1.0))
assert abs(c.volume() - 1.0) < 1e-6
print("OK 修補套件（pymeshfix、manifold3d）：numpy", np.__version__)
''',
    "igl": r'''
import numpy as np, igl, trimesh
assert np.__version__.startswith("1."), "numpy 變成 %s" % np.__version__
fn = getattr(igl, "fast_winding_number", None) or getattr(igl, "fast_winding_number_for_meshes", None)
assert fn is not None, "找不到 fast_winding_number"
m = trimesh.creation.box()
w = fn(np.asarray(m.vertices, dtype=np.float64), np.asarray(m.faces, dtype=np.int64), np.array([[0.0, 0.0, 0.0]]))
assert abs(float(w[0]) - 1.0) < 0.01, w
print("OK libigl：numpy", np.__version__)
''',
    "imports_b": r'''
import json, os, sys
out = {}
try:
    import transformers
    out["transformers"] = transformers.__version__
    from transformers import DINOv3ViTModel  # noqa: F401
    out["DINOv3ViTModel"] = "ok"
except Exception as e:
    out.setdefault("transformers", "ERR " + str(e)[:120])
    out["DINOv3ViTModel"] = "ERR " + str(e)[:120]
try:
    import diffusers
    out["diffusers"] = diffusers.__version__
    from diffusers import ZImagePipeline  # noqa: F401
    out["ZImagePipeline"] = "ok"
except Exception as e:
    out.setdefault("diffusers", "ERR " + str(e)[:120])
    out["ZImagePipeline"] = "ERR " + str(e)[:120]
try:
    import numpy
    out["numpy"] = numpy.__version__
except Exception as e:
    out["numpy"] = "ERR " + str(e)[:120]
f = os.path.join(sys.prefix, "attn_backend")
out["attn_backend"] = open(f).read().strip() if os.path.exists(f) else ""
print(json.dumps(out))
''',
    "attn": r'''
import os, sys, torch
f = os.path.join(sys.prefix, "attn_backend")
name = open(f).read().strip() if os.path.exists(f) else "flash_attn"
q = torch.randn(1, 64, 4, 32, device="cuda", dtype=torch.float16)
if name == "xformers":
    import xformers.ops
    o = xformers.ops.memory_efficient_attention(q, q, q)
else:
    from flash_attn import flash_attn_func
    o = flash_attn_func(q, q, q)
assert tuple(o.shape) == (1, 64, 4, 32), o.shape
print("OK 注意力後端 %s 在顯卡上能算" % name)
''',
    # CuMesh：方塊 → 補洞 → 窄帶重建 → 數連通塊（預期 2：外殼＋內層殼，見 docs/spec-round4.md A3）→ 簡化
    "cumesh": r'''
import torch, cumesh
v = torch.tensor([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)], dtype=torch.float32, device="cuda")
f = torch.tensor([[0,1,3],[0,3,2],[4,6,7],[4,7,5],[0,4,5],[0,5,1],[2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]],
                 dtype=torch.int32, device="cuda")
cm = cumesh.CuMesh()
cm.init(v, f)
cm.fill_holes(max_hole_perimeter=3e-2)
V, F = cm.read()
bvh = cumesh.cuBVH(V, F)
V, F = cumesh.remeshing.remesh_narrow_band_dc(V, F, center=torch.zeros(3, device="cuda"), scale=(64 + 3) / 64,
                                              resolution=64, band=1, project_back=0, bvh=bvh)
cm.init(V, F)
cm.get_connected_components()
n, _ids = cm.read_connected_components()
faces = cm.num_faces
cm.simplify(2000)
print("OK CuMesh：重建後 %d 面、%d 塊，簡化後 %d 面" % (faces, int(n), cm.num_faces))
print("COMPONENTS %d" % int(n))
''',
    # 二次精修（第二套環境）：要用的套件都 import 得到、numpy 還是 1.x（實驗 R1 不固定地裝把它升到 2.5.5）
    "refine": r'''
import importlib, importlib.util, json, sys
out = {}
for m in ["numpy", "scipy", "torch", "transformers", "diffusers", "omegaconf", "einops", "timm", "skimage", "pymeshlab",
          "pytorch_lightning", "trimesh", "cubvh"]:
    try:
        x = importlib.import_module(m)
        out[m] = str(getattr(x, "__version__", "ok"))
    except Exception as e:
        out[m] = "ERR " + ((str(e).splitlines() or [type(e).__name__])[0])[:120]
out["flash_attn"] = "真的" if importlib.util.find_spec("flash_attn") else "替身（推理用不到）"
bad = [k for k, v in out.items() if str(v).startswith("ERR")]
if not str(out.get("numpy", "")).startswith("1."):
    bad.append("numpy %s（要 1.x）" % out.get("numpy"))
print(json.dumps(out, ensure_ascii=False))
if bad:
    print("壞掉：" + "、".join(bad))
    sys.exit(1)
print("OK 二次精修的套件：numpy %s、pytorch_lightning %s、cubvh；flash_attn %s" % (
    out["numpy"], out["pytorch_lightning"], out["flash_attn"]))
''',
    # cubvh 的稀疏 marching cubes 真的在顯卡上算出一個球（跟 UltraShape 解碼的呼叫一樣：體素座標＋8 個角的值）
    "cubvh": r'''
import torch, cubvh
n = 24
ax = torch.arange(n, device="cuda")
c = torch.stack(torch.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
off = torch.tensor([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], device="cuda")
p = (c[:, None, :] + off[None]).float() / n * 2 - 1
sdf = p.norm(dim=-1) - 0.6
keep = (sdf.min(1).values < 0) & (sdf.max(1).values > 0)
v, f = cubvh.sparse_marching_cubes(c[keep].int(), sdf[keep].float(), 0.0)
assert len(f) > 100, "cubvh 沒有產生網格（%d 面）" % len(f)
print("OK cubvh 在顯卡上算出 %d 點 %d 面" % (len(v), len(f)))
''',
    "trellis_ext": r'''
import importlib.util
import flex_gemm, o_voxel  # noqa: F401
spec = importlib.util.find_spec("nvdiffrast")
kind = "沒有"
if spec is not None:
    import nvdiffrast
    kind = "空殼" if "空殼" in (nvdiffrast.__doc__ or "") else "真的"
print("OK flex_gemm、o_voxel 可以 import；nvdiffrast：%s" % kind)
''',
}


# ───────────────────────── 執行環境（真的／假的） ─────────────────────────

class Ctx(object):
    """所有對外的事都經過這裡（跑指令、讀系統資訊、連網）。測試換成 FakeCtx。"""

    fake = False

    def __init__(self, ws=None, level="quick"):
        self.ws = os.path.abspath(ws or os.environ.get("IMG3D_WS") or os.path.dirname(HERE))
        self.app = os.path.join(self.ws, "img-to-3d")
        self.venv = os.environ.get("IMG3D_VENV", os.path.join(self.ws, "img3d-venv"))
        self.venv2 = os.environ.get("IMG3D_VENV2", os.path.join(self.ws, "img3d-venv2"))
        self.weights = os.environ.get("WEIGHTS_DIR", os.path.join(self.ws, "weights"))
        self.hf_home = os.environ.get("HF_HOME", os.path.join(self.ws, "hf-cache"))
        self.out_dir = os.environ.get("OUT_DIR", os.path.join(self.app, "outputs"))
        self.level = level
        self.sys_py = os.environ.get("IMG3D_SYS_PY") or sys.executable or "python3"
        self.cache = {}

    # 路徑
    def p(self, *parts):
        return os.path.join(self.ws, *parts)

    @property
    def py_a(self):
        p = os.path.join(self.venv, "bin", "python")
        return p if os.path.exists(p) else None

    @property
    def py_b(self):
        p = os.path.join(self.venv2, "bin", "python")
        return p if os.path.exists(p) else None

    def env(self):
        return dict(os.environ)

    # 指令
    def run(self, argv, timeout=60, key=None, env=None):
        """回傳 (結束代碼, stdout+stderr)。找不到指令 127，逾時 124。"""
        try:
            e = dict(os.environ)
            if env:
                e.update(env)
            r = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout, env=e,
                               stdin=subprocess.DEVNULL)
            return r.returncode, r.stdout.decode("utf-8", "replace")
        except FileNotFoundError:
            return 127, "找不到 %s" % argv[0]
        except subprocess.TimeoutExpired:
            return 124, "超過 %d 秒沒有結束" % timeout

    def probe(self, name, py, timeout=90):
        return self.run([py, "-c", PROBES[name]], timeout=timeout, key="probe:" + name)

    def which(self, name):
        return shutil.which(name)

    def git_head(self, path):
        rc, out = self.run(["git", "-C", path, "rev-parse", "HEAD"], timeout=20, key="git")
        return out.strip() if rc == 0 else None

    # 系統資訊
    def platform(self):
        return platform_info.detect()

    def os_name(self):
        try:
            with open("/etc/os-release", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("PRETTY_NAME="):
                        return line.split("=", 1)[1].strip().strip('"')
        except OSError:
            pass
        return "不知道"

    def user(self):
        try:
            return getpass.getuser(), os.geteuid() == 0
        except Exception:   # noqa: BLE001
            return "?", False

    def disk_free_gb(self, path):
        return shutil.disk_usage(path).free / 2**30

    def ram_gb(self):
        """這個容器能用的上限（cgroup／RUNPOD_MEM_GB），不是整台主機：便宜的 Pod 主機有 131 GB、容器只給 31 GB。"""
        gb = platform_info.ram_limit_gb()
        if gb is None:
            raise RuntimeError("讀不到 /proc/meminfo")
        return gb

    def python_info(self):
        import importlib.util
        import sysconfig
        inc = sysconfig.get_paths().get("include") or ""
        return {"version": list(sys.version_info[:3]),
                "venv": importlib.util.find_spec("venv") is not None and importlib.util.find_spec("ensurepip") is not None,
                "python_h": os.path.exists(os.path.join(inc, "Python.h")), "include": inc}

    def reachable(self, host):
        req = urllib.request.Request("https://%s/" % host, method="HEAD")
        try:
            urllib.request.urlopen(req, timeout=8).close()
            return True, "可以連"
        except urllib.error.HTTPError as e:
            return True, "可以連（HTTP %d）" % e.code
        except Exception as e:   # noqa: BLE001
            return False, first_line(getattr(e, "reason", None) or e, 80)

    def hf_status(self, repo, token):
        """HEAD config.json：回傳 HTTP 狀態碼（連不上回傳 None, 說明）。"""
        req = urllib.request.Request("https://huggingface.co/%s/resolve/main/config.json" % repo, method="HEAD")
        req.add_header("Authorization", "Bearer " + token)
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, ""
        except urllib.error.HTTPError as e:
            return e.code, ""
        except Exception as e:   # noqa: BLE001
            return None, first_line(getattr(e, "reason", None) or e, 80)

    def stop_keys(self):
        p1 = platform_info._proc1_env()
        keys = [os.environ.get("RUNPOD_API_KEY"), p1.get("RUNPOD_API_KEY")]
        return [k for k in keys if k]


class FakeCtx(Ctx):
    """假的：所有指令的輸出、系統資訊都來自 fixture（dict）。fixture 沒有的指令輸出 → 用目前的 Python 真的跑功能檢查
    （pymeshlab、修補套件這些不用顯卡的，測試機上真的跑得起來）。"""

    fake = True

    def __init__(self, fixture, ws=None, level="quick"):
        Ctx.__init__(self, ws=ws, level=level)
        self.fx = fixture
        self.sys_py = sys.executable

    @property
    def py_a(self):
        return sys.executable if os.path.exists(os.path.join(self.venv, ".installed-v1")) else None

    @property
    def py_b(self):
        return sys.executable if os.path.exists(os.path.join(self.venv2, ".installed-v1")) else None

    def env(self):
        return dict(self.fx.get("env", {}))

    def run(self, argv, timeout=60, key=None, env=None):
        runs = self.fx.get("run", {})
        for k in (key, argv[0], os.path.basename(argv[0])):
            if k and k in runs:
                rc, out = runs[k]
                return int(rc), out
        if key and (key.startswith("probe:") or key.startswith("selftest:")):
            return Ctx.run(self, argv, timeout=timeout, env=env)
        if key == "git":
            heads = self.fx.get("git", {})
            name = os.path.basename(argv[2].rstrip("/"))
            return (0, heads[name] + "\n") if name in heads else (128, "not a git repository")
        return 127, "（假）沒有 %s" % argv[0]

    def which(self, name):
        return self.fx.get("which", {}).get(name)

    def platform(self):
        return platform_info.detect(env=self.env(), proc1="/nonexistent", rp_file="/nonexistent")

    def os_name(self):
        return self.fx.get("os", "Ubuntu 22.04.5 LTS")

    def user(self):
        return self.fx.get("user", "root"), bool(self.fx.get("root", True))

    def disk_free_gb(self, path):
        return float(self.fx["disk_gb"])

    def ram_gb(self):
        return float(self.fx["ram_gb"])

    def python_info(self):
        d = {"version": [3, 12, 3], "venv": True, "python_h": True, "include": "/usr/include/python3.12"}
        d.update(self.fx.get("python", {}))
        return d

    def reachable(self, host):
        ok = self.fx.get("net", {}).get(host, True)
        return bool(ok), "可以連" if ok else "（假）連不上"

    def hf_status(self, repo, token):
        return self.fx.get("hf_status", 200), ""

    def stop_keys(self):
        return [k for k in (self.env().get("RUNPOD_API_KEY"),) if k]


# ───────────────────────── E：環境 ─────────────────────────

def _torch(ctx):
    """系統的 torch（快取；E07、E09、E11、E15、I02 共用）。"""
    if "torch" not in ctx.cache:
        rc, out = ctx.run([ctx.sys_py, "-c", PROBES["torch"]], timeout=60, key="torch")
        info = None
        for line in reversed(out.strip().splitlines()):
            try:
                info = json.loads(line)
                break
            except ValueError:
                continue
        if info is None:
            info = {"error": first_line(out) or "代碼 %d" % rc}
        ctx.cache["torch"] = info
    return ctx.cache["torch"]


def _gpus(ctx):
    if "gpus" not in ctx.cache:
        rc, out = ctx.run(["nvidia-smi", "--query-gpu=index,name,memory.total,compute_cap,driver_version",
                           "--format=csv,noheader,nounits"], timeout=20, key="nvidia-smi")
        gpus = []
        if rc == 0:
            for line in out.strip().splitlines():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) >= 5 and parts[0].isdigit():
                    try:
                        mem = float(parts[2])
                    except ValueError:
                        mem = 0.0
                    gpus.append({"index": int(parts[0]), "name": parts[1].replace("NVIDIA GeForce ", "").replace("NVIDIA ", ""),
                                 "mem_gb": mem / 1024.0, "cap": parts[3], "driver": parts[4]})
        ctx.cache["gpus"] = (gpus, rc, out)
    return ctx.cache["gpus"]


def _cap_tuple(cap):
    try:
        a, b = cap.split(".")[:2]
        return int(a), int(b)
    except (ValueError, AttributeError):
        return None


def gpu_usable(cap, arch_list):
    """這張卡（compute capability）能不能用現在的 torch。CUDA 的相容規則：
    sm_XY 的機器碼可以跑在同一代（X 一樣）、Y 一樣或更新的卡上（torch 2.6 cu126 只有 sm_86，4090 的 8.9 照樣能用）；
    compute_XY（PTX）可以跑在 X.Y 以上的任何卡。不知道 torch 的清單時：torch 2.6 只到 9.x（12 以上 = RTX 50 系列不行）。"""
    t = _cap_tuple(cap)
    if t is None:
        return False
    if arch_list:
        for a in arch_list:
            m = re.match(r"(sm|compute)_(\d+)(\d)$", a)
            if not m:
                continue
            have = (int(m.group(2)), int(m.group(3)))
            if m.group(1) == "sm" and have[0] == t[0] and have[1] <= t[1]:
                return True
            if m.group(1) == "compute" and have <= t:
                return True
        return False
    return t[0] < 12


def check_E01(ctx):
    info = ctx.platform()
    if info["kind"] == "runpod":
        return Row("E01", "ok", "平台：RunPod（Pod %s）" % (info.get("pod_id") or "?"))
    return Row("E01", "ok", "平台：一般 Linux 主機（%s）" % info["why"])


def check_E02(ctx):
    user, root = ctx.user()
    txt = "系統：%s；使用者 %s%s" % (ctx.os_name(), user, "（root）" if root else "")
    if ctx.platform()["kind"] == "runpod" and not root:
        return Row("E02", "warn", txt, "RunPod 上應該是 root；用 root@ 的 SSH 指令連進來")
    return Row("E02", "ok", txt)


def check_E03(ctx):
    root = ctx.ws
    if not os.path.isdir(root):
        return Row("E03", "fail", "安裝位置 %s 不存在" % root, "硬碟沒掛上？RunPod 要有 Volume（建議 120GB）")
    if not os.access(root, os.W_OK):
        return Row("E03", "fail", "安裝位置 %s 不能寫入" % root, "換一個可以寫的位置（IMG3D_WS）")
    rc, out = ctx.run(["findmnt", "-n", "-o", "TARGET,SOURCE,FSTYPE", "-T", root], timeout=10, key="findmnt")
    mnt = " ".join(out.split()) if rc == 0 and out.strip() else "（findmnt 看不到）"
    return Row("E03", "ok", "安裝位置 %s 可以寫入；掛載：%s" % (root, mnt))


def check_E04(ctx):
    gb = ctx.disk_free_gb(ctx.ws if os.path.isdir(ctx.ws) else "/")
    txt = "安裝位置剩 %.0f GB" % gb
    if ctx.level == "pre":
        if gb < 60:
            return Row("E04", "fail", txt, "全部裝好約要 80GB：到 RunPod 把 Volume 加大到 120GB")
        if gb < 100:
            return Row("E04", "warn", txt, "可能不夠裝全部（建議 120GB 的 Volume）；選裝的部分會自己跳過")
    return Row("E04", "ok", txt)


def check_E05(ctx):
    gb = ctx.ram_gb()
    txt = "系統記憶體 %.0f GB（這個容器能用的上限）" % gb
    if gb < 24:
        return Row("E05", "fail", txt, "太少：TRELLIS.2、文字轉圖片會被系統砍掉；換記憶體 48GB 以上的機器")
    if gb < 48:
        return Row("E05", "warn", txt, "有點少：換模型時會把暫時不用的從記憶體放掉、再用要重新載入（每次多等約 1 分鐘）；"
                                       "TRELLIS.2 可能不夠")
    return Row("E05", "ok", txt)


def check_E06(ctx):
    gpus, rc, out = _gpus(ctx)
    if rc == 127:
        return Row("E06", "fail", "找不到 nvidia-smi：這台沒有 NVIDIA 顯卡（或驅動沒裝）", "換有顯卡的 Pod／機器",
                   detail=out)
    if not gpus:
        return Row("E06", "fail", "nvidia-smi 看不到顯卡（%s）" % first_line(out, 80), "Pod 重開一次；還是不行就換一台",
                   detail=out)
    return [Row("E06", "ok", "顯卡 %d：%s，%.0f GB，compute capability %s，驅動 %s"
                % (g["index"], g["name"], g["mem_gb"], g["cap"], g["driver"])) for g in gpus]


def check_E07(ctx):
    gpus = _gpus(ctx)[0]
    if not gpus:
        return Row("E07", "fail", "沒有顯卡可以檢查", "先解決 E06")
    arch = _torch(ctx).get("arch") or []
    rows, good = [], 0
    for g in gpus:
        if gpu_usable(g["cap"], arch):
            good += 1
            rows.append(Row("E07", "ok", "顯卡 %d（%s）這套 torch 能用" % (g["index"], g["name"])))
        else:
            rows.append(Row("E07", "warn", "顯卡 %d（%s，%s）這套 torch（2.6）不能用" % (g["index"], g["name"], g["cap"]),
                            "RTX 50 系列要更新的 torch；這張先不用（見 docs/spec-round4.md §9）"))
    if not good:
        for r in rows:
            r.status = "fail"
            r.hint = "換 4090／A5000／L4／3090 之類的顯卡（RTX 50 系列這套環境不支援）"
    return rows


def check_E08(ctx):
    gpus = _gpus(ctx)[0]
    arch = _torch(ctx).get("arch") or []
    rows = []
    for g in gpus:
        if not gpu_usable(g["cap"], arch):
            continue
        short = [k for k, need in VRAM_NEED_GB.items() if g["mem_gb"] < need * 0.95]
        measured = [k for k, need in VRAM_MEASURED_GB.items() if g["mem_gb"] < need * 0.95]
        if not short and not measured:
            rows.append(Row("E08", "ok", "顯卡 %d：%.0f GB，五個模型和二次精修都夠" % (g["index"], g["mem_gb"])))
        else:
            what = "、".join(["%s 官方要求 %d GB" % (MODEL_ZH[k], VRAM_NEED_GB[k]) for k in short] +
                            ["%s 實測用到 %d GB" % (MODEL_ZH[k], VRAM_MEASURED_GB[k]) for k in measured])
            hints = []
            if "trellis2" in short:
                hints.append("TRELLIS.2 可能要用 512")
            if measured:
                hints.append("二次精修會自動用省記憶體的設定（還沒實測過）")
            if [k for k in short if k != "trellis2"]:
                hints.append("這些模型可能會記憶體不足")
            rows.append(Row("E08", "warn", "顯卡 %d：%.0f GB：%s" % (g["index"], g["mem_gb"], what), "；".join(hints)))
    return rows or Row("E08", "skip", "沒有能用的顯卡，略過")


def _nvcc_path(ctx):
    p = ctx.which("nvcc")
    if p:
        return p
    if ctx.fake:
        return None
    for d in [os.environ.get("CUDA_HOME", "")] + ["/usr/local/cuda"] + sorted(glob.glob("/usr/local/cuda-12.*")):
        if d and os.access(os.path.join(d, "bin", "nvcc"), os.X_OK):
            return os.path.join(d, "bin", "nvcc")
    return None


def check_E09(ctx):
    p = _nvcc_path(ctx)
    if not p:
        return Row("E09", "fail", "找不到 nvcc（CUDA 編譯工具）：PATH 和 /usr/local/cuda 都沒有",
                   "把這一行貼回來（範本要選 RunPod PyTorch 2.6，含編譯工具）")
    rc, out = ctx.run([p, "--version"], timeout=20, key="nvcc")
    m = re.search(r"release (\d+)\.(\d+)", out)
    if rc != 0 or not m:
        return Row("E09", "fail", "nvcc 跑不起來（%s）" % first_line(out, 80), "把這一行貼回來", detail=out)
    ver = "%s.%s" % m.groups()
    tcuda = str(_torch(ctx).get("cuda") or "")
    txt = "nvcc %s（%s）" % (ver, p)
    if tcuda and tcuda.split(".")[0] != m.group(1):
        return Row("E09", "warn", txt + "；torch 是 CUDA %s" % tcuda, "主版本不一樣，編譯擴充可能失敗；把這一行貼回來")
    return Row("E09", "ok", txt + ("；torch 是 CUDA %s" % tcuda if tcuda else ""))


def check_E10(ctx):
    pi = ctx.python_info()
    v = tuple(pi["version"])
    txt = "python3 %s；venv %s；Python.h %s" % (".".join(map(str, v)), "有" if pi["venv"] else "沒有",
                                              "有" if pi["python_h"] else "沒有")
    if not pi["venv"]:
        return Row("E10", "fail", txt, "要裝 python3-venv（apt-get install python3.12-venv）")
    if not (3, 10) <= v[:2] <= (3, 12):
        return Row("E10", "warn", txt, "上游只測過 Python 3.10–3.12")
    if not pi["python_h"]:
        return Row("E10", "warn", txt, "沒有 Python 開發標頭，編譯擴充會失敗（apt-get install python3.12-dev）")
    return Row("E10", "ok", txt)


def check_E11(ctx):
    t = _torch(ctx)
    generic = ctx.platform()["kind"] != "runpod"
    if "error" in t:
        if generic:
            return Row("E11", "skip", "這台要自己裝 torch（還沒支援）")
        return Row("E11", "fail", "系統的 torch 載入失敗：%s" % first_line(t["error"], 120),
                   "範本要選 RunPod PyTorch 2.6（兩套 venv 都靠它）")
    txt = "系統 torch %s（CUDA %s），顯卡%s" % (t.get("version"), t.get("cuda"), "能用" if t.get("available") else "不能用")
    if generic:
        return Row("E11", "ok", txt)
    if not str(t.get("version", "")).startswith("2.6."):
        return Row("E11", "fail", txt, "要 torch 2.6.x：範本選 runpod/pytorch:1.6.0-cu1281-torch260-ubuntu2204")
    if not t.get("available"):
        return Row("E11", "fail", txt, "torch 看不到顯卡：Pod 重開一次；還是不行就換一台")
    return Row("E11", "ok", txt)


def check_E12(ctx):
    missing = [n for n in ("gcc", "g++", "git", "curl") if not ctx.which(n)]
    if missing:
        return Row("E12", "fail", "缺少 %s" % "、".join(missing), "apt-get install -y build-essential git curl")
    return Row("E12", "ok", "gcc、g++、git、curl 都有")


def check_E13(ctx):
    bad = []
    for h in REACH_HOSTS:
        ok, why = ctx.reachable(h)
        if not ok:
            bad.append("%s（%s）" % (h, why))
    if bad:
        return Row("E13", "warn", "連不上：%s" % "、".join(bad), "下載會失敗；等一下再試，或換一台 Pod")
    return Row("E13", "ok", "%s 都連得上" % "、".join(REACH_HOSTS))


def _hf_token(ctx):
    f = os.path.join(ctx.app, "hf_token.txt")
    try:
        with open(f, encoding="utf-8") as fh:
            t = fh.read().strip()
            if t:
                return t
    except OSError:
        pass
    return ctx.env().get("HF_TOKEN", "")


def _dinov3_name(ctx):
    try:
        with open(os.path.join(ctx.weights, "TRELLIS.2-4B", "dinov3_name.txt"), encoding="utf-8") as fh:
            return fh.read().strip() or DINOV3_DEFAULT
    except OSError:
        return DINOV3_DEFAULT


def check_E14(ctx):
    tok = _hf_token(ctx)
    if not tok:
        return Row("E14", "warn", "Hugging Face 權杖：沒有", "TRELLIS.2 會跳過；要用的話 start.ps1 -HfToken hf_xxx")
    name = _dinov3_name(ctx)
    code, why = ctx.hf_status(name, tok)
    if code is None:
        return Row("E14", "warn", "Hugging Face 權杖：有，但連不上 huggingface.co（%s）" % why, "等一下再跑一次")
    if code < 400:
        return Row("E14", "ok", "Hugging Face 權杖：有，DINOv3（%s）可以下載" % name)
    if code in (401, 403):
        return Row("E14", "warn", "Hugging Face 權杖：有，但還沒有 DINOv3 的使用權（HTTP %d）" % code,
                   "TRELLIS.2 會跳過；到模型頁同意授權後重跑 start.ps1")
    return Row("E14", "warn", "Hugging Face 權杖：有，DINOv3 查詢回 HTTP %d" % code, "把這一行貼回來")


def check_E15(ctx):
    f = os.path.join(ctx.app, "env-fingerprint.txt")
    if not os.path.exists(f):
        return Row("E15", "skip", "還沒安裝（沒有 env-fingerprint.txt）")
    with open(f, encoding="utf-8") as fh:
        want = fh.read().replace("\r", "").strip()
    t = _torch(ctx)
    have = "python %s\ntorch %s" % (t.get("python", "none"), t.get("version", "none"))
    if want != have:
        return Row("E15", "fail", "映像跟安裝時不一樣（安裝時：%s；現在：%s）" % (want.replace("\n", " "), have.replace("\n", " ")),
                   "用 img-to-3d 範本（同一個映像）重開")
    return Row("E15", "ok", "映像跟安裝時一樣（%s）" % have.replace("\n", "、"))


def check_E16(ctx):
    rc, out = ctx.run(["ldconfig", "-p"], timeout=20, key="ldconfig")
    if "libOpenGL.so.0" in out:
        return Row("E16", "ok", "libOpenGL.so.0 有（pymeshlab 簡化要用）")
    return Row("E16", "warn", "沒有 libOpenGL.so.0", "面數簡化會失敗：apt-get install -y libopengl0（setup.sh 會自己裝）")


def check_E17(ctx):
    have = os.path.exists(os.path.join(ctx.app, "telegram.json")) or bool(ctx.env().get("IMG3D_TG_TOKEN"))
    return Row("E17", "ok", "Telegram：%s（這裡不會傳訊息）" % ("有設定" if have else "沒設定"))


def check_E18(ctx):
    info = ctx.platform()
    if info["kind"] != "runpod":
        if ctx.env().get("IMG3D_STOP_CMD"):
            return Row("E18", "ok", "閒置自動停機：用 IMG3D_STOP_CMD")
        return Row("E18", "skip", "一般主機：不自動停機（要的話設 IMG3D_STOP_CMD）")
    keys = ctx.stop_keys()
    if os.path.exists(os.path.join(ctx.app, "runpod_key.txt")):
        keys = keys + ["file"]
    rpc = ctx.which("runpodctl")
    parts = ["Pod 編號 %s" % ("有" if info.get("pod_id") else "沒有"), "runpodctl %s" % ("有" if rpc else "沒有"),
             "金鑰 %d 把" % len(keys)]
    txt = "閒置自動停機的條件：" + "、".join(parts) + "（沒有真的呼叫 API）"
    if not info.get("pod_id") or (not keys and not rpc):
        return Row("E18", "warn", txt, "網頁會顯示「不能自動停機」：用完記得自己 Stop；或 start.ps1 -RunpodKey")
    return Row("E18", "ok", txt)


E_CHECKS = [check_E01, check_E02, check_E03, check_E04, check_E05, check_E06, check_E07, check_E08, check_E09,
            check_E10, check_E11, check_E12, check_E13, check_E14, check_E15, check_E16, check_E17, check_E18]
PRE_CODES = ["E%02d" % i for i in range(1, 15)]


# ───────────────────────── I：安裝 ─────────────────────────

STAMPS = [   # (名稱, 相對於哪個位置, 檔案)
    ("主環境", "venv", ".installed-v1"), ("多張圖片套件", "venv", ".installed-hy"),
    ("Hunyuan3D-2.1 套件", "venv", ".installed-hy21"), ("修補套件", "venv", ".installed-printprep"),
    ("libigl", "venv", ".installed-igl"), ("第二套環境", "venv2", ".installed-v1"),
    ("TRELLIS.2 擴充", "venv2", ".installed-trellis"), ("TripoSG 權重", "weights", ".done"),
    ("Hunyuan3D-2mv 權重", "weights", ".done-hy"), ("Hunyuan3D-2.1 權重", "weights", ".done-hy21"),
    ("BiRefNet", "weights", ".done-birefnet"), ("Real-ESRGAN", "weights", ".done-esrgan"),
    ("Z-Image-Turbo 權重", "weights", ".done-t2i"), ("TRELLIS.2 權重", "weights", ".done-trellis2"),
    ("二次精修套件", "venv2", ".installed-refine"), ("二次精修權重", "weights", ".done-ultrashape"),
]


def _stamp(ctx, where, name):
    base = {"venv": ctx.venv, "venv2": ctx.venv2, "weights": ctx.weights}[where]
    return os.path.exists(os.path.join(base, name))


def installed(ctx):
    return _stamp(ctx, "venv", ".installed-v1")


def _not_installed(code):
    return Row(code, "skip", "還沒安裝（略過）")


def check_I01(ctx):
    have = [n for n, w, f in STAMPS if _stamp(ctx, w, f)]
    miss = [n for n, w, f in STAMPS if not _stamp(ctx, w, f)]
    detail = ""
    f = os.path.join(ctx.app, "setup-result.txt")
    if os.path.exists(f):
        with open(f, encoding="utf-8", errors="replace") as fh:
            detail = fh.read()
    txt = ("完成標記：有 %s" % "、".join(have)) if have else "完成標記：一個都沒有"
    if miss:
        txt += "；沒有 %s" % "、".join(miss)
    if not installed(ctx):
        return Row("I01", "fail", txt, "還沒安裝：在電腦跑 start.ps1", detail=detail)
    return Row("I01", "ok", txt, detail=detail)


def _json_out(out):
    for line in reversed(out.strip().splitlines()):
        try:
            return json.loads(line)
        except ValueError:
            continue
    return None


def check_I02(ctx):
    if not installed(ctx) or not ctx.py_a:
        return _not_installed("I02")
    rc, out = ctx.probe("imports_a", ctx.py_a)
    d = _json_out(out)
    if d is None:
        return Row("I02", "fail", "主環境的 Python 跑不起來（%s）" % first_line(out, 100), "把這一行貼回來", detail=out)
    want = {"diffusers": "0.33.1", "transformers": "4.51.3", "gradio": "5.50.0"}
    sys_t = _torch(ctx).get("version")
    if sys_t:
        want["torch"] = sys_t
    need = ["torch", "numpy", "diffusers", "transformers", "gradio", "trimesh", "scipy", "skimage", "cv2", "pymeshlab"]
    if _stamp(ctx, "venv", ".installed-hy21"):
        need.append("timm")
    bad = []
    for m in need:
        v = d.get(m, "ERR 沒有")
        if v.startswith("ERR"):
            bad.append("%s（%s）" % (m, v[4:60]))
        elif m in want and v != want[m]:
            bad.append("%s 是 %s，要 %s" % (m, v, want[m]))
        elif m == "numpy" and not v.startswith("1."):
            bad.append("numpy 是 %s，要 1.x" % v)
    txt = "主環境：" + "、".join("%s %s" % (m, d.get(m)) for m in need if not str(d.get(m, "ERR")).startswith("ERR"))
    if bad:
        return Row("I02", "fail", "主環境有問題：%s" % "；".join(bad), "重跑 start.ps1；還是不行把這一行貼回來", detail=out)
    return Row("I02", "ok", txt)


def _probe_row(ctx, code, name, py, what, hint, fail_status="fail"):
    rc, out = ctx.probe(name, py)
    oks = [l for l in out.strip().splitlines() if l.startswith("OK")]
    if rc == 0 and oks:
        return Row(code, "ok", oks[-1][3:].strip(), detail=out if len(out) < 2000 else "")
    err = [l for l in out.strip().splitlines() if l.strip()]
    return Row(code, fail_status, "%s：%s" % (what, (err[-1] if err else "代碼 %d" % rc)[:160]), hint, detail=out)


def check_I03(ctx):
    if not installed(ctx) or not ctx.py_a:
        return _not_installed("I03")
    return _probe_row(ctx, "I03", "diso", ctx.py_a, "diso 在顯卡上算不出網格（TripoSG 會失敗）",
                      "重跑 start.ps1（會重新編譯 diso）；還是不行把這一行貼回來")


def check_I04(ctx):
    if not installed(ctx) or not ctx.py_a:
        return _not_installed("I04")
    return _probe_row(ctx, "I04", "pymeshlab", ctx.py_a, "pymeshlab 簡化失敗",
                      "通常是少了 libOpenGL.so.0（見 E16）；面數上限會沒有作用")


def check_I05(ctx):
    if not installed(ctx) or not ctx.py_a:
        return _not_installed("I05")
    rows = []
    for name, stamp, what in (("printprep", ".installed-printprep", "修補套件"), ("igl", ".installed-igl", "libigl")):
        if not _stamp(ctx, "venv", stamp):
            rows.append(Row("I05", "skip", "%s 沒裝（略過；修補少幾步）" % what))
            continue
        rows.append(_probe_row(ctx, "I05", name, ctx.py_a, "%s 裝了但不能用" % what,
                               "修補會少幾步，其他照常；把這一行貼回來", fail_status="warn"))
    return rows


def check_I06(ctx):
    pins = upstream_contract.pins_from_setup(os.path.join(ctx.app, "setup.sh"))
    if not pins:
        pins = upstream_contract.pins_from_setup(os.path.join(HERE, "setup.sh"))
    roots = upstream_contract.roots_under(ctx.ws)
    if not roots:
        return Row("I06", "skip", "還沒有任何上游原始碼（略過）")
    wrong, ok = [], []
    for k, path in sorted(roots.items()):
        head = ctx.git_head(path)
        want = pins.get(k)
        if want and head != want:
            wrong.append("%s 是 %s，要 %s" % (os.path.basename(path), (head or "讀不到")[:10], want[:10]))
        else:
            ok.append(os.path.basename(path))
    rows = []
    if wrong:
        rows.append(Row("I06", "fail", "上游版本不對：%s" % "；".join(wrong), "重跑 start.ps1（會 checkout 固定版本）"))
    else:
        rows.append(Row("I06", "ok", "上游版本都對：%s" % "、".join(ok)))
    res = upstream_contract.check(roots)
    bad = [r for r in res if not r[1]]
    detail = "\n".join("%s %s：%s" % ("✔" if r[1] else "✘", r[0], r[2]) for r in res)
    if bad:
        rows.append(Row("I06", "fail", "上游合約不合 %d 項：%s" % (len(bad), "；".join("%s（%s）" % (b[0], b[2]) for b in bad[:3])),
                        "上游的參數改了：把這一行貼回來", detail=detail))
    else:
        rows.append(Row("I06", "ok", "上游合約 %d 項都對（我們呼叫的參數名稱、順序）" % len(res), detail=detail))
    return rows


def _du(path):
    total = 0
    for dp, _dn, fns in os.walk(path):
        for f in fns:
            try:
                total += os.path.getsize(os.path.join(dp, f))
            except OSError:
                pass
    return total


def _gb(n):
    return "%.1f GB" % (n / 2**30) if n >= 2**30 else "%.0f MB" % (n / 2**20)


def _hf_cached(ctx, repo):
    d = os.path.join(ctx.hf_home, "hub", "models--" + repo.replace("/", "--"))
    return d if os.path.isdir(d) else None


def _sha_from_setup(ctx):
    out = {}
    for p in (os.path.join(ctx.app, "setup.sh"), os.path.join(HERE, "setup.sh")):
        try:
            with open(p, encoding="utf-8") as fh:
                for line in fh:
                    m = re.match(r"^ESRGAN_(X\d)_SHA=([0-9a-f]{64})", line)
                    if m:
                        out[m.group(1).lower()] = m.group(2)
        except OSError:
            continue
        if out:
            break
    return out


def _index_components(folder):
    try:
        with open(os.path.join(folder, "model_index.json"), encoding="utf-8") as fh:
            idx = json.load(fh)
    except (OSError, ValueError):
        return None
    return sorted(k for k, v in idx.items() if isinstance(v, list) and not k.startswith("_"))


def _weights_one(ctx, key):
    """回傳 (狀態, 說明)。"""
    W = ctx.weights
    if key == "TripoSG":
        d = os.path.join(W, "TripoSG")
        comps = _index_components(d)
        if comps is None:
            return "fail", "沒有 model_index.json"
        miss = [c for c in comps if not os.path.isdir(os.path.join(d, c))]
        rmbg = os.path.join(W, "RMBG-1.4")
        size = _du(d)
        if miss:
            return "fail", "少了 %s" % "、".join(miss)
        if not os.path.isdir(rmbg) or _du(rmbg) < 50 * 2**20:
            return "fail", "%s；RMBG-1.4 不見了或太小" % _gb(size)
        return ("ok" if size > 1 * 2**30 else "fail"), "%s（%s）；RMBG-1.4 %s" % (_gb(size), "、".join(comps), _gb(_du(rmbg)))
    if key in ("Hunyuan3D-2mv", "Hunyuan3D-2.1"):
        sub = {"Hunyuan3D-2mv": ("hunyuan3d-dit-v2-mv", "model.fp16.safetensors"),
               "Hunyuan3D-2.1": ("hunyuan3d-dit-v2-1", "model.fp16.ckpt")}[key]
        d = os.path.join(W, "hy3dgen", "tencent", key, sub[0])
        need = ["config.yaml", sub[1]]
        miss = [n for n in need if not os.path.exists(os.path.join(d, n))]
        if miss:
            return "fail", "%s 裡少了 %s" % (d, "、".join(miss))
        size = os.path.getsize(os.path.join(d, sub[1]))
        return ("ok" if size > 500 * 2**20 else "fail"), "%s %s" % (sub[1], _gb(size))
    if key == "BiRefNet":
        d = os.path.join(W, "BiRefNet")
        st = glob.glob(os.path.join(d, "*.safetensors"))
        rev = os.path.join(d, "REVISION.txt")
        if not st:
            return "fail", "沒有 .safetensors"
        r = open(rev, encoding="utf-8").read().strip()[:12] if os.path.exists(rev) else "?"
        return "ok", "%s，版本 %s" % (_gb(sum(os.path.getsize(x) for x in st)), r)
    if key == "Real-ESRGAN":
        shas = _sha_from_setup(ctx)
        out = []
        for fx in ("x4", "x2"):
            p = os.path.join(W, "Real-ESRGAN", "RealESRGAN_%splus.pth" % fx)
            if not os.path.exists(p):
                return "fail", "沒有 %s" % os.path.basename(p)
            h = hashlib.sha256()
            with open(p, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            if shas.get(fx) and h.hexdigest() != shas[fx]:
                return "fail", "%s 的 SHA-256 不對" % os.path.basename(p)
            out.append("%s %s" % (fx, _gb(os.path.getsize(p))))
        return "ok", "、".join(out) + "（SHA-256 對）"
    if key == "Z-Image-Turbo":
        d = os.path.join(W, "Z-Image-Turbo")
        comps = _index_components(d)
        if comps is None:
            return "fail", "沒有 model_index.json"
        miss = [c for c in comps if not os.path.isdir(os.path.join(d, c))]
        size = _du(d)
        if miss:
            return "fail", "少了 %s" % "、".join(miss)
        return ("ok" if size > 5 * 2**30 else "fail"), "%s（%s）" % (_gb(size), "、".join(comps))
    if key == "TRELLIS.2":
        d = os.path.join(W, "TRELLIS.2-4B")
        try:
            with open(os.path.join(d, "pipeline.json"), encoding="utf-8") as fh:
                models = json.load(fh)["args"]["models"]
        except (OSError, ValueError, KeyError) as e:
            return "fail", "pipeline.json 讀不到（%s）" % first_line(e, 60)
        need = ["sparse_structure_flow_model", "sparse_structure_decoder", "shape_slat_flow_model_512",
                "shape_slat_flow_model_1024", "shape_slat_decoder"]
        miss, other = [], []
        for k in need:
            v = models.get(k, "")
            if os.path.exists(os.path.join(d, v + ".json")) and os.path.exists(os.path.join(d, v + ".safetensors")):
                continue
            parts = v.split("/")
            if len(parts) >= 3 and _hf_cached(ctx, "/".join(parts[:2])):
                other.append(k)
                continue
            miss.append(k)
        dino = _dinov3_name(ctx)
        if miss:
            return "fail", "少了 %s" % "、".join(miss)
        if not _hf_cached(ctx, dino):
            return "fail", "HF 快取裡沒有 %s" % dino
        txt = "%s；DINOv3 在 HF 快取" % _gb(_du(d))
        if other:
            txt += "；%s 在別的 repo（HF 快取）" % "、".join(other)
        return "ok", txt
    if key == "UltraShape":
        p = os.path.join(W, "UltraShape", "ultrashape_v1.pt")
        if not os.path.exists(p):
            return "fail", "沒有 ultrashape_v1.pt"
        n = os.path.getsize(p)
        want = _ckpt_bytes(ctx)
        if want and n != want:
            return "fail", "ultrashape_v1.pt %s（%d bytes，應該是 %d：沒下載完）" % (_gb(n), n, want)
        txt = "ultrashape_v1.pt %s%s" % (_gb(n), "（大小對）" if want else "")
        if not _hf_cached(ctx, "facebook/dinov2-large"):
            return "warn", txt + "；HF 快取裡沒有 facebook/dinov2-large（第一次精修會先下載約 1.2 GB）"
        return "ok", txt + "；DINOv2 在 HF 快取"
    return "skip", "?"


def _ckpt_bytes(ctx):
    for p in (os.path.join(ctx.app, "setup.sh"), os.path.join(HERE, "setup.sh")):
        try:
            with open(p, encoding="utf-8") as fh:
                for line in fh:
                    m = re.match(r"^ULTRASHAPE_CKPT_BYTES=(\d+)", line)
                    if m:
                        return int(m.group(1))
        except OSError:
            continue
    return None


def check_I07(ctx):
    table = [("TripoSG", ".done"), ("Hunyuan3D-2mv", ".done-hy"), ("Hunyuan3D-2.1", ".done-hy21"),
             ("BiRefNet", ".done-birefnet"), ("Real-ESRGAN", ".done-esrgan"), ("Z-Image-Turbo", ".done-t2i"),
             ("TRELLIS.2", ".done-trellis2"), ("UltraShape", ".done-ultrashape")]
    rows = []
    for key, stamp in table:
        if not _stamp(ctx, "weights", stamp):
            continue
        st, txt = _weights_one(ctx, key)
        hint = "重新下載：刪掉 %s/%s 再跑 start.ps1" % (ctx.weights, stamp) if st == "fail" else ""
        rows.append(Row("I07", st, "權重 %s：%s" % (key, txt), hint))
    return rows or Row("I07", "skip", "還沒有下載任何權重（略過）")


def check_I08(ctx):
    if not _stamp(ctx, "venv2", ".installed-v1") or not ctx.py_b:
        return Row("I08", "skip", "第二套環境：沒安裝（略過）")
    rc, out = ctx.probe("imports_b", ctx.py_b)
    d = _json_out(out)
    if d is None:
        return Row("I08", "fail", "第二套環境的 Python 跑不起來（%s）" % first_line(out, 100), "把這一行貼回來", detail=out)
    bad = []
    if d.get("transformers") != "4.57.6":
        bad.append("transformers %s（要 4.57.6）" % d.get("transformers"))
    if d.get("diffusers") != "0.36.0":
        bad.append("diffusers %s（要 0.36.0）" % d.get("diffusers"))
    for k in ("DINOv3ViTModel", "ZImagePipeline"):
        if d.get(k) != "ok":
            bad.append("%s（%s）" % (k, str(d.get(k))[:60]))
    if not str(d.get("numpy", "")).startswith("1."):
        bad.append("numpy %s（要 1.x）" % d.get("numpy"))
    txt = "第二套環境：transformers %s、diffusers %s、numpy %s；注意力後端 %s" % (
        d.get("transformers"), d.get("diffusers"), d.get("numpy"), d.get("attn_backend") or "（還沒裝）")
    if bad:
        return Row("I08", "fail", "第二套環境有問題：%s" % "；".join(bad), "文字轉 3D／TRELLIS.2 會失敗；把這一行貼回來",
                   detail=out)
    return Row("I08", "ok", txt)


def _trellis_ok(ctx):
    return _stamp(ctx, "venv2", ".installed-trellis") and ctx.py_b


def check_I09(ctx):
    if not _trellis_ok(ctx):
        return Row("I09", "skip", "TRELLIS.2 沒裝（略過）")
    return _probe_row(ctx, "I09", "attn", ctx.py_b, "注意力後端在顯卡上不能算（TRELLIS.2 會失敗）", "把這一行貼回來")


def check_I10(ctx):
    if not _trellis_ok(ctx):
        return Row("I10", "skip", "TRELLIS.2 沒裝（略過）")
    row = _probe_row(ctx, "I10", "cumesh", ctx.py_b, "CuMesh 在顯卡上失敗（TRELLIS.2 會失敗）", "把這一行貼回來")
    if row.status == "ok":
        m = re.search(r"COMPONENTS (\d+)", row.detail or "")
        n = int(m.group(1)) if m else None
        if n != 2:
            row.status = "warn"
            row.hint = "預期 2 塊（外殼＋內層殼）；不是的話「刪掉內層殼」可能不會作用，把這一行貼回來"
    return row


def check_I11(ctx):
    if not _trellis_ok(ctx):
        return Row("I11", "skip", "TRELLIS.2 沒裝（略過）")
    return _probe_row(ctx, "I11", "trellis_ext", ctx.py_b, "TRELLIS.2 的擴充 import 失敗", "重跑 start.ps1；把這一行貼回來")


def check_I12(ctx):
    gpus = _gpus(ctx)[0]
    caps = sorted({g["cap"] for g in gpus})
    if not installed(ctx):
        return _not_installed("I12")
    rows = []
    for name, f in (("主環境（diso）", os.path.join(ctx.venv, ".build-arch")),
                    ("第二套環境（TRELLIS.2 擴充）", os.path.join(ctx.venv2, ".build-arch")),
                    ("第二套環境（二次精修的 cubvh）", os.path.join(ctx.venv2, ".build-arch-refine"))):
        if not os.path.exists(f):
            continue
        with open(f, encoding="utf-8") as fh:
            have = [x.strip() for x in fh.read().replace("\n", ";").split(";") if x.strip()]
        miss = [c for c in caps if c not in have]
        txt = "%s 編譯給 %s" % (name, ";".join(have))
        if miss:
            rows.append(Row("I12", "warn", txt + "，這台是 %s" % "、".join(miss), "重跑 start.ps1 會重新編譯給這張卡"))
        else:
            rows.append(Row("I12", "ok", txt))
    return rows or Row("I12", "skip", "沒有 .build-arch（舊的安裝）")


def _yaml_targets(path):
    """不用 PyYAML：config.yaml 裡的 target: 和 version:（這兩個檔案是很單純的巢狀 key: value）。"""
    with open(path, encoding="utf-8") as fh:
        txt = fh.read()
    targets = re.findall(r"^\s*target:\s*([\w\.]+)\s*$", txt, re.M)
    versions = re.findall(r"^\s*version:\s*['\"]?([\w\./\-]+)", txt, re.M)
    return targets, versions, txt


def _resolve_target(target, roots):
    """a.b.C → 在 roots 裡找 a/b.py 或 a/b/__init__.py，而且 C 出現在那個模組（或套件裡）。不 import。"""
    mod, _sep, cls = target.rpartition(".")
    rel = mod.replace(".", os.sep)
    for r in roots:
        f1, f2 = os.path.join(r, rel + ".py"), os.path.join(r, rel, "__init__.py")
        if os.path.exists(f1):
            files = [f1]
        elif os.path.exists(f2):
            files = glob.glob(os.path.join(r, rel, "**", "*.py"), recursive=True)
        else:
            continue
        for f in files:
            with open(f, encoding="utf-8", errors="replace") as fh:
                if re.search(r"^\s*(class|def)\s+%s\b" % re.escape(cls), fh.read(), re.M):
                    return True, os.path.relpath(f, r)
        return False, "%s 裡找不到 %s" % (rel, cls)
    return False, "找不到模組 %s" % mod


def check_I13(ctx):
    rows = []
    cases = [("Hunyuan3D-2mv", os.path.join(ctx.weights, "hy3dgen", "tencent", "Hunyuan3D-2mv", "hunyuan3d-dit-v2-mv"),
              [ctx.p("Hunyuan3D-2")]),
             ("Hunyuan3D-2.1", os.path.join(ctx.weights, "hy3dgen", "tencent", "Hunyuan3D-2.1", "hunyuan3d-dit-v2-1"),
              [ctx.p("Hunyuan3D-2.1", "hy3dshape")])]
    for name, d, roots in cases:
        f = os.path.join(d, "config.yaml")
        if not os.path.exists(f):
            continue
        targets, versions, txt = _yaml_targets(f)
        bad = []
        for t in targets:
            ok, why = _resolve_target(t, roots)
            if not ok:
                bad.append("%s（%s）" % (t, why))
        enc = [v for v in versions if "/" in v]
        extra = ("；第一次載入會另外下載 %s" % "、".join(enc)) if enc else "；圖片編碼器的設定寫在檔案裡（不用另外下載）"
        if bad:
            rows.append(Row("I13", "fail", "%s config.yaml 的 target 找不到：%s" % (name, "；".join(bad)),
                            "上游程式和權重版本對不上；把這一行貼回來", detail=txt[:3000]))
        else:
            rows.append(Row("I13", "ok", "%s config.yaml：%d 個 target 都找得到%s" % (name, len(targets), extra)))
    return rows or Row("I13", "skip", "還沒有 Hunyuan 的 config.yaml（略過）")


def check_I14(ctx):
    f = os.path.join(ctx.weights, "TRELLIS.2-4B", "pipeline.json")
    if not os.path.exists(f):
        return Row("I14", "skip", "沒有 TRELLIS.2 的 pipeline.json（略過）")
    with open(f, encoding="utf-8") as fh:
        cfg = json.load(fh)
    a = cfg.get("args", {})
    models = a.get("models", {})
    local = [k for k, v in models.items() if v.count("/") < 2]
    other = ["%s=%s" % (k, v) for k, v in models.items() if v.count("/") >= 2]
    txt = "TRELLIS.2 pipeline.json：子模型 %d 個（本 repo %d、別的 repo %d）；圖片編碼器 %s；去背 %s；low_vram %s；預設 %s" % (
        len(models), len(local), len(other),
        (a.get("image_cond_model") or {}).get("args", {}).get("model_name", "?"),
        (a.get("rembg_model") or {}).get("name", "?"), a.get("low_vram", "?"), a.get("default_pipeline_type", "?"))
    return Row("I14", "ok", txt, detail=json.dumps(models, ensure_ascii=False, indent=1))


def _refine_ok(ctx):
    return _stamp(ctx, "venv2", ".installed-refine") and ctx.py_b


def check_I15(ctx):
    """二次精修（超細）的套件：import 得到、numpy 還是 1.x。"""
    if not _refine_ok(ctx):
        return Row("I15", "skip", "二次精修（超細）沒裝（略過）")
    return _probe_row(ctx, "I15", "refine", ctx.py_b, "二次精修的套件有問題（超細會失敗）",
                      "重跑 start.ps1；還是不行把這一行貼回來")


def check_I16(ctx):
    """cubvh（二次精修解碼用的 CUDA 擴充）真的在顯卡上算得出網格。"""
    if not _refine_ok(ctx):
        return Row("I16", "skip", "二次精修（超細）沒裝（略過）")
    return _probe_row(ctx, "I16", "cubvh", ctx.py_b, "cubvh 在顯卡上失敗（超細會失敗）",
                      "重跑 start.ps1（會重新編譯）；還是不行把這一行貼回來")


I_CHECKS = [check_I01, check_I02, check_I03, check_I04, check_I05, check_I06, check_I07, check_I08, check_I09,
            check_I10, check_I11, check_I12, check_I13, check_I14, check_I15, check_I16]


# ───────────────────────── L／G：載入、生成（app.py --selftest） ─────────────────────────

def app_serving(ctx):
    """網頁（不是自我測試）在跑嗎？"""
    rc, out = ctx.run(["pgrep", "-af", os.path.join(ctx.app, "app.py")], timeout=10, key="pgrep")
    if rc != 0:
        return False
    return any("--selftest" not in l and "pgrep" not in l for l in out.strip().splitlines())


def run_selftest(ctx, level, force=False, models=None):
    """跑 app.py --selftest LEVEL（用網頁同一套程式），讀 selftest.json 變成 Row。"""
    code = "L00" if level == "load" else "G00"
    if not installed(ctx) or not ctx.py_a:
        return [Row(code, "skip", "還沒安裝（略過%s）" % ("載入" if level == "load" else "生成"))]
    if not force and app_serving(ctx):
        return [Row(code, "warn", "網頁正在跑，顯卡在用：%s測試沒有跑" % ("載入" if level == "load" else "生成"),
                    "在電腦跑 start.ps1 -Doctor %s（會先停網頁），或加 --force" % level)]
    out_json = os.path.join(ctx.app, "selftest.json")
    argv = [ctx.py_a, os.path.join(ctx.app, "app.py"), "--selftest", level]
    if ctx.fake:
        argv.insert(2, "--fake")
    if models:
        argv += ["--selftest-models", models]
    env = {"IMG3D_WS": ctx.ws}
    rc, out = ctx.run(argv, timeout=3600, key="selftest:" + level, env=env)
    try:
        with open(out_json, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return [Row(code, "fail", "自我測試沒有產生結果（代碼 %d）：%s" % (rc, first_line(out.strip().splitlines()[-1]
                                                                                if out.strip() else "", 120)),
                    "把 doctor.log 貼回來（或下載紀錄包）", detail="\n".join(out.splitlines()[-40:]))]
    rows = []
    prefix = "L" if level == "load" else "G"
    for r in data.get("rows", []):
        if r.get("code", "").startswith(prefix):
            rows.append(Row(r["code"], r.get("status", "fail"), r.get("text", ""), r.get("hint", ""),
                            detail=r.get("detail", "")))
    if rc != 0 and not rows:
        rows.append(Row(code, "fail", "自我測試結束代碼 %d" % rc, "把 doctor.log 貼回來", detail=out[-3000:]))
    return rows


# ───────────────────────── 執行、輸出 ─────────────────────────

def run_checks(ctx, checks, only=None):
    rows = []
    for fn in checks:
        code = fn.__name__.split("_")[-1]
        if only and code not in only:
            continue
        try:
            r = fn(ctx)
        except Exception as e:   # noqa: BLE001 — 任何一項壞掉都只是一行 ✘
            import traceback
            r = Row(code, "fail", "這項檢查本身出錯：%s" % first_line(repr(e), 150), "把這一行貼回來",
                    detail=traceback.format_exc())
        rows.extend(r if isinstance(r, list) else [r])
    return rows


def summary(rows):
    n = {k: sum(1 for r in rows if r.status == k) for k in ("ok", "warn", "fail", "skip")}
    out = ["===== 結果：%d 項通過、%d 項要注意、%d 項有問題 =====" % (n["ok"], n["warn"], n["fail"])]
    fails = sorted({r.code for r in rows if r.status == "fail"})
    warns = sorted({r.code for r in rows if r.status == "warn"})
    if fails:
        out.append("有問題的：%s" % "、".join(fails))
    if warns:
        out.append("要注意的：%s" % "、".join(warns))
    return out


def report(ctx, rows, level, log_path=None, stream=None):
    stream = stream or sys.stdout
    head = "===== 圖片轉 3D 自我檢查 %s（%s）=====" % (time.strftime("%Y-%m-%d %H:%M"), level)
    lines = [head] + [r.line() for r in rows] + summary(rows)
    for l in lines:
        stream.write(l + "\n")
    stream.flush()
    if log_path:
        try:
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write("\n" + head + "\n")
                for r in rows:
                    fh.write(r.line() + "\n")
                    if r.detail and r.status in ("fail", "warn"):
                        for d in r.detail.strip().splitlines()[-15:]:
                            fh.write("      " + d + "\n")
                for l in summary(rows):
                    fh.write(l + "\n")
        except OSError:
            pass
    return lines


LEVELS = {
    "pre": ("E",),
    "quick": ("E", "I"),
    "load": ("E", "I", "L"),
    "gen": ("E", "I", "G"),
    "all": ("E", "I", "L", "G"),
}


def doctor(ctx, level, only_blocking=False, force=False, models=None):
    parts = LEVELS[level]
    rows = []
    only = None
    if level == "pre":
        only = set(PRE_CODES)
    if only_blocking:
        only = set(BLOCKING) & (only or set(BLOCKING))
    if "E" in parts:
        rows += run_checks(ctx, E_CHECKS, only)
    if "I" in parts and not only_blocking:
        rows += run_checks(ctx, I_CHECKS)
    for lv in ("L", "G"):
        if lv in parts and not only_blocking:
            try:
                rows += run_selftest(ctx, "load" if lv == "L" else "gen", force=force, models=models)
            except Exception as e:   # noqa: BLE001
                rows.append(Row(lv + "00", "fail", "自我測試啟動失敗：%s" % first_line(repr(e)), "把這一行貼回來"))
    return rows


# ───────────────────────── 紀錄包 ─────────────────────────

REDACT_RULES = [
    (re.compile(r"hf_[A-Za-z0-9]{20,}"), "hf_***"),
    (re.compile(r"(?<![0-9])\d{6,}:[A-Za-z0-9_-]{30,}"), "***:***"),          # Telegram（含 .../bot<權杖>/...）
    (re.compile(r"rpa_[A-Za-z0-9]{20,}"), "rpa_***"),
    (re.compile(r"(RUNPOD_API_KEY|HF_TOKEN|IMG3D_TG_TOKEN|IMG3D_PASSWORD|PUBLIC_KEY)=\S+"), r"\1=***"),
    (re.compile(r"(Bearer\s+)\S+"), r"\1***"),
    (re.compile(r"密碼：\S+"), "密碼：***"),
]


def secret_literals(ctx):
    """這台上真正的秘密字串（檔案、環境變數）：紀錄包裡一律換掉，就算格式不在上面的規則裡。"""
    out = []
    for name in NEVER_BUNDLE:
        try:
            with open(os.path.join(ctx.app, name), encoding="utf-8", errors="replace") as fh:
                txt = fh.read().strip()
        except OSError:
            continue
        if name == "telegram.json":
            try:
                d = json.loads(txt)
                out += [str(d.get("token") or ""), str(d.get("chat_id") or "")]
            except ValueError:
                out.append(txt)
        else:
            out.append(txt)
    env = ctx.env()
    for k in ("HF_TOKEN", "RUNPOD_API_KEY", "IMG3D_PASSWORD", "IMG3D_TG_TOKEN", "IMG3D_TG_CHAT"):
        if env.get(k):
            out.append(env[k])
    out += ctx.stop_keys()
    return sorted({s for s in out if s and len(s) >= 6}, key=len, reverse=True)


def redact(text, literals=()):
    for lit in literals:
        text = text.replace(lit, "***")
    for rx, rep in REDACT_RULES:
        text = rx.sub(rep, text)
    return text


def _tail_text(path, n):
    with open(path, "rb") as fh:
        data = fh.read()
    lines = data.decode("utf-8", "replace").splitlines()
    if n and len(lines) > n:
        lines = ["（前面省略 %d 行）" % (len(lines) - n)] + lines[-n:]
    return "\n".join(lines) + "\n"


def _metas(out_dir, n=20):
    rows = []
    try:
        ids = sorted((d for d in os.listdir(out_dir) if not d.startswith("_")), reverse=True)
    except OSError:
        return rows
    for gid in ids:
        f = os.path.join(out_dir, gid, "meta.json")
        try:
            with open(f, encoding="utf-8") as fh:
                m = json.load(fh)
        except (OSError, ValueError):
            continue
        rows.append({"id": m.get("id"), "model": m.get("model"), "params": m.get("params"),
                     "metrics": m.get("metrics"), "repair_steps": (m.get("repair") or {}).get("steps"),
                     "print": (m.get("result") or {}).get("print"), "selftest": bool(m.get("selftest"))})
        if len(rows) >= n:
            break
    return rows


def _job_records(out_dir, n=30):
    """最近 n 個背景工作（outputs/_jobs/*.json）：種類、狀態、時間、錯誤。不放標題、設定、畫面資料
    （文字轉 3D 的標題有使用者寫的描述）。"""
    rows = []
    for p in sorted(glob.glob(os.path.join(out_dir, "_jobs", "j*.json")), reverse=True)[:n]:
        try:
            with open(p, encoding="utf-8") as fh:
                j = json.load(fh)
        except (OSError, ValueError):
            continue
        rows.append({k: j.get(k) for k in ("id", "kind", "status", "created", "started", "finished",
                                           "error", "entries", "progress", "notes")})
    return rows


def _no_paths(v):
    """紀錄包用：絕對路徑的字串拿掉（只留檔名）。"""
    if isinstance(v, dict):
        return {k: _no_paths(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_no_paths(x) for x in v]
    if isinstance(v, str) and v.startswith("/"):
        return os.path.basename(v)
    return v


def _auto_runs(out_dir, n=3):
    """最新 n 次自動優化（outputs/_auto/*/run.json，第五輪）：狀態、候選的分數、每一級的結果、停止原因、秒數。
    沒有圖片、沒有路徑。"""
    rows = []
    for p in sorted(glob.glob(os.path.join(out_dir, "_auto", "*", "run.json")), reverse=True)[:n]:
        try:
            with open(p, encoding="utf-8") as fh:
                r = json.load(fh)
        except (OSError, ValueError):
            continue
        r.pop("advice", None)
        rows.append(_no_paths(r))
    return rows


def make_bundle(ctx, out_dir=None):
    """打包紀錄 → 路徑。秘密檔案不放；每個文字檔都經過 redact()。"""
    out_dir = out_dir or ctx.app
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "img3d-bundle-%s.tar.gz" % time.strftime("%Y%m%d-%H%M%S"))
    lits = secret_literals(ctx)
    members, missing = {}, []
    files = [("doctor.log", 3000), ("selftest.json", 0), ("setup.log", 3000), ("setup-result.txt", 0), ("boot.log", 500),
             ("app.log", 3000), ("worker-trellis.log", 1500), ("worker-t2i.log", 1500), ("worker-refine.log", 1500),
             ("env-fingerprint.txt", 0), ("constraints.txt", 0), ("constraints2.txt", 0), ("constraints-refine.txt", 0),
             ("refine-check.txt", 0), ("pins-a.txt", 0), ("pins-b.txt", 0), ("freeze-a.txt", 0),
             ("freeze-b.txt", 0), ("prefs.json", 0), ("settings.env", 0)]
    for name, n in files:
        assert name not in NEVER_BUNDLE
        p = os.path.join(ctx.app, name)
        if os.path.exists(p):
            try:
                members[name] = _tail_text(p, n)
            except OSError as e:
                missing.append("%s（%s）" % (name, e))
        else:
            missing.append(name)
    for name, p in (("build-arch-a.txt", os.path.join(ctx.venv, ".build-arch")),
                    ("build-arch-b.txt", os.path.join(ctx.venv2, ".build-arch")),
                    ("build-arch-refine.txt", os.path.join(ctx.venv2, ".build-arch-refine")),
                    ("attn_backend.txt", os.path.join(ctx.venv2, "attn_backend"))):
        if os.path.exists(p):
            members[name] = _tail_text(p, 0)
    cmds = [("nvidia-smi.txt", ["nvidia-smi"], 0), ("nvidia-smi-q.txt", ["nvidia-smi", "-q"], 200),
            ("df.txt", ["df", "-h"], 0), ("free.txt", ["free", "-g"], 0)]
    for name, argv, n in cmds:
        rc, out = ctx.run(argv, timeout=30, key=argv[0] + ("-q" if "-q" in argv else ""))
        lines = out.splitlines()
        members[name] = "\n".join(lines[:n] if n else lines) + "\n（代碼 %d）\n" % rc
    du = []
    for d in sorted(glob.glob(os.path.join(ctx.weights, "*"))):
        if os.path.isdir(d):
            du.append("%s\t%s" % (_gb(_du(d)), os.path.basename(d)))
    members["du-weights.txt"] = "\n".join(du) + "\n"
    members["metas.json"] = json.dumps(_metas(ctx.out_dir), ensure_ascii=False, indent=1)
    members["jobs.json"] = json.dumps(_job_records(ctx.out_dir), ensure_ascii=False, indent=1)
    members["auto-runs.json"] = json.dumps(_auto_runs(ctx.out_dir), ensure_ascii=False, indent=1)
    info = ctx.platform()
    members["bundle-info.txt"] = "時間 %s\n平台 %s（%s）\n安裝位置 %s\n沒有的檔案：%s\n" % (
        time.strftime("%Y-%m-%d %H:%M:%S"), info["kind"], info["why"], ctx.ws, "、".join(missing) or "（都有）")
    with tarfile.open(path, "w:gz") as tar:
        for name in sorted(members):
            data = redact(members[name], lits).encode("utf-8")
            ti = tarfile.TarInfo("img3d-bundle/" + name)
            ti.size = len(data)
            ti.mtime = int(time.time())
            ti.mode = 0o600
            tar.addfile(ti, io.BytesIO(data))
    os.chmod(path, 0o600)
    return path


# ───────────────────────── 指令列 ─────────────────────────

def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["probe"]:
        ap = argparse.ArgumentParser(prog="doctor.py probe")
        ap.add_argument("probe")
        ap.add_argument("name", choices=sorted(PROBES))
        ap.add_argument("--py", default=sys.executable)
        a = ap.parse_args(argv)
        r = subprocess.run([a.py, "-c", PROBES[a.name]])
        return r.returncode
    ap = argparse.ArgumentParser(description="圖片轉 3D 自我檢查")
    ap.add_argument("level", nargs="?", default="quick", choices=list(LEVELS) + ["bundle"])
    ap.add_argument("--strict", action="store_true", help="有 ✘ 就結束代碼 1")
    ap.add_argument("--only-blocking", action="store_true", help="只跑會擋住安裝的那幾項")
    ap.add_argument("--force", action="store_true", help="網頁開著也跑 load／gen")
    ap.add_argument("--models", default=None, help="load／gen 只測這些（逗號分隔）")
    ap.add_argument("--out", default=None, help="bundle 放哪個資料夾")
    ap.add_argument("--fake", default=None, metavar="FIXTURE.json", help="測試：用假資料，不執行任何指令")
    ap.add_argument("--ws", default=None, help="安裝位置（預設 IMG3D_WS 或這個資料夾的上一層）")
    ap.add_argument("--app", default=None, help="紀錄、設定所在的資料夾（預設 <安裝位置>/img-to-3d；網頁假模式用）")
    ap.add_argument("--no-log", action="store_true", help="不寫 doctor.log")
    a = ap.parse_args(argv)
    if a.fake:
        with open(a.fake, encoding="utf-8") as fh:
            ctx = FakeCtx(json.load(fh), ws=a.ws, level=a.level)
    else:
        ctx = Ctx(ws=a.ws, level=a.level)
    if a.app:
        ctx.app = os.path.abspath(a.app)
    if a.level == "bundle":
        p = make_bundle(ctx, a.out)
        print("紀錄包：%s（權杖、金鑰、密碼都已經去掉）" % p)
        return 0
    rows = doctor(ctx, a.level, only_blocking=a.only_blocking, force=a.force, models=a.models)
    log_path = None if a.no_log or not os.path.isdir(ctx.app) else os.path.join(ctx.app, "doctor.log")
    report(ctx, rows, a.level + ("（只看會擋住安裝的）" if a.only_blocking else ""), log_path)
    if a.strict and any(r.status == "fail" for r in rows):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
