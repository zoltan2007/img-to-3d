# -*- coding: utf-8 -*-
"""上游合約檢查：我們呼叫的上游函式（TripoSG、Hunyuan3D、TRELLIS.2、CuMesh、UltraShape、cubvh）的參數名稱還對不對。

用 ast 讀原始碼，不 import 任何東西：環境壞掉時也能查，沒有 torch 的電腦也能查。
程式裡每個真正的呼叫點旁邊都有「# 合約：upstream_contract.py」，改呼叫時兩邊一起改。

  python upstream_contract.py /workspace          → 依 REPOS 找到各個 clone，印出結果（有錯結束代碼 1）
  check({"triposg": "/workspace/TripoSG", ...})   → [(名稱, 通過?, 說明), ...]

只用標準函式庫。
"""
import ast
import os
import re
import sys

# repo key → (相對於安裝位置的資料夾, setup.sh 裡記 commit 的變數名稱)
REPOS = {
    "triposg": ("TripoSG", "TRIPOSG_COMMIT"),
    "hunyuan2": ("Hunyuan3D-2", "HUNYUAN_COMMIT"),
    "hunyuan21": ("Hunyuan3D-2.1", "HUNYUAN21_COMMIT"),
    "trellis2": ("TRELLIS.2", "TRELLIS2_COMMIT"),
    "cumesh": ("ext/CuMesh", "CUMESH_COMMIT"),
    "flexgemm": ("ext/FlexGEMM", "FLEXGEMM_COMMIT"),
    # 第二階段：二次精修（超細）
    "ultrashape": ("UltraShape-1.0", "ULTRASHAPE_COMMIT"),
    "cubvh": ("ext/cubvh", "CUBVH_COMMIT"),
}

# (repo key, 相對路徑, 類別或 None, 函式, 我們會傳的參數名[, 前面幾個是照位置傳的])
# 照位置傳的參數：名字不重要，但順序要對（self／cls 不算）。
CONTRACTS = [
    ("triposg", "scripts/inference_triposg.py", None, "run_triposg",
     ["pipe", "image_input", "rmbg_net", "seed", "num_inference_steps", "guidance_scale", "faces"], 1),
    ("triposg", "scripts/image_process.py", None, "prepare_image", ["image_path", "bg_color", "rmbg_net"]),
    ("hunyuan2", "hy3dgen/shapegen/pipelines.py", "Hunyuan3DDiTPipeline", "from_pretrained",
     ["model_path", "device", "dtype", "variant", "subfolder"], 1),
    ("hunyuan2", "hy3dgen/shapegen/pipelines.py", "Hunyuan3DDiTFlowMatchingPipeline", "__call__",
     ["image", "num_inference_steps", "guidance_scale", "generator", "octree_resolution", "num_chunks", "output_type"]),
    ("hunyuan21", "hy3dshape/hy3dshape/pipelines.py", "Hunyuan3DDiTPipeline", "from_pretrained",
     ["model_path", "device", "dtype", "variant", "subfolder"], 1),
    # 第五輪（hy21.py）：取樣時 output_type="latent"＋callback（callback 走 **kwargs，見 FACTS）
    ("hunyuan21", "hy3dshape/hy3dshape/pipelines.py", "Hunyuan3DDiTFlowMatchingPipeline", "__call__",
     ["image", "num_inference_steps", "guidance_scale", "generator", "octree_resolution", "num_chunks", "output_type",
      "enable_pbar"]),
    # 第五輪：同一個 latent 解碼幾次（私有函式；hy21._export 有照抄的退路）
    ("hunyuan21", "hy3dshape/hy3dshape/pipelines.py", "Hunyuan3DDiTPipeline", "_export",
     ["latents", "output_type", "box_v", "mc_level", "num_chunks", "octree_resolution", "mc_algo", "enable_pbar"], 1),
    ("hunyuan21", "hy3dshape/hy3dshape/pipelines.py", None, "export_to_trimesh", ["mesh_output"], 1),
    ("hunyuan21", "hy3dshape/hy3dshape/models/autoencoders/model.py", "VectsetVAE", "latents2mesh", ["latents"], 1),
    ("hunyuan21", "hy3dshape/hy3dshape/models/autoencoders/model.py", "VectsetVAE", "enable_flashvdm_decoder",
     ["enabled", "adaptive_kv_selection", "topk_mode", "mc_algo"]),
    ("trellis2", "trellis2/pipelines/trellis2_image_to_3d.py", "Trellis2ImageTo3DPipeline", "sample_sparse_structure",
     ["cond", "resolution", "num_samples", "sampler_params"], 4),
    ("trellis2", "trellis2/pipelines/trellis2_image_to_3d.py", "Trellis2ImageTo3DPipeline", "sample_shape_slat",
     ["cond", "flow_model", "coords", "sampler_params"], 4),
    ("trellis2", "trellis2/pipelines/trellis2_image_to_3d.py", "Trellis2ImageTo3DPipeline", "sample_shape_slat_cascade",
     ["lr_cond", "cond", "flow_model_lr", "flow_model", "lr_resolution", "resolution", "coords", "sampler_params",
      "max_num_tokens"], 9),
    ("trellis2", "trellis2/pipelines/trellis2_image_to_3d.py", "Trellis2ImageTo3DPipeline", "decode_shape_slat",
     ["slat", "resolution"], 2),
    ("trellis2", "trellis2/pipelines/trellis2_image_to_3d.py", "Trellis2ImageTo3DPipeline", "get_cond",
     ["image", "resolution"], 2),
    ("trellis2", "trellis2/pipelines/trellis2_image_to_3d.py", "Trellis2ImageTo3DPipeline", "preprocess_image",
     ["input"], 1),
    ("cumesh", "cumesh/cumesh.py", "CuMesh", "fill_holes", ["max_hole_perimeter"]),
    ("cumesh", "cumesh/cumesh.py", "CuMesh", "simplify", ["target_num_faces"], 1),
    ("cumesh", "cumesh/cumesh.py", "CuMesh", "read_connected_components", []),
    ("cumesh", "cumesh/remeshing.py", None, "remesh_narrow_band_dc",
     ["vertices", "faces", "center", "scale", "resolution", "band", "project_back", "bvh"], 2),
    # 第二階段（worker_refine.py）：照 scripts/infer_dit_refine.py 的做法，不用 --low_vram
    ("ultrashape", "ultrashape/utils/misc.py", None, "instantiate_from_config", ["config"], 1),
    ("ultrashape", "ultrashape/pipelines.py", "DiTPipeline", "__init__",
     ["vae", "model", "scheduler", "conditioner", "image_processor", "device", "dtype"]),
    ("ultrashape", "ultrashape/pipelines.py", "UltraShapePipeline", "__call__",
     ["image", "voxel_cond", "generator", "box_v", "mc_level", "octree_resolution", "num_inference_steps", "num_chunks",
      "enable_pbar"]),
    ("ultrashape", "ultrashape/surface_loaders.py", "SharpEdgeSurfaceLoader", "__init__",
     ["num_uniform_points", "num_sharp_points"]),
    ("ultrashape", "ultrashape/surface_loaders.py", "SharpEdgeSurfaceLoader", "__call__",
     ["mesh_or_mesh_path", "normalize_scale"], 1),
    # 第七輪：這個函式被我們換成固定種子的版本（worker_refine._sample_pointcloud）
    ("ultrashape", "ultrashape/surface_loaders.py", None, "sample_pointcloud", ["mesh", "num"], 1),
    ("ultrashape", "ultrashape/utils/voxelize.py", None, "voxelize_from_point", ["pc", "num_latents", "resolution"], 2),
    # 第七輪：latent 檔案再解碼（整個、或只解頭的方塊）；取樣時多傳 output_type／guidance_scale
    ("ultrashape", "ultrashape/pipelines.py", "DiTPipeline", "_export",
     ["latents", "output_type", "box_v", "mc_level", "num_chunks", "octree_resolution", "mc_algo", "enable_pbar"], 7),
    ("ultrashape", "ultrashape/pipelines.py", "UltraShapePipeline", "__call__", ["output_type", "guidance_scale"]),
    ("ultrashape", "ultrashape/models/autoencoders/model.py", "VectsetVAE", "enable_flashvdm_decoder", []),
    ("cubvh", "cubvh/api.py", None, "sparse_marching_cubes", ["coords", "corners", "iso"], 3),
]

# 另外檢查的事實（字串比對）：(repo key, 相對路徑, 字串[, 要有 True／不能有 False])
FACTS = [
    ("trellis2", "trellis2/pipelines/base.py", "model_names_to_load"),
    ("trellis2", "trellis2/pipelines/trellis2_image_to_3d.py", "getattr(rembg, args['rembg_model']['name'])"),
    ("trellis2", "trellis2/__init__.py", "from . import renderers"),
    # renderers 要是 lazy（__getattr__ 才 import），不然只算形狀也要真的 nvdiffrast
    ("trellis2", "trellis2/renderers/__init__.py", "def __getattr__"),
    ("trellis2", "trellis2/renderers/__init__.py", "\nimport nvdiffrast", False),
    ("trellis2", "trellis2/renderers/__init__.py", "\nfrom .mesh_renderer", False),
    ("hunyuan21", "hy3dshape/hy3dshape/utils/utils.py", "HY3DGEN_MODELS"),
    # 第五輪（hy21.py）
    ("hunyuan21", "hy3dshape/hy3dshape/pipelines.py", 'output_type == "latent"'),
    ("hunyuan21", "hy3dshape/hy3dshape/pipelines.py", 'kwargs.pop("callback"'),
    ("hunyuan21", "hy3dshape/hy3dshape/pipelines.py", "callback(step_idx, t, outputs)"),
    # hy21.HierDecoder 取代上游壞掉的 HierarchicalVolumeDecoding：靠的是 vae.latents2mesh 這樣呼叫解碼器、
    # geo_decoder 吃 queries／latents、回傳 (B, P, 1)
    ("hunyuan21", "hy3dshape/hy3dshape/models/autoencoders/model.py",
     "grid_logits = self.volume_decoder(latents, self.geo_decoder, **kwargs)"),
    ("hunyuan21", "hy3dshape/hy3dshape/models/autoencoders/model.py", "self.volume_decoder = HierarchicalVolumeDecoding()"),
    ("hunyuan21", "hy3dshape/hy3dshape/models/autoencoders/attention_blocks.py",
     "def forward(self, queries=None, query_embeddings=None, latents=None):"),
    ("hunyuan21", "hy3dshape/hy3dshape/models/autoencoders/volume_decoders.py",
     "logits = geo_decoder(queries=batch_queries, latents=latents)"),
    ("hunyuan21", "hy3dshape/hy3dshape/models/autoencoders/model.py", "self.latent_shape = (num_latents, embed_dim)"),
    ("hunyuan21", "hy3dshape/hy3dshape/__init__.py", "FloaterRemover, DegenerateFaceRemover"),
    # 第二階段：進度回呼走 **kwargs；回傳 (網格, latents)；設定檔的五個部分；
    # flash_attn 只 import 這一個名字（worker 的替身只有它）；套件的 __init__ 不 import rembg（我們不裝 rembg）
    ("ultrashape", "ultrashape/pipelines.py", 'callback = kwargs.pop("callback", None)'),
    ("ultrashape", "ultrashape/pipelines.py", "callback(step_idx, t, outputs)"),
    ("ultrashape", "ultrashape/pipelines.py", "        ), latents\n"),
    # 第七輪：上游怎麼抽亂數（改了的話 worker_refine 的固定種子就管不到，要讓這裡先壞掉）、
    # 只要 latent 的寫法、解碼器實際的格數（facepick.actual_res）、位置編碼的格數（實驗 E3）
    ("ultrashape", "ultrashape/surface_loaders.py", "    rng = np.random.default_rng()\n"),
    ("ultrashape", "ultrashape/surface_loaders.py", "np.random.rand(num)"),
    ("ultrashape", "ultrashape/surface_loaders.py", "sample_pointcloud(mesh, num=num)"),
    ("ultrashape", "ultrashape/pipelines.py", 'if not output_type == "latent":'),
    ("ultrashape", "ultrashape/models/autoencoders/volume_decoders.py",
     "resolutions[0] = round(resolutions[0] / mini_grid_num) * mini_grid_num - 1"),
    ("ultrashape", "ultrashape/models/denoisers/dit_mask.py", "current_res=self.voxel_query_res"),
    ("ultrashape", "configs/infer_dit_refine.yaml", "voxel_query_res: &voxel_query_res 128"),
    ("ultrashape", "configs/infer_dit_refine.yaml", "target: ultrashape.models.denoisers.dit_mask.RefineDiT"),
    ("ultrashape", "configs/infer_dit_refine.yaml", "target: ultrashape.models.conditioner_mask.SingleImageEncoder"),
    ("ultrashape", "ultrashape/models/denoisers/dit_mask.py", "from flash_attn import flash_attn_varlen_func"),
    ("ultrashape", "ultrashape/__init__.py", "rembg", False),
    ("ultrashape", "ultrashape/models/autoencoders/surface_extractors.py", "cubvh.sparse_marching_cubes("),
]


def _find_func(tree, cls, func):
    body = tree.body
    if cls:
        found = [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == cls]
        if not found:
            return None, "找不到類別 %s" % cls
        body = found[0].body
    for n in body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == func:
            return n, ""
    return None, "找不到函式 %s%s" % (cls + "." if cls else "", func)


def _params(fn, is_method):
    a = fn.args
    pos = [x.arg for x in list(getattr(a, "posonlyargs", [])) + list(a.args)]
    if is_method and pos and pos[0] in ("self", "cls"):
        pos = pos[1:]
    kwonly = [x.arg for x in a.kwonlyargs]
    return pos, kwonly, a.vararg is not None, a.kwarg is not None


def check_one(root, entry):
    repo, rel, cls, func, names = entry[:5]
    npos = entry[5] if len(entry) > 5 else 0
    label = "%s %s%s" % (repo, cls + "." if cls else "", func)
    path = os.path.join(root, rel)
    try:
        with open(path, encoding="utf-8") as fh:
            tree = ast.parse(fh.read(), filename=path)
    except OSError as e:
        return label, False, "讀不到 %s（%s）" % (rel, e.strerror or e)
    except SyntaxError as e:
        return label, False, "%s 解析失敗：%s" % (rel, e)
    fn, why = _find_func(tree, cls, func)
    if fn is None:
        return label, False, "%s：%s" % (rel, why)
    pos, kwonly, varargs, varkw = _params(fn, bool(cls))
    problems = []
    if npos and pos[:npos] != names[:npos] and not (varargs and len(pos) < npos):
        problems.append("照位置傳的順序不對：上游是 (%s)，我們傳 (%s)" % (", ".join(pos[:npos]), ", ".join(names[:npos])))
    missing = [n for n in names if n not in pos and n not in kwonly]
    if missing and not varkw:
        problems.append("上游沒有參數 %s" % "、".join(missing))
    if problems:
        return label, False, "；".join(problems)
    return label, True, "參數都在" + ("（其他的走 **kwargs）" if missing else "")


def check_fact(root, entry):
    repo, rel, text = entry[:3]
    want = entry[3] if len(entry) > 3 else True
    label = "%s %s：%s「%s」" % (repo, rel, "要有" if want else "不能有", text.strip())
    try:
        with open(os.path.join(root, rel), encoding="utf-8") as fh:
            src = fh.read()
    except OSError as e:
        return label, False, "讀不到（%s）" % (e.strerror or e)
    ok = (text in src) == want
    return label, ok, "對" if ok else ("找不到" if want else "有，跟預期不一樣")


def check(roots):
    """roots = {repo key: clone 資料夾}。沒給的 repo 略過。回傳 [(名稱, 通過?, 說明)]。"""
    out = []
    for e in CONTRACTS:
        if e[0] in roots:
            out.append(check_one(roots[e[0]], e))
    for e in FACTS:
        if e[0] in roots:
            out.append(check_fact(roots[e[0]], e))
    return out


def pins_from_setup(path):
    """setup.sh 裡的 XXX_COMMIT=<40 碼> → {repo key: commit}。"""
    want = {v: k for k, (_d, v) in REPOS.items()}
    pins = {}
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                m = re.match(r"^([A-Z0-9_]+_COMMIT)=([0-9a-f]{40})\b", line)
                if m and m.group(1) in want:
                    pins[want[m.group(1)]] = m.group(2)
    except OSError:
        pass
    return pins


def roots_under(ws):
    """安裝位置底下有 clone 的 repo。"""
    out = {}
    for k, (d, _v) in REPOS.items():
        p = os.path.join(ws, d)
        if os.path.isdir(p):
            out[k] = p
    return out


def main(argv):
    ws = argv[1] if len(argv) > 1 else os.environ.get("IMG3D_WS", "/workspace")
    roots = roots_under(ws)
    # 測試用：IMG3D_EXT_DIR 底下直接放 clone（CuMesh 不在 ext/ 裡）
    for k, (d, _v) in REPOS.items():
        alt = os.path.join(ws, os.path.basename(d))
        if k not in roots and os.path.isdir(alt):
            roots[k] = alt
    rows = check(roots)
    for name, ok, msg in rows:
        print("%s %s：%s" % ("✔" if ok else "✘", name, msg))
    print("%d 項，%d 項不對；找到的 repo：%s" % (len(rows), sum(1 for r in rows if not r[1]), ", ".join(sorted(roots))))
    return 0 if all(r[1] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
