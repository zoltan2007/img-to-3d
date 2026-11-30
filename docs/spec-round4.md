# img-to-3d: implementation spec for round 4 — make the first real run succeed, and be diagnosable in one pass

> **Implementation notes (2026-11-29, round 4 implemented).** Everything marked "In" was built in the order of §11; §9 and §12 were not touched. Nothing ran on a GPU: CPU parts ran for real in `tests/test_fake.py` (67 tests, 25 new), the page in `--fake` mode on an iPhone 13 viewport (Playwright), the `.ps1` files only through a tokenizer (`tests/pscheck.py`), **not the real PowerShell parser** (no `pwsh` here; `tools/check-ps.ps1` is the first thing to run on Windows). Where the code differs from the text below, and why:
>
> 1. **A4, diso check.** The call is copied from TripoSG's `flash_extract_geometry`: `DiffDMC(dtype=torch.float32).to("cuda")(sdf, deform=None, return_quads=False, normalize=False)`, not the `isovalue=…, normalize=True` sketch. The snippet lives once in `doctor.py` (`PROBES["diso"]`); `setup.sh` runs it with `python doctor.py probe diso`, as it does the repair-library and libigl probes.
> 2. **A3, `_components`.** Components are renumbered to those that own faces. As written, an unreferenced vertex becomes a component with an infinite bounding box and wins as "outermost". `drop_cavities` returns `{"error": …}` instead of raising. The result text now says when an inner shell was dropped, because auto repair no longer reports it.
> 3. **A6.** A cache hit in `preprocess.raw()` resets `waited` to 0, so changing a rescue setting does not repeat an old "等了 N 秒". The RMBG-1.4 fallback is gated too.
> 4. **A12** is also skipped for `--selftest` (no UI is started). **A14**: `store_input` returns the padded image; callers keep passing the unpadded RGBA to Hunyuan3D-2.1, which crops to the alpha box anyway.
> 5. **A9.** Every venv-A install goes through `pip_a` (pins + unpinned retry), not only the main one; venv B's three pins are written to `pins-b.txt`. A test checks that `pins-a.txt` equals the test venv's versions. **A2** also installs `ninja` in venv A with setuptools/wheel.
> 6. **setup.sh** no longer adds an arch that torch 2.6 rejects (12.x) to `TORCH_CUDA_ARCH_LIST`; E07 already stops a box whose only card is Blackwell.
> 7. **R3.** Each contract entry can carry the number of arguments we pass by position, and their order is checked (every TRELLIS.2 call in the worker is positional). `FACTS` can also assert that a string is absent (renderers must not import nvdiffrast at top level). The test also feeds the checker a fake upstream with renamed and reordered parameters. 24 entries pass at the pinned commits.
> 8. **R5.** On a generic host with a loopback bind, `base_url` is `http://127.0.0.1:<port>`; a LAN address is only used when bound to a non-loopback address (a LAN URL would not work otherwise). `img3d_platform` also looks in `/proc/1/environ` (`IMG3D_PROC1_ENVIRON` for tests). Fake mode counts as RunPod unless `IMG3D_PLATFORM` is set, so existing tests and the e2e flow are unchanged. The location checks compare physical paths (`pwd -P`).
> 9. **R1, E07.** "Usable" follows CUDA binary compatibility: an `sm_XY` cubin runs on the same major with an equal or newer minor; `compute_XY` (PTX) runs on X.Y and newer. torch 2.6 cu126 ships no `sm_89`, so a literal "cap in arch list" test would mark every RTX 4090 unusable. Without torch the rule is "major < 12". E08 allows 5 % slack (a 4090 reports 24 564 MiB).
> 10. **R1, doctor shape.** `doctor.py` writes `doctor.log` itself (row plus up to 15 indented detail lines) instead of `doctor.sh | tee`. Extra options: `--ws`, `--app`, `--no-log`, `--models`, and `probe NAME [--py]`. I13 reads `config.yaml` with a regex and resolves each `target:` to a file under the clone (no PyYAML, and no import of model code). `doctor.sh --takeover` (used by `start.ps1 -Doctor load|gen|all`) stops the page, runs the doctor and restarts the page.
> 11. **R1, bundle.** The literal secrets on the box (the four secret files, the Telegram chat id, the token environment variables, the pod key) are replaced first, then the patterns. The Telegram pattern uses `(?<!\d)` instead of `\b`, because `\b` does not match inside `…/bot<token>/…`. A `Bearer …` rule was added, and `pins-b.txt` is bundled. The page buttons run `doctor.sh quick` / `doctor.sh bundle`; in fake mode they use canned RunPod-4090 data.
> 12. **R1, self-test.** `selftest.json` merges the L and G rows across runs, because `doctor all` starts two processes. G06 is text-to-image only; text→3D is the same `generate_one` as G01. An OOM in G05 is detected through the `gr.Error` cause chain.
> 13. **R2, `install.sh`.** The inner process inherits the outer's lock descriptor, so there is no unlock/relock window in which two installs could start. Children run with that descriptor closed, otherwise the background web page would hold the lock forever. Before the first self-test it stops an already running page, which holds the card.
> 14. **R4.** `-Doctor` GPU levels go through `doctor.sh --takeover`: a `pkill -f …/app.py` inside the remote `bash -c` string would match, and kill, that shell itself. `fetch.ps1 -Bundle` builds into a fresh remote folder and downloads it with a remote glob (no output capture needed). `-Doctor` has no empty value in its `ValidateSet`.
> 15. **UI.** The self-check block wraps its lines (it widened the phone page by 430 px). A 21 px horizontal overflow on an iPhone 13 at page load predates this round (Gradio container) and was left alone.
> 16. **Not done:** `shellcheck` is not installed here (the test says so and runs `bash -n`); no Windows parse; nothing from §9 or §12.

Researched 2026-11-29 against the current code in the repository (HEAD `52d7aa7`, `gallery_store.APP_VERSION = "2026-11-17.3"`). Nothing in the repo was modified. Nothing here was executed on a GPU, and no downloaded third-party code was imported or run; upstream code was read only.

Evidence labels, as in `docs/spec.md`: **[SRC]** read in source at a pinned commit (path given), **[WEB]** web/registry lookup on 2026-11-29 (links in §14), **[UNVERIFIED]** inference that could not be checked here. `huggingface.co`, `runpod.io`, `sources.debian.org` and `app.cinevva.com` were not reachable from the research container.

Sources read for this round, in addition to those in `docs/spec.md` §0 and `docs/spec-tier2.md`:

| Source | Commit / version | What for |
|---|---|---|
| `runpod/containers` (`ext/runpod-containers`) | `8993749` | What is actually inside `runpod/pytorch:1.6.0-cu1281-torch260-ubuntu2204`: base image, Python, how env vars reach SSH sessions |
| `pytorch/pytorch` `torch/utils/cpp_extension.py` | tag `v2.6.0` (fetched from raw.githubusercontent.com) | CUDA home lookup, arch list, ninja, setuptools use |
| `SarahWeiii/diso` (cloned to `ext/diso`) | `9792ad9` (0.1.4) | Build script, licence |
| `Dao-AILab/flash-attention` release `v2.7.4.post1` asset list | — | Which prebuilt wheels exist |
| Test venv used for `tests/test_fake.py` (`scratchpad/venv`, Python 3.13) | `pip list` | Versions the CPU code is known to pass with |

---

## 0. Summary of decisions

**Theme of the round: no new features. Three rounds of real-model code have never met a GPU; this round removes the defects that can be found by reading, and makes whatever is left show itself in one pass.**

| Item | Decision |
|---|---|
| **A. Static audit** of every real-model path against upstream at the pinned commits | **Done in this spec (§2).** 17 findings: 1 blocker, 1 high, 7 medium, 8 low. All have a fix specified. 12 things previously marked [UNVERIFIED] are now confirmed from source (§2.4). |
| **R1. Doctor / self-test / log bundle** | **In. The centrepiece.** `pod/doctor.py` (stdlib) + `pod/doctor.sh`, four levels (`pre`, `quick`, `load`, `gen`), stable check codes, Chinese one-line results. The GPU levels run the app's own code path through a new `app.py --selftest`. One redacted log bundle; a button for it in the page. |
| **R2. Install robustness** | **In.** Install survives an SSH drop and is logged on the pod (`pod/install.sh`); build tooling and CPU-side packages pinned to versions that are known to work; `pip freeze` saved; one environment for the app regardless of how it was started. |
| **R3. Upstream contract check** | **In, small.** One declarative table of the upstream signatures we call, checked with `ast` (no imports) by the tests here and by the doctor on the pod. |
| **R4. PowerShell de-risk** | **In, small.** `tools\check-ps.ps1` (real parser, run on Windows before renting a pod), `-DryRun`, SSH host-key handling, `-Doctor`, `fetch.ps1 -Bundle`. |
| **R5. Portability groundwork** (new requirement) | **In, minimal.** Install root derived from the script location; one RunPod detection point (`pod/platform_info.py`, `envlib.sh::img3d_platform`); password always mandatory; doctor works off RunPod. No generic-Linux installer this round. |
| **Porting assessment** for the user's own server (2 × RTX 3080 20 GB + RTX 5060 Ti 16 GB, 64 GB RAM, Linux) | **Written (§9), not implemented.** Later phase, 4–7 working days plus on-box debugging. |
| **O12** texture / colour | **Skip.** Unchanged reasoning: single-colour prints; adds a non-commercial renderer for real and VRAM, on an unverified base. |
| **O13** model refresh | **Checked (§8), no change this round.** No open successor to Hunyuan3D-2.1, TripoSG or TRELLIS.2 was found. Two candidates for the round *after* the first GPU session: UltraShape 1.0 (refiner on top of Hunyuan3D-2.1) and Pixal3D (TRELLIS.2 backbone). |
| **O14–O16** | **Skip.** Nothing changed; O16 matters less since the network volume. |
| `app.py` refactor (2,695 lines) | **Skip.** A structural rewrite right before the first real run would invalidate the only testing the code has had. New code goes into new modules instead of growing `app.py`. |
| Threshold tuning, prompt tuning, soft-alpha cut-outs, draft/fine defaults | **Skip.** All need real outputs. Listed in §12 with the measurement each needs. |

New Python dependencies: **none**. New files: `pod/doctor.py`, `pod/doctor.sh`, `pod/install.sh`, `pod/platform_info.py`, `pod/selftest.py`, `pod/upstream_contract.py`, `tools/check-ps.ps1`.

---

## 1. Why this, and why now

- The README's "第一次上顯卡要確認的事" is a 20-item manual checklist. Every item is a place where the user, on a phone, has to notice something, find a log over SSH and paste it back. A failure in item 1 hides items 2–20. Rental time runs while this happens.
- The audit found one defect that would very probably stop the install at its first line on a real pod (A1), and one that makes every TRELLIS.2 "列印用" mesh a hollow double shell that is only rescued by a chain of unrelated repair steps (A3). Neither is visible in `--fake` mode. There will be more that reading cannot find; the doctor is for those.
- The user's own server (unknown-quantity hardware, mixed GPU generations) makes a preflight that explains itself even more valuable, and it costs little to make the same doctor work there.

---

## 2. Audit of the real-model paths

### 2.1 Scope and method

Every code path that only runs without `--fake` was traced to the upstream function it calls, at the commit `setup.sh` pins: `app.py` (`load_triposg`, `load_hy2mv`, `load_hy21`, `run_model`, `run_multi`, `_set_flashvdm`, `simplify`, `gpu_info`), `preprocess.py` (`_get_rmbg`, `_alpha_rmbg`, `_get_birefnet`, `_alpha_birefnet`, `_get_esrgan`, `_esrgan`), `worker_trellis.py`, `worker_t2i.py`, `gpu_arbiter.py` (device moves), `idle_guard.py` (stop calls), `setup.sh`, `start.sh`, `boot.sh`, `envlib.sh`, `start.ps1`, `fetch.ps1`. Checked: argument names and order, return types, axis conventions, import graph against what `setup.sh` installs, config keys, dtype/device handling, the worker protocol, and the environment each script actually runs in.

Not auditable here: the contents of Hugging Face repos (file names, `config.yaml` targets, `pipeline.json`), BiRefNet's remote code against transformers 4.51.3, VRAM, speed. The doctor reports each of these on the first run (§3, codes I07, I13, I14, L*, G*).

### 2.2 Findings

Severity: **Blocker** = very likely stops the first install or first generation. **High** = wrong output or a likely failure in normal use. **Medium** = fails in a plausible situation, or silently degrades. **Low** = cosmetic, rare, or documentation.

| ID | Sev. | Where | One line |
|---|---|---|---|
| A1 | **Blocker** | `setup.sh:80` | `command -v nvcc` runs in a non-interactive SSH session whose `PATH` does not contain `/usr/local/cuda/bin`; install aborts with a misleading "找不到 nvcc：範本要選…" |
| A3 | **High** | `worker_trellis.py:142–151`, `printprep.repair` | TRELLIS.2 "重建外殼" returns **two nested shells** (outer and inner offset surface); it becomes a solid only if three later repair steps happen to succeed, and half the face budget is spent on the invisible inner shell |
| A2 | Medium | `setup.sh:140`, `:347` | Both venvs upgrade `setuptools`/`wheel` to latest (84.x today) before compiling six extensions with `--no-build-isolation`; the image ships and tests 81.0.0 |
| A4 | Medium | `setup.sh:154–155`, `:166–167` | `diso` falls back to a CPU-only build without error if CUDA is not detected at build time; the check is only `import diso` |
| A5 | Medium | `start.ps1:125`, `fetch.ps1:15` | `StrictHostKeyChecking=accept-new` + RunPod regenerating host keys on every container start → "REMOTE HOST IDENTIFICATION HAS CHANGED" on a later session, reported as "SSH 連不上（Pod 開了嗎？…）" |
| A6 | Medium | `preprocess.cut_alpha`, `maybe_upscale`; `app.py:2373–2374`, `:2436–2438` | Upload previews run BiRefNet/Real-ESRGAN on the GPU outside the arbiter lock; an upload during a TRELLIS.2 / Hunyuan run can OOM the *generation* |
| A7 | Medium | `worker_trellis.py:149`, `app.py:828` | With 面數上限 = 0, a remeshed TRELLIS.2 mesh is exported unsimplified (millions of faces at 1024); upstream always decimates |
| A8 | Medium | `worker_trellis.py`, `gpu_arbiter.Worker.call` | After a CUDA OOM inside TRELLIS.2's low-VRAM stage shuffling, a sub-model stays on the GPU; the retry at 512 starts with less VRAM |
| A9 | Medium | `setup.sh:149–152`, `:355–357` | A dozen packages our own code calls are unpinned (trimesh, scipy, scikit-image, pymeshlab, opencv, fastapi/starlette under Gradio…); the tests passed with specific versions that the pod will not get |
| A10 | Medium | `start.sh:15`, `:51`; `boot.sh` | The app's environment differs by launch path (SSH vs. template start command): `HF_HUB_ENABLE_HF_TRANSFER`, `PIP_CACHE_DIR`, `PATH`; and `start.sh` *executes* `/etc/rp_environment` |
| A11 | Low | `setup.sh:347`, `:500–505` | `ninja` is installed into venv B but venv B is never on `PATH`; torch falls back to the slow single-threaded build backend (a compiled flash-attn would take hours) |
| A12 | Low | `app.py:2684` | No `IMG3D_PASSWORD` → Gradio starts on `0.0.0.0` with no login |
| A13 | Low | `setup.sh:437–443` | The nvdiffrast stub raises `ImportError` from module `__getattr__` for *every* name, including dunder probes (`hasattr` only swallows `AttributeError`) |
| A14 | Low | `app.py:773`, TripoSG `image_process.py` | If the cut-out has < 1 % transparent or < 1 % opaque pixels, TripoSG silently ignores our alpha and re-segments with RMBG-1.4 |
| A15 | Low | `start.ps1`, `fetch.ps1` | `ssh` prints "Warning: Permanently added…" on stderr; harmless in a console, fatal under `$ErrorActionPreference='Stop'` in hosts that capture stderr |
| A16 | Low | `README.md` "版本與授權" | `diso` (TripoSG's mesh extractor) is CC BY-NC 4.0; not listed |
| A17 | Low | `setup.sh` (whole) | Install output exists only on the PC console; nothing on the pod except the 10-line `setup-result.txt` |

### 2.3 Findings in detail

#### A1 — `nvcc` is not on `PATH` in the session `start.ps1` opens (Blocker)

*Evidence.*
- The image is built `FROM nvidia/cuda:<ver>-cudnn-devel-ubuntu22.04` [SRC `runpod-containers/official-templates/base/docker-bake.hcl:67`], so `nvcc` exists at `/usr/local/cuda/bin/nvcc`, and that directory is on `PATH` only through the Docker image's `ENV`.
- Docker `ENV` is not passed to processes started by `sshd`. RunPod's `/start.sh` works around this by dumping `printenv` to `/etc/rp_environment` and appending `source /etc/rp_environment` to `~/.bashrc` [SRC `runpod-containers/container-template/start.sh:71–77`]. The same Dockerfile also appends a banner `cat /etc/runpod.txt` to `/root/.bashrc` [SRC `official-templates/base/Dockerfile:291`].
- `start.ps1:168` runs `ssh … 'sed … && bash …/setup.sh && bash …/start.sh'`: a non-interactive command. Ubuntu's root `.bashrc` returns at its first line when the shell is not interactive, before anything appended to it runs. [UNVERIFIED on a live pod: the exact `.bashrc` in this image. If it had no such guard, the appended banner would be printed into every `scp`/`rsync` stream, which RunPod documents as working.]
- `setup.sh:80`: `command -v nvcc >/dev/null || { echo "找不到 nvcc：範本要選 RunPod PyTorch 2.6（含編譯工具）…"; exit 1; }`. `start.sh:15` already sources `/etc/rp_environment`; `setup.sh` does not.
- torch itself would have coped: `_find_cuda_home()` falls back to `/usr/local/cuda` when `nvcc` is not on `PATH` [SRC `torch/utils/cpp_extension.py@v2.6.0:94–119`]. Only our own check fails.

*Effect.* The first `start.ps1` run stops within seconds with a message that sends the user to change the template, which is already right.

*Fix.* In `envlib.sh` add two functions and call them at the top of `setup.sh`, `start.sh` and `doctor.sh` (after sourcing `envlib.sh`):

```bash
# RunPod 把容器的環境變數寫在 /etc/rp_environment（一行一個 export KEY="VALUE"），只有互動式 shell 會自動讀。
# 這裡只「讀」不「執行」，只拿白名單裡的變數；PATH 是把缺的目錄接在後面（不蓋掉 venv）。
img3d_rp_env() {
  local f=${1:-/etc/rp_environment} line k v d
  [ -f "$f" ] || return 0
  while IFS= read -r line || [ -n "$line" ]; do
    line=${line%$'\r'}
    case "$line" in 'export '*) line=${line#export } ;; *) continue ;; esac
    k=${line%%=*}; v=${line#*=}
    [[ "$k" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
    v=${v#\"}; v=${v%\"}
    case "$k" in
      PATH) local IFS=:; for d in $v; do case ":$PATH:" in *":$d:"*) ;; *) PATH="$PATH:$d" ;; esac; done; export PATH ;;
      RUNPOD_*|IMG3D_*|CUDA_*|NVIDIA_*|LD_LIBRARY_PATH) if [ -z "${!k+x}" ]; then export "$k=$v"; fi ;;
    esac
  done < "$f"
}
# nvcc 不在 PATH 就試常見位置。找到回傳 0。
img3d_cuda_path() {
  command -v nvcc >/dev/null 2>&1 && return 0
  local d
  for d in "${CUDA_HOME:-}" /usr/local/cuda /usr/local/cuda-12.*; do
    if [ -n "$d" ] && [ -x "$d/bin/nvcc" ]; then export PATH="$PATH:$d/bin"; export CUDA_HOME="${CUDA_HOME:-$d}"; return 0; fi
  done
  return 1
}
```

`setup.sh`: replace line 80 with `img3d_rp_env; img3d_cuda_path || { echo "找不到 nvcc（CUDA 編譯工具）：PATH 和 /usr/local/cuda 都沒有。把 doctor 的輸出貼回來"; exit 1; }` (and see R1: the `pre` doctor level replaces the scattered checks at lines 78–85 and 109–113). `start.sh`: replace line 15 (`source /etc/rp_environment`) with `img3d_rp_env`, moved below the `. "$APP/envlib.sh"` line.

*Tests.* `test_settings_env` gains: a fixture file with `export PATH="/a:/usr/local/cuda/bin"`, `export RUNPOD_POD_ID="abc"`, `export EVIL="$(touch /tmp/x)"`, `export HF_HOME="/x"` → after `img3d_rp_env fixture`: `PATH` ends with the two new dirs, `RUNPOD_POD_ID=abc`, `EVIL` and `HF_HOME` unset, `/tmp/x` not created; an already-set `RUNPOD_POD_ID` is kept. `img3d_cuda_path` with `CUDA_HOME=<tmp with fake bin/nvcc>` and an empty `PATH` returns 0 and extends `PATH`.

#### A3 — TRELLIS.2 "重建外殼" produces a double shell (High)

*Evidence.* `cumesh.remeshing.remesh_narrow_band_dc` extracts the zero set of `UDF − eps` with `eps = band * scale / resolution` [SRC `CuMesh/cumesh/remeshing.py:99–100`, `:164`: "Effectively we compute the isosurface of (UDF - eps) = 0"]. An unsigned distance has that level set on **both** sides of the input surface. For a closed input (a solid object) the output is therefore two closed surfaces: one `eps` outside and one `eps` inside the original, consistently oriented away from the thin band between them (triangle winding is chosen from the sign of the crossing, `:216`, `:225`). Upstream uses exactly this call for its textured GLB with `remesh_project=0` [SRC `TRELLIS.2/app.py:503–505`, `example.py:43–45`] and never notices, because the inner surface is invisible when rendered single-sided.

With our parameters (`band = 1`, `project_back = 0`, `worker_trellis.py:144–147`), `eps ≈ 1/res` of the unit cube. At 80 mm that is a wall of about 0.16 mm at 1024 and 0.31 mm at 512, around a cavity the size of the whole object.

*What happens to it today.* `pp.repair()`:
1. `floaters`: both shells have nearly equal area, nothing is dropped.
2. `normals`: `trimesh.repair.fix_normals(m, multibody=True)` flips any body with negative volume, so the inner shell is turned outward.
3. `union` (only if manifold3d is installed, the mesh has ≤ 800 k faces, and **both** shells are valid manifolds after GPU decimation): the union of two nested outward solids is the outer one. Correct result, by accident.
4. If `union` is skipped (dual-contouring output commonly has non-manifold edges; decimation adds more): the mesh stays as two overlapping outward shells. `report()` then gives 殼數 2 and a volume close to **twice** the real one (so the price estimate doubles), and what the slicer does depends on its fill rule. If the user turned 列印前自動修補 off, the STL is the raw hollow double shell.

Also, `cm.simplify(target_faces)` runs on the double shell, so a 50 000-face budget buys a 25 000-face object.

*Fix, three parts.*

(a) **`printprep.py`: an explicit `cavities` stage**, CPU-only and unit-testable, placed after `floaters` and **before** `normals` (the orientation it needs is destroyed by `fix_normals`). It is model-agnostic: an inward-oriented closed surface inside the outer body is a sealed internal void, which is never wanted in a print.

```python
CAVITY_MAX_DROP = 0.6      # 會刪掉超過六成面積 → 方向資訊不可靠，不做

def _components(m):
    """共用頂點就算同一塊（比 face_adjacency 寬鬆：非流形邊不會把一張殼拆成好幾片）。回傳 (每個面的塊編號, 塊數)。"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = m.edges_unique
    g = coo_matrix((np.ones(len(e), dtype=bool), (e[:, 0], e[:, 1])), shape=(len(m.vertices),) * 2)
    n, vlab = connected_components(g, directed=False)
    return vlab[m.faces[:, 0]], int(n)

def _cavities(m):
    """刪掉「內層殼」：方向跟最外層相反、而且整個在最外層外框裡面的殼（封死的內部空腔）。
    TRELLIS.2 的窄帶重建一定會產生一張（UDF−eps 的等值面有內外兩張）。"""
    flab, n = _components(m)
    if n <= 1:
        return m, {"shells": n, "dropped": 0}
    tri = m.triangles
    lo = np.full((n, 3), np.inf); hi = np.full((n, 3), -np.inf)
    np.minimum.at(lo, flab, tri.min(axis=1)); np.maximum.at(hi, flab, tri.max(axis=1))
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
    out.update_faces(~np.isin(flab, drop)); out.remove_unreferenced_vertices()
    return out, {"shells": n, "dropped": len(drop), "area_frac": round(frac, 3)}

def drop_cavities(m):          # 公開：app.run_model 的 TRELLIS.2 分支直接用（不管有沒有開自動修補）
    return _cavities(m)
```

In `repair()`: `run("cavities", _cavities)` between `run("floaters", …)` and `run("normals", …)`. `STAGE_ZH["cavities"] = "刪掉內層殼"`; `repair_summary()` prints it when `dropped > 0`. `info["changed"]` already picks it up (face count changes).

(b) **`worker_trellis.py::_postprocess`**: budget for the shell that will be dropped, and never export an unbounded mesh (this is also the fix for **A7**):

```python
MAX_FACES = 2_000_000        # 面數上限 = 0 時的保險（官方 to_glb 預設也會簡化到 100 萬）
...
goal = (2 * target_faces if remesh else target_faces) if target_faces and target_faces > 0 else MAX_FACES
if cm.num_faces > goal:
    cm.simplify(int(goal))
```

Return `"capped": True` in the result when the cap applied.

(c) **`app.py::run_model`, TRELLIS.2 branch**, after `trimesh.load(raw_ply, process=False)`:

```python
cav = None
if p.get("remesh", True):
    mesh, cav = pp.drop_cavities(mesh)          # 重建外殼的副產品，跟「自動修補」開不開無關
if faces > 0 and len(mesh.faces) > faces * 1.15 and not FAKE:
    t2 = time.time(); mesh = simplify(mesh, faces); stages["simplify"] = round(time.time() - t2, 2)
return mesh, {..., "cavities": cav, "capped": r.get("capped")}
```

`write_outputs` copies `extra["cavities"]` into `meta["metrics"]`. When `capped`, `result_md` adds `- TRELLIS.2 原始網格太大，已先簡化到 200 萬面`.

*Fake mode.* `worker_trellis.py::run_fake` with `remesh=True` returns the subdivided box **plus an inverted copy scaled 0.96** (faces reversed), so the path is visible in the UI and in tests; `remesh=False` keeps the open-top box.

*Tests.* New `test_repair_drops_inner_shell`: icosphere r = 1 plus an inverted icosphere r = 0.97 → after `repair()` one shell, volume within 1 % of the outer sphere, step `cavities` with `dropped == 1`; the same with `pp._LIBS["manifold3d"] = None` (proves it no longer depends on `union`); two outward spheres side by side → `dropped == 0`; an outward sphere nested in an outward sphere → `dropped == 0` (left for `union`); a single open sheet → `skipped`. `test_trellis_worker_roundtrip` asserts two components in the fake PLY with `remesh=True`. `test_write_outputs_meta_and_candidates` (or a new `test_trellis_single_shell`): fake TRELLIS.2 generation with 自動修補 **off** still yields `result.print.shells == 1`.

*Left for the GPU session.* Whether thin open sheets (which become a slab `2·eps` thick: 0.16–0.3 mm at 80 mm) should be thickened by raising `band`. It trades detail for printability and needs real outputs to judge. The doctor reports the number of components CuMesh produces for a closed cube (code I10), which confirms or refutes this finding on real hardware in the first minute.

#### A2 — build tooling upgraded past what the image ships (Medium)

*Evidence.* `setup.sh:140`: `python -m pip install -q --upgrade pip wheel setuptools`; `:347` the same plus `ninja packaging psutil` for venv B. Latest setuptools is 84.2.1 [WEB PyPI]; `pkg_resources` was removed in 82.0.0 [WEB setuptools docs]. The image pins `setuptools==81.0.0`, `wheel==0.46.2` with the note "torch 2.12.x caps setuptools at <82" [SRC `runpod-containers/official-templates/base/requirements.txt`]. Python 3.12 venvs contain no setuptools of their own; with `--system-site-packages` the image's 81.0.0 is already visible. Six builds use `--no-build-isolation` and therefore whatever setuptools is installed: diso (mandatory; a failure aborts the whole install under `set -e`), CuMesh, FlexGEMM, o-voxel, nvdiffrast, and the flash-attn source fallback. torch 2.6.0's own `cpp_extension` does not import `pkg_resources` [SRC `cpp_extension.py@v2.6.0` imports], so this is not a certain failure; it is an unnecessary change to the one build-time dependency nobody has tested [UNVERIFIED which, if any, of the six `setup.py` files breaks].

*Fix.* Both venvs: `python -m pip install -q --upgrade pip` only. Add to the generated `constraints.txt` / `constraints2.txt` (the heredoc at `:142–146` and `:348–352`):

```python
import setuptools, wheel
print(f"setuptools=={setuptools.__version__}" if int(setuptools.__version__.split(".")[0]) < 82 else "setuptools<82")
print(f"wheel=={wheel.__version__}")
```

and install them explicitly so they are present even on an image without them: `pip install -q -c "$APP/constraints.txt" setuptools wheel`. venv B keeps `ninja packaging psutil`.

#### A4 — `diso` can build without CUDA and still pass the check (Medium)

*Evidence.* `diso/setup.py:24–26`: the CUDA sources are compiled only `if (torch.cuda.is_available() and (CUDA_HOME is not None)) or os.getenv("FORCE_CUDA", "0") == "1"`; otherwise a `CppExtension` is built and `import diso` still works. TripoSG's extractor calls `DiffDMC` on CUDA tensors [SRC `TripoSG/triposg/inference_utils.py` via `from diso import DiffDMC`]. `setup.sh:155` checks `import diso, diffusers, gradio, pymeshlab`. On the RunPod image `CUDA_HOME` resolves to `/usr/local/cuda` (see A1), so the risk there is low; on a machine with the toolkit elsewhere it is real.

*Fix.* Prefix both diso installs (`:154`, `:166`) with `FORCE_CUDA=1`. Replace the import check with a functional one, shared with the doctor (code I03):

```python
import torch, diso
from diso import DiffDMC
g = torch.linspace(-1, 1, 24, device="cuda")
x, y, z = torch.meshgrid(g, g, g, indexing="ij")
v, f = DiffDMC(dtype=torch.float32).cuda()((x * x + y * y + z * z).sqrt() - 0.6, isovalue=0.0, normalize=True)
assert len(f) > 100, "diso 沒有產生網格"
print("diso CUDA OK：", len(v), "點", len(f), "面")
```

[UNVERIFIED: the exact `DiffDMC.forward` keyword names at 0.1.4; the engineer copies the call from `TripoSG/triposg/inference_utils.py::flash_extract_geometry`, which is the call that has to work.]

#### A5 — SSH host keys change on every container start (Medium)

*Evidence.* RunPod's `/start.sh` generates host keys when they are missing [SRC `container-template/start.sh:32–52`]; they live on the container disk, which is reset on every Stop/Start and is new on every Deploy. Both scripts use `-o StrictHostKeyChecking=accept-new`, which accepts unknown hosts but **refuses changed keys**. The second session against the same `[IP]:port` fails in `ssh`, and `start.ps1:131` reports "SSH 連不上（Pod 開了嗎？金鑰有加到 RunPod 嗎？）".

*Fix.* A known-hosts file that belongs to this tool and is emptied at the start of each script run (trust on first use per run; a pod's key is meaningless across restarts anyway):

```powershell
$khFile = Join-Path $env:USERPROFILE '.img-to-3d\known_hosts'
New-Item -ItemType Directory -Force -Path (Split-Path $khFile -Parent) | Out-Null
if (Test-Path $khFile) { Remove-Item -Force $khFile }
if ($khFile -match '\s') { $khOpts = @('-o', 'UserKnownHostsFile=NUL', '-o', 'StrictHostKeyChecking=no') }   # 路徑有空白時 ssh 的 -o 不好帶引號
else { $khOpts = @('-o', "UserKnownHostsFile=$khFile", '-o', 'StrictHostKeyChecking=accept-new') }
$common = @('-i', $KeyFile) + $khOpts + @('-o', 'ServerAliveInterval=30', '-o', 'LogLevel=ERROR')
```

`LogLevel=ERROR` is the fix for **A15**. Same block in `fetch.ps1`. The connect-failure message becomes: `SSH 連不上：Pod 開了嗎？IP 和埠號是不是這次的（每次 Start 可能會換）？金鑰有加到 RunPod 嗎？`. [UNVERIFIED on Windows OpenSSH: `UserKnownHostsFile=NUL`; `-DryRun` (R4) prints the command line so it can be tried by hand.]

#### A6 — cut-out and upscale use the GPU outside the arbiter (Medium)

*Evidence.* `prep_preview` / `prep_preview_multi` are bound with `concurrency_id="prep"` (`app.py:2374`, `:2438`), generation with `"gpu"`; they run concurrently. `_alpha_birefnet` moves a Swin-L model to the GPU and runs at 1024² (`preprocess.py:185–191`); `_esrgan` likewise. TRELLIS.2 states a 24 GB minimum on a 24 GB card [SRC `TRELLIS.2/README.md:60`]. A photo uploaded while a batch is running takes a few GB at an arbitrary moment; the OOM lands in whichever side allocates next, and the user sees "顯示記憶體不足" on a generation that would have fitted.

*Fix.* `preprocess.py`: `CFG["gate"] = None`; `set_gate(lock)`; a helper

```python
@contextlib.contextmanager
def _gpu():
    g = CFG.get("gate")
    if g is None or CFG["fake_nogate"]:        # 見下
        yield 0.0; return
    t = time.time()
    with g:
        yield time.time() - t                   # 等了幾秒
```

wrapped around the real GPU sections in `cut_alpha` (inside `_LOCK`) and `maybe_upscale`. In fake mode the gate is honoured too (so it is testable); `fake_nogate` does not exist — delete that line; the gate is simply `None` until set. `app.setup_arbiter()` ends with `prep.set_gate(ARB.lock)`. `ARB.lock` is an `RLock`; generation handlers call `prep_single` *before* `ARB.use`, in the same thread, so the order is always `prep._LOCK → ARB.lock` and never the reverse (checked: `run_model` only calls `prep._get_rmbg()`, which takes neither). A preview therefore waits for the current model call (one seed of a batch, one model of a compare), not for the whole batch. `raw()` records `out["waited"]`; `advice_md` appends `（顯卡剛才在忙，等了 N 秒）` when it exceeds 2 s.

*Test.* `test_prep_waits_for_gpu`: fake app, hold `ARB.lock` in a thread for 1 s, call `prep_preview` on a new image → returns after the release, `waited ≥ 0.8`; with the lock free, `waited < 0.2`.

#### A8 — TRELLIS.2 worker is left dirty after an OOM (Medium)

*Evidence.* In low-VRAM mode each stage does `flow_model.to(self.device)` … sample … `flow_model.cpu()` with no `try/finally` [SRC `trellis2_image_to_3d.py:210–221`, `:258–269`, `:303–314`, `:347–358`, `:382–388`]. An exception in between leaves that sub-model (2–3 GB) on the GPU. `workerlib.serve` answers `oom: true` and keeps the process; `friendly_error` tells the user to retry at 512, which then has less memory than a fresh worker would.

*Fix.* `gpu_arbiter.Worker`: `self.poisoned = False`; in `call()`, when a reply has `ok: false` and `oom: true`, set `self.poisoned = True` before raising. `Arbiter.acquire()`: `if w.poisoned: self.log("…記憶體不足過，重開背景程式"); w.stop(); w.poisoned = False; self._event("restart", key)` before `ensure_loaded`. Cost: one model reload (about a minute) after an OOM, in exchange for a clean card. For in-process models, `generate_one`'s `except` calls `ARB._empty_cache()` when `is_oom(e)`.

*Test.* Extend `test_worker_oom`: after the OOM reply, the next `ARB.use("trellis")` shows `("restart", "trellis")` then `("start", "trellis")` in `ARB.events`, and a normal run succeeds once `IMG3D_FAKE_OOM` is cleared.

#### A9 — unpinned packages under our own code (Medium)

*Evidence.* `setup.sh:149–152` pins diffusers, transformers, peft, gradio and leaves `einops opencv-python-headless trimesh omegaconf scikit-image scipy jaxtyping typeguard pymeshlab` and all of Gradio's dependencies (fastapi, starlette, uvicorn, pydantic) to whatever is newest on install day. `printprep.py`, `render.py`, `preprocess.py` and the UI are the only code that *has* been tested, with: numpy 1.26.4, trimesh 5.2.1, scipy 1.17.1, scikit-image 0.26.0, pymeshlab 2025.7.post1, pillow 11.3.0, opencv-python-headless 4.11.0.86, gradio 5.50.0, gradio_client 1.14.0, pydantic 2.12.3, fastapi 0.163.1, starlette 0.52.1, uvicorn 0.54.0, huggingface_hub 0.36.2, pymeshfix 0.18.1, manifold3d 3.5.4, libigl 2.6.3 [SRC test venv `pip list`]. `opencv-python-headless` ≥ 4.12 requires numpy ≥ 2, so today's resolver has to backtrack against `numpy<2` to find 4.11 [UNVERIFIED exact bound; the tested 4.11.0.86 sidesteps it].

*Fix.* `setup.sh` writes `$APP/pins-a.txt` from a heredoc (it must be inside a `.sh`: `start.ps1` uploads only `*.py`/`*.sh`) and passes it as a second constraints file:

```
numpy==1.26.4
trimesh==5.2.1
scipy==1.17.1
scikit-image==0.26.0
pymeshlab==2025.7.post1
pillow==11.3.0
opencv-python-headless==4.11.0.86
gradio_client==1.14.0
pydantic==2.12.3
fastapi==0.163.1
starlette==0.52.1
uvicorn==0.54.0
huggingface_hub==0.36.2
einops==0.8.2
omegaconf==2.4.0
jaxtyping==0.3.11
typeguard==4.6.0
```

The engineer regenerates this list from the venv in which `tests/test_fake.py` passes at the time of implementation (same package names; `pip freeze`), so the pins are by construction the tested ones. The pinned install is tried first; **on failure it retries without `pins-a.txt` and warns** (`固定版本裝不起來，改裝最新版；把這段訊息存起來回報`) — the pins were validated on Python 3.13 here and the pod is 3.12 [SRC `Dockerfile:259–262`], so a missing wheel must not abort a mandatory step. venv B: add `-c` pins for `trimesh`, `pillow`, `opencv-python-headless` only (the rest of that stack has no tested versions to pin to).

At the end of `setup.sh`, after the fingerprint: `"$VENV/bin/pip" freeze > "$APP/freeze-a.txt"`; the same for venv B into `freeze-b.txt` if it exists. They go into the log bundle. After the first fully working install, those two files are the real lock; copying them back into the repo as constraints is a follow-up (§12).

#### A10 — one environment for the app, whatever started it (Medium)

*Evidence.* Started by `start.ps1` over SSH, `start.sh` sources `/etc/rp_environment` and so inherits the image's `HF_HUB_ENABLE_HF_TRANSFER=1`, `HF_XET_HIGH_PERFORMANCE=1`, `PIP_CACHE_DIR=/workspace/.cache/pip/`, `HF_HOME` [SRC `official-templates/base/Dockerfile:46–59`]; `setup.sh`, in the same SSH session, does not. Started by `boot.sh` from the template start command, the process has the Docker `ENV` directly. So downloads during setup use one transfer backend and any first-use download at run time (for example an encoder that a Hunyuan `config.yaml` names by `version:`, or a TRELLIS.2 sub-model in another repo) uses another. `hf_transfer==0.1.9` is in the image [SRC `base/requirements.txt`] and visible through `--system-site-packages`, so this probably works; it is one more untested combination. Also, `source` on that file executes it: a value containing `$(…)` or a backtick runs.

*Fix.* A1 already replaces `source` with the whitelist parser. In `envlib.sh` add `img3d_app_env` and call it from `setup.sh`, `start.sh`, `doctor.sh`:

```bash
img3d_app_env() {            # 需要 WS 已設好
  export HF_HOME="$WS/hf-cache"
  export HF_HUB_ENABLE_HF_TRANSFER=0          # 安裝和執行都用同一種下載方式（內建的；慢一點但少一個變數）
  export TRITON_CACHE_DIR="$WS/cache/triton"
  export PYTHONUNBUFFERED=1
  unset PIP_CACHE_DIR                          # 不要把 pip 快取堆在雲端硬碟上
  if [ -s "$WS/img-to-3d/hf_token.txt" ]; then HF_TOKEN="$(tr -d '\r\n ' < "$WS/img-to-3d/hf_token.txt")"; export HF_TOKEN; fi
}
```

and delete the corresponding lines in `setup.sh:100–108` and `start.sh:42`, `:46–50` (keep the "權杖：有／沒有" echo in `setup.sh`).

#### A11 — `ninja` not found during venv B builds (Low)

*Evidence.* torch's `BuildExtension` tests `ninja --version` on `PATH` and otherwise warns and uses "the slow distutils backend" [SRC `cpp_extension.py@v2.6.0:520–530`, `:1932–1939`]. `setup.sh` calls `"$PIP2"` by absolute path and never activates venv B. *Fix:* first line of `step_trellis` (it already runs in a subshell): `export PATH="$VENV2/bin:$PATH"`. For venv A add `ninja` to the first `pip install` (the venv is activated there).

#### A12 — password must not be optional (Low; needed for §7)

`app.py::main`: when not `--fake` and `pw` is empty and `args.host` is not `127.0.0.1`/`localhost`: log `沒有設密碼（IMG3D_PASSWORD），不啟動：網址是公開的。用 start.sh 啟動會自動產生密碼` and `sys.exit(2)`. `--fake` keeps today's behaviour (the tests rely on it). *Test:* `test_refuses_open_bind` runs `app.py` as a subprocess with `IMG3D_REQUIRE_PASSWORD=1` in fake mode (the switch forces the check so it can be tested without a GPU) and asserts exit code 2 and the message.

#### A13 — nvdiffrast stub (Low)

In the heredoc at `setup.sh:437–443`: `if name.startswith("__"): raise AttributeError(name)` before the `ImportError`.

#### A14 — TripoSG ignores a cut-out whose alpha is "not valid" (Low)

*Evidence.* `TripoSG/scripts/image_process.py:25–32`: the alpha channel is used only if at least 1 % of pixels fall in the lowest histogram bin **and** 1 % in the highest; otherwise `rmbg_net` segments the RGB again (`:64–67`, `:75–`). Our cut-out keeps the original RGB under the transparent pixels, so the fallback segments the original photo with RMBG-1.4 and ignores BiRefNet and the rescue controls. It triggers when the subject fills > 99 % of the frame (tight crops, upscaled crops of a subject touching all edges).

*Fix.* `app.store_input()` (and `prepare_input`, `refine_entry` reads the saved file so needs nothing): before saving `cutout.png`, if the fully transparent fraction is under 3 %, pad the RGBA with a transparent border of 10 % of the longer side on every side (`ImageOps.expand(rgba, border, fill=(255, 255, 255, 0))`). All three models crop to the alpha bounding box themselves [SRC `image_process.py:103–113`; `hy3dshape/preprocessors.py::recenter`; `trellis2_image_to_3d.py:152–158`], so padding changes nothing else. *Test:* a fully opaque-subject image → saved cut-out has ≥ 3 % alpha-0 pixels and the same subject bbox content.

#### A16, A17

A16: add to README "版本與授權": `diso 0.1.4（TripoSG 取出網格用）：CC BY-NC 4.0，非商業`. [SRC `diso/setup.py:79`]. A17 is fixed by R2 (`install.sh` logs to `setup.log`).

### 2.4 Checked and found consistent (no change needed)

These were open or [UNVERIFIED] in earlier specs and are now confirmed from source. They are listed so nobody re-audits them.

1. **The image is a `devel` image with `nvcc`** (`nvidia/cuda:…-cudnn-devel-ubuntu22.04`), `python`/`python3` → **Python 3.12** in `/usr/local/bin`, with `python3.12-venv` and `-dev` installed; torch 2.6.0 comes from the **cu126** index into that interpreter [SRC `base/docker-bake.hcl:67`, `base/Dockerfile:215–218`, `:259–262`, `pytorch/docker-bake.hcl:70`]. So `python3 -m venv --system-site-packages` sees torch, as `setup.sh` assumes.
2. **`TORCH_CUDA_ARCH_LIST` is honoured** by diso, CuMesh, FlexGEMM and o-voxel: all four build with torch's `CUDAExtension`/`BuildExtension` [SRC each `setup.py`]; `8.6;8.9` are valid arch strings in torch 2.6.0 [SRC `cpp_extension.py@v2.6.0:2046–2049`]. nvdiffrast is never executed.
3. **The flash-attn prebuilt wheel exists** for this image: `v2.7.4.post1` has `+cu12torch2.6cxx11abi{TRUE,FALSE}-cp312-cp312-linux_x86_64.whl` (and cp39–cp313) [WEB release asset list]. `install_attn` builds exactly that name from the running torch's ABI flag.
4. **TripoSG**: `run_triposg(pipe, image_input, rmbg_net, seed, num_inference_steps, guidance_scale, faces)` matches `app.py:773–775`; a path to an RGBA PNG with valid alpha is used as-is and cropped/padded the official way [SRC `scripts/inference_triposg.py:24–47`, `image_process.py`]. `TripoSGPipeline.from_pretrained(dir).to("cuda", torch.float16)` is upstream's own line (`:97`). `_alpha_rmbg` indexes the RMBG output the same way upstream does (`result[0][0]`).
5. **Hunyuan3D-2mv**: `from_pretrained(repo, subfolder, variant="fp16", device, dtype)` with the default `use_safetensors=True` → `model.fp16.safetensors` under `$HY3DGEN_MODELS/tencent/Hunyuan3D-2mv/hunyuan3d-dit-v2-mv/` [SRC `hy3dgen/shapegen/pipelines.py:201–230`, `utils.py:89–126`], which is where `setup.sh:195–196` puts it. A `{"front": PIL, "left": PIL, …}` dict is the documented input of `MVImageProcessorV2` [SRC `preprocessors.py:120–160`]. `pipe.to("cpu")`/`.to("cuda")` move vae/model/conditioner (`:300–311`).
6. **Hunyuan3D-2.1**: default `use_safetensors=False` → `model.fp16.ckpt` (asserted by `setup.sh:226`); the inference import graph needs only `timm` beyond the main venv — `pytorch_lightning`, `torchdiffeq`, `rembg` are imported only by training/visualisation modules that `hy3dshape/__init__.py` does not load [SRC import trace of `hy3dshape/{__init__,pipelines,postprocessors,preprocessors}.py`, `models/**`, `utils/{__init__,misc,utils}.py`]. `pipe.vae.enable_flashvdm_decoder(enabled, adaptive_kv_selection, topk_mode, mc_algo)` exists with those names (`models/autoencoders/model.py:218–235`); `"mc"` is a valid key. The flow-matching `__call__` accepts every keyword `app.py:800–802` passes (`pipelines.py:691–710`).
7. **TRELLIS.2**: `trellis2/__init__.py` imports `renderers` lazily, so no renderer dependency is pulled in; the only third-party imports on the shape path are easydict, cumesh, flex_gemm, o_voxel (→ cv2, trimesh, plyfile, zstandard, nvdiffrast), all installed. `Trellis2ShapeOnly.model_names_to_load` is honoured by the base loader (`pipelines/base.py:41–42`); the subclass `from_pretrained` only reads keys present in any `pipeline.json` (`trellis2_image_to_3d.py:89–117`); replacing the remover class on `trellis2.pipelines.rembg` works because the pipeline resolves it with `getattr(rembg, name)` at load time (`:105`). `_run_shape` reproduces `run()` (`:536–591`) minus texture, with the same positional arguments to `sample_shape_slat_cascade` (`:277–288`). Sampler keys `steps`, `guidance_strength`, `guidance_rescale`, `rescale_t` are the ones upstream's demo passes [SRC `app.py:376–385`] with the same defaults (12 / 7.5 / 0.7 / 5.0 and 12 / 7.5 / 0.5 / 3.0, `:539–548`). The worker's `check_alpha` threshold (204) equals the pipeline's bbox threshold `alpha > 0.8 * 255` (`:152`). The Z-up → Y-up conversion is upstream's (`o_voxel/postprocess.py:311–312`).
8. **CuMesh**: `init`, `fill_holes(max_hole_perimeter=)`, `read`, `num_faces` (property), `simplify(target_num_faces)`, `cuBVH(V, F)`, `remeshing.remesh_narrow_band_dc(vertices, faces, center, scale, resolution, band, project_back, bvh)` all exist with those names; float32 vertices / int32 faces are asserted (`remeshing.py:64–66`) and are what `cm.read()` returns to upstream's identical call.
9. **Z-Image**: `ZImagePipeline` at diffusers v0.36.0 has `model_cpu_offload_seq` and every keyword `worker_t2i.py:57–64` passes [SRC `git show v0.36.0:…/pipeline_z_image.py:138`, `:295–317`].
10. **spandrel 0.4.1**: `ModelLoader().load_from_file`, `.eval()/.half()/.cuda()/.cpu()`, `.supports_half`, and `__call__` under `torch.inference_mode()` [SRC `spandrel/__helpers/model_descriptor.py:334–379`, `:446`], so `_esrgan` needs no `no_grad` of its own.
11. **Stop calls**: `runpodctl pod stop <id>` and the legacy `runpodctl stop pod <id>` both exist [SRC `runpodctl/cmd/pod/stop.go:13`, `cmd/legacy/legacy.go:69`]; REST v2 as in `spec-tier2.md` §1.
12. **`setup.sh` control flow**: `( set -e; "$fn" )` after `set +e` is not in a conditional context, so `-e` is effective inside optional steps; `"${again[@]}"` on an empty array is safe under `set -u` on bash 5.1 (Ubuntu 22.04).

---

## 3. R1 — doctor, self-test and log bundle

### 3.1 Shape

- **`pod/doctor.py`**: standard library only, runs with the system `python3` before any venv exists. Every check is a function `check_xxx(ctx) -> Row | list[Row]`; `Row = (code, status, text, hint)` with `status` in `ok / warn / fail / skip`. `ctx` carries the paths (from `IMG3D_WS`, default derived from the script location as in §7.1), a command runner `ctx.run(argv, timeout) -> (rc, stdout+stderr)`, and `ctx.py_a` / `ctx.py_b` (venv interpreters or `None`). Tests inject a fake runner and a temp tree. No check may raise: the dispatcher wraps each in `try/except` and turns an exception into a `fail` row with the first line of the error.
- **`pod/doctor.sh`**: thin launcher. `sed`-safe (no bashisms beyond what `boot.sh` uses), sources `envlib.sh`, calls `img3d_rp_env; img3d_cuda_path; img3d_app_env`, picks `python3`, runs `doctor.py "$@"`, and tees to `$APP/doctor.log` (appending, with a dated header). Exit code 0 unless `--strict`.
- **`pod/selftest.py`** + `app.py --selftest LEVEL`: the GPU levels. `app.main()` gains `--selftest {load,gen}` and `--selftest-models a,b`; when given it does exactly what `main()` does up to and including `setup_arbiter()` (so `detect_models`, `prep.configure`, the same loaders, the same `gpu.Worker` objects), **skips** `setup_notifier`, `setup_guard`, `build_ui`, and calls `selftest.run(app_module, level, only)`. The point is that the self-test exercises `prep_single → generate_one / run_multi / ARB.use("t2i")`, the code the page uses, not a second implementation that can drift.

Levels:

| Command | Needs | Time | Runs |
|---|---|---|---|
| `doctor.sh pre` | nothing installed | seconds | E-codes. Called by `setup.sh` as its first step; blocking failures stop the install before anything is downloaded |
| `doctor.sh` (= `quick`) | install | < 1 min, no VRAM beyond tiny tensors | E + I codes. Called at the end of `setup.sh`; also the page's 自我檢查 button |
| `doctor.sh load` | install, GPU | 3–6 min | + L codes (`app.py --selftest load`) |
| `doctor.sh gen` | install, GPU | 5–12 min | + G codes (`app.py --selftest gen`) |
| `doctor.sh all` | | | everything above |
| `doctor.sh bundle` | — | seconds | writes the log bundle (§3.5) and prints its path |

`load` and `gen` refuse to run while `app.py` is serving (`pgrep -f "$APP/app.py"` without `--selftest`) unless `--force`: they need the card. `install.sh` runs them before `start.sh` (§4.1).

### 3.2 Output format

One line per check, to stdout and `doctor.log` (UTF-8):

```
===== 圖片轉 3D 自我檢查 2026-12-02 21:14（quick）=====
✔ [E01] 平台：RunPod（Pod abc123xyz）
✔ [E06] 顯卡 0：RTX 4090，24 GB，compute capability 8.9，驅動 570.86
✘ [E09] 找不到 nvcc（CUDA 編譯工具）：PATH 和 /usr/local/cuda 都沒有 → 把這一行貼回來
⚠ [E14] Hugging Face 權杖：有，但還沒有 DINOv3 的使用權（HTTP 403）→ TRELLIS.2 會跳過；到模型頁同意授權後重跑 start.ps1
– [I08] 第二套環境：沒安裝（略過）
…
===== 結果：18 項通過、1 項要注意、1 項有問題 =====
有問題的：E09
```

Rules: codes are stable identifiers (never renumbered; new checks get new numbers); the text states the measured value; a `fail` or `warn` always ends with `→` and a next action in Chinese; no tracebacks (the detail goes to `doctor.log` under the line, indented, at most 15 lines). The last block repeats the failing codes so a phone screenshot of the end is enough.

### 3.3 Checks

**E — environment (stdlib + shell commands; valid on any Linux box)**

| Code | Check | fail / warn rule |
|---|---|---|
| E01 | Platform: RunPod (pod id) or 一般 Linux主機 (`platform_info.detect()`, §7.2) | never fails |
| E02 | OS release, user, is root | warn when not root on RunPod |
| E03 | Install root exists and is writable; is it a mount (`findmnt`) | fail if missing or read-only |
| E04 | Free disk on the root | before install: fail < 60 GB, warn < 100 GB; after: report only |
| E05 | System RAM | fail < 24 GB, warn < 48 GB |
| E06 | One row per GPU: index, name, VRAM, compute capability, driver (`nvidia-smi --query-gpu=index,name,memory.total,compute_cap,driver_version --format=csv,noheader,nounits`) | fail if no GPU / no `nvidia-smi` |
| E07 | Per GPU: usable by the installed torch? (`cap` major < 12 for torch 2.6; when torch imports, compare with `torch.cuda.get_arch_list()`) | fail only if **no** GPU is usable; unusable extra cards are `warn` |
| E08 | Per usable GPU: which models fit, from one table `VRAM_NEED_GB = {"triposg": 8, "hunyuan2mv": 8, "hunyuan21": 12, "t2i": 16, "trellis2": 24}` [SRC upstream READMEs; t2i from diffusers docs] | warn listing models below the stated need, e.g. `20 GB：TRELLIS.2 官方要求 24 GB，可能要用 512` |
| E09 | `nvcc` found (after `img3d_cuda_path`), version; major must be 12 for a cu12x torch | fail if missing; warn if major ≠ torch's CUDA major |
| E10 | `python3` version, `venv` importable, `Python.h` present (`sysconfig.get_paths()["include"]`) | warn if not 3.10–3.12; fail if no `venv` |
| E11 | System torch: version, CUDA build, `torch.cuda.is_available()` (subprocess, 60 s) | RunPod: fail if absent or not 2.6.x (the venvs are built on it). Generic: `skip` with "這台要自己裝 torch（還沒支援）" |
| E12 | `gcc`, `g++`, `git`, `curl` present | fail if missing |
| E13 | Reachability, 8 s each: `github.com`, `huggingface.co`, `pypi.org`, `gitlab.com` (Eigen submodule) | warn per host |
| E14 | HF token present; with a token, `HEAD https://huggingface.co/<dinov3 name>/resolve/main/config.json` → 200 / 401 / 403 | warn (TRELLIS.2 optional) |
| E15 | `env-fingerprint.txt` vs. now | fail on mismatch (same rule as `boot.sh`); skip if not installed |
| E16 | `libOpenGL.so.0` in `ldconfig -p` | warn |
| E17 | Telegram configured (file or env); nothing is sent | never fails |
| E18 | Auto-stop prerequisites on RunPod: pod id found, `runpodctl` on `PATH`, a key found (pod-scoped / user file). **No API call** | warn if it would be `unavailable` |

`pre` = E01–E14 with the "before install" thresholds. Blocking for `setup.sh`: E03, E06, E07, E09, E10, E11, E12. `setup.sh` lines 78–85 and the Blackwell guard at 109–113 are replaced by `python3 "$APP/doctor.py" pre --strict --only-blocking || exit 1` (the rows it prints are the explanation); the `nvidia-smi`, `python3 --version`, `free`, `df` echo lines stay as they are informative in the log.

**I — install state (each probe is a subprocess of the relevant venv interpreter with a 90 s timeout; a crash or hang becomes a `fail` row, not a dead doctor)**

| Code | Check |
|---|---|
| I01 | Stamp files present (table: main, hy, hy21, printprep, birefnet, esrgan, igl, venv2, trellis ext, weights ×5) and `setup-result.txt` lines |
| I02 | venv A imports with versions: torch (same as system), numpy (`< 2`), diffusers 0.33.1, transformers 4.51.3, gradio 5.50.0, trimesh, scipy, skimage, cv2, pymeshlab, timm; one row, failing names listed |
| I03 | diso builds a mesh **on CUDA** (snippet in A4) |
| I04 | pymeshlab decimation works (icosphere 5 120 → 1 000 faces): proves `libOpenGL` at run time |
| I05 | pymeshfix / manifold3d / libigl functional (the three snippets already in `setup.sh`, moved to `doctor.py` and called from both) |
| I06 | Upstream checkouts: `git rev-parse HEAD` of TripoSG, Hunyuan3D-2, Hunyuan3D-2.1, TRELLIS.2, CuMesh, FlexGEMM equals the pins; then the **contract check** (§5) against those trees |
| I07 | Weights: per model, required files exist and total size ≥ a floor (TripoSG `model_index.json` + component folders; RMBG-1.4; 2mv `config.yaml` + `model.fp16.safetensors`; 2.1 `config.yaml` + `model.fp16.ckpt`; BiRefNet `*.safetensors` + `REVISION.txt`; Real-ESRGAN SHA-256; Z-Image folders from `model_index.json`; TRELLIS.2 `pipeline.json` + the five `.json/.safetensors` pairs locally or in the HF cache; DINOv3 snapshot in `$HF_HOME`). Sizes are printed: they fill in the [UNVERIFIED] size rows of `docs/spec.md` |
| I08 | venv B imports: transformers 4.57.6 with `DINOv3ViTModel`, diffusers 0.36.0 with `ZImagePipeline`, numpy `< 2`, `attn_backend` file content |
| I09 | The attention backend works on CUDA: `flash_attn.flash_attn_func` (or `xformers.ops.memory_efficient_attention`) on a `(1, 64, 4, 32)` fp16 tensor |
| I10 | CuMesh works on CUDA: unit cube → `init` → `fill_holes` → `remesh_narrow_band_dc(resolution=64, band=1, project_back=0)` → `get_connected_components` / `read_connected_components` → `simplify(2000)`. Prints the component count. **Expected: 2** (see A3); any other number is reported as `warn` with the number |
| I11 | `import flex_gemm, o_voxel`; nvdiffrast is real or the stub |
| I12 | `.build-arch` of each venv contains this card's capability |
| I13 | Reads `config.yaml` of 2mv and 2.1 (PyYAML in venv A): every `target:` resolves with `importlib.util.find_spec` on its module (no import of model code), and whether the conditioner names an encoder by `version:` (→ "第一次載入會另外下載 facebook/dinov2-…") or carries an inline `config:`. Resolves the [UNVERIFIED] note in `docs/spec.md` §2.1 |
| I14 | Prints `pipeline.json`: the `models` map (local vs. other repo), `image_cond_model`, `rembg_model.name`, `low_vram`, `default_pipeline_type` |

**L — load (inside `app.py --selftest load`; every row has seconds, VRAM after, process RSS after)**

L01 BiRefNet on GPU on the test image (mask is 1–99 % foreground); L02 RMBG-1.4; L03 Real-ESRGAN ×2 on a 64 px tile; L04 `ARB.use("triposg")`; L05 `"hy2mv"`; L06 `"hunyuan21"`; L07 `"trellis"` (worker `load`); L08 `"t2i"` (worker `load`); L09 swap back to `"triposg"` (seconds to move, proves CPU parking); L10 `HF_HOME` growth during the level (bytes downloaded at first load — hidden downloads become visible here, not on the phone).

**G — generate (inside `app.py --selftest gen`; draft presets; every row has seconds per stage, VRAM peak, raw/final faces, shells, watertight, bbox ratio, gallery id)**

G01 TripoSG; G02 Hunyuan3D-2.1 (reports whether FlashVDM was really on); G03 Hunyuan3D-2mv with three views; G04 TRELLIS.2 `512`, remesh on (reports `res`, components dropped by `cavities`, final shells — must be 1); G05 TRELLIS.2 `1024_cascade` — an OOM here is a **warn** with the peak, not a fail, and the hint says the default should become 512 on this card; G06 Z-Image-Turbo one 1024² image (seconds; the file is kept); G07 the print pipeline on G01's mesh at 80 mm: repair steps, `printable`, STL written and re-read.

Inputs: `IMG3D_SMOKE_IMAGE` / `IMG3D_SMOKE_MV_DIR` if set; else the examples the upstream clones already contain — `TripoSG/assets/example_data/*.png` (first by name) and `Hunyuan3D-2/assets/example_mv_images/1/{front,left,back}.png` [SRC both exist at the pinned commits]; else (and always in fake mode) a Pillow-drawn object on white from `selftest.synthetic_image()`. Results are written as **real gallery entries** with `title = "自我測試"`, `candidate = True`, `selftest = True`, so the user can open them on the phone and answer the one thing no script can: is it the right way up (README item 3/4). They disappear with "刪除未選的候選". They also seed `typical_secs`, so the plan line shows a real time estimate from the first use.

`selftest.run()` writes `$APP/selftest.json` (the rows, plus GPU name and versions) and touches `$APP/.selftest-done`.

### 3.4 In the page and from the PC

- `app.py`, 其他設定 accordion: button `自我檢查（約 1 分鐘）` → `run_doctor()` runs `doctor.sh quick` as a subprocess (timeout 180 s, `concurrency_id="cpu"`) and shows the output in a `gr.Markdown` code block; button `下載紀錄包` → `make_bundle()` runs `doctor.sh bundle --out <OUT_DIR>/_tmp` and returns the path to a `gr.File` (already under `allowed_paths`). When a generation fails on the phone, the page itself can now produce what needs to be pasted back. `friendly_error`'s "把最後幾行複製下來回報" becomes "到最下面「其他設定」按「下載紀錄包」".
- `start.ps1 -Doctor <pre|quick|load|gen|all>`: uploads `pod\*.py`, `pod\*.sh` as now, fixes line endings, runs `bash <app>/doctor.sh <level>` **instead of** the install, and exits. `fetch.ps1 -Bundle`: runs `doctor.sh bundle`, downloads the one file to `%USERPROFILE%\.img-to-3d\bundles\` (not Nextcloud) and prints the path.

### 3.5 Log bundle

`doctor.sh bundle [--out DIR]` → `DIR/img3d-bundle-YYYYmmdd-HHMM.tar.gz` (default `DIR` = `$APP`), built by `doctor.py` with `tarfile`:

`doctor.log`, `selftest.json`, `setup.log` (last 3 000 lines), `setup-result.txt`, `boot.log` (last 500), `app.log` (last 3 000), `worker-trellis.log`, `worker-t2i.log` (last 1 500 each), `env-fingerprint.txt`, both `.build-arch`, `constraints*.txt`, `pins-a.txt`, `freeze-a.txt`, `freeze-b.txt`, `attn_backend`, `prefs.json`, `settings.env`, a fresh `nvidia-smi` and `nvidia-smi -q` (first 200 lines), `df -h`, `free -g`, `du -sh` of each weights folder, and `metas.json` = for the newest 20 gallery entries only `id`, `model`, `params`, `metrics`, `repair.steps`, `result.print` (no images, no prompts).

Never included: `hf_token.txt`, `telegram.json`, `runpod_key.txt`, `password.txt`. Every text member is passed through `redact()` line by line: `hf_[A-Za-z0-9]{20,}` → `hf_***`; `\b\d{6,}:[A-Za-z0-9_-]{30,}` → `***:***` (Telegram); `rpa_[A-Za-z0-9]{20,}` → `rpa_***`; `(RUNPOD_API_KEY|HF_TOKEN|IMG3D_TG_TOKEN|IMG3D_PASSWORD|PUBLIC_KEY)=\S+` → `\1=***`; the literal content of `password.txt` if it occurs; `密碼：\S+` → `密碼：***`.

### 3.6 `--fake` and tests

`doctor.py --fake` uses fixture command output instead of running anything (the runner returns canned text keyed by `argv[0]`), and I-checks that need a venv use `sys.executable`. Fixtures (in the test file): RunPod 4090; the user's server (`0, RTX 3080, 20480, 8.6` ×2 and `2, RTX 5060 Ti, 16311, 12.0`); no GPU; no `nvcc`.

New tests in `tests/test_fake.py`:
- `test_doctor_rows_and_codes`: `pre` on the RunPod fixture → all E-codes present once, summary line counts match, exit 0; the "no nvcc" fixture → `✘ [E09]`, a `→` hint, and exit 1 with `--strict --only-blocking`.
- `test_doctor_mixed_gpus`: the server fixture → three E06 rows; E07 `ok` for both 3080s, `warn` for the 5060 Ti naming it; E08 warns about TRELLIS.2 on 20 GB; no fail.
- `test_doctor_never_raises`: a runner that raises for every command → every row is `fail`, the process still prints a summary.
- `test_doctor_install_state`: temp tree with some stamps and a wrong git commit → I01 lists them, I06 fails naming the repo.
- `test_bundle_redaction`: plant a fake HF token, Telegram token, RunPod key and the password in `app.log`/`setup.log` → none of the four strings occurs anywhere in the extracted tar; the four secret files are absent; expected members present.
- `test_selftest_fake`: `app.py --fake --selftest gen` as a subprocess with a temp `OUT_DIR` → exit 0, `selftest.json` has G01–G07 rows all `ok` (G05 `ok` in fake), gallery has entries titled 自我測試 with `candidate` and `selftest`, G04 reports 1 shell and 1 dropped cavity.
- `test_selftest_one_failure_continues`: with `IMG3D_FAKE_CRASH=1` → the TRELLIS rows are `fail` with a Chinese reason, the others `ok`, exit 0.
- Playwright (`--fake`, iPhone 13): 其他設定 → 自我檢查 shows a block containing `[E01]`; 下載紀錄包 yields a `.tar.gz` download.

---

## 4. R2 — install robustness

### 4.1 `pod/install.sh` (new): logged, detached, re-attachable

Today `start.ps1` holds one SSH command open for 30–60 minutes; if the PC sleeps or Wi-Fi drops, `setup.sh` gets SIGHUP mid-compile, and its output was only ever on that console.

```bash
#!/usr/bin/env bash
# 安裝＋自我測試＋啟動。輸出寫進 setup.log；SSH 斷線不會中斷；重跑會接回正在跑的那一次。
#   install.sh            （start.ps1 呼叫）開始或接上，跟著輸出到結束，結束代碼 = 安裝的結束代碼
#   install.sh --inner    真正做事的那一個（背景、脫離終端機）
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
LOG=$HERE/setup.log; LOCK=$HERE/.install.lock; PIDF=$HERE/.install.pid; RCF=$HERE/.install.rc
if [ "${1:-}" = "--inner" ]; then
  exec 9>"$LOCK"; flock -n 9 || exit 0
  echo $$ > "$PIDF"; rm -f "$RCF"
  echo; echo "===== $(date '+%F %T') 安裝開始 ====="
  rc=0
  bash "$HERE/setup.sh" || rc=$?
  if [ $rc -eq 0 ] && [ ! -f "$HERE/.selftest-done" ] && [ "${IMG3D_SKIP_SELFTEST:-0}" != 1 ]; then
    bash "$HERE/doctor.sh" all || true            # 第一次安裝：真的用顯卡跑一輪（約 10 分鐘），有問題照樣往下啟動
  fi
  if [ $rc -eq 0 ]; then bash "$HERE/start.sh" || rc=$?; fi
  echo "===== $(date '+%F %T') 結束（代碼 $rc）====="
  echo $rc > "$RCF"; exit $rc
fi
exec 8>"$LOCK"
if flock -n 8; then
  flock -u 8; exec 8>&-
  off=$(stat -c %s "$LOG" 2>/dev/null || echo 0)
  rm -f "$RCF" "$PIDF"
  setsid nohup bash "$HERE/install.sh" --inner >> "$LOG" 2>&1 < /dev/null &
  for _ in $(seq 1 50); do [ -s "$PIDF" ] && break; sleep 0.1; done
else
  exec 8>&-
  echo "已經有一個安裝在跑，接上它的輸出…"
  off=$(( $(stat -c %s "$LOG" 2>/dev/null || echo 0) - 4000 )); [ "$off" -lt 0 ] && off=0
fi
pid=$(cat "$PIDF" 2>/dev/null || echo "")
if [ -n "$pid" ]; then tail -c +$((off + 1)) -f "$LOG" --pid="$pid"; else tail -c +$((off + 1)) "$LOG"; fi
[ -f "$RCF" ] && exit "$(cat "$RCF")"
exit 1
```

`start.ps1`'s remote command becomes `sed -i 's/\r$//' <app>/*.sh && bash <app>/install.sh` (plus `IMG3D_SKIP_SELFTEST=1` in front when `-SkipSelfTest` is given). If the session drops, running `start.ps1` again re-attaches. `setup.sh` and `start.sh` are otherwise unchanged in how they are called; `boot.sh` keeps calling `start.sh` directly.

The automatic first-install self-test costs about ten minutes of GPU time once. It is on by default because it converts the 20-item manual checklist into a table in `setup.log`, pre-warms the FlexGEMM autotune cache and any hidden first-load download, and happens while the user is still at the PC. `-SkipSelfTest` exists; `.selftest-done` makes later runs skip it; `start.ps1 -Doctor gen` re-runs it on demand.

*Test.* `test_install_wrapper` (skip without `bash`/`flock`): temp dir with stub `setup.sh` (prints three lines, sleeps 1 s, exits with `$STUB_RC`), stub `doctor.sh`, stub `start.sh`, real `install.sh` and `envlib.sh`: (1) output contains the stub lines and the exit code equals `STUB_RC` for 0 and 3; (2) `start.sh` is not run when setup fails; (3) a second `install.sh` started while the first is running prints "接上" and ends with the same code; (4) killing the outer process with SIGHUP leaves the inner one running to completion (`.install.rc` appears, `setup.log` has the end marker).

### 4.2 Pins, freeze, environment

Specified in A2 (build tooling), A9 (`pins-a.txt`, `freeze-*.txt`), A10 (`img3d_app_env`), A11 (`ninja`), A4 (`FORCE_CUDA`, functional diso check). `setup.sh` ends by running `doctor.sh quick` so `setup.log` closes with the table.

### 4.3 `bash -n` in the tests

`test_shell_syntax`: `bash -n` on every `pod/*.sh` (and `shellcheck -S error` when `shellcheck` is on `PATH`; printed as skipped otherwise). `setup.sh` has never been executed anywhere; this at least proves it parses.

---

## 5. R3 — upstream contract check

`pod/upstream_contract.py` (stdlib; uploaded with the other `.py` files): a table of the upstream callables this project depends on and the parameter names it passes, plus a checker that parses the source files with `ast` (no import, so it works when the environment is broken, and here without torch).

```python
# (repo key, 相對路徑, 類別或 None, 函式, 我們會傳的參數名)
CONTRACTS = [
    ("triposg", "scripts/inference_triposg.py", None, "run_triposg",
     ["pipe", "image_input", "rmbg_net", "seed", "num_inference_steps", "guidance_scale", "faces"]),
    ("triposg", "scripts/image_process.py", None, "prepare_image", ["image_path", "bg_color", "rmbg_net"]),
    ("hunyuan2", "hy3dgen/shapegen/pipelines.py", "Hunyuan3DDiTPipeline", "from_pretrained",
     ["model_path", "device", "dtype", "variant", "subfolder"]),
    ("hunyuan2", "hy3dgen/shapegen/pipelines.py", "Hunyuan3DDiTFlowMatchingPipeline", "__call__",
     ["image", "num_inference_steps", "guidance_scale", "generator", "octree_resolution", "num_chunks", "output_type"]),
    ("hunyuan21", "hy3dshape/hy3dshape/pipelines.py", "Hunyuan3DDiTPipeline", "from_pretrained",
     ["model_path", "device", "dtype", "variant", "subfolder"]),
    ("hunyuan21", "hy3dshape/hy3dshape/pipelines.py", "Hunyuan3DDiTFlowMatchingPipeline", "__call__",
     ["image", "num_inference_steps", "guidance_scale", "generator", "octree_resolution", "num_chunks", "output_type"]),
    ("hunyuan21", "hy3dshape/hy3dshape/models/autoencoders/model.py", "VectsetVAE", "enable_flashvdm_decoder",
     ["enabled", "adaptive_kv_selection", "topk_mode", "mc_algo"]),
    ("trellis2", "trellis2/pipelines/trellis2_image_to_3d.py", "Trellis2ImageTo3DPipeline", "sample_sparse_structure",
     ["cond", "resolution", "num_samples", "sampler_params"]),
    ("trellis2", "trellis2/pipelines/trellis2_image_to_3d.py", "Trellis2ImageTo3DPipeline", "sample_shape_slat",
     ["cond", "flow_model", "coords", "sampler_params"]),
    ("trellis2", "trellis2/pipelines/trellis2_image_to_3d.py", "Trellis2ImageTo3DPipeline", "sample_shape_slat_cascade",
     ["lr_cond", "cond", "flow_model_lr", "flow_model", "lr_resolution", "resolution", "coords", "sampler_params", "max_num_tokens"]),
    ("trellis2", "trellis2/pipelines/trellis2_image_to_3d.py", "Trellis2ImageTo3DPipeline", "decode_shape_slat", ["slat", "resolution"]),
    ("trellis2", "trellis2/pipelines/trellis2_image_to_3d.py", "Trellis2ImageTo3DPipeline", "get_cond", ["image", "resolution"]),
    ("trellis2", "trellis2/pipelines/trellis2_image_to_3d.py", "Trellis2ImageTo3DPipeline", "preprocess_image", ["input"]),
    ("cumesh", "cumesh/cumesh.py", "CuMesh", "fill_holes", ["max_hole_perimeter"]),
    ("cumesh", "cumesh/cumesh.py", "CuMesh", "simplify", ["target_num_faces"]),
    ("cumesh", "cumesh/cumesh.py", "CuMesh", "read_connected_components", []),
    ("cumesh", "cumesh/remeshing.py", None, "remesh_narrow_band_dc",
     ["vertices", "faces", "center", "scale", "resolution", "band", "project_back", "bvh"]),
]
# 另外檢查的事實（字串比對）：類別屬性、匯入方式
FACTS = [
    ("trellis2", "trellis2/pipelines/base.py", "model_names_to_load"),
    ("trellis2", "trellis2/pipelines/trellis2_image_to_3d.py", "getattr(rembg, args['rembg_model']['name'])"),
    ("trellis2", "trellis2/__init__.py", "from . import renderers"),      # 要是 lazy：renderers/__init__.py 沒有頂層 import nvdiffrast
    ("hunyuan21", "hy3dshape/hy3dshape/utils/utils.py", "HY3DGEN_MODELS"),
]
def check(roots: dict) -> list[tuple[str, bool, str]]: ...     # roots = {"triposg": "/workspace/TripoSG", ...}
```

`check()` finds the `FunctionDef` (inside the `ClassDef` when a class is given), collects positional and keyword-only parameter names, and fails an entry when a name we pass is missing and the function has no `**kwargs`. The engineer must make the call sites and the table agree by reading both once; a comment at each real call site (`# 合約：upstream_contract.py`) keeps them together.

- `tests/test_fake.py::test_upstream_contract`: runs when `IMG3D_EXT_DIR` points at a directory holding the clones (in this workspace: `…/scratchpad/ext`, with `Hunyuan3D-2`, `Hunyuan3D-2.1`, `TripoSG`, `TRELLIS.2`, `CuMesh`); prints "skipped" otherwise. All entries must pass at the pinned commits (they do: §2.4).
- Doctor I06 runs the same check against the real clones on the pod, after confirming the commits.
- Z-Image is not in the table (it is a PyPI package at a pinned version, not a clone).

---

## 6. R4 — PowerShell

`start.ps1` and `fetch.ps1` have only ever been tokenised by a home-made script. Every edit below is mechanical, and two additions let the user validate the scripts on Windows before a pod is running.

1. **`tools\check-ps.ps1`** (new; ASCII only, so no BOM question): for each of `..\start.ps1`, `..\fetch.ps1`: `[System.Management.Automation.Language.Parser]::ParseFile($path, [ref]$tokens, [ref]$errors)`; prints each error with line and column, checks the first three bytes are `EF BB BF`, and exits 1 on any problem, else prints `OK`. README "測試" gets the line `powershell -NoProfile -ExecutionPolicy Bypass -File .\img-to-3d\tools\check-ps.ps1`. This is the first thing to run on the Windows machine after this round is merged.
2. **`-DryRun`** on both scripts: everything local runs (parameter parsing, key-file check, secret lookup and the Nextcloud guard, file list), Telegram network calls are skipped, and each `ssh`/`scp` is replaced by `Write-Host "[dry] ssh …"` with the exact argument list. Implement with one helper `Invoke-Remote([string[]]$argv, [string]$stdinText)` that both scripts route every native call through; it also centralises `$LASTEXITCODE` handling.
3. **`-Ssh` accepts any user**: `'([\w\-]+)@([\w\.\-]+)'` → `$sshUser`, `$podIp`; `$target = "$sshUser@$podIp"`. **`-RemoteRoot`** (default `/workspace`): `$appDir = "$RemoteRoot/img-to-3d"` replaces the six literal paths in `start.ps1` and the one in `fetch.ps1`. (Variable names chosen to avoid case-insensitive clashes with `$Ssh`, `$RemoteRoot`.)
4. Host keys and `LogLevel` (A5, A15).
5. `-Doctor`, `-SkipSelfTest` (`start.ps1`), `-Bundle` (`fetch.ps1`) as in §3.4 / §4.1.
6. Both files stay UTF-8 with BOM, CRLF.

No automated test is possible here (no `pwsh`); extend the existing tokenizer check to the new parameters, and record in the implementation notes that item 1 was or was not run on Windows.

---

## 7. R5 — portability groundwork (this round: three small things only)

The first real run stays on RunPod. The user's own server is "maybe later" (§9). What is cheap now and expensive to retrofit:

### 7.1 Install root from the script location

`setup.sh`, `start.sh`, `doctor.sh`, `install.sh` start with

```bash
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
WS=${IMG3D_WS:-$(dirname "$HERE")}
APP=$WS/img-to-3d
[ "$HERE" = "$APP" ] || { echo "腳本要放在 <安裝位置>/img-to-3d/ 裡（現在在 $HERE）"; exit 1; }
```

(`boot.sh` already computes `HERE`; give it the same `WS` rule.) On RunPod this resolves to `/workspace` exactly as today. `app.py` already takes `IMG3D_WS`; `start.sh` already passes it. Remaining literal `/workspace` strings in user-facing text (`app.py::GALLERY_FOOT`, `boot.sh` notes, `notify.py --file` default) are built from `WS` / `OUT_DIR`. `$HOME/.flex_gemm` and `pkill -f "$APP/app.py"` already work for a non-root user.

### 7.2 One detection point

`pod/platform_info.py` (new, stdlib; not named `platform.py`, which would shadow the standard library):

```python
def detect(env=None) -> dict:
    """{"kind": "runpod" | "generic", "pod_id", "public_ip", "ssh_port", "can_stop": bool, "why": str}
    IMG3D_PLATFORM 可以強制指定。RunPod = 有 RUNPOD_POD_ID（環境變數 → /proc/1/environ → /etc/rp_environment）。"""
def base_url(info, port) -> str:
    """runpod: https://<pod>-<port>.proxy.runpod.net；generic: IMG3D_PUBLIC_URL，沒有就 http://<第一個非 loopback IPv4>:<port>"""
```

`idle_guard._proc1_env` moves here (the guard imports it back). `envlib.sh::img3d_platform` echoes the same answer for the shell scripts (`runpod` when `RUNPOD_POD_ID` is set after `img3d_rp_env`, else `generic`; `IMG3D_PLATFORM` overrides).

Consumers, and the behaviour on `generic`:

| Place | RunPod (unchanged) | Generic |
|---|---|---|
| `app.base_url()`, `boot_message()` | proxy URL, `fetch.ps1` line | `IMG3D_PUBLIC_URL` or LAN address; no `fetch.ps1` line |
| `app.setup_guard()` | `RunpodStopper` | no stopper → guard state `off`; with `IMG3D_STOP_CMD` set, that command is used as today. Banner shows only the status strip. No "到 RunPod 網站 Stop" wording anywhere |
| `app.main()` default `--host` | `0.0.0.0` | `127.0.0.1` unless `IMG3D_HOST` is set |
| `GALLERY_FOOT`, error texts | as now | no Stop/Terminate sentence |
| `setup.sh` | runs | refuses unless `IMG3D_ALLOW_GENERIC=1`: `這台不是 RunPod：安裝腳本還沒支援一般主機（見 docs/spec-round4.md §9）。可以先跑 doctor.sh pre 看這台缺什麼` |
| `boot.sh` | runs | not used |
| `doctor.py` | all checks | all E-checks; I/L/G once something is installed |

*Tests.* `test_platform_detect`: env with/without `RUNPOD_POD_ID`, `IMG3D_PLATFORM=generic` override, `base_url` for both kinds; `test_generic_platform_ui`: fake app with `IMG3D_PLATFORM=generic` → `idle_view()` HTML contains no "RunPod", guard state `off`, `boot_message()` has no `fetch.ps1` line and uses `IMG3D_PUBLIC_URL`.

### 7.3 Password always

A12. `start.sh` keeps generating `password.txt`.

That is all for this round. Everything else about another machine is §9.

---

## 8. Tier 3 and model refresh (O12–O16)

### 8.1 O13: what changed since the pins [WEB, 2026-11-29]

| Model | Status | Relevance |
|---|---|---|
| Hunyuan3D 3.0 (Sept 2025) | Hosted service; no open weights found. "Hunyuan3D-Omni" was announced as a planned open release; no evidence it shipped. 2.5 has only a technical report | None. **Hunyuan3D-2.1 is still the newest open Hunyuan** |
| TripoSG / TripoSF | No update since March–April 2025. Tripo's 2026 open release is **TripoSplat** (June 2026, MIT) which outputs Gaussian splats, not meshes | None for printing |
| TRELLIS.2-4B | No new checkpoints, no distilled or low-VRAM variant; README still says 24 GB minimum | Unchanged |
| **Pixal3D** (TencentARC, SIGGRAPH 2026) | Code May 2026; `main` is "an improved implementation based on the TRELLIS.2 backbone"; multi-view inference added Sept 2026 (views + camera matrices). GitHub says MIT; the Hugging Face card says a custom `pixal3d-license` with an EU restriction — **conflict, read the LICENSE before use**. Install = TRELLIS.2 environment + `natten==0.21.0` (compiled) + a `utils3d` wheel; has `--low_vram`, default 1024 in that mode | **Candidate.** It would reuse venv B and the worker pattern (one more worker file). Only sensible once TRELLIS.2 itself is shown to run on the user's card |
| **UltraShape 1.0** (PKU-YuanGroup; Apache-2.0; code + weights Dec 2025) | A geometry *refiner*: takes a coarse mesh (their README: from Hunyuan3D-2.1) and the image, returns a higher-fidelity shape | **Candidate.** Fits the product's "草稿 → 精細" step for Hunyuan3D-2.1 results directly. VRAM and time unknown |
| Direct3D-S2 (MIT) | Open; secondary sources: ~10 GB at 512, ~24 GB at 1024 | Watch; Pixal3D's older branch was built on it |
| Step1X-3D (Apache-2.0) | Open; ~27–29 GB reported | Does not fit 24 GB |
| SAM 3D (Meta) | Code/weights announced with the CVPR 2026 paper; object-from-scene reconstruction | Different problem |
| Hi3D / Sparc3D | Conflicting reports on whether weights are downloadable | Unclear; ignore |
| Text-to-image | Z-Image (non-distilled base, Jan 2026, Apache-2.0, 28–50 steps): slower, no benefit for our use. FLUX.2 [klein] 4B is Apache-2.0 (~13 GB) | Keep Z-Image-Turbo. klein 4B remains the fallback named in `docs/spec.md` §3.1 if Chinese prompts disappoint |

**Decision: no model is added or replaced this round.** Adding a fifth unverified model stack to four unverified ones is the opposite of what this round is for. After the first GPU session, in this order: (1) UltraShape as the "精細" path for Hunyuan3D-2.1 if 2.1's fine mode is not clearly good enough on the user's photos; (2) Pixal3D as a fourth single-image model if TRELLIS.2 fits in memory and its results are liked. Both need one evening of reading their repos at a pinned commit first.

### 8.2 O12, O14, O15, O16

- **O12 texture**: skip. Nothing changed: the user prints in one colour; the cheapest route (TRELLIS.2's texture models + `to_glb`) makes nvdiffrast (non-commercial) a real dependency and roughly doubles TRELLIS.2's load, on a card where shape alone is unproven.
- **O14 multi-view from one image**: skip. Still worse than single-image models in general; Pixal3D's multi-view mode is the thing to look at instead, later.
- **O15 light edits**: skip, no request.
- **O16 auto-sync**: skip. With a network volume the gallery survives Terminate; `fetch.ps1` covers the rest. A WebDAV credential on a rented machine is a cost with little benefit now.

---

## 9. Later phase (not this round): running on the user's own server

**Hardware as stated:** Linux; 2 × RTX 3080 modified to 20 GB (Ampere, compute capability 8.6); 1 × RTX 5060 Ti 16 GB (Blackwell, 12.0); 64 GB DDR5. **Status: assessment only. Estimated effort 4–7 working days of implementation plus on-box debugging sessions, split into phases below. Do not start before the RunPod run has produced a working, frozen stack.**

### 9.1 What fits where

| Model | Upstream statement | RTX 3080 20 GB | RTX 5060 Ti 16 GB |
|---|---|---|---|
| TripoSG | "at least 8GB VRAM" [SRC `TripoSG/README.md:85`] | Yes | Yes by memory; **not with the current stack** (see 9.2) |
| Hunyuan3D-2mv | 6 GB for shape [SRC `Hunyuan3D-2/README.md:126`, stated for 2.0] | Yes | Yes by memory; same caveat |
| Hunyuan3D-2.1 | 10 GB for shape [SRC `Hunyuan3D-2.1/README.md:81`] | Yes; octree 512 decode [UNVERIFIED] | Probably [UNVERIFIED]; same caveat |
| BiRefNet, Real-ESRGAN, RMBG-1.4 | a few GB | Yes | Yes; same caveat |
| Z-Image-Turbo | "fits comfortably within 16G VRAM" with CPU offload [SRC diffusers docs] | Yes | Yes by memory; same caveat |
| TRELLIS.2 | "at least 24GB", verified only on A100/H100 [SRC `TRELLIS.2/README.md:60`] | **Unknown.** `512` is the likely fit; `1024_cascade` may need `max_num_tokens` lowered; `1536` no. Low-VRAM mode keeps one 1.3 B sub-model on the card at a time, so the peak is activations, which nobody has published for 20 GB. A third-party page claims far lower peaks; unverified | **No** for this plan: below the stated minimum by a third, and it would need all four CUDA extensions rebuilt for sm_120 under a newer torch |

What the page would do with less than 24 GB (design for the port, not built now): the doctor's `VRAM_NEED_GB` table becomes an input to `detect_models()`; a model whose need exceeds the card it is assigned to is hidden with a line in the status ("TRELLIS.2：這張卡 20 GB，官方要 24 GB，先藏起來；設定 IMG3D_ALLOW_SMALL_VRAM=trellis2 可以試 512"), and TRELLIS.2 on a < 24 GB card defaults to `512` with the 1024 choice labelled 可能記憶體不足.

### 9.2 Mixed GPU generations

- torch 2.6.0 from the cu124/cu126 indexes has no Blackwell kernels: "cu126 stops at sm_90 and ships no PTX, so it cannot run on Blackwell at all" [SRC `runpod-containers/official-templates/pytorch/docker-bake.hcl:63`], and torch 2.6.0's extension builder does not even accept `12.0` as an arch string (the list ends at `10.0`) [SRC `cpp_extension.py@v2.6.0:2046–2048`]. So with today's pins **the 5060 Ti is unusable and the two 3080s are fully usable**.
- The existing RTX 50 guard reads only the first GPU (`img3d_gpu_cap` uses `head -1`; `img3d_is_blackwell` then stops `setup.sh` and `boot.sh`). If the 5060 Ti enumerates as GPU 0, the install refuses a machine that has two perfectly good cards. The port must select devices: pick the GPUs the installed torch supports, export `CUDA_VISIBLE_DEVICES`, and apply the guard per card (doctor E06/E07 already report per card).
- Three ways to use the 5060 Ti, cheapest first:
  1. **Leave it idle** (phase P1/P2). Zero risk.
  2. **A third venv with a newer torch (≥ 2.7, cu128) only for pure-PyTorch tenants**, pinned to that card with `CUDA_VISIBLE_DEVICES`: the Z-Image worker (diffusers 0.36, no compiled extension) and optionally cut-out/upscale. The worker architecture already isolates it; the 3080 stack stays on the validated torch 2.6. This is the recommended use (phase P3).
  3. **Move everything to one newer torch** that supports both generations. Requires re-validating TripoSG/Hunyuan on it, rebuilding diso and the four TRELLIS.2 extensions for `8.6;12.0`, and a flash-attn build for that torch. Highest risk; only worth it if option 2 proves awkward.
- One NVIDIA driver serves all three cards; it must be new enough for the 50-series, which is newer than torch 2.6's CUDA 12.x needs — fine. The CUDA **toolkit** for compiling must be 12.x to match torch's cu12x runtime; a distro that only offers a CUDA 13 toolkit needs a side-by-side 12.x install [UNVERIFIED for the user's distro].

### 9.3 Does a multi-GPU box change the arbiter?

Yes, and mostly by removing work. Today: one lock, one tenant on the single card, in-process models parked on the CPU, at most one worker alive.

Proposed for the port ("device slots"):
- The app process is started with `CUDA_VISIBLE_DEVICES=<3080 #1>`; every `"cuda"` literal in `app.py`, `preprocess.py` and `gpu_arbiter.py` (16 places) keeps working unchanged. In-process models (TripoSG, 2mv, 2.1, cut-out) live on that card.
- The TRELLIS.2 worker is spawned with `CUDA_VISIBLE_DEVICES=<3080 #2>`; the Z-Image worker with the 5060 Ti (P3) or 3080 #2. `gpu.Worker` already takes an `env`; this is a one-line change per worker plus a small assignment table (`IMG3D_GPU_MAP="inproc=0,trellis=1,t2i=2"`).
- `Arbiter` gets one lock per device instead of one global lock; `_make_room` only evicts tenants of the same device. Text-to-image no longer evicts a 3D model, and "三個模型都跑" can run TRELLIS.2 concurrently with the in-process models.
- **Keep-resident policy on a 20 GB card:** the three in-process pipelines hold roughly 3 + 2.5 + 7.5 = 13 GB of fp16 weights [UNVERIFIED estimates from `docs/spec.md` §2.7]; the largest working peak on top is Hunyuan3D-2.1's ~2.5 GB of activations, about 15.5 GB in total. They may all be able to stay on the card, removing CPU parking and the swap delay. To be measured, not assumed; the arbiter needs a mode switch (`park` vs. `resident`).
- **Parallel batches** ("一次 4 個" split across both 3080s) would halve wall time but needs a second copy of the model in a second process. It is a larger redesign (P4) and should wait for evidence that batch time is what the user actually waits for.

### 9.4 64 GB of system RAM

Budget when everything is alive under the *current* parking design: in-process pipelines parked on CPU ≈ 13 GB; BiRefNet + Python + Gradio ≈ 3 GB; TRELLIS.2 worker in low-VRAM mode (all five sub-models and DINOv3 in RAM) 16–24 GB; Z-Image worker ≈ 20 GB (8 GB text encoder + 12 GB transformer) [UNVERIFIED, same sources as `docs/spec.md`]. Sum ≈ 52–60 GB: it fits in 64 GB with little headroom, which is why the "one worker alive at a time" rule and the 10-minute reaper should stay on by default even when each worker has its own card. With the keep-resident policy the 13 GB of parked pipelines moves to VRAM and the pressure goes away.

### 9.5 RunPod assumptions that the port has to replace

| Assumption | Where | Generic-Linux replacement |
|---|---|---|
| The image provides Python 3.12 + torch 2.6.0, shared into both venvs with `--system-site-packages` | `setup.sh:137`, `:346`, constraints from the system torch, `env-fingerprint.txt` | `setup.sh` installs `torch==2.6.0 torchvision==0.21.0` from the cu124 or cu126 index into venv A, and again into venv B (2.5 GB each) or builds B on A. Needs Python 3.10–3.12 (Ubuntu 26.04's system Python is 3.14: use deadsnakes or `uv`). The fingerprint becomes "python + torch of venv A" |
| A `devel` image with `nvcc`, compilers, git | `setup.sh:80`, builds | Doctor E09/E10/E12 report what is missing and print the `apt` line; the installer does not run `apt` itself when not root |
| Root, `apt-get install libopengl0`, `.deb` cache for the next boot | `setup.sh:91–98`, `boot.sh` | Not root: print `sudo apt-get install -y libopengl0` and continue (E16 warns). No container-disk reset, so no `.deb` cache |
| `/workspace` | everywhere | §7.1 (done this round) |
| `/etc/rp_environment`, `/proc/1/environ`, `RUNPOD_*` | `start.sh`, `idle_guard`, `app.py` | §7.2 (done this round) |
| Proxy URL, port 7860 exposed by the platform, HTTPS for free | `app.base_url`, `start.sh` | Bind to `127.0.0.1` by default. LAN: `IMG3D_HOST=0.0.0.0` on a trusted network, password still required; note that it is plain HTTP, so the password is readable on that LAN. Remote: Tailscale / WireGuard, or `ssh -L 7860:localhost:7860`. **Do not** forward the port on the router and do not use Gradio's `share=True` public tunnel |
| Idle → stop the machine | `idle_guard`, banners, Telegram texts | An always-on box should free the cards, not power off. New stopper `UnloadStopper`: `stop()` calls a new `Arbiter.unload_all()` (drop in-process pipelines, `gc`, `empty_cache`, stop workers, drop cut-out models) and the guard returns to `armed` instead of `stopped` (a new terminal-less state, e.g. `idle`), so the next generation simply reloads. Banner: `閒置 30 分鐘會釋放顯示記憶體（下次用要重新載入約 1 分鐘）`. Optional `IMG3D_STOP_CMD="systemctl suspend"` for people who do want the machine to sleep |
| Template start command + `boot.sh` | README, `boot.sh` | A systemd unit (user or system). `start.sh` daemonises with `setsid nohup` and exits; the unit needs a foreground mode: `start.sh --foreground` (`exec python app.py …`), `Restart=on-failure`, `User=<non-root>`, `Environment=IMG3D_WS=…`. Telegram "boot" message still works |
| `start.ps1` pushes code and secrets as `root@` to `/workspace` | `start.ps1` | `-Ssh user@host -RemoteRoot /home/user/img3d` (done this round) |
| One GPU | `gpu_info()` takes the first line; `img3d_gpu_cap` | Device selection as in 9.2 |

If the server had been Windows: native Windows is not a target (TRELLIS.2 is "tested only on Linux" [SRC README:59]; diso and the four extensions would need MSVC builds). The route would be WSL2 with Ubuntu 22.04/24.04 and the NVIDIA driver on the Windows side, everything inside the WSL filesystem (not `/mnt/c`), the same Linux path as above, and `netsh interface portproxy` or mirrored networking for LAN access. Moot now that the server is Linux.

### 9.6 Phases and effort

| Phase | Content | Effort |
|---|---|---|
| P0 | Root from script location, platform detection, mandatory password, doctor off RunPod | **this round** |
| P1 | Generic installer branch (own torch, no `apt` as non-root, device selection, per-card guard), TripoSG + Hunyuan on one 3080, `UnloadStopper`, `start.sh --foreground` + systemd unit, LAN/tunnel README section | 2–3 days |
| P2 | TRELLIS.2 worker on the second 3080: per-device locks, VRAM gating/hiding, measure 512 and 1024 on 20 GB | 1–2 days |
| P3 | 5060 Ti: third venv with torch ≥ 2.7 cu128 for the Z-Image worker (and optionally cut-out) | 1–2 days |
| P4 (optional) | Keep-resident policy; parallel batch across the two 3080s | 3–5 days |

### 9.7 Unknown until tried

- Whether TRELLIS.2 runs at all in 20 GB, at which resolution, and how slowly.
- Stability of the modified 20 GB cards at full memory use for minutes at a time (the stock card has 10/12 GB; the doctor's `gen` level is the first stress test).
- The distro: Python version, available CUDA toolkit versions, whether compilers and headers are installed, whether the user has `sudo`.
- GPU enumeration order, PCIe lanes and power for three cards under simultaneous load.
- Whether diso and the TRELLIS.2 extensions compile against the box's toolkit (they have never been compiled anywhere by this project).
- Load times from the box's disk; RAM pressure with all tenants alive.
- Whether a newer torch in a third venv coexists cleanly with the driver/toolkit used for the 2.6 stack.

---

## 10. Files touched

| File | Change |
|---|---|
| `pod/envlib.sh` | `img3d_rp_env`, `img3d_cuda_path`, `img3d_app_env`, `img3d_platform` |
| `pod/setup.sh` | root from location; rp env + CUDA path; `doctor.py pre` replaces lines 78–85 and 109–113; no setuptools/wheel upgrade, constraints for them; `pins-a.txt` with unpinned retry; `ninja`; `FORCE_CUDA=1` + functional diso check; functional snippets moved to `doctor.py`; nvdiffrast stub fix; `freeze-*.txt`; ends with `doctor.sh quick`; generic-platform refusal |
| `pod/start.sh` | root from location; `img3d_rp_env` instead of `source`; `img3d_app_env` |
| `pod/boot.sh` | same `WS` rule; texts from `WS` |
| `pod/install.sh` | **new** |
| `pod/doctor.py`, `pod/doctor.sh` | **new** |
| `pod/selftest.py` | **new** |
| `pod/upstream_contract.py` | **new** |
| `pod/platform_info.py` | **new** (takes `_proc1_env` from `idle_guard.py`) |
| `pod/app.py` | `--selftest`; password required; platform-aware `base_url`, guard setup, host default, texts; `prep.set_gate(ARB.lock)`; TRELLIS.2 branch: `drop_cavities` + CPU simplify + `capped`; alpha padding in `store_input`; `_empty_cache` after in-process OOM; 自我檢查 / 下載紀錄包 buttons; error text points to the bundle |
| `pod/printprep.py` | `_components`, `_cavities`, `drop_cavities`, stage in `repair()`, `STAGE_ZH`, summary line |
| `pod/preprocess.py` | GPU gate, `waited` |
| `pod/gpu_arbiter.py` | `Worker.poisoned`, restart in `acquire` |
| `pod/worker_trellis.py` | simplify goal and `MAX_FACES`; fake double shell |
| `pod/idle_guard.py` | import `_proc1_env` from `platform_info` |
| `start.ps1`, `fetch.ps1` | `Invoke-Remote`, `-DryRun`, `-RemoteRoot`, any user, own known-hosts file, `LogLevel=ERROR`, `-Doctor`, `-SkipSelfTest`, `-Bundle`, `install.sh` as the remote command |
| `tools/check-ps.ps1` | **new** |
| `tests/test_fake.py` | about 16 new tests, 4 extended (listed per section) |
| `README.md` | first-run section rewritten around the doctor (below); 測試 gains `check-ps.ps1`, `-DryRun`, the new fake switches; licence line for diso; 狀態 entry |
| `docs/spec.md` | round-4 implementation notes at the top, same format |
| repo `CLAUDE.md` | img-to-3d row: doctor, `install.sh`, bundle location, test count |

New fake/test switches: `IMG3D_PLATFORM`, `IMG3D_PUBLIC_URL`, `IMG3D_HOST`, `IMG3D_REQUIRE_PASSWORD`, `IMG3D_SKIP_SELFTEST`, `IMG3D_SMOKE_IMAGE`, `IMG3D_SMOKE_MV_DIR`, `IMG3D_EXT_DIR`, `IMG3D_ALLOW_GENERIC`. Fake mode must still run without torch.

**README "第一次上顯卡要確認的事" becomes:**

1. Before renting: `tools\check-ps.ps1`, then `start.ps1 -Ssh "…" -DryRun`.
2. `start.ps1 -Ssh "…" [-HfToken …] [-TelegramToken …]`. It installs, runs the self-test (about 10 extra minutes the first time) and starts the page. If the window closes or the network drops, run the same line again: it re-attaches.
3. Read the table at the end. All ✔: go to 5. Any ✘ or ⚠: `fetch.ps1 -Ssh "…" -Bundle` and send the file (or, on the phone: 其他設定 → 下載紀錄包).
4. (re-check after a fix) `start.ps1 -Ssh "…" -Doctor gen`.
5. Things only a person can check — open the gallery entries titled 自我測試: is each model the right way up; then: auto-stop (`-IdleMinutes 3`, old item 15), the template start command on a throw-away pod (old item 13), the phone camera on the upload button (old item 18).

Old items 1, 2, 3 (load), 4, 5 (speed), 6, 8, 10 (which cut-out model), 11, 17 and 19 are answered by the doctor table and `selftest.json`.

---

## 11. Implementation order

1. **A1, A2, A4, A10, A11, A13** in `envlib.sh` / `setup.sh` / `start.sh`, with the `test_settings_env` additions and `test_shell_syntax`. Small, and A1 is the blocker.
2. **A3 + A7** (`printprep` stage, worker goal, app branch, fake double shell) with its tests. Self-contained, CPU-testable.
3. **A6, A8, A12, A14** (gate, poisoned worker, password, alpha padding) with tests.
4. **R3** `upstream_contract.py` and its test (needs `IMG3D_EXT_DIR`). Do it before the doctor, which calls it.
5. **R5** `platform_info.py`, `img3d_platform`, root-from-location, texts; tests. The doctor depends on it.
6. **R1** `doctor.py` / `doctor.sh` E and I levels, bundle and redaction; tests with fixtures.
7. **R1** `selftest.py`, `app.py --selftest`, L and G levels; fake tests; the two buttons; Playwright.
8. **R2** `install.sh`, pins and freeze (A9); `test_install_wrapper`.
9. **R4** PowerShell changes and `tools/check-ps.ps1`; tokenizer check; note whether the real parser was run on Windows.
10. README, `docs/spec.md` notes, `CLAUDE.md` row; full `tests/test_fake.py` and the iPhone-size `--fake` run (every existing Playwright flow: steps 2, 3 and 7 touch `run_model`, `store_input`, the settings accordion and five handlers' error text).

Then one GPU session, in this order: `check-ps.ps1` and `-DryRun` on Windows → throw-away pod, plain volume → `start.ps1` (install + self-test) → bundle back → fix → template start command → network volume → auto-stop.

---

## 12. Deliberately left out

| Left out | Why | What would bring it back |
|---|---|---|
| Any new model (UltraShape, Pixal3D), texture, O14–O16 | §8 | A working base and the user's ratings |
| Generic-Linux installer, multi-GPU arbiter, unload-on-idle, systemd unit, VRAM-based hiding | Re-scoped by the user to "maybe later"; §9 is the plan | The user deciding to move, after the RunPod stack is frozen |
| Splitting `app.py` into modules | Regression risk with zero functional gain right before the first real run | After the first GPU session, when real-mode behaviour is known and can be regression-tested with the self-test |
| Soft alpha from BiRefNet (instead of a 0.5 threshold) | Closer to how Hunyuan and TRELLIS.2 were fed upstream, but the effect on meshes is a guess | A/B on five real photos with the self-test's metrics |
| TRELLIS.2 thin-sheet thickening (`band`) | Trades detail for printability; needs real outputs | First TRELLIS.2 results on thin objects |
| Tuning: upload-check thresholds, prompt template, draft/fine step counts, default "草稿 × 4", `min_secs`, pin clearance | All need real photos, real prints or real timings | A few dozen rated entries (`fetch.ps1`, then compare `prep.measures`) |
| Turning `freeze-*.txt` into repo constraints | The lock is only worth having from an install that worked | The first all-✔ self-test |
| `hf_transfer` / Xet for faster downloads | Explicitly turned off for determinism (A10); 60 GB with the plain downloader is minutes on a data-centre link [UNVERIFIED] | Install time dominated by downloads in `setup.log` |
| A "停止" button for running batches | Useful (a compare run cannot be cancelled), but it touches generator handlers and Gradio 5.50 event quirks; not a first-run risk | Next UX round |
| Hunyuan3D-2mv turbo weights | Same trigger as before: multi-view draft measured above 40 s (G03 now measures it) | G03 |
| Automatic "is it the right way up" check | No reliable heuristic; the self-test entries let the user look once | — |
| Running the doctor's GPU levels from the page | They need the card the page is using; the PC command and the first-install run cover it | — |

---

## 13. Risks, ranked

1. **The audit is reading, not running.** It found what signatures and build scripts can show. Wrong assumptions about Hugging Face file layouts, VRAM, BiRefNet's remote code and Gradio-on-RunPod behaviour remain; the doctor's job is to surface them in one pass, and it is itself new code that has never run on a pod. Mitigation: `doctor.py` is stdlib, every check is wrapped, and the fake fixtures exercise the failure formatting; if the doctor itself breaks, `setup.log` and the bundle still exist.
2. **A1 is inferred, not observed.** If the pod's non-interactive SSH sessions do have `nvcc` on `PATH`, the fix is a no-op; nothing is lost.
3. **A3's fix changes TRELLIS.2 output** on the strength of reading the remesher. If CuMesh's output is not two clean components (for example many fragments), `_cavities` rejects (60 % rule) or drops nothing and behaviour falls back to today's. Doctor I10 and G04 report the component counts immediately.
4. **`install.sh` adds a process-management layer** (flock, detached child, `tail --pid`) to the path every install takes. It is tested with stubs here, but a bug in it blocks installation entirely. Fallback documented in README: `bash /workspace/img-to-3d/setup.sh && bash /workspace/img-to-3d/start.sh` over SSH still works.
5. **Pins validated on Python 3.13, deployed on 3.12.** Mitigated by the unpinned retry; the freeze files record what was really installed.
6. **PowerShell edits are still unparsed here.** `check-ps.ps1` and `-DryRun` move the discovery to before the pod is rented, but only if they are run.
7. **The first-install self-test spends about ten GPU-minutes** and writes test entries into the gallery. Opt-out exists; entries are flagged and bulk-deletable.
8. **The GPU gate can make an upload preview wait** behind a long model call (up to one TRELLIS.2 run). Chosen over random OOMs; the wait is shown.
9. **Platform detection changes text and defaults in the page.** On RunPod the detection must stay `runpod` in both launch contexts (SSH and start command); tested through `IMG3D_PLATFORM` and the three env sources, verified for real only on the pod (E01 prints it).
10. **Portability groundwork may not match the eventual port.** It is deliberately limited to things that are right regardless (no hard-coded root, one detection point, mandatory password).

---

## 14. Open [UNVERIFIED] items in one place

- A1: root's `.bashrc` in the image returns early for non-interactive shells (so `/etc/rp_environment` is not loaded for `ssh host cmd`).
- A2: whether any of the six `setup.py` files breaks with setuptools ≥ 82.
- A3: that CuMesh's dual contouring returns exactly two clean components for a closed input, with opposite signed volumes (doctor I10).
- A4: `DiffDMC` call signature at diso 0.1.4 (copy from TripoSG's call).
- A5: `UserKnownHostsFile=NUL` on Windows OpenSSH.
- A9: wheel availability of each pin for Python 3.12; the exact numpy bound of `opencv-python-headless` ≥ 4.12.
- Pixal3D's licence (GitHub MIT vs. the Hugging Face card); UltraShape's VRAM and run time.
- Everything in §9.1/§9.4 marked so: TRELLIS.2 on 20 GB, RAM figures, resident-on-VRAM sums.
- Still open from earlier specs and now *reported by the doctor* rather than assumed: Hugging Face file names and sizes (I07), Hunyuan `config.yaml` targets and encoder source (I13), `pipeline.json` contents (I14), VRAM per model (L/G), STL orientation (user looks at the 自我測試 entries), the start command on a live pod, the pod-scoped key's right to stop its own pod.

---

## 15. Sources

Read directly (local clones under `scratchpad/ext`, nothing executed or imported):

- `runpod/containers` @8993749: `official-templates/base/{Dockerfile,docker-bake.hcl,requirements.txt}`, `official-templates/pytorch/{Dockerfile,docker-bake.hcl}`, `container-template/start.sh` — https://github.com/runpod/containers
- `pytorch/pytorch` tag v2.6.0: `torch/utils/cpp_extension.py` — https://raw.githubusercontent.com/pytorch/pytorch/v2.6.0/torch/utils/cpp_extension.py
- `SarahWeiii/diso` @9792ad9: `setup.py` — https://github.com/SarahWeiii/diso
- TripoSG @fc5c409: `scripts/{inference_triposg,image_process,briarmbg}.py`, `triposg/pipelines/pipeline_triposg.py`, `README.md`
- Hunyuan3D-2 @f8db630: `hy3dgen/shapegen/{__init__,pipelines,preprocessors,utils}.py`, `README.md`
- Hunyuan3D-2.1 @82920d6: `hy3dshape/hy3dshape/{__init__,pipelines,preprocessors,postprocessors}.py`, `models/{conditioner.py,autoencoders/model.py,denoisers/*}`, `utils/*`, `README.md`
- TRELLIS.2 @75fbf01: `trellis2/__init__.py`, `pipelines/{__init__,base,trellis2_image_to_3d}.py`, `pipelines/rembg/BiRefNet.py`, `pipelines/samplers/*`, `modules/{image_feature_extractor.py,sparse/config.py,attention/config.py}`, `renderers/__init__.py`, `representations/mesh/base.py`, `models/{__init__.py,sc_vaes/fdg_vae.py}`, `o-voxel/{pyproject.toml,setup.py,o_voxel/__init__.py,o_voxel/postprocess.py}`, `app.py`, `example.py`, `README.md`
- CuMesh @12289e1: `cumesh/{__init__,cumesh,remeshing}.py`, `src/{connectivity.cu,clean_up.cu,cumesh.h,ext.cpp}`, `setup.py`, `pyproject.toml`; FlexGEMM @6dd94a8: `setup.py`, `pyproject.toml`
- diffusers tag v0.36.0: `src/diffusers/pipelines/z_image/pipeline_z_image.py`, `setup.py`
- spandrel 0.4.1 wheel: `spandrel/__helpers/model_descriptor.py`
- runpodctl @72afce1: `cmd/pod/stop.go`, `cmd/legacy/legacy.go`; runpod-docs @ee20bfa: `api-reference-v2/migrate-from-v1.mdx`, `pods/templates/environment-variables.mdx`

Web (2026-11-29):

- flash-attention v2.7.4.post1 release assets: https://github.com/Dao-AILab/flash-attention/releases/expanded_assets/v2.7.4.post1
- setuptools versions: https://pypi.org/pypi/setuptools/json ; `pkg_resources` removal: https://setuptools.pypa.io/en/latest/deprecated/pkg_resources.html , https://fedoraproject.org/wiki/Changes/Setuptools_82%2B
- TRELLIS.2 repository page (no new checkpoints; 24 GB statement): https://github.com/microsoft/TRELLIS.2 ; third-party low-VRAM claim (unverified): https://trellis2.app/blog/trellis-2-low-vram ; ComfyUI note on TRELLIS.2/Pixal3D: https://blog.comfy.org/p/trellis2-and-pixal3d-are-now-native
- Pixal3D: https://github.com/TencentARC/Pixal3D , https://huggingface.co/TencentARC/Pixal3D (search snippet), https://startupfortune.com/pixal3d-goes-mit-open-source-for-3d-asset-creation/
- UltraShape 1.0: https://arxiv.org/abs/2512.21185 , https://huggingface.co/infinith/UltraShape/blob/main/README.md (search snippet), https://cgworld.jp/flashnews/01-202601-UltraShape.html
- Hunyuan3D 3.0 (hosted; Omni planned): https://www.notebookcheck.net/Tencent-s-new-Hunyuan-3D-3-0-brings-realistic-AI-model-generation-to-developers-and-creators.1116964.0.html , https://github.com/Tencent/Hunyuan3D-2
- TripoSplat: https://cgworld.jp/flashnews/01-202606-TripoSplat.html ; TripoSG repo: https://github.com/VAST-AI-Research/TripoSG
- SAM 3D: https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_SAM_3D_3Dfy_Anything_in_Images_CVPR_2026_paper.pdf
- Direct3D-S2: https://arxiv.org/abs/2505.17412 ; Step1X-3D: https://arxiv.org/abs/2505.07747 ; secondary comparison: https://www.creativeainews.com/articles/best-open-source-ai-3d-models-2026/
- Z-Image base release: https://gigazine.net/gsc_news/en/20260128-z-image-image-generation-ai/ , https://huggingface.co/Tongyi-MAI/Z-Image ; FLUX.2 klein 4B: https://huggingface.co/Zyx06/FLUX.2-klein-base-4B (mirror card)

Not reachable from the research environment: `huggingface.co` (model cards and file listings; search snippets only), `www.runpod.io`, `sources.debian.org`, `app.cinevva.com`.
