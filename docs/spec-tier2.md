# img-to-3d: implementation spec for Tier 2 (O7–O11) and the round-2 gaps

> **Implementation notes, round 3 (2026-11-17).** Everything in §10 was implemented in the order given. Nothing has run on a GPU; all of it was exercised in `--fake` mode (Playwright, iPhone 13, 31 checks) and by `tests/test_fake.py` (42 tests: 19 new, 2 extended). Telegram was only ever sent to a local fake server or a fake directory; RunPod was only ever called through stubs. Deviations from the text below, and why:
>
> 1. **Winding-number test threshold.** §8.4 asks for "volume ≥ 80 % of the full sphere" after removing the top 30 %. With the cap above z = 0.4 removed, a perfect solid reconstruction can be at most ≈ 78 % of the full sphere (the volume below the plane), so the test asserts ≥ 95 % of the volume below the plane instead. Measured: 99.4 %. N = 192 costs ≈ 5 s on CPU for a 2 k-face mesh.
> 2. **Decimation guard in the last-resort stage.** pymeshlab decimation of a voxel *thin shell* collapsed the two layers and grew the bbox by 15 %, which then made the whole stage "rejected". `_reduce()` now also refuses a decimation that moves the bbox by > 3 % (keeps the unreduced mesh). The stage's own 3 % acceptance rule is unchanged.
> 3. **libigl facts checked here** (wheel installed into the test venv only): `fast_winding_number(V, F:int64, Q)` exists in 2.6.3; the wheel is `cp312-abi3` (RunPod base images default to Python 3.12) and keeps numpy 1.26. Licence: metadata classifier MPL-2.0; the wheel also carries `LICENSE.GPL` and an Apache `LICENSE.txt` for optional modules/dependencies. Only the core winding number is used.
> 4. **`settings.env` is parsed, not sourced.** `envlib.sh::img3d_load_env` reads `KEY=VALUE` lines and exports only variables not already set (same precedence as §5.2, no code execution). `start.ps1` no longer prefixes `IMG3D_IDLE_MINUTES=` on the remote command at all; it writes `settings.env` only when `-IdleMinutes` is passed explicitly — otherwise the parameter's default 30 would override the remembered value on every update.
> 5. **`boot.sh` details.** A missing `env-fingerprint.txt` (install from before this round) starts the app and logs "略過映像檢查"; the Blackwell guard is checked before the fingerprint and is also in `setup.sh` (exits before compiling); a missing `/workspace` and a failing `start.sh` are reported (log + Telegram). `notify.py` is called from the script's own directory. Dry-run mode sends notifications only when `IMG3D_TG_FAKE_DIR` is set.
> 6. **Arch gate asymmetry.** `setup.sh` treats a missing `.build-arch` as a mismatch (rebuilds diso, and the TRELLIS.2 extensions with `--force-reinstall --no-deps`, once); `app.detect_models()` treats a missing file as "unknown, allow". The gate in `app.py` runs on `GPU["cap"]` read once by `gpu_info()` (one `nvidia-smi` call for name, memory and compute capability).
> 7. **Split bookkeeping.** File names follow §6.3 (`<id>-<mm>mm-A.stl` etc.), which contain only the size, so a second cut at the same size overwrites the files. `meta.splits` is therefore keyed by `mm` alone (not `mm`+`axis`+`frac`), and a re-cut without pins deletes the old `-pins.stl`. Hole placement additionally casts a ray up and down from each hole centre and skips the hole if either half has < depth + 0.8 mm of material there (a hole must not punch through a thin half). Part reports skip the thickness estimate (speed).
> 8. **Gallery layout.** The size slider `g_mm` moved out of "換尺寸／取名字" so restl, split and analysis visibly share it; selecting an entry sets it to the entry's print size. The cut preview renders on accordion `.expand`, slider `.release` and axis `.change` (all `concurrency_id="cpu"`), from a 3-entry cache of printable meshes.
> 9. **Notifications.** The guard's `stopped` event sends nothing (the `stopping` message already says it). `t2i_generate` sends a contact sheet of the images. The fake-directory numbering continues from files already there, so `boot.sh` and the app can share one directory. `failed` carries a button to the RunPod pods page.
> 10. **Wording.** Error and checklist texts say "複製下來回報" instead of naming an assistant.
> 11. **Measures.** `subject_h` (subject bbox height ÷ image height, measured *before* upscaling) was added to `measures`; the multi-view `scale` check uses it. Thresholds are re-read from `prefs.json` on every preview (mtime-cached), so editing them needs no restart. `prefs.json` stores only keys that were changed; defaults are merged on read.
> 12. **Handler signatures.** `generate_multi` gained keyword arguments `keep_largest`, `grow`, `upscale` (with defaults) and one extra output (the advice Markdown); `t2i_select`/`t2i_generate` gained the text-tab advice output; `batch_select`, `batch_keep`, `refine_current` gained the "✓ 保留並用精細重做" button output; `detail_outputs` returns 14 values (cut preview, analysis text and image are cleared on selection). Every `longest_mm` handler kept its positional signature.
> 13. **Small additions.** A next-step line also after a single draft; the status strip is shown even when idle stop is off; `-TelegramToken` with no chat found yet saves the token with an empty chat id and retries `getUpdates` on the next run; the "自動" hint is also filled by `demo.load` (a value that does not change fires no `.change`).
> 14. **PowerShell check.** No `pwsh` here (downloading one was not allowed), so `start.ps1` was checked with a tokenizer script (strings, here-strings, bracket balance, BOM + CRLF, reserved names, case-only variable collisions), not a real parser. First real run on Windows is the true check.


Researched 2026-11-17 against the current code in the repository (`gallery_store.APP_VERSION = "2026-11-17.2"`). Nothing was modified in the repo. Nothing here has run on a GPU; the base it builds on has not either.

Evidence labels, as in `docs/spec.md`: **[SRC]** read in source or docs at a pinned commit, **[WEB]** registry lookup today, **[UNVERIFIED]** inference that could not be checked here.

Sources read for this round (nothing executed):

| Source | Commit | Date |
|---|---|---|
| `runpod/docs` (local clone `ext/runpod-docs`) | `ee20bfa` | 2026-11-16 |
| `runpod/runpodctl` (`ext/runpodctl`) | `72afce1` | 2026-11-11 |
| `runpod/containers` (cloned to `ext/runpod-containers`; base image sources) | `8993749` | 2026-11-16 |
| PyPI JSON for `libigl` | — | 2026-11-17 |

---

## 0. Summary of decisions

| Item | Decision |
|---|---|
| **F0 (new, urgent)** | The idle guard's REST fallback calls RunPod REST **v1, which the docs say was retired on 2026-11-15**. Switch to v2. Do this first. |
| **O7** guided workflow | **In.** Photo → cut-out → size → one big button. Model default "自動" learned from ratings. Settings collapsed. Settings remembered **on the pod** (`prefs.json`), not in `gr.BrowserState` (reason in §3.5). Status strip with cost. |
| **O8** Telegram | **In.** New stdlib module `pod/notify.py`. Job done / failed, idle warning, auto-stop result, and a **"pod is up" message carrying the URL**. Dedicated bot recommended; token in `%USERPROFILE%\.img-to-3d\telegram.json`. |
| **O9a** self-start on resume | **In.** Custom private template whose start command runs `/workspace/img-to-3d/boot.sh` beside the image's `/start.sh`. |
| **O9b** network volume | **In, as the recommended deployment, documentation plus three small code changes.** It is also much cheaper while stopped (120 GB: about US$8.40 vs US$24 per month). |
| **O9c** custom image | **Cut.** With a network volume the venvs and compiled extensions already survive Terminate; an image needs a Docker build pipeline the user does not have, and the stack is still unverified on GPU. |
| **O9d** spot pods | **Cut: RunPod retired spot pods.** Nothing to document except that. |
| **O10** size and splitting | **In, reduced.** Size presets, build-volume warning, one planar cut into two halves with dowel holes. No multi-cut, no automatic segmentation, no connectors other than dowel holes. |
| **O11** hollowing | **Measurement only, on demand.** Hollow-volume estimate at three wall thicknesses, thin-spot picture, price estimate. No geometry is hollowed. |
| Gap: checks only on single tab | **In.** Multi-view gets checks and a cut-out per view on upload plus one shared rescue row; text tab gets checks and auto-upscale, no rescue controls. |
| Gap: webcam has no preview | **Fixed by removing the `webcam` source.** The phone's file picker already offers the native camera at full resolution. |
| Gap: 2mv turbo weights | **Cut again**, with a measured trigger for revisiting. |
| Gap: weak voxel repair | **In, small.** Winding-number solidify (optional `libigl`), finer grid on the old path, and a visible warning when it ran. |
| Gap: untuned thresholds | **In as tooling, not as new numbers.** Log raw measurements per upload and make thresholds editable in `prefs.json`. Real tuning needs real photos. |

New Python dependency: only `libigl==2.6.3` (optional). Everything else uses the standard library, Pillow, NumPy, SciPy, trimesh and manifold3d, which are already installed.

---

## 1. F0 — fix the stop call before anything else

`pod/idle_guard.py::RunpodStopper.stop()` tries, per key: `runpodctl pod stop`, `runpodctl stop pod`, then `POST https://rest.runpod.io/v1/pods/<id>/stop`, then GraphQL `podStop`.

[SRC `api-reference-v2/migrate-from-v1.mdx`]: "REST API v1 is deprecated and will be retired on November 15, 2026." The v2 call is `POST https://api.runpod.io/v2/pods/{id}/action` with body `{"action":"stop"}`, same Bearer auth [SRC `pods/manage-pods.mdx`]. The `action` field accepts `start`, `stop`, `restart`, `terminate`.

Change in `stop()`: the `attempts` list becomes

```python
attempts = [
    ("REST v2", "https://api.runpod.io/v2/pods/%s/action" % pid, {"action": "stop"}, False),
    ("GraphQL", "https://api.runpod.io/graphql", {"query": 'mutation { podStop(input: {podId: "%s"}) { id desiredStatus } }' % pid}, True),
]
```

Drop the v1 entry. The body must be the literal `stop`; add an assertion in the test that no request body or argv ever contains `terminate` or `delete`. Update the docstring at the top of `idle_guard.py`, README "閒置自動停機", and `tests/test_fake.py::test_runpod_stopper_commands`.

Whether the pod-scoped `RUNPOD_API_KEY` may stop its own pod is still [UNVERIFIED]; the user-key fallback stays.

---

## 2. Shared plumbing introduced this round

### 2.1 `pod/prefs.py` (new, stdlib only)

One user, and with a network volume the URL host changes on every deploy, so settings live on the volume.

- Path: `os.path.join(LOG_DIR, "prefs.json")` → `/workspace/img-to-3d/prefs.json`; override with env `IMG3D_PREFS` (tests).
- `load(path) -> dict`: read, deep-merge over `DEFAULTS`, never raise (corrupt file → defaults, log once).
- `save(path, changes: dict) -> dict`: deep-merge, write temp file + `os.replace`, guarded by a module `threading.Lock`.
- `start.ps1` uploads only `*.py` and `*.sh`, so it never overwrites this file. Keep it that way.

```json
{
  "schema": 1,
  "ui": {"model": "auto", "preset": "draft", "count": 4, "size_mm": 80,
         "faces": 50000, "flat": 0, "repair": true, "rnd": false},
  "price_usd_hr": 0,
  "build_mm": [256, 256, 256],
  "price_twd_cm3": 0,
  "checks": {"border": 0.02, "multi": 0.15, "small": 0.25, "lowres": 512, "blur": 30.0},
  "telegram": {"min_secs": 45, "photo": true, "include_password": true}
}
```

No secrets in this file.

### 2.2 Changes to `gallery_store.py`

- `preferred_model(entries, available) -> (key, reason_zh)`. Entries with `mode` in `single`/`text` only. Rule, first that applies:
  1. Models with ≥ 3 rated entries: highest mean `rating`. Reason: `你的評分最高（4.2 星，8 件）`.
  2. Else models with ≥ 2 entries where `picked` or `favorite` is true: highest count. Reason: `你最常保留它（5 件）`.
  3. Else `"triposg"`, reason `還沒有評分，先用最快的`.
  Ties go to the earlier key in `app.MODEL_INFO` order; pass that order in as an argument rather than importing `app`.
- `typical_secs(entries, model, preset, n=20) -> float | None`: median of `metrics.total_s` over the newest `n` matching entries; `None` with fewer than 2.
- `repair_stats(entries) -> dict`: counts of entries whose `metrics.repair_steps` contains `voxel`, and of entries with `metrics.watertight_after` false. Shown in the gallery header (§8.4).
- Bump `APP_VERSION` to `"2026-11-xx.3"`. `SCHEMA` stays 1; all new `meta.json` keys are optional.

New optional `meta.json` keys this round: `params.auto` (bool, model was chosen by "自動"), `prep.measures` (§8.5), `splits` (§6.3), `analysis` (§7), `repair.steps[].method` for the voxel stage.

---

## 3. O7 — guided phone workflow

### 3.1 What moves (single-image tab, `build_ui()` in `app.py`)

Today the left column is: image, model radio, hint, preset, longest, faces, flat, repair, advanced accordion, count, generate, compare. On a phone the button is about two screens down and the cut-out is below it.

New order. Left column (inputs):

| # | Component | Change |
|---|---|---|
| 1 | `img` | `sources=["upload", "clipboard"]`, label `圖片（手機點這裡可以直接拍照）`, height 280 |
| 2 | `cut`, `advice` | **Moved here from the right column**, `cut` height 160 |
| 3 | `size` (new `gr.Radio`) + `s["longest"]` | Choices `[("5 公分", 50), ("8 公分", 80), ("12 公分", 120), ("15 公分", 150), ("自訂", 0)]`, label `列印尺寸（最長邊）`. The slider is visible only for `自訂`. See §6.1 |
| 4 | `plan` (new `gr.Markdown`) | One line saying what the button will do and roughly how long, §3.3 |
| 5 | `btn` | `size="lg"`, `elem_id="go"`, stays `variant="primary"` |
| 6 | `gr.Accordion("設定（模型、品質、一次幾個）", open=False)` | Contains `s["model"]`, `s["hint"]`, `s["preset"]`, `count`, `s["faces"]`, `s["flat"]`, `s["repair"]`, the existing `進階設定` accordion, `cmp_btn`, and a new `reset_btn` `恢復建議設定` |
| 7 | `gr.Accordion("去背不理想？", open=False)` | Unchanged content, moved from the right column |

Right column (results): `b_gal`, `view`, `files`, `info`, the button row, `cmp_pick`. The button row gains `b_keep_refine` `✓ 保留並用精細重做` (visible when the previewed candidate is a draft): `b_keep_refine.click(batch_keep, ...).then(refine_current, ...)`, second step with `concurrency_id="gpu"`.

`TIPS_SINGLE + FOOT` go into `gr.Accordion("拍照小技巧", open=False)`.

Do not try a sticky button. `position: sticky` did not work inside Gradio's layout last round (deviation 2 of round 2).

Refactor to keep three tabs consistent:

- `print_settings(defaults)` returns `size`, `longest`, and wires `size.change(lambda v: gr.update(visible=v == 0, value=v or 80), size, longest)`. `faces`, `flat`, `repair` move to a second helper `quality_settings(defaults)` so they can sit inside the accordion.
- `model_controls(defaults, with_count=False)` takes defaults from `prefs["ui"]`.
- Multi-view tab: order becomes the four images, cut-out gallery and advice (§8.1), `size`, `m_btn`, then one accordion `設定` holding `m_preset`, faces/flat/repair, the shared rescue row and the advanced sliders.
- Text tab: `tc` controls go into an accordion `3D 設定` between the cut-out and `t_go`; `size` stays visible above `t_go`.

Every handler that takes `longest_mm` keeps its signature; only the component wiring changes.

### 3.2 "自動" model

- `MODEL_CHOICES = [("自動（建議）", "auto")] + installed models`. Default value `auto` in the single and text tabs.
- `resolve_model(model) -> (key, reason)`: returns `store.preferred_model(...)` when `model == "auto"`, cached for 60 s; otherwise `(model, "")`.
- Call it at the top of `generate_single`, `t2i_to_3d` and inside `on_model_change` (so sliders show the resolved model's defaults and `hint` reads `自動＝TripoSG：你的評分最高（4.2 星，8 件）`).
- When the model came from `auto`, steps, guidance, octree and TRELLIS resolution are taken from `PRESETS`/`MODEL_INFO` for the chosen preset, ignoring the advanced sliders, and `meta["params"]["auto"] = True`.
- `compare_single` is unaffected.

Defaults for a first-time user become `auto` + `草稿` + `4 個`: the README's own recommended loop. `reset_btn` writes those back to the components and to `prefs`.

### 3.3 Plan line and progress stages

`plan_md(model, preset, count)` → for example
`會做：TripoSG 草稿 × 4（約 1 分 20 秒，依你之前 12 次）→ 挑一個 → 精細重做`.
Time comes from `store.typical_secs`; with no history print `第一次用，時間還不知道`. Update on `demo.load` and on `.change` of model, preset, count.

Progress text: one helper `stage(progress, frac, i, n, text)` producing `（2/5）載入模型…`. Stages: 去背 → 載入模型 → 生成 → 修補＋報告 → 存檔. Replace the bare `progress(x, desc=...)` calls in `run_model`, `generate_one`, `run_multi`. Gradio's progress overlay already shows elapsed seconds; do not add a second timer.

After-result guidance appended to `info`:

- after a batch: `下一步：點縮圖 → 「✓ 保留並用精細重做」`
- after a fine result: `下一步：下載 STL，或到作品庫換尺寸／切成兩半／列印分析`

### 3.4 Errors: cause plus next action, never a traceback

- `friendly_error()` gets a second sentence per case: OOM → `改用草稿或解析度 512 再按一次`; worker died → `再按一次；還是不行，把下面這段貼給 Claude`; empty cut-out → `換一張背景單純的照片`; anything else → `已記在 app.log，把最後幾行貼給 Claude`.
- In `_touching()` (the wrapper already applied to every event function) add a catch-all: an exception that is not `gr.Error` is logged with `traceback.format_exc()` and re-raised as `gr.Error("出錯了：%s。已記在 app.log。" % short, title="出錯了")`. Keep generator functions generators, as the wrapper already does.

### 3.5 Remembered settings: server-side, not `gr.BrowserState`

`gr.BrowserState` stores in the browser's localStorage, which is per origin. The RunPod proxy URL is `https://<pod id>-7860.proxy.runpod.net`, and with the network-volume flow (§5.3) every deploy has a new pod id, so the state would be empty every session. `prefs.json` on the volume survives that and is unit-testable without a browser.

- `demo.load(load_prefs, None, [model, preset, count, size, longest, faces, flat, repair, rnd, ...])`.
- Save at the start of each generate handler (`prefs.save(PREFS, {"ui": {...}})`), not on every `.change`: fewer events, and it records what was actually used.

### 3.6 Status strip

Second line inside the existing idle bar (`idle_view()` returns one more `<div class="idle-sub">`; no new timer):

`RTX 4090・顯示記憶體 剩 21.3／24 GB・已開機 1:12・約 US$0.83（每小時 $0.69）`

- GPU name and total: `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader` once in `main()`. Fake mode: env `IMG3D_FAKE_GPU="RTX 4090,24"`.
- Free VRAM: only when `"torch" in sys.modules`, via the existing `Arbiter.vram()`; otherwise omit that part. Never import torch from the timer.
- Uptime: container age from `/proc/1/stat` field 22 and `/proc/uptime` (`os.sysconf("SC_CLK_TCK")`); fall back to app start time. Fake: `IMG3D_FAKE_UPTIME` seconds.
- Cost: `uptime_h × prefs["price_usd_hr"]`; hidden when the price is 0. The price is typed once in a page-bottom accordion `其他設定` (also holds build volume, price per cm³, and `傳一則測試通知`). Fetching the price from the API is not done: the pod-scoped key's read rights are [UNVERIFIED] and a typed number is enough.

### 3.7 Tests

`tests/test_fake.py`:

- `test_prefs_roundtrip`: defaults, deep merge, corrupt file, atomic write.
- `test_preferred_model`: the three rules and the tie order; `test_typical_secs`.
- `test_auto_resolves_and_records`: `generate_single` in fake mode with `model="auto"` writes `params.auto` and the resolved model.
- `test_unexpected_error_is_friendly`: a handler raising `ValueError` through `_touching` surfaces as `gr.Error` without `Traceback`.
- `test_status_strip`: with the fake GPU and uptime envs and a price, the HTML contains the cost.

Playwright, iPhone 13, `--fake`: the generate button is within the first two viewport heights after an upload; accordions closed by default; after one generation and a page reload the chosen size and count are still selected; `恢復建議設定` restores auto/草稿/4.

---

## 4. O8 — Telegram notifications

### 4.1 Where the token lives

Existing practice: `paper-trading/notify.json` holds `{"telegram": {"token", "chatId"}}` next to the scripts. That file is git-ignored but **does sit in the Nextcloud folder**, which is the thing the repo rule says not to do for new projects. This tool must not copy that.

- PC: `%USERPROFILE%\.img-to-3d\telegram.json` → `{"token": "...", "chat_id": "..."}`.
- Pod: `/workspace/img-to-3d/telegram.json`, pushed over SSH stdin with `umask 077` exactly like `hf_token.txt` (reuse `Send-Secret`).
- Env override on the pod: `IMG3D_TG_TOKEN`, `IMG3D_TG_CHAT`. This lets the user keep the token as a RunPod Secret referenced from the template (`{{ RUNPOD_SECRET_img3d_tg_token }}`) [SRC `pods/templates/secrets.mdx`] instead of a file. Optional; document in one line.
- Add `img-to-3d/**/telegram.json` to the repo `.gitignore` beside the two existing img-to-3d secret patterns.

`start.ps1` additions (keep UTF-8 with BOM, PowerShell 5.1):

| Parameter | Behaviour |
|---|---|
| `-TelegramToken <token>` | Validate with `getMe`. If `-TelegramChat` is absent, find the chat id with `getUpdates` the way `paper-trading/telegram-setup.ps1` does (user must have pressed 開始 in the bot first; otherwise print that instruction and continue without Telegram). Save to the `%USERPROFILE%` file. |
| `-TelegramChat <id>` | Optional explicit chat id. |
| `-TelegramImport` | Read token and `chatId` from `..\paper-trading\notify.json` and save them to the `%USERPROFILE%` file. Convenience only. |
| `-TelegramFile` | Default `"$env:USERPROFILE\.img-to-3d\telegram.json"`; refuse a path under `$syncRoot` (same check as `Get-Secret`). |

Variable names: avoid `$Token`/`$token` style collisions (PowerShell is case-insensitive; repo rule). Use `$tgToken`, `$tgChat`, `$tgFile`.

**Recommendation to the user: make a separate bot for this tool** (@BotFather → `/newbot`, one minute). The token ends up on a rented machine; a leaked token lets someone send as the bot and read what is sent to it. With a separate bot the trading notifications are unaffected and the chats stay separate. `-TelegramImport` exists for people who do not care.

### 4.2 `pod/notify.py` (new, stdlib only)

```python
class Notifier:
    def __init__(self, token, chat_id, base_url="", log=print, api="https://api.telegram.org", fake_dir=None): ...
    @classmethod
    def from_env(cls, path, base_url, log): ...   # env first, then file; returns a disabled notifier if neither
    enabled: bool
    def send(self, text, photo=None, button=None, wait=False): ...
```

- `send()` enqueues to one daemon worker thread; it never blocks a GPU handler. `wait=True` sends inline with a 5 s timeout (used right before stopping the pod).
- `photo` path given and the file exists → `sendPhoto` as `multipart/form-data` built by hand (boundary from `uuid`), caption truncated to 1024 characters; any failure falls back to `sendMessage`. No photo → `sendMessage` JSON, text truncated to 4096.
- `button=(label, url)` → `reply_markup={"inline_keyboard": [[{"text": label, "url": url}]]}`.
- Timeout 10 s, one retry after 3 s, then drop and log. Log lines must never contain the token: build the URL in one place and log `bot<…>/sendPhoto`.
- `api` override via env `IMG3D_TG_API` (tests point it at a local `http.server`). `fake_dir` via env `IMG3D_TG_FAKE_DIR`: instead of HTTP, write `NNN-<method>.json` (fields plus photo path and size) there. In `--fake` without either env the notifier is disabled.
- CLI for `boot.sh`: `python3 notify.py --file <telegram.json> --text "..."`. Works with the system Python.

`base_url` in `app.py`: `https://%s-%d.proxy.runpod.net` from `RUNPOD_POD_ID` (env, else `idle_guard._proc1_env()`), port from `--port`; empty when unknown.

### 4.3 Events

| Event | When | Message |
|---|---|---|
| `boot` | `main()`, after the server is listening (`demo.launch(prevent_thread_lock=True)`, send, then `demo.block_thread()`) | `🟢 圖片轉 3D 已開機` + URL, 帳號, 密碼 (if `telegram.include_password`), `fetch.ps1 -Ssh "root@<RUNPOD_PUBLIC_IP> -p <RUNPOD_TCP_PORT_22>"` when both env vars exist [SRC `environment-variables.mdx`], idle minutes, and which models are installed |
| `job_done` | End of `generate_single`, `compare_single`, `generate_multi`, `t2i_generate`, `t2i_to_3d`, `refine_current`, `gallery_refine`, when wall time ≥ `telegram.min_secs` (45) | `✅ 完成：TripoSG 草稿 × 4（3 個成功），2 分 10 秒` + one report line (封閉、體積) or `圖片好了，回去挑一張`; photo = the thumbnail, or a 2×2 contact sheet for batches and compares; button `打開網頁` |
| `job_failed` | Same handlers, on `gr.Error`, same time threshold | `❌ 失敗：` + first line of the friendly error |
| `idle_warn` | The guard enters the warning window, once per countdown | `⚠️ 再 5 分鐘沒有操作就會自動停機（Stop，作品庫保留）。還要用就打開網頁。` Opening the page is enough: `demo.load` is already counted as activity |
| `stopping` | Just before `stopper.stop()`, sent with `wait=True` | `🛑 閒置太久，自動停機（Stop）。作品庫還在。要再用：RunPod 按 Start／重新 Deploy。` |
| `stop_failed` | `stop()` returned failure | `⚠️ 自動停機失敗，請自己到 RunPod 按 Stop，不然會一直計費` |

The password in the boot message is a deliberate trade-off: with a new URL host per deploy the browser's saved password does not autofill, and typing a random password on a phone each session defeats the point. The chat is the user's own. `include_password: false` turns it off.

### 4.4 Code changes

- `idle_guard.IdleGuard.__init__(..., on_event=None)`. Add `warn_secs()` = `min(300, idle / 3)` and use it in `app.idle_view()` too, replacing the inline `warn_at`. In `check()`: emit `("warn", status)` once when `remaining <= warn_secs()` and not busy (reset the flag in `touch()`/`extend()`/job exit when remaining rises above it); emit `("stopping", …)` before `stop()`; emit `("stopped" | "failed", …)` after. Callbacks run outside `self.lock` and inside try/except.
- `app.py`: global `NOTE`; `setup_notifier()` after `setup_guard()`; helpers `note_done(t0, title, ids)` and `note_fail(t0, title, err)`. `note_done` reads the metas for `ids`, builds the caption and picks or composes the photo (`contact_sheet(paths) -> path` with Pillow, written to `OUT_DIR/_tmp/`). Call them explicitly at the end of the seven handlers and in their `except` paths; no decorator magic around generators.
- `status_line()` adds `；Telegram 通知：開` or `沒設定`.
- `其他設定` accordion: `傳一則測試通知` button → `NOTE.send("測試：…")` and a toast.

### 4.5 Tests

- `test_notify_http`: local `http.server` on a random port capturing requests; assert `sendMessage` JSON, `sendPhoto` multipart with a JPEG part, inline keyboard present, caption ≤ 1024, fallback to `sendMessage` when the server answers 400 to `sendPhoto`, and that the token never appears in captured log lines.
- `test_notify_disabled_and_fake_dir`: no config → `enabled` false and `send` is a no-op; fake dir → numbered JSON files.
- `test_idle_guard_events`: with `_Clock`, sequence `warn` (once), touch, `warn` again later, `stopping`, `stopped`; and `failed` with a failing stopper. A raising callback must not break `check()`.
- `test_job_notifications`: fake mode, `IMG3D_FAKE_SECS` small and `min_secs` set to 0 via prefs → one `sendPhoto` file after a single generation; with `min_secs` 999 → none.

---

## 5. O9 — cold start

### 5.1 What was verified about RunPod

| Fact | Evidence |
|---|---|
| A template has a **Container start command** that "overrides the default CMD instruction in your Docker container". Accepted forms: a bash command such as `bash -c 'mkdir /workspace && /start.sh'`, or JSON `{"cmd": [...], "entrypoint": [...]}` | [SRC `pods/templates/manage-templates.mdx`] |
| The official base image ends with `CMD ["/start.sh"]`. `/start.sh` starts nginx, runs `/pre_start.sh` if present, sets up SSH from `PUBLIC_KEY`, starts Jupyter if a password is set, writes `/etc/rp_environment`, runs `/post_start.sh` if present, then `sleep infinity` | [SRC `runpod/containers` `official-templates/base/Dockerfile` line 302, `container-template/start.sh`] |
| `/pre_start.sh` and `/post_start.sh` live on the **container disk**, which is cleared on stop. So they cannot be used without a custom image; the template start command is the mechanism | [SRC `pods/storage/types.mdx`: container disk "Lost on stop/restart"] |
| `/workspace` is mounted before the start command runs | RunPod's own ComfyUI image has `ENTRYPOINT ["/start.sh"]` and that script reads `/workspace/runpod-slim/...` immediately to detect an existing install [SRC `official-templates/comfyui`]. Not stated in prose in the docs: treat as **[UNVERIFIED on a live pod]** and check once |
| The start command's process inherits the pod's environment (`RUNPOD_POD_ID`, `RUNPOD_API_KEY`, `RUNPOD_PUBLIC_IP`, `RUNPOD_TCP_PORT_22`, `RUNPOD_VOLUME_ID`, template variables) | [SRC `environment-variables.mdx`; `export_env_vars` in `start.sh` dumps `printenv`] |
| Stopping releases the GPU; on Start the pod may get **zero GPUs** if that host's GPU was rented. Options: wait, CPU-only start, beta "Pod migration" (new pod id), or terminate and redeploy | [SRC `pods/troubleshooting/zero-gpus.mdx`, `pod-migration.mdx`] |
| **Network volume**: exists independently of pods; replaces the volume disk at `/workspace`; must be attached at deploy and cannot be detached; **Secure Cloud only**; created in one data centre, and "available GPU options depend on volume location"; standard tier 200–400 MB/s; size can grow but not shrink | [SRC `storage/network-volumes.mdx`, `pods/storage/types.mdx`] |
| Prices: volume disk US$0.10/GB/month running and **US$0.20/GB/month stopped**; network volume US$0.07/GB/month always; container disk not charged while stopped | [SRC `pods/pricing.mdx`] |
| With a network volume, `/workspace` survives both Stop and Terminate; at zero balance such pods are stopped rather than terminated | [SRC `manage-pods.mdx`, `pricing.mdx`] |
| **Spot pods were retired.** "Spot Pods (`interruptible`, `bid_per_gpu`) were retired by the platform. The APIs stopped accepting bids"; v2 has no equivalent; savings plans are deprecated too | [SRC `integrations/terraform/migration.mdx`, `api-reference-v2/migrate-from-v1.mdx` "Removed"] |
| Global volumes (any data centre) exist but are beta, charge per request and write slower | [SRC `storage/globalvolume/overview.mdx`] — not used |
| Community Cloud takes no new hosts | [SRC `pods/choose-a-pod.mdx`] |

Not verified: which data centres currently have 24 GB cards (check with `runpodctl datacenter list` or the deploy screen); how the console text box parses quotes in a bash-form start command; whether a native RunPod phone app exists (the docs do not mention one; the console in a phone browser is what this spec assumes); import speed of a venv on a network volume.

### 5.2 O9a — the app starts by itself

**Template** (created once in the console: Templates → New Template; README gets these steps in Chinese):

- Name `img-to-3d`, private, NVIDIA GPU.
- Container image: **exactly the tag used for the install**, `runpod/pytorch:1.6.0-cu1281-torch260-ubuntu2204`. The venvs on the volume point at that image's interpreter and torch.
- Container disk 20 GB. Volume: none when a network volume is attached; otherwise 120 GB at `/workspace`.
- HTTP port `7860`; TCP port `22`.
- Container start command, JSON form (avoids the console's quote handling):

  ```json
  {"cmd": ["bash", "-c", "if [ -f /workspace/img-to-3d/boot.sh ]; then (bash /workspace/img-to-3d/boot.sh >> /workspace/img-to-3d/boot.log 2>&1 &); fi; exec /start.sh"]}
  ```

  `exec /start.sh` always runs, so SSH and the pod itself come up even if `boot.sh` is missing or broken. For a pod that already exists, the same string goes into Edit Pod → Container Start Command (editing resets the container disk only).

**`pod/boot.sh`** (new; uploaded by `start.ps1` with the other `.sh` files; `WS=${IMG3D_WS:-/workspace}` so tests can redirect it):

1. `sleep 5` so `/start.sh` has written `/etc/rp_environment`; log date and `nvidia-smi --query-gpu=name,compute_cap`.
2. Not installed (`$VENV/.installed-v1` missing) → `python3 notify.py --text "這台還沒安裝，請在電腦跑 start.ps1"` if a Telegram file exists; exit 0.
3. Fingerprint check: `setup.sh` writes `$APP/env-fingerprint.txt` (`python3 --version` and `torch.__version__`). Mismatch → notify `映像跟安裝時不一樣，請用 img-to-3d 範本重開`; exit 0. Do not start a half-working app.
4. Restore what lived on the container disk: `libopengl0` (`dpkg -i $WS/cache/debs/*.deb` if `ldconfig -p` lacks `libOpenGL.so.0`; `setup.sh` fills that folder with `apt-get download libopengl0` after installing it; fall back to `apt-get install`).
5. `bash $APP/start.sh`. Its output lands in `boot.log`.

Every step is `|| true`-safe; the script never exits non-zero. `IMG3D_BOOT_DRY=1` prints the decisions instead of acting (tests).

**`pod/start.sh` changes:**

- `WS=${IMG3D_WS:-/workspace}`.
- Before the `IMG3D_IDLE_MINUTES` default: `if [ -f "$APP/settings.env" ]; then set -a; . "$APP/settings.env"; set +a; fi`, but only for variables not already set in the environment. `settings.env` holds `IMG3D_IDLE_MINUTES=…`; `start.ps1` writes it only when `-IdleMinutes` was passed explicitly (`$PSBoundParameters.ContainsKey('IdleMinutes')`), so a boot without a PC keeps the user's last choice.
- `chmod 600` `telegram.json` if present.
- The `~/.flex_gemm` symlink block already recreates itself each run; keep.

**`start.ps1`**: no behavioural change beyond the Telegram parameters and `settings.env`. It stays the install and code-update path. Its final hint changes to: `之後不用再跑這支：在 RunPod 按 Start（或用 img-to-3d 範本重新 Deploy），網頁會自己起來，Telegram 會傳網址。`

Resulting daily flow: phone → console.runpod.io → Start (or Deploy from the template with the network volume) → about a minute later a Telegram message with the link → use → walk away → auto-Stop after 30 minutes and a Telegram message saying so.

### 5.3 O9b — network volume (recommended deployment)

Why it is worth it for this user:

- **Cost while idle**: 120 GB stopped volume disk = US$24/month; network volume = US$8.40/month. Since the tool sits stopped most of the month, this is the larger saving after auto-stop itself.
- **No "that host's GPU got rented"**: Terminate the stopped pod, Deploy from the template on any free 24 GB card in the volume's data centre, same `/workspace`.
- **Terminate is safe**: the gallery and the 60 GB of weights survive it. `fetch.ps1` becomes a convenience, not a precondition.
- Nothing is installed on a real pod yet, so there is nothing to migrate: create the network volume before the first real install.

Constraints to put in the README: Secure Cloud only (GPU hourly price may be higher than Community); pick the data centre once — outside EU/UK/South Korea (Hunyuan licence) and with good 24 GB stock; 120 GB, standard tier; the volume cannot move between data centres (copying means `runpodctl send/receive` between two pods).

Code changes this requires:

1. **Compile for more than one GPU family.** `setup.sh` sets `TORCH_CUDA_ARCH_LIST` to the current card's `compute_cap` only. With a portable volume the next pod may be an A5000/3090/A6000 (8.6) instead of a 4090/L4/L40S (8.9). Change to `export TORCH_CUDA_ARCH_LIST="8.6;8.9"` plus the current card's value if different, and write the list to `$VENV/.build-arch` and `$VENV2/.build-arch`. That every extension (diso, CuMesh, FlexGEMM, nvdiffrast, o-voxel, a compiled flash-attn) honours the variable is [UNVERIFIED]; prebuilt flash-attn wheels are multi-arch already.
2. **Check at start.** `app.detect_models()`: read the card's `compute_cap`; if it is not in `.build-arch` for venv B, drop `trellis2` from `AVAILABLE` and add to `status_line()`: `TRELLIS.2 是替另一種顯卡編譯的，這台先不能用（重跑 start.ps1 會重新編譯）`. Same check for venv A's `diso` → show a warning only (TripoSG needs it; re-run setup). `setup.sh` treats an arch mismatch as "not installed" for the compiled parts.
3. **Blackwell guard.** If `compute_cap` ≥ 12.0, torch 2.6 cannot use the card: `boot.sh` notifies `這張顯卡（RTX 50 系列）這套環境不支援，請換 4090／A5000／L4／3090` and does not start the app. The template cannot restrict GPU types, so this is the safety net.

The idle guard is unchanged and still only ever stops. With a network volume a stopped pod costs nothing beyond the volume, so there is no reason to auto-terminate.

### 5.4 Cut

- **Custom image (O9c).** The network volume already removes the reinstall-after-Terminate cost that the image was meant to remove. An image needs Docker and a registry (the user's Windows machines have neither; it would mean a GitHub Actions pipeline), a 20 GB+ pull on every host that has not cached it, and a rebuild whenever a pin changes — while no pin has been validated on a GPU yet. Revisit after the stack has been stable for a month.
- **Spot pods (O9d).** Retired by RunPod; see the table.
- **Serverless, global volumes.** As in §9 of `docs/spec.md`; global volumes additionally are beta.

### 5.5 Tests

- `test_boot_script` (skip when `bash` is missing): run `boot.sh` with `IMG3D_WS=<tmp>` and `IMG3D_BOOT_DRY=1` for three layouts — no stamp, fingerprint mismatch, healthy — and assert the logged decision and, with `IMG3D_TG_FAKE_DIR`, the notification for the first two.
- `test_settings_env`: `start.sh` logic is shell; test the precedence rule through a tiny extracted function file `pod/envlib.sh` sourced by both scripts, or assert by running `bash -c 'source envlib.sh; …'`.
- `test_arch_gate`: `detect_models()` in non-fake mode against a temp tree with stamps and `.build-arch`, with the compute cap injected through env `IMG3D_GPU_CAP`.
- `test_runpod_stopper_commands`: updated for v2 (§1).
- First GPU session additions to README's checklist: start-command pod boots and `boot.log` shows the app starting; time from Start to the Telegram message; `/workspace` present at `boot.sh` start; Stop from the idle guard with the pod-scoped key; deploy a second pod type on the same network volume and confirm TRELLIS.2 loads or is hidden with the message.

---

## 6. O10 — size-aware export and splitting

### 6.1 Size presets and build-volume warning (all tabs)

- `size` radio as in §3.1; the chosen number feeds the existing `longest_mm` argument.
- `printprep.report(m, thin=True, build=None)`: when `build` (three mm values from `prefs["build_mm"]`) is given, add `rep["fits"] = {"ok": bool, "build_mm": [...], "over_mm": [...]}`. Fit test: Z against `build[2]`; the X/Y extents sorted against the build X/Y sorted (a part may be turned 90° on the bed). No tilted orientations.
- `report_lines()` adds `- ⚠️ 超過可列印範圍 256 × 256 × 256 mm（超出 12 mm）：縮小尺寸，或到作品庫「切成兩半」`.
- `write_outputs()` and `gallery_restl()` pass `build`.
- Build volume is edited in `其他設定` (three numbers; default 256).

### 6.2 `printprep.split()` (new)

```python
def split(mesh_mm, axis="z", frac=0.5, pins=True, pin_d=4.0, pin_len=10.0, clearance=0.25):
    """mesh_mm: printable mesh (Z up, mm, on the bed). Returns (part_a, part_b, pins_mesh_or_None, info)."""
```

- Needs a manifold input: `_manifold(mesh_mm)`; `None` → `ValueError("這個模型不是封閉的，先用自動修補")`. No fallback: a non-manifold cut produces unprintable halves.
- Cut with manifold3d `split_by_plane(normal, offset)` (returns both halves, each guaranteed manifold). `offset = lo[axis] + frac * extent[axis]`; `frac` clamped to 0.1–0.9. Either half empty → error.
- Dowel holes rather than a pin on one half: both halves are printed **cut face down**, so nothing can protrude from that face. Subtract cylinders of diameter `pin_d + clearance` and depth `pin_len / 2 + 0.5` from both halves, centred on the plane; export separate dowels (`pin_d`, length `pin_len - 0.5`, lying flat) as `pins_mesh`. The README says a 4 mm rod or filament offcut works too.
- Hole placement: cross-section at the plane via `Manifold.slice()` (or `trimesh.section` → `to_planar`), rasterised at 0.5 mm, `scipy.ndimage.distance_transform_edt`. First hole at the maximum; second at the maximum after masking a disc of radius `3 × pin_d` around the first, preferring a different island when the section has several. Require ≥ `pin_d / 2 + 2` mm of material around each hole; a hole that fails is skipped. Zero holes → `info["pins"] = 0` and a note `切面太小，沒加定位孔`.
- Re-seat each half: rotate so the cut face points down, drop to Z = 0, centre in X/Y.
- `info`: `axis`, `frac`, `offset_mm`, `pins`, `section_mm2`, and `report()` for each part including `fits`.

### 6.3 UI: gallery detail only

New accordion `切成兩半（太大印不下時）` under `換尺寸／取名字`:

- `g_cut_axis` radio: `上下（建議）` z, `左右` x, `前後` y.
- `g_cut_pos` slider 20–80 %, default 50.
- `g_cut_img` (`gr.Image`, 256 px): side view with the plane drawn as a red line. New `render.cut_preview(mesh, axis, frac, size=256)` reusing `render_view()` with a view direction perpendicular to the cut axis and a line drawn with Pillow. Update on `.release` of the slider and `.change` of the radio; about 0.3 s on CPU.
- `g_cut_pins` checkbox `加定位孔（附兩根定位銷）`, default on.
- `g_cut_btn` `切開` → `gallery_split(gid, mm, axis, pos, pins)`: builds the printable mesh at `g_mm` as `gallery_restl` does, calls `split`, writes `<id>-<mm>mm-A.stl`, `-B.stl`, `-pins.stl`, updates `meta["files"]["stl"]` and `meta["splits"]` (list; same `mm`+`axis`+`frac` replaces the earlier entry), returns files and Markdown with both parts' reports.

A drag handle in the 3D viewer is not possible with `gr.Model3D`; the slider and preview picture are the substitute.

`meta.json`:

```json
"splits": [{"mm": 200, "axis": "z", "frac": 0.5, "pins": 2,
            "files": ["…-200mm-A.stl", "…-200mm-B.stl", "…-200mm-pins.stl"],
            "parts": [{"bbox_mm": [..], "volume_cm3": 0, "fits": {"ok": true}}, {...}]}]
```

`entry_files()` already lists everything in `files.stl`; no change.

Cut from O10: more than one cut, automatic part segmentation, dovetails or keyed joints, cutting at an arbitrary angle. If a half still does not fit, the report says so and the advice is a smaller size.

### 6.4 Tests

- `test_split_halves`: box and a capsule; both parts manifold, volumes sum to the original minus the hole volume within 1 %, each part's lowest face is the flat cut face (`base_area` > 0), `pins` = 2 on a large section and 0 on a thin rod.
- `test_split_rejects_open_mesh`.
- `test_fits_build`: a 300 × 100 × 100 mm box fails 256³, passes after the split; a 100 × 250 × 100 box passes (X/Y swap).
- `test_cut_preview_image`: returns an RGB image containing red pixels in the expected row.
- Playwright: gallery → detail → accordion → move slider → picture changes → `切開` → three new files in the download list.

---

## 7. O11 — hollowing: measurement only, on demand

Button `列印分析（挖空能省多少、哪裡太薄）` in the gallery detail, inside the same tools area. It runs on the CPU for the size in `g_mm` and writes `meta["analysis"][str(mm)]`. It is not part of generation, so a batch of four does not pay for it four times.

`printprep.analyse(mesh_mm, walls=(1.5, 2.0, 3.0)) -> dict`:

- Needs a watertight mesh; otherwise `{"error": "不是封閉的，算不準"}`.
- Voxelise the solid: pitch `max(0.4, longest / 200)` mm, `mesh.voxelized(pitch).fill()`; inside distance with `scipy.ndimage.distance_transform_edt(...) * pitch`.
- For each wall `t`: inner volume = voxels with distance > `t`, times pitch³; `material_cm3 = volume − inner`; `saved_pct`. Calibrate against the exact mesh volume by scaling with `exact_volume / voxel_volume`.
- `thin`: reuse `thickness()` but extended to return the sample points under `THIN_MM` (`return_points=True`), not stored in `meta`.
- Result: `{"mm", "solid_cm3", "hollow": [{"wall_mm", "material_cm3", "saved_pct"}], "pitch_mm", "thin_points": n, "secs"}`.

`render.thin_overlay(mesh, points, path)`: the standard front-3/4 view with red dots at the thin samples (project the points with the same matrix `render_view` uses; skip the ones behind the surface by a depth test against the z-buffer). Saved as `thin-<mm>.jpg`, shown in a `gr.Image` under the Markdown, hidden when there are no thin points.

Markdown:

```
**列印分析（80 mm）**
- 實心：42.1 cm³（約 NT$ 1,263）
- 挖空、壁厚 2 mm：約 11.3 cm³（省 73%，約 NT$ 339）
- 挖空、壁厚 3 mm：約 16.0 cm³（省 62%）
- 太薄（< 1 mm）的地方：紅點（耳朵、尾巴常見）。放大尺寸或換精細模式。
- FDM（線材）不用挖空，填充率就夠；光固化／尼龍粉末（SLA／SLS／MJF）依體積計價才值得。
  多數代印和切片軟體可以幫你挖空並開排料孔，下單時問一下。
```

Prices appear only when `prefs["price_twd_cm3"]` > 0 (金額用元).

Cut: producing a hollowed STL with drain holes. Trapped resin or powder and walls thinner than intended are real failure modes, services and slicers do it for free, and for FDM it changes nothing. The numbers above are what the user needs to decide.

Tests: `test_analyse_hollow` — a 40 mm solid cube: 2 mm walls → material within 5 % of `40³ − 36³` mm³; an open mesh returns the error; a plate 0.6 mm thick yields thin points and `thin_overlay` writes an image with red pixels.

---

## 8. Round-2 gaps

### 8.1 Checks and rescue beyond the single tab — in

Multi-view (`generate_multi` and the tab):

- Each `mv[tag]` gets `upload` → `prep_preview_multi(front, left, back, right, keep, grow, upscale)` returning the cut-out gallery (`m_cut`, moved up under the images) and one Markdown with a line per view that has warnings (`**背面**：主體碰到圖片邊緣…`). `concurrency_id="prep"`.
- One shared rescue row inside the tab's `設定` accordion (`只留最大塊`, `遮罩縮放`, `自動放大`), applied to all views. Per-view controls would be twelve widgets on a phone.
- `generate_multi` replaces `cutout(inp)` with `prep_single(path, keep, grow, upscale)` per view and stores `meta["prep"] = {"views": {tag: info}}`. `detail_md()` learns that shape.
- An extra check only here: views whose subject bounding-box heights differ by more than 25 % from the front view → `這張拍得比正面近／遠，距離要一樣`. Code `scale`. Threshold [UNVERIFIED], in `prefs["checks"]` as `mv_scale: 0.25`.

Text tab: `_t2i_pick()` switches from `cutout()` to `prep.raw()` + `prep.apply()` with defaults, so small subjects get upscaled and `t_cut` gets an advice line. No rescue controls: generated white-background images rarely need them, and a bad image is cheaper to regenerate than to rescue. `t2i_to_3d` stores `meta["prep"]`.

Tests: extend `test_preprocess_checks_and_rescue` with a four-view case (one view at half scale → `scale`), and a text-tab case asserting `prep` in the meta.

### 8.2 Webcam preview — fixed by removal

All five `gr.Image` inputs: `sources=["upload", "clipboard"]`. On iOS and Android the upload picker offers "拍照", which uses the native camera (full resolution, autofocus, HDR) and then fires `upload`, so the preview path already works. The in-page webcam widget grabs a low-resolution video frame, fires no `upload`, and was the only reason for the gap. Remove the comment about it in `build_ui()`.

[UNVERIFIED on a real phone]: that Gradio 5.50's upload input lets the OS offer the camera. First-session check; if it does not, restore `webcam` and bind `img.input` instead.

### 8.3 Hunyuan3D-2mv turbo — cut again

It would add about 5 GB, a second 2mv pipeline object for the arbiter to park in RAM, and an unverified weight subfolder, to speed up a mode that produces one result per run from real photos. Multi-view has no batch loop to amortise it. Revisit only if the first GPU session measures the current multi-view draft (25 steps, octree 256) above 40 s.

### 8.4 Last-resort voxel repair — in, small

Problems today (`printprep._voxel`): fixed `diag / 150` grid, half-voxel fattening, and for a mesh with a large opening `fill()` fills nothing, so the "repair" is a one-voxel hollow shell that reports as watertight.

- Rename the stage's internals to `_solidify(m, faces_cap)`; the stage name in `steps` stays `voxel` so old metas and `STAGE_ZH` still work. Add `method`.
- **Preferred path, when `igl` imports** (`_lib("igl")`): sample the generalized winding number on a grid over the padded bounding box (`N = 192` along the longest axis, fewer on the others) with `igl.fast_winding_number(V, F, Q)`, then `skimage.measure.marching_cubes(field, level=0.5)`. A winding-number field is defined for open meshes, so a large opening is closed where the surface "mostly surrounds" the point, real cavities stay empty, and the iso-surface has no staircase or fattening. `method = "winding"`. The function name differs across libigl releases (`fast_winding_number_for_meshes` in older ones): resolve with `getattr` and treat a missing name as "not available" [UNVERIFIED API name for 2.6.3].
- **Fallback path** (no `igl`): the current code with pitch `diag / 256`, plus shell detection: if filled voxels ≤ 1.3 × surface voxels, set `detail["thin_shell"] = True`. `method = "voxel"`.
- Accept the result only if it is watertight and its bounding box is within 3 % of the input's; otherwise keep the previous mesh and record `rejected`.
- `report_lines()`: when the voxel stage ran, add `- ⚠️ 用了最後手段重建外殼，細節會少一些；可以的話換種子或用精細模式重做`, and when `thin_shell`: `…而且只重建出一層薄殼，這個不建議直接印`.
- Gallery header: `store.repair_stats()` → `最後手段重建 N 件、仍不封閉 M 件`. This is the number that says whether the stage deserves more work.

Dependency: `libigl==2.6.3` [WEB PyPI: released 2026-09-01, `cp312-abi3` manylinux x86_64 wheels, requires `numpy`, `scipy`]. Licence: libigl core is MPL-2.0; PyPI metadata lists none, so confirm from the wheel's licence file at install [UNVERIFIED]. Install in `setup.sh` as its own `optional` step in venv A with `-c constraints.txt "numpy<2"`, followed by a self-test (import, winding number of a cube's centre ≈ 1, `numpy.__version__` still 1.x). If the wheel drags numpy to 2 or the test fails, uninstall and skip: the fallback path remains. Add `igl` to `printprep.available()`.

Tests: extend `test_repair_voxel_fallback_and_library_failure` — a sphere with the top 30 % removed and MeshFix disabled: with `igl`, result watertight with volume ≥ 80 % of the full sphere; without (`_LIBS["igl"] = None`), result flagged `thin_shell`. Skip the first half when `igl` is not installed in the test environment and say so in the output.

### 8.5 Upload-check thresholds — tooling in, tuning deferred

Thresholds cannot be tuned without the user's photos. What can be done now:

- `preprocess.checks()` also returns the raw numbers; `apply()` stores them as `info["measures"] = {"border": 0.031, "second_blob": 0.04, "subject_frac": 0.52, "bbox_px": 880, "src_px": 3024, "blur_var": 212.0}`. They land in `meta["prep"]["measures"]`.
- Module constants become defaults; `preprocess.configure(..., checks=prefs["checks"])` overrides them, so a threshold changes by editing `prefs.json` on the pod, no deploy.
- `detail_md()` shows the measures in the settings line for entries that have warnings.
- After the first few dozen rated generations, compare `measures` of low-rated and high-rated entries from the fetched `outputs/*/meta.json` and set the thresholds from that. Add this as an item in README's first-session checklist; no script now.

Test: `test_preprocess_checks_and_rescue` asserts `measures` keys and that a `checks` override changes which warnings fire.

---

## 9. Files touched

| File | Change |
|---|---|
| `pod/idle_guard.py` | REST v2 stop; `on_event`, `warn_secs()` |
| `pod/notify.py` | **new** — Telegram, CLI |
| `pod/prefs.py` | **new** — settings on the volume |
| `pod/boot.sh` | **new** — start-command entry point |
| `pod/start.sh` | `IMG3D_WS`, `settings.env`, `telegram.json` permissions |
| `pod/setup.sh` | arch list + `.build-arch`, `env-fingerprint.txt`, cached `libopengl0` deb, optional `libigl` step |
| `pod/app.py` | layout (§3.1), auto model, plan line, stages, error wrapper, prefs load/save, status strip, notifier hooks, multi/text prep, size radio, gallery split and analysis handlers, arch gate, `launch(prevent_thread_lock=True)` |
| `pod/gallery_store.py` | `preferred_model`, `typical_secs`, `repair_stats`, version bump |
| `pod/printprep.py` | `report(build=)`, `split`, `analyse`, `thickness(return_points=)`, `_solidify`, `available()` adds `igl` |
| `pod/preprocess.py` | `measures`, configurable thresholds, `scale` check helper |
| `pod/render.py` | `cut_preview`, `thin_overlay` |
| `start.ps1` | Telegram parameters and upload, `settings.env`, closing hint (UTF-8 with BOM) |
| `fetch.ps1` | none |
| `tests/test_fake.py` | about 18 new tests, 3 extended (listed per section) |
| `README.md` | deployment rewritten around template + network volume, Telegram setup, new tools, checklist items, licences (`libigl`) |
| `docs/spec.md` | round-3 implementation notes at the top, same format as rounds 1–2 |
| repo `.gitignore` | `img-to-3d/**/telegram.json` |
| repo `CLAUDE.md` | img-to-3d row: template/boot, network volume, Telegram file location, new tests |

New `--fake` switches: `IMG3D_PREFS`, `IMG3D_TG_FAKE_DIR`, `IMG3D_TG_API`, `IMG3D_FAKE_GPU`, `IMG3D_FAKE_UPTIME`, `IMG3D_GPU_CAP`, `IMG3D_BOOT_DRY`. Fake mode must keep running without torch.

---

## 10. Implementation order

1. **F0** stop call (minutes) and its test.
2. **`prefs.py`** and `gallery_store` helpers with tests. Everything later reads them.
3. **O8**: `notify.py`, guard events, `start.ps1` parameters, app hooks. Self-contained and testable against a local HTTP server.
4. **O9**: `boot.sh`, `start.sh`/`setup.sh` changes, arch gate, README deployment section. Needs no GPU to write, but it is the first thing to verify on one.
5. **O7**: layout, auto model, plan line, errors, status strip, webcam removal, multi/text prep (§8.1, §8.2). The largest UI diff: do it in one pass and rerun every existing Playwright flow, since output tuples of five generator handlers are touched.
6. **O10** then **O11**: `printprep`/`render` functions with unit tests first, gallery UI second.
7. **§8.4, §8.5** repair and measures.
8. README, `docs/spec.md` notes, `CLAUDE.md` row; full `tests/test_fake.py` and the iPhone-size `--fake` run.

One GPU session afterwards should cover, in this order: the existing round-1/2 checklist, then template boot, network volume, idle stop with the pod key, Telegram end to end.

---

## 11. Risks, ranked

1. **Start command on a live pod is unverified.** Parsing of the command, and `/workspace` being mounted when it runs, come from docs and RunPod's own image sources, not from a test. A wrong command can leave a pod whose container never becomes ready. Mitigation: `exec /start.sh` is unconditional and `boot.sh` is backgrounded; verify on a throwaway pod before pointing the real volume at the template.
2. **Auto-stop is still unproven and its REST fallback was dead.** v1 retired two days ago; whether the pod-scoped key can stop its own pod has never been tested. Self-start makes it easier to leave a pod running, so this must be the first live test. The `stop_failed` Telegram message is the backstop.
3. **Network volume portability breaks compiled code.** Extensions built for one GPU family may not load on another, and a different image tag breaks both venvs. The arch list, `.build-arch` gate and fingerprint check contain it, but the multi-arch build itself is unverified for five extensions.
4. **Network volume trade-offs.** Secure Cloud pricing, GPU stock tied to one data centre, and unknown import/load speed from network storage. If start-up is slow, the fallback is the plain volume disk with the same template; nothing else in this spec depends on the network volume.
5. **The O7 rewrite can regress working flows.** Batch, compare, refine and gallery selection depend on exact output tuples and on Gradio 5.50 quirks documented in rounds 1–2. Budget for a full fake-mode regression pass.
6. **Default "草稿 × 4" on unmeasured timings.** If a draft takes much longer than expected on real hardware, the default costs time. The plan line shows the measured typical time after two runs; the default is one line in `prefs.DEFAULTS`.
7. **Telegram token on a rented machine**, and the password in the boot message. Mitigated by a dedicated bot, a `chmod 600` file or a RunPod Secret, and the `include_password` switch.
8. **Split depends on a manifold input and on hole placement heuristics.** Thin or multi-island cross-sections may get no holes; the tool says so instead of guessing.
9. **Hollow estimate is a voxel approximation** (pitch ≥ 0.4 mm). Good for a decision, not for a quote; the text says "約".
10. **`libigl` against `numpy<2`** is unverified; the step is optional and self-testing.
11. **`prefs.json` assumes one user.** Two browser tabs generating at once would interleave saves; last write wins, which is acceptable here.

---

## 12. Open [UNVERIFIED] items in one place

- Console parsing of the start command (JSON form recommended); `/workspace` mounted before it runs.
- Pod-scoped `RUNPOD_API_KEY` allowed to call `runpodctl pod stop` / `POST /v2/pods/{id}/action` on its own pod.
- Which data centres have 24 GB cards with a network volume; Secure Cloud price difference; venv import speed on a network volume.
- A native RunPod phone app (docs mention none; the mobile web console is assumed).
- `TORCH_CUDA_ARCH_LIST` honoured by diso, CuMesh, FlexGEMM, nvdiffrast, o-voxel.
- Phone upload picker offering the camera through Gradio 5.50's image input.
- `libigl==2.6.3`: function name, numpy 1.x compatibility, licence file.
- All thresholds: upload checks, `mv_scale`, the 45 s notification threshold, pin clearance 0.25 mm.
