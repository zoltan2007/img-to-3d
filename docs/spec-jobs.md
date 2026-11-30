# img-to-3d: background jobs (round 5) — design as built

Built 2026-11-30 (`gallery_store.APP_VERSION = "2026-11-30.5"`). Tested in `tests/test_fake.py` (79 tests, 12 new) and with Playwright against `app.py --fake` on an iPhone 13 viewport. **Not run on a GPU or behind the RunPod proxy yet.**

## Problem

Every long handler (`generate_single`, `compare_single`, `generate_multi`, `t2i_generate`, `t2i_to_3d`, `refine_current`, `gallery_refine`, `gallery_analyse`) was a Gradio event bound to the browser session. When a phone switches app or locks, the connection drops, Gradio stops iterating the generator (a batch of 4 stops midway), the result never reaches the page and per-session state (candidates, compare views, current id) is lost.

## Design

```
button ──submit_*()──► JobManager.submit() ──► outputs/_jobs/<id>.json (queued)
   (returns at once)            │
                                ▼  one daemon thread, FIFO
                     run_job(): fn(**args, progress=ctl.progress)
                     each yield → ctl.payload(out) → record (rev += 1)
page: gr.Timer(2 s busy / 8 s idle) → jobs_tick()
      → status line + cancel button per tab
      → hidden "sig" textboxes ("<job id>:<rev>")
      → sig.change → render_<tab>() → the same outputs the generator used to yield
```

- **`pod/jobs.py`** (`JobManager`, `Ctl`, `JobCancelled`, `encode`/`decode`). Standard library + Pillow; does not import gradio.
  - Record: `id, kind, slot, title, args, status, progress{frac,desc}, created, started, finished, made, entries, error, payload, rev, dedupe, notes, extra`. Status: `queued / running / done / failed / cancelled / interrupted`.
  - Written as `<id>.json` (temp file + `os.replace`) on every state change and on every yield; progress at most every 2 s.
  - Uploaded inputs are copied to `_jobs/<id>/in/` before queuing (Gradio temp files can vanish); deleted when the job is done, kept for failed/cancelled/interrupted so they can be re-run. `preprocess.alias()` gives the copy the upload's cut-out cache entry.
  - Payload encoding: PIL images go to `_jobs/<id>/ui/*.png` (an image opened from a file keeps its path), tuples become lists, unknown types become `None`. So a finished job re-renders identically after an app restart.
  - At start-up, `queued`/`running` records become `interrupted`; the `made` gallery folders without `meta.json` are deleted, complete ones are listed in `entries`.
  - Duplicate guard: `dedupe` = kind + hash of the arguments (image files by content hash). Same key within 8 s, or an identical job still queued → the existing job is returned and the page shows a toast.
  - Pruning keeps the newest 200 records (`IMG3D_JOB_KEEP`); active jobs are never pruned; only `_jobs/` files are deleted, never gallery entries.
- **Generation code is unchanged.** `run_job` looks the function up by name and passes `ctl.progress` (same call shape as `gr.Progress`). Old direct calls (tests, `selftest.py`) still work.
- **Gallery entries made by a job**: `new_entry()` registers the folder with `jobs.current()` (thread-local). After the run, complete folders become `job.entries`; half-written ones are removed.
- **Cancel.** Queued → removed from the queue. Running → an event; `Ctl.progress()` and the loop between yields raise `JobCancelled`, a `BaseException`, so the per-seed `except Exception` in the batch loop does not swallow it and `ARB.use` releases its lock normally. `Worker.call` now catches an exception from its progress callback and raises it only after the worker's reply arrives, so the JSON-lines protocol with the second-venv worker never desyncs; a cancel during a TRELLIS.2 or text-to-image call takes effect when that call returns. In-process pipelines get no callback, so a GPU call is never interrupted.
- **Errors.** `gr.Error` text is stored as is; anything else goes through `_unexpected()` (traceback to `app.log`, one Chinese line). The generation code contains no `gr.Info`/`gr.Warning`; `Ctl.note()` exists for that and shows in the status line.
- **Idle guard.** `busy_fn` is `guard_busy()` = GPU lock held or any job queued/running. The bodies still enter `busy()` (`GUARD.job()`), so the countdown restarts when a job ends. Submitting while the guard is stopping is refused. The poll and render handlers are excluded from "activity" (`wrap_activity` skip list), otherwise an open page would never let the pod stop.
- **Telegram.** `note_done` / `note_fail` stay inside the bodies, so each job notifies once; cancelled and interrupted jobs do not notify; polling and re-rendering never send.

## What moved to jobs

| Button | Kind | Tab slot |
|---|---|---|
| 生成 3D 模型 (single, 1–4 seeds) | `single` | single |
| 三個模型都跑（比較） | `compare` | single |
| 用精細模式重做 / ✓ 保留並用精細重做 | `refine` (keeps the batch as context) | single |
| 用多張圖生成 | `multi` | multi |
| ① 產生圖片 | `t2i` | t2i |
| ② 用這張圖生成 3D | `t2i3d` (the chosen image and its cut-out cache are copied) | t3d |
| 作品庫：精細重做 | `grefine` (body now returns the new id) | gallery |
| 作品庫：列印分析 | `analyse` | gallery |

Kept interactive (fast, CPU, seconds at most): cut-out preview on upload, gallery browsing/select/keep/rate/title/delete, re-STL, cut preview, split in two (manifold3d is fast), zip, doctor and bundle.

## Page

- Each tab has a status box under its main button: queued (position), running (percent, stage text, elapsed, "已開始，可以離開這個網頁或關掉螢幕…"), or the last result / failure reason / 中斷; plus a cancel button.
- On load, reload, and when the page becomes visible again (`visibilitychange` clicks a hidden poke button), `jobs_tick` runs; a changed sig re-renders that tab from the latest job that has a payload. Restored: preview, files, info, seed, cut-out, advice, compare radio and views, batch gallery (captions rebuilt from current meta, so ✓ kept marks are right), batch state, current id, follow-up buttons, and — only if the upload box is empty — the photo. Missing files (deleted entries) are dropped from the payload instead of breaking the render.
- `Model3D` always receives a real value (path or `None`): renders run only when the sig changes, never as `gr.update()` (that crashes the 5.50 front end).
- **History** (「生成紀錄」) is an accordion at the top of 作品庫, not a fifth tab: on a 390 px phone the fifth tab did not fit and Gradio's tab bar overlapped/hid tabs. Cards are HTML; their buttons call `img3dJob()` (in `Blocks(head=…)`), which writes `action:id|time` into a CSS-hidden textbox whose `change` runs `history_cmd` / `history_open`. Thumbnails open the work in the gallery (filters reset, list extended to include it, detail scrolled into view). The accordion label shows "N 個進行中、N 個排隊、N 個失敗".
- Gallery detail: 「全部打包下載（.zip）」 — every file in the entry folder except `preview.glb` and dot files, under `<id>/` in the archive, built in `outputs/_tmp/zip/`.
- Phone width: tab padding reduced and the gallery grid's 100 px column minimum removed; the page is now 390 px on an iPhone 13 on every tab (it was 411/420 px before this round).

## Differences from the request, and known limits

1. History is a section of the gallery tab (see above), not its own tab.
2. Done jobs cannot be re-run (their copied inputs are deleted to save disk); failed, cancelled and interrupted can.
3. One FIFO for everything: a CPU print analysis waits behind a GPU batch.
4. pymeshlab (Qt) used from a non-main thread makes the Python process abort intermittently **at interpreter exit** (`malloc_consolidate`), reproduced without jobs by calling `simplify()` from any thread. The old app already ran it on Gradio worker threads; 30 threaded calls followed by main-thread calls ran fine. `tests/test_fake.py` therefore ends with `os._exit()` so its exit code is reliable.
5. On a real GPU: in-process model calls cannot be stopped midway, so "停止" can take as long as the current seed (minutes for TRELLIS.2 1536). Behind the RunPod proxy the page makes one short request every 2 s while a job runs (8 s idle); if the proxy drops the SSE stream, the next tick or a reload re-attaches — nothing on the server depends on the connection.
