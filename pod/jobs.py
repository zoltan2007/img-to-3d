# -*- coding: utf-8 -*-
"""背景工作（第五版）：按「生成」只是排一個工作，真正的生成在伺服器的一條背景執行緒裡跑，
跟網頁連線無關——手機切到別的 App、關掉螢幕、關掉分頁都不會中斷，回來再看結果。

  outputs/_jobs/<工作編號>.json     每個工作一筆紀錄（每次狀態改變都先寫暫存檔再改名）
  outputs/_jobs/<工作編號>/in/      開始前先把上傳的圖片複製進來（Gradio 的暫存檔可能會不見）；做完就刪
  outputs/_jobs/<工作編號>/ui/      畫面要用、但不是檔案的圖（例如去背預覽），重新整理或程式重開也拿得到

- 一條背景執行緒、先來先做（FIFO），單一使用者。同時按兩次（同樣的設定、8 秒內）只會排一個。
- 狀態：queued（排隊）／running（進行中）／done（完成）／failed（失敗）／cancelled（已取消）／
  interrupted（中斷：程式重開時還沒做完；可以重跑）。
- 進度：progress(frac, desc=…) 跟 gr.Progress 一樣的呼叫方式。取消：在下一次回報進度（或兩個種子之間）
  丟 JobCancelled（BaseException，生成程式裡的 except Exception 攔不到它）。顯卡呼叫中間不會被打斷。
- 畫面：生成函式每 yield 一次，就把那一組輸出存成這個工作的 payload（PIL 圖存成 ui/ 的 PNG）。
  網頁每幾秒問一次，有新的就畫出來。
- 最多留 keep（預設 200）筆紀錄；刪紀錄絕不會刪作品庫。

只用標準函式庫＋Pillow，不 import gradio（錯誤怎麼翻成中文由 app.py 傳 describe_error 進來）。
"""
import collections
import json
import os
import shutil
import threading
import time
import uuid

ACTIVE = ("queued", "running")
TERMINAL = ("done", "failed", "cancelled", "interrupted")
STATUS_ZH = {"queued": "排隊中", "running": "進行中", "done": "完成", "failed": "失敗", "cancelled": "已取消",
             "interrupted": "中斷"}
DUP_SECS = 8.0            # 同樣的設定在幾秒內又按一次 → 當作連點，不重複排
PROGRESS_WRITE_SECS = 2.0  # 進度最多每幾秒寫一次檔（狀態改變一定馬上寫）

_TLS = threading.local()


class JobCancelled(BaseException):
    """使用者按了取消。BaseException：生成程式裡「一個種子失敗不影響其他」的 except Exception 不會吞掉它。"""


def current():
    """在背景執行緒裡：目前這個工作的控制物件（Ctl）；不是在工作裡就是 None。"""
    return getattr(_TLS, "ctl", None)


# ───────────────────────── payload ↔ JSON ─────────────────────────

def _is_pil(v):
    return hasattr(v, "save") and hasattr(v, "size") and hasattr(v, "mode")


def encode(v, ui_dir, cache=None):
    """把生成函式 yield 出來的東西轉成 JSON 存得下的樣子。PIL 圖 → {"__img__": 路徑}（從檔案打開的圖直接用原檔）。
    cache：同一個圖物件只存一次。看不懂的型別 → None。"""
    if cache is None:
        cache = {}
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, (list, tuple)):
        return [encode(x, ui_dir, cache) for x in v]
    if isinstance(v, dict):
        return {str(k): encode(x, ui_dir, cache) for k, x in v.items()}
    if _is_pil(v):
        key = id(v)
        if key in cache:
            return cache[key]
        src = getattr(v, "filename", "") or ""
        if src and os.path.exists(src):
            out = {"__img__": src}
        else:
            os.makedirs(ui_dir, exist_ok=True)
            p = os.path.join(ui_dir, "%s.png" % uuid.uuid4().hex[:10])
            try:
                v.save(p)
                out = {"__img__": p}
            except Exception:   # noqa: BLE001
                out = None
        cache[key] = out
        return out
    try:   # numpy 的數字
        return v.item()
    except Exception:   # noqa: BLE001
        return None


def decode(v):
    """encode 的反方向：{"__img__": p} → 路徑字串。"""
    if isinstance(v, list):
        return [decode(x) for x in v]
    if isinstance(v, dict):
        if set(v) == {"__img__"}:
            return v["__img__"]
        return {k: decode(x) for k, x in v.items()}
    return v


# ───────────────────────── 控制物件（給生成程式用） ─────────────────────────

class Ctl:
    """背景執行緒裡傳給生成程式的東西：progress（跟 gr.Progress 一樣叫）、payload()、checkpoint()、made()、note()。"""

    def __init__(self, mgr, jid):
        self.mgr = mgr
        self.jid = jid
        self.cancel = threading.Event()
        self._cache = {}
        self._last_write = 0.0

    @property
    def dir(self):
        return os.path.join(self.mgr.root, self.jid)

    def checkpoint(self):
        if self.cancel.is_set():
            raise JobCancelled()

    def progress(self, frac=None, desc="", **_kw):
        """跟 gr.Progress.__call__ 一樣：progress(0.3, desc="…")。按了取消就在這裡停（丟 JobCancelled）。"""
        try:
            f = None if frac is None else max(0.0, min(1.0, float(frac)))
        except (TypeError, ValueError):
            f = None
        now = time.time()
        with self.mgr.lock:
            job = self.mgr._jobs.get(self.jid)
            if job is not None:
                job["progress"] = {"frac": f if f is not None else (job.get("progress") or {}).get("frac"),
                                   "desc": str(desc or "")}
                self.mgr._tick()
        if now - self._last_write >= PROGRESS_WRITE_SECS:
            self._last_write = now
            self.mgr._save(self.jid)
        self.checkpoint()

    __call__ = progress

    def set_progress(self, frac=None, desc=""):
        """跟 progress 一樣記進度，但按了取消也不丟例外（第五輪：自動優化自己在兩個候選之間停）。"""
        try:
            self.progress(frac, desc)
        except JobCancelled:
            pass

    def cancel_requested(self):
        return self.cancel.is_set()

    def set_extra(self, **kw):
        """記在工作紀錄的 extra（例如自動優化的 run 編號 ref：中斷後「接著做」用）。"""
        with self.mgr.lock:
            job = self.mgr._jobs.get(self.jid)
            if job is not None:
                job["extra"] = dict(job.get("extra") or {}, **kw)
                self.mgr._tick()
        self.mgr._save(self.jid)

    def tqdm(self, it, *a, **k):   # gr.Progress 也有這個；我們的程式沒用到，給個不會壞的版本
        return it

    def payload(self, out):
        enc = encode(out, os.path.join(self.dir, "ui"), self._cache)
        self.mgr._update(self.jid, payload=enc, bump=True)

    def made(self, gid):
        """生成程式建了一筆作品庫資料夾（還不一定完整）。"""
        with self.mgr.lock:
            job = self.mgr._jobs.get(self.jid)
            if job is not None and gid not in job["made"]:
                job["made"].append(gid)
        self.mgr._save(self.jid)

    def note(self, text):
        """生成程式想跳的提示（gr.Info／gr.Warning 在背景執行緒沒地方跳）→ 記在工作上，網頁顯示。"""
        with self.mgr.lock:
            job = self.mgr._jobs.get(self.jid)
            if job is not None:
                job["notes"] = (job.get("notes") or [])[-9:] + [str(text)]
                self.mgr._tick()
        self.mgr._save(self.jid)


# ───────────────────────── 工作管理 ─────────────────────────

def new_job_id():
    """j<台灣時間 YYYYMMDD-HHMMSS>-<4 個十六進位字>（跟作品庫的編號一樣用台灣時間）。"""
    return "j" + time.strftime("%Y%m%d-%H%M%S", time.gmtime(time.time() + 8 * 3600)) + "-" + uuid.uuid4().hex[:4]


class JobManager:
    """runner(job, ctl)：真正去跑（app.py 的 run_job）。entry_ok(gid)：作品庫這筆完整嗎（有 meta.json）。
    discard(gid)：刪掉做到一半的作品庫資料夾。describe_error(e)：錯誤 → 給人看的中文。
    on_finish(job)：做完（任何結果）之後呼叫一次。"""

    def __init__(self, root, runner, entry_ok=None, discard=None, describe_error=None, log=print, keep=200,
                 clock=time.time, on_finish=None, on_interrupted=None):
        self.root = root
        self.runner = runner
        self.entry_ok = entry_ok or (lambda gid: True)
        self.discard = discard or (lambda gid: None)
        self.describe_error = describe_error or (lambda e: str(e) or type(e).__name__)
        self.log = log
        self.keep = int(keep)
        self.clock = clock
        self.on_finish = on_finish
        self.on_interrupted = on_interrupted     # 程式重開時，每個變成「中斷」的工作呼叫一次（第五輪：自動優化）
        self.lock = threading.RLock()
        self.cond = threading.Condition(self.lock)
        self._jobs = {}
        self._queue = collections.deque()
        self._ctl = {}
        self._thread = None
        self._stop = False
        self.rev = 0
        os.makedirs(root, exist_ok=True)

    # ── 檔案 ──
    def _path(self, jid):
        return os.path.join(self.root, jid + ".json")

    def _save(self, jid):
        with self.lock:
            job = self._jobs.get(jid)
            if job is None:
                return
            data = json.dumps(job, ensure_ascii=False)
        tmp = self._path(jid) + ".%d.tmp" % threading.get_ident()
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(data)
            os.replace(tmp, self._path(jid))
        except OSError as e:
            self.log("工作紀錄寫不進去（%s）：%r" % (jid, e))

    def _tick(self):
        self.rev += 1

    def _update(self, jid, bump=True, **changes):
        with self.lock:
            job = self._jobs.get(jid)
            if job is None:
                return None
            job.update(changes)
            if bump:
                job["rev"] = job.get("rev", 0) + 1
            self._tick()
        self._save(jid)
        return job

    def load(self):
        """程式啟動：讀回所有紀錄。還在排隊／進行中的 = 上次程式關掉時沒做完 → 中斷（可以重跑）。"""
        n_int = 0
        try:
            names = sorted(os.listdir(self.root))
        except OSError:
            names = []
        for name in names:
            p = os.path.join(self.root, name)
            if name.endswith(".tmp"):
                try:
                    os.remove(p)
                except OSError:
                    pass
                continue
            if not name.endswith(".json"):
                continue
            try:
                with open(p, encoding="utf-8") as fh:
                    job = json.load(fh)
                jid = job["id"]
            except (OSError, ValueError, KeyError, TypeError):
                self.log("壞掉的工作紀錄，略過：%s" % name)
                continue
            job.setdefault("made", [])
            job.setdefault("entries", [])
            changed = job.get("status") in ACTIVE
            if changed:
                job["status"] = "interrupted"
                job["error"] = "程式重開了，這個工作沒有做完（已做好的會留在作品庫）"
                job["finished"] = job.get("finished") or self.clock()
                job["entries"] = [g for g in job["made"] if self._ok(g)]
                for g in job["made"]:
                    if g not in job["entries"]:
                        self._discard(g)
                job["rev"] = job.get("rev", 0) + 1
                n_int += 1
            with self.lock:
                self._jobs[jid] = job
            if changed:
                self._save(jid)
                if self.on_interrupted is not None:
                    try:
                        self.on_interrupted(dict(job))
                    except Exception as e:   # noqa: BLE001
                        self.log("on_interrupted 出錯（%s）：%r" % (jid, e))
        self._tick()
        if n_int:
            self.log("程式重開：%d 個沒做完的工作標成「中斷」（可以到「生成紀錄」重跑）" % n_int)
        self._prune()
        return n_int

    def _ok(self, gid):
        try:
            return bool(self.entry_ok(gid))
        except Exception:   # noqa: BLE001
            return False

    def _discard(self, gid):
        try:
            self.discard(gid)
        except Exception as e:   # noqa: BLE001
            self.log("清掉做一半的作品失敗（%s）：%r" % (gid, e))

    # ── 排工作 ──
    def submit(self, kind, slot, title, args, files=None, dedupe=None, extra=None):
        """排一個工作。files = {參數名: 路徑或路徑清單}：先複製進 in/，args 裡換成新路徑。
        回傳 (工作, 是不是新排的)。dedupe：一樣的值在 DUP_SECS 秒內（或還在排隊）→ 回傳原本那個。"""
        now = self.clock()
        with self.lock:
            if dedupe:
                for job in self._jobs.values():
                    if job.get("dedupe") == dedupe and (
                            now - job["created"] < DUP_SECS or job["status"] == "queued"):
                        return dict(job), False
            jid = new_job_id()
            while jid in self._jobs:
                jid = new_job_id()
        args = dict(args)
        in_dir = os.path.join(self.root, jid, "in")
        for name, src in (files or {}).items():
            if isinstance(src, (list, tuple)):
                args[name] = [self._copy_in(s, in_dir, "%s-%d" % (name, i)) for i, s in enumerate(src)]
            else:
                args[name] = self._copy_in(src, in_dir, name)
        job = {"id": jid, "kind": kind, "slot": slot, "title": title, "args": args, "status": "queued",
               "progress": {"frac": None, "desc": ""}, "created": now, "started": None, "finished": None,
               "made": [], "entries": [], "error": "", "payload": None, "rev": 1, "dedupe": dedupe,
               "notes": [], "extra": extra or {}}
        with self.cond:
            self._jobs[jid] = job
            self._queue.append(jid)
            self._tick()
            self.cond.notify_all()
        self._save(jid)
        self.log("排工作 %s：%s" % (jid, title))
        self._prune()
        return dict(job), True

    @staticmethod
    def _copy_in(src, in_dir, name):
        if not src or not isinstance(src, str) or not os.path.exists(src):
            return src
        os.makedirs(in_dir, exist_ok=True)
        ext = os.path.splitext(src)[1] or ".png"
        dst = os.path.join(in_dir, name + ext)
        shutil.copyfile(src, dst)
        return dst

    def rerun(self, jid):
        """重跑：同樣的種類、設定、輸入（in/ 裡的檔案）排一個新的。回傳 (新工作, 是不是新排的) 或 (None, 原因)。"""
        with self.lock:
            old = self._jobs.get(jid)
            if old is None:
                return None, "找不到這個工作"
            if old["status"] in ACTIVE:
                return None, "這個工作還在排隊或進行中"
            old = json.loads(json.dumps(old))
        files = {}
        for k, v in old["args"].items():
            vs = v if isinstance(v, list) else [v]
            if any(isinstance(x, str) and x.startswith(os.path.join(self.root, jid) + os.sep) for x in vs):
                files[k] = v
                if not all(isinstance(x, str) and os.path.exists(x) for x in vs if x):
                    return None, "原本的輸入圖片已經不在了，請重新上傳"
        args = {k: v for k, v in old["args"].items() if k not in files}
        args.update(files)
        job, new = self.submit(old["kind"], old["slot"], old["title"], args, files=files, dedupe=None,
                               extra=dict(old.get("extra") or {}, rerun_of=jid))
        return job, new

    # ── 取消、刪紀錄 ──
    def cancel(self, jid):
        """排隊中 → 直接取消；進行中 → 在下一個安全的地方停（兩個種子／兩個階段之間）。回傳說明。"""
        with self.lock:
            job = self._jobs.get(jid)
            if job is None:
                return "找不到這個工作"
            if job["status"] == "queued":
                try:
                    self._queue.remove(jid)
                except ValueError:
                    pass
                job.update(status="cancelled", finished=self.clock(), error="還沒開始就取消了")
                job["rev"] = job.get("rev", 0) + 1
                self._tick()
                msg = "已取消（還沒開始）"
            elif job["status"] == "running":
                ctl = self._ctl.get(jid)
                if ctl is not None:
                    ctl.cancel.set()
                job["cancel_requested"] = True
                job["rev"] = job.get("rev", 0) + 1
                self._tick()
                msg = "會在目前這一步做完後停下來（顯卡正在算的那一步不會被打斷）"
            else:
                return "這個工作已經結束了"
        self._save(jid)
        return msg

    def remove(self, jid):
        """從紀錄刪掉（不會刪作品庫）。還在排隊／進行中的不能刪。"""
        with self.lock:
            job = self._jobs.get(jid)
            if job is None or job["status"] in ACTIVE:
                return False
            del self._jobs[jid]
            self._tick()
        self._delete_files(jid)
        return True

    def _delete_files(self, jid):
        try:
            os.remove(self._path(jid))
        except OSError:
            pass
        shutil.rmtree(os.path.join(self.root, jid), ignore_errors=True)

    def _prune(self):
        """只留最新 keep 筆（還在排隊／進行中的一定留）。只刪紀錄和 _jobs 底下的檔案，不碰作品庫。"""
        with self.lock:
            jobs = sorted(self._jobs.values(), key=lambda j: (j["created"], j["id"]), reverse=True)
            drop = [j["id"] for j in jobs[self.keep:] if j["status"] not in ACTIVE]
            for jid in drop:
                del self._jobs[jid]
            if drop:
                self._tick()
        for jid in drop:
            self._delete_files(jid)
        return len(drop)

    # ── 查詢 ──
    def get(self, jid):
        with self.lock:
            job = self._jobs.get(jid)
            return dict(job) if job else None

    def list(self, limit=None):
        with self.lock:
            jobs = sorted(self._jobs.values(), key=lambda j: (j["created"], j["id"]), reverse=True)
            jobs = [dict(j) for j in jobs[:limit]] if limit else [dict(j) for j in jobs]
        return jobs

    def latest(self, slots, with_payload=False, active=False, terminal=False):
        """slots（字串或清單）裡最新的一個工作。with_payload：要有畫面可以畫的；active：排隊或進行中的
        （回傳最早的那個 = 正在跑或下一個）。"""
        if isinstance(slots, str):
            slots = (slots,)
        with self.lock:
            jobs = [j for j in self._jobs.values() if j.get("slot") in slots]
            if active:
                jobs = [j for j in jobs if j["status"] in ACTIVE]
                jobs.sort(key=lambda j: (j["status"] != "running", j["created"], j["id"]))
                return dict(jobs[0]) if jobs else None
            if with_payload:
                jobs = [j for j in jobs if j.get("payload") is not None]
            if terminal:
                jobs = [j for j in jobs if j["status"] in TERMINAL]
            if not jobs:
                return None
            return dict(max(jobs, key=lambda j: (j["created"], j["id"])))

    def active(self):
        with self.lock:
            run = [dict(j) for j in self._jobs.values() if j["status"] == "running"]
            return run + [dict(self._jobs[jid]) for jid in self._queue if jid in self._jobs]

    def busy(self):
        with self.lock:
            return any(j["status"] in ACTIVE for j in self._jobs.values())

    def position(self, jid):
        """排第幾：0 = 正在跑；1 = 下一個；None = 不在排隊。"""
        with self.lock:
            job = self._jobs.get(jid)
            if job is None:
                return None
            if job["status"] == "running":
                return 0
            if jid in self._queue:
                running = any(j["status"] == "running" for j in self._jobs.values())
                return list(self._queue).index(jid) + (1 if running else 0)
            return None

    def wait(self, jid, timeout=30.0):
        """測試用：等到這個工作結束。回傳最後的狀態。"""
        t0 = time.time()
        while time.time() - t0 < timeout:
            job = self.get(jid)
            if job is None or job["status"] in TERMINAL:
                return job
            time.sleep(0.02)
        return self.get(jid)

    # ── 背景執行緒 ──
    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop = False
        self._thread = threading.Thread(target=self._loop, daemon=True, name="jobs-worker")
        self._thread.start()

    def stop(self, wait=5.0):
        with self.cond:
            self._stop = True
            self.cond.notify_all()
        if self._thread is not None:
            self._thread.join(wait)

    def _loop(self):
        while True:
            with self.cond:
                while not self._queue and not self._stop:
                    self.cond.wait(1.0)
                if self._stop:
                    return
                jid = self._queue.popleft()
                job = self._jobs.get(jid)
                if job is None or job["status"] != "queued":
                    continue
                ctl = Ctl(self, jid)
                self._ctl[jid] = ctl
                job.update(status="running", started=self.clock())
                job["rev"] = job.get("rev", 0) + 1
                self._tick()
                snap = json.loads(json.dumps(job))
            self._save(jid)
            try:
                self._run(snap, ctl)
            except Exception as e:   # noqa: BLE001 — 背景執行緒絕對不能死
                self.log("工作執行緒出錯（%s）：%r" % (jid, e))
            finally:
                with self.lock:
                    self._ctl.pop(jid, None)

    def _run(self, snap, ctl):
        jid = snap["id"]
        self.log("開始工作 %s：%s" % (jid, snap["title"]))
        _TLS.ctl = ctl
        status, error = "done", ""
        try:
            self.runner(snap, ctl)
        except JobCancelled:
            status, error = "cancelled", "已取消（做好的會留在作品庫）"
        except Exception as e:   # noqa: BLE001
            status = "failed"
            try:
                error = self.describe_error(e)
            except Exception:   # noqa: BLE001
                error = str(e) or type(e).__name__
        except BaseException:
            status, error = "interrupted", "程式結束了，這個工作沒有做完"
            raise
        finally:
            _TLS.ctl = None
            with self.lock:
                job = self._jobs.get(jid)
                made = list(job["made"]) if job else []
            entries = [g for g in made if self._ok(g)]
            for g in made:
                if g not in entries:
                    self._discard(g)
            if status == "done" and job is not None and job.get("cancel_requested"):
                status, error = "cancelled", "已取消（停下來之前已經做完了）"
            job = self._update(jid, status=status, error=error, finished=self.clock(), entries=entries)
            if status == "done":
                shutil.rmtree(os.path.join(self.root, jid, "in"), ignore_errors=True)
            secs = (job["finished"] - (job["started"] or job["finished"])) if job else 0
            self.log("工作 %s %s（%.0f 秒）%s" % (jid, STATUS_ZH.get(status, status), secs,
                                             ("：" + error.splitlines()[0][:200]) if error else ""))
            if self.on_finish is not None and job is not None:
                try:
                    self.on_finish(dict(job))
                except Exception as e:   # noqa: BLE001
                    self.log("on_finish 出錯：%r" % e)
            self._prune()
