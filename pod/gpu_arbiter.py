# -*- coding: utf-8 -*-
"""顯卡調度：同一時間只讓一個模型用顯卡。

- 主程式裡的模型（TripoSG、Hunyuan3D-2mv、Hunyuan3D-2.1）：第一次用才載入；
  換別的模型時先搬回 CPU 記憶體（再用時搬回顯卡只要幾秒）。
- 背景工作程序（TRELLIS.2、文字轉圖片）：另一套 Python 環境，用 JSON lines 通訊；
  同時最多只開一個（省系統記憶體），閒置 10 分鐘自動關掉。

只用標準函式庫；torch 只在正式模式才 import。
"""
import collections
import gc
import json
import os
import queue
import subprocess
import threading
import time


class WorkerError(Exception):
    """worker 回報失敗或中途結束。oom=True 表示顯示記憶體不足。"""

    def __init__(self, msg, oom=False, log_tail="", died=False):
        super().__init__(msg)
        self.oom = oom
        self.log_tail = log_tail
        self.died = died


def tail(path, n=20, start=0):
    """紀錄檔最後 n 行；start = 這次啟動時檔案的大小（只看這次的紀錄）。"""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(start, size - 16384))
            lines = fh.read().decode("utf-8", "replace").splitlines()
        return "\n".join(lines[-n:])
    except OSError:
        return ""


class Worker:
    """一個背景工作程序。call() 是同步的；同一時間只會有一個呼叫（由 Arbiter 的鎖保證）。"""

    def __init__(self, name, argv, log_path, env=None, cwd=None):
        self.name = name
        self.argv = list(argv)
        self.log_path = log_path
        self.env = env
        self.cwd = cwd
        self.proc = None
        self.q = None
        self.loaded = False
        self.poisoned = False      # 顯示記憶體不足過：子模型可能還卡在顯卡上，下次用之前重開
        self.last_used = time.time()
        self._next_id = 0
        self._log_start = 0
        self._lock = threading.Lock()

    def tail(self, n=20):
        return tail(self.log_path, n, self._log_start)

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self):
        if self.alive():
            return
        os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
        logf = open(self.log_path, "ab")
        self._log_start = logf.tell()
        logf.write(("\n===== %s 啟動 %s =====\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), " ".join(self.argv))).encode())
        logf.flush()
        env = dict(os.environ)
        if self.env:
            env.update(self.env)
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        self.proc = subprocess.Popen(
            self.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=logf,
            env=env, cwd=self.cwd, text=True, encoding="utf-8", bufsize=1,
        )
        logf.close()   # 子程序有自己的一份
        self.q = queue.Queue()
        self.loaded = False
        self.poisoned = False
        threading.Thread(target=self._reader, args=(self.proc, self.q), daemon=True,
                         name="worker-%s-reader" % self.name).start()

    def _reader(self, proc, q):
        for line in proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                q.put(json.loads(line))
            except ValueError:
                print("[%s] 非 JSON 輸出（忽略）：%s" % (self.name, line[:200]), flush=True)
        q.put(None)   # 管道關了 = 程序結束

    def call(self, cmd, on_progress=None, timeout=1800, **params):
        with self._lock:
            if not self.alive():
                raise WorkerError("%s 背景程式沒有在跑" % self.name, died=True, log_tail=self.tail())
            self._next_id += 1
            rid = self._next_id
            self.last_used = time.time()
            msg = dict(params, id=rid, cmd=cmd)
            try:
                self.proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
                self.proc.stdin.flush()
            except (BrokenPipeError, OSError):
                self._reap()
                raise WorkerError("%s 背景程式已經結束" % self.name, died=True, log_tail=self.tail())
            deadline = time.time() + timeout
            deferred = []    # 進度回呼丟的例外（例如使用者按了取消）：等這次呼叫做完才丟，背景程式的狀態才不會亂掉
            try:
                return self._wait(rid, cmd, deadline, timeout, on_progress, deferred)
            finally:
                if deferred:
                    raise deferred[0]

    def _wait(self, rid, cmd, deadline, timeout, on_progress, deferred):
        while True:
            left = deadline - time.time()
            if left <= 0:
                self.kill()
                raise WorkerError("%s 超過 %d 秒沒有回應，已強制結束" % (self.name, timeout),
                                  died=True, log_tail=self.tail())
            try:
                obj = self.q.get(timeout=min(left, 1.0))
            except queue.Empty:
                continue
            if obj is None:
                self._reap()
                code = self.proc.returncode if self.proc else None
                raise WorkerError("%s 背景程式中途結束（代碼 %s）" % (self.name, code),
                                  died=True, log_tail=self.tail())
            if obj.get("id") != rid:
                continue   # 舊呼叫留下來的回應
            if "progress" in obj and "ok" not in obj:
                if on_progress and not deferred:
                    try:
                        on_progress(float(obj.get("progress", 0)), obj.get("desc", ""))
                    except BaseException as e:   # noqa: BLE001
                        deferred.append(e)
                continue
            self.last_used = time.time()
            if obj.get("ok"):
                if cmd == "load":
                    self.loaded = True
                return obj
            if obj.get("oom"):
                # TRELLIS.2 低顯示記憶體模式在階段中間 OOM 時，搬上顯卡的子模型不會搬回去（官方沒有 try/finally）
                self.poisoned = True
            raise WorkerError(obj.get("error", "未知錯誤"), oom=bool(obj.get("oom")),
                              log_tail=self.tail())

    def ensure_loaded(self, on_progress=None):
        if not self.alive():
            self.start()
        if not self.loaded:
            self.call("load", on_progress=on_progress, timeout=3600)

    def _reap(self):
        if self.proc is not None:
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.loaded = False

    def kill(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()
        self.loaded = False

    def stop(self, wait=10):
        """請它自己結束，等 wait 秒，不行就強制結束。"""
        if not self.alive():
            self.loaded = False
            return
        try:
            self._next_id += 1
            self.proc.stdin.write(json.dumps({"id": self._next_id, "cmd": "shutdown"}) + "\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=wait)
        except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
            self.kill()
        self.loaded = False


# 系統記憶體（不是顯示記憶體）的估計值，GB，抓寬一點。2026-11-30 實機：記憶體上限 31 GB 的機器上，
# 搬回 CPU 放著的 TripoSG＋Hunyuan3D-2mv 加上正在載入的 Hunyuan3D-2.1 超過上限，整個程式被系統砍掉（代碼 -9）。
# refine（二次精修 UltraShape）：7.4 GB 的權重檔先整個讀進記憶體、模型在 CPU 上建好才搬上顯卡，估 24 GB（還沒量過；
# 實驗 R1 在 31 GB 上限的機器上跑過、沒有被砍，但那時網頁沒開）
RAM_LOAD = {"triposg": 8, "hy2mv": 14, "hunyuan21": 24, "t2i": 24, "trellis": 26, "refine": 24}   # 載入過程最多用到多少
RAM_PARK = {"triposg": 4, "hy2mv": 9, "hunyuan21": 8}                               # 搬回 CPU 放著佔多少
RAM_MARGIN = 3
# 要整張顯卡的背景程式：二次精修在 24 GB 的卡上用預設設定量到 23.9 GB（實驗 R1，網頁沒開）。
# 用它之前：主程式的模型全部搬回 CPU、其他背景程式關掉（本來就會），再請登記的 hook 把常駐顯卡的小模型（去背）也搬走
EXCLUSIVE = ("refine",)


def _malloc_trim():
    """把 Python 已經釋放的記憶體真的還給系統（glibc 不一定會自己還）。"""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:   # noqa: BLE001 — 不是 glibc 就算了
        pass


class Arbiter:
    """一次只有一個「房客」在顯卡上。

    inproc：key → loader()，回傳有 .to(device) 的物件；第一次 use 才呼叫 loader。
    workers：key → Worker。
    用法：
        with ARB.use("hunyuan21") as pipe: ...      # 主程式裡的模型
        with ARB.use("trellis") as worker: ...      # 背景程式
    整個 with 期間都拿著鎖，別的生成要排隊。
    """

    def __init__(self, fake=False, log=print, ram_free=None):
        """ram_free：回傳「系統記憶體還能再用幾 GB」的函式（platform_info.ram_free_gb）。有給的話，
        記憶體不夠時暫時不用的模型不留在 CPU、直接放掉（下次用重新載入）；沒給（測試、假模式）就照舊全部留著。"""
        self.fake = fake
        self.ram_free = ram_free
        self.used_at = {}
        self.lock = threading.RLock()
        self.loaders = {}
        self.inproc = {}
        self.on_gpu = None
        self.workers = {}
        self.events = collections.deque(maxlen=200)   # 給測試看：("to", key, device) / ("stop", key) …
        self.log = log
        self._reaper = None
        self.exclusive_hooks = []      # 要整張顯卡之前呼叫（例如 preprocess.park：去背模型搬回 CPU）

    def register_inproc(self, key, loader):
        self.loaders[key] = loader

    def register_worker(self, key, worker):
        self.workers[key] = worker

    def _event(self, *ev):
        self.events.append(ev)

    def _empty_cache(self):
        gc.collect()
        if self.fake:
            return
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:   # noqa: BLE001
            pass

    def vram(self):
        """回傳 (剩餘 GB, 總共 GB)；假模式或沒有顯卡回傳 None。"""
        if self.fake:
            return None
        try:
            import torch
            free, total = torch.cuda.mem_get_info()
            return free / 2**30, total / 2**30
        except Exception:   # noqa: BLE001
            return None

    def log_vram(self, tag):
        v = self.vram()
        if v:
            self.log("[VRAM] %s：剩 %.1f / %.1f GB" % (tag, v[0], v[1]))

    def _ram(self):
        if self.ram_free is None:
            return None
        try:
            return self.ram_free()
        except Exception:   # noqa: BLE001 — 量不到就當作沒有限制
            return None

    def _drop(self, k, free, need):
        """把主程式裡的一個模型整個放掉（不是搬回 CPU）。"""
        self.log("系統記憶體只剩 %.0f GB（接下來要 %d GB）：把 %s 從記憶體放掉，下次用會重新載入"
                 % (free, need, k))
        self.inproc.pop(k, None)
        self.used_at.pop(k, None)
        if self.on_gpu == k:
            self.on_gpu = None
        self._empty_cache()
        _malloc_trim()
        self._event("drop", k)

    def _stop_other_workers(self, key):
        for name, w in self.workers.items():
            if name != key and w.alive():
                self.log("關掉背景程式 %s" % name)
                w.stop()
                self._event("stop", name)

    def _make_room(self, key):
        if key in self.workers:
            w = self.workers[key]
            need = 0 if (w.alive() and w.loaded) else RAM_LOAD.get(key, 20)
        else:
            need = 0 if key in self.inproc else RAM_LOAD.get(key, 14)
        limited = self._ram() is not None
        if limited:
            self._stop_other_workers(key)      # 先關背景程式（它們佔最多），再量還剩多少
        if self.on_gpu and self.on_gpu != key:
            cur = self.on_gpu
            free = self._ram()
            if free is not None and free - RAM_PARK.get(cur, 8) < need + RAM_MARGIN:
                self._drop(cur, free, need)
            else:
                self.log("把 %s 搬回 CPU" % cur)
                self.inproc[cur].to("cpu")
                self._event("to", cur, "cpu")
                self.on_gpu = None
        if not limited:
            self._stop_other_workers(key)
        if key in EXCLUSIVE:
            for hook in self.exclusive_hooks:
                try:
                    hook()
                except Exception as e:   # noqa: BLE001 — 搬不走就算了（頂多顯示記憶體不足 → 省記憶體的設定）
                    self.log("把常駐顯卡的小模型搬走失敗：%r" % e)
            self._event("exclusive", key)
        if limited:
            # 還是不夠：把放在 CPU 的模型從最久沒用的開始放掉
            for k in sorted([k for k in self.inproc if k != key], key=lambda k: self.used_at.get(k, 0)):
                free = self._ram()
                if free is None or free >= need + RAM_MARGIN:
                    break
                self._drop(k, free, need)
        self._empty_cache()

    def acquire(self, key, on_progress=None):
        """拿到鎖之後呼叫：把 key 放上顯卡，回傳模型物件或 Worker。"""
        self._make_room(key)
        if key in self.loaders:
            if key not in self.inproc:
                if on_progress:
                    on_progress(0.05, "第一次使用，載入模型（約 1 分鐘）…")
                self.log("載入 %s" % key)
                self.inproc[key] = self.loaders[key]()   # loader 直接載到顯卡
                self._event("load", key)
            elif self.on_gpu != key:
                self.inproc[key].to("cuda")
                self._event("to", key, "cuda")
            self.on_gpu = key
            self.used_at[key] = time.time()
            return self.inproc[key]
        w = self.workers[key]
        if w.poisoned:
            self.log("背景程式 %s 剛才顯示記憶體不足過，重開一次（把卡住的記憶體清乾淨）" % key)
            w.stop()
            w.poisoned = False
            self._event("restart", key)
        if not w.alive() or not w.loaded:
            if not w.alive():
                self._event("start", key)
            w.ensure_loaded(on_progress=on_progress)
        return w

    class _Use:
        def __init__(self, arb, key, on_progress):
            self.arb, self.key, self.on_progress = arb, key, on_progress

        def __enter__(self):
            self.arb.lock.acquire()
            try:
                self.arb.log_vram("%s 開始前" % self.key)
                return self.arb.acquire(self.key, self.on_progress)
            except BaseException:
                self.arb.lock.release()
                raise

        def __exit__(self, *exc):
            try:
                self.arb.log_vram("%s 結束後" % self.key)
            finally:
                self.arb.lock.release()
            return False

    def use(self, key, on_progress=None):
        return Arbiter._Use(self, key, on_progress)

    def reap_idle(self, idle_secs):
        """關掉閒置太久的背景程式；正在生成（鎖被拿走）就下次再說。回傳關掉的名字。"""
        stopped = []
        if not self.lock.acquire(blocking=False):
            return stopped
        try:
            now = time.time()
            for name, w in self.workers.items():
                if w.alive() and now - w.last_used > idle_secs:
                    self.log("背景程式 %s 閒置超過 %d 秒，關掉" % (name, idle_secs))
                    w.stop()
                    self._event("reap", name)
                    stopped.append(name)
        finally:
            self.lock.release()
        return stopped

    def start_reaper(self, idle_secs=600, every=30):
        def loop():
            while True:
                time.sleep(every)
                try:
                    self.reap_idle(idle_secs)
                except Exception as e:   # noqa: BLE001
                    self.log("reaper 出錯：%r" % e)

        self._reaper = threading.Thread(target=loop, daemon=True, name="worker-reaper")
        self._reaper.start()

    def shutdown(self):
        for w in self.workers.values():
            try:
                w.stop(wait=5)
            except Exception:   # noqa: BLE001
                pass


class FakePipe:
    """假模式用：只記錄 .to() 被叫了幾次，不碰 torch。"""

    def __init__(self, name):
        self.name = name
        self.device = "cuda"
        self.moves = []

    def to(self, device, *a, **k):
        self.device = str(device)
        self.moves.append(self.device)
        return self
