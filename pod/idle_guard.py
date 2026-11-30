# -*- coding: utf-8 -*-
"""閒置自動停機：沒有生成、也沒有人操作網頁超過 N 分鐘（預設 30）→ 自動 Stop 這台 Pod。

只會 Stop（保留 /workspace：安裝、權重、作品庫都在），絕對不會 Terminate。
生成中（有工作在跑，或顯卡鎖被拿走）永遠不停；工作結束時重新開始倒數。

怎麼停（RunPod 文件 2026-11：每台 Pod 都有 RUNPOD_POD_ID、RUNPOD_API_KEY（只限這台 Pod 的金鑰），
而且預先裝好 runpodctl）。依序試，第一個成功就停：
  1. 環境變數 IMG3D_STOP_CMD（測試用的替身，或自己指定的指令）
  2. runpodctl pod stop <id>（新版）→ runpodctl stop pod <id>（舊版）
  3. REST v2：POST https://api.runpod.io/v2/pods/<id>/action，內容 {"action": "stop"}（Bearer 金鑰）
     （REST v1 rest.runpod.io/v1 在 2026-11-15 停用，不再呼叫）
  4. GraphQL：mutation podStop
金鑰：先用 Pod 自己的 RUNPOD_API_KEY，不行再用使用者給的 /workspace/img-to-3d/runpod_key.txt（start.ps1 -RunpodKey）。
找不到 Pod 編號或金鑰 → 不會當掉，只在網頁上顯示「無法自動停機，記得自己停」。
送出的指令和 API 內容只會有 stop，絕不會有 terminate／delete（測試會檢查）。

on_event(kind, info)：倒數進入最後幾分鐘（warn，每次倒數只一次）、要停了（stopping）、
停好了（stopped）、停機失敗（failed）。app.py 用它發 Telegram；回呼出錯不會影響倒數。

只用標準函式庫。
"""
import json
import os
import shlex
import shutil
import subprocess
import threading
import time
import urllib.request

from platform_info import _proc1_env   # 平台判斷集中在 platform_info（這裡沿用舊名字）


def _mask(s):
    return s[:4] + "…" if s else ""


class RunpodStopper:
    """呼叫一次 stop()：回傳 (成功?, 說明)。available() 回傳 (可以用?, 原因)。"""

    def __init__(self, pod_id=None, keys=None, cmd=None, runpodctl=None, timeout=30, log=print):
        self.pod_id = pod_id
        self.keys = [k for k in (keys or []) if k]
        self.cmd = cmd
        self.runpodctl = runpodctl
        self.timeout = timeout
        self.log = log

    @classmethod
    def from_env(cls, key_file=None, log=print):
        env = dict(os.environ)
        p1 = _proc1_env()
        pod_id = env.get("RUNPOD_POD_ID") or p1.get("RUNPOD_POD_ID")
        keys = [env.get("RUNPOD_API_KEY"), p1.get("RUNPOD_API_KEY")]
        if key_file and os.path.exists(key_file):
            try:
                with open(key_file, encoding="utf-8") as fh:
                    keys.append(fh.read().strip())
            except OSError:
                pass
        uniq = []
        for k in keys:
            if k and k not in uniq:
                uniq.append(k)
        return cls(pod_id=pod_id, keys=uniq, cmd=env.get("IMG3D_STOP_CMD") or None,
                   runpodctl=shutil.which("runpodctl"), log=log)

    def available(self):
        if self.cmd:
            return True, "自訂停機指令"
        if not self.pod_id:
            return False, "找不到這台 Pod 的編號（RUNPOD_POD_ID）"
        if not self.keys and not self.runpodctl:
            return False, "找不到 RunPod 金鑰，也沒有 runpodctl"
        return True, "runpodctl" if self.runpodctl else "RunPod API"

    def _run(self, argv, env=None):
        e = dict(os.environ)
        if env:
            e.update(env)
        r = subprocess.run(argv, capture_output=True, text=True, timeout=self.timeout, env=e)
        out = (r.stdout + r.stderr).strip()
        return r.returncode == 0, out[-300:]

    def _http(self, url, key, body=None, graphql=False):
        data = json.dumps(body).encode() if body is not None else b""
        req = urllib.request.Request(url, data=data, method="POST")
        req.add_header("Content-Type", "application/json")
        req.add_header("Authorization", "Bearer " + key)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            text = resp.read().decode("utf-8", "replace")
            if graphql and '"errors"' in text:
                return False, text[:300]
            return 200 <= resp.status < 300, text[:300]

    def stop(self):
        tried = []
        if self.cmd:
            try:
                ok, out = self._run(shlex.split(self.cmd))
            except Exception as e:   # noqa: BLE001
                ok, out = False, repr(e)
            return ok, ("停機指令完成" if ok else "停機指令失敗：%s" % out)
        if not self.pod_id:
            return False, "找不到 Pod 編號"
        pid = self.pod_id
        for key in self.keys or [None]:
            env = {"RUNPOD_API_KEY": key} if key else None
            if self.runpodctl:
                for argv in ([self.runpodctl, "pod", "stop", pid], [self.runpodctl, "stop", "pod", pid]):
                    try:
                        ok, out = self._run(argv, env)
                    except Exception as e:   # noqa: BLE001
                        ok, out = False, repr(e)
                    tried.append("%s：%s" % (" ".join(argv[1:3]), out[-120:]))
                    if ok:
                        return True, "runpodctl %s 成功" % " ".join(argv[1:3])
            if not key:
                continue
            attempts = [
                ("REST v2", "https://api.runpod.io/v2/pods/%s/action" % pid, {"action": "stop"}, False),
                ("GraphQL", "https://api.runpod.io/graphql",
                 {"query": 'mutation { podStop(input: {podId: "%s"}) { id desiredStatus } }' % pid}, True),
            ]
            for name, url, body, gql in attempts:
                try:
                    ok, out = self._http(url, key, body, gql)
                except Exception as e:   # noqa: BLE001
                    ok, out = False, repr(e)
                tried.append("%s（金鑰 %s）：%s" % (name, _mask(key), out[-120:]))
                if ok:
                    return True, "%s 成功" % name
        self.log("停機都失敗：" + " | ".join(tried))
        return False, "試過 %d 種方法都失敗（看 app.log）" % len(tried)


class FakeStopper:
    """假模式：不會真的停機，只記錄。"""

    def __init__(self):
        self.calls = 0

    def available(self):
        return True, "假模式"

    def stop(self):
        self.calls += 1
        return True, "假模式，沒有真的停機"


class IdleGuard:
    """倒數計時。touch()＝有人操作；job()＝生成中（with 區塊）；extend()＝延長。

    state：armed（倒數中）／stopping／stopped（已送出停機）／failed（停機失敗，延長後會再試）／
           off（設定成 0 分鐘）／unavailable（這台不能自動停機）
    """

    def __init__(self, idle_secs, stopper, extend_secs=1800, busy_fn=None, log=print, clock=time.time,
                 on_event=None):
        self.idle = float(idle_secs)
        self.on_event = on_event
        self._warned = False
        self.extend_secs = float(extend_secs)
        self.stopper = stopper
        self.busy_fn = busy_fn
        self.log = log
        self.clock = clock
        self.lock = threading.Lock()
        self.active = 0
        self.message = ""
        self.stopped_at = None
        self.deadline = clock() + self.idle
        self._thread = None
        if self.idle <= 0:
            self.state = "off"
        else:
            ok, why = stopper.available()
            self.state = "armed" if ok else "unavailable"
            self.message = why

    @property
    def enabled(self):
        return self.state not in ("off", "unavailable")

    def warn_secs(self):
        """剩幾秒開始警告（橘色橫幅＋Telegram）：5 分鐘，或總時間的 1/3（比較短的那個）。"""
        return min(300.0, self.idle / 3)

    def _rearm_warn(self):
        # 在 lock 裡呼叫：時間又變多了，下次快到時要再警告一次
        if self.deadline - self.clock() > self.warn_secs():
            self._warned = False

    def _emit(self, kind, info):
        if not self.on_event:
            return
        try:
            self.on_event(kind, info)
        except Exception as e:   # noqa: BLE001 — 通知失敗不能影響停機
            self.log("自動停機通知出錯（%s）：%r" % (kind, e))

    def touch(self):
        with self.lock:
            self.deadline = max(self.deadline, self.clock() + self.idle)
            self._rearm_warn()

    def extend(self):
        with self.lock:
            self.deadline = max(self.deadline, self.clock()) + self.extend_secs
            if self.state == "failed":
                self.state = "armed"
            self._rearm_warn()
        return self.remaining()

    def remaining(self):
        return max(0.0, self.deadline - self.clock())

    def busy(self):
        if self.active > 0:
            return True
        try:
            return bool(self.busy_fn and self.busy_fn())
        except Exception:   # noqa: BLE001
            return False

    class _Job:
        def __init__(self, g):
            self.g = g

        def __enter__(self):
            with self.g.lock:
                if self.g.state in ("stopping", "stopped"):
                    raise RuntimeError("這台 Pod 正在自動停機，不能再開始新的生成")
                self.g.active += 1
            return self

        def __exit__(self, *exc):
            with self.g.lock:
                self.g.active -= 1
                self.g.deadline = max(self.g.deadline, self.g.clock() + self.g.idle)
                self.g._rearm_warn()
            return False

    def job(self):
        return IdleGuard._Job(self)

    def check(self):
        """背景執行緒定期呼叫。時間到、沒在忙 → 停機。回傳是否送出了停機。"""
        warn, go = None, False
        with self.lock:
            if self.state != "armed":
                return False
            if self.busy():
                self.deadline = max(self.deadline, self.clock() + self.idle)
                self._rearm_warn()
                return False
            rem = self.deadline - self.clock()
            if rem > 0:
                if rem <= self.warn_secs() and not self._warned:
                    self._warned = True
                    warn = {"remaining": rem, "idle_min": self.idle / 60}
                elif rem > self.warn_secs():
                    self._warned = False
            else:
                self.state = "stopping"      # 從這裡開始，新的生成會被擋下來
                go = True
        if warn is not None:
            self._emit("warn", warn)
        if not go:
            return False
        self.log("閒置超過 %.0f 分鐘，自動停機（Stop，不是 Terminate）" % (self.idle / 60))
        self._emit("stopping", {"idle_min": self.idle / 60})
        try:
            ok, msg = self.stopper.stop()
        except Exception as e:   # noqa: BLE001
            ok, msg = False, repr(e)
        with self.lock:
            self.message = msg
            if ok:
                self.state = "stopped"
                self.stopped_at = self.clock()
            else:
                self.state = "failed"
        self.log("自動停機：%s（%s）" % ("已送出" if ok else "失敗", msg))
        self._emit("stopped" if ok else "failed", {"message": msg})
        return ok

    def start(self, every=10):
        if self.state == "off":
            return

        def loop():
            while True:
                time.sleep(every)
                try:
                    self.check()
                except Exception as e:   # noqa: BLE001
                    self.log("自動停機檢查出錯：%r" % e)

        self._thread = threading.Thread(target=loop, daemon=True, name="idle-guard")
        self._thread.start()

    def status(self):
        return {"state": self.state, "remaining": self.remaining(), "busy": self.busy(),
                "message": self.message, "idle_min": self.idle / 60, "extend_min": self.extend_secs / 60}
