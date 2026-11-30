# -*- coding: utf-8 -*-
"""Telegram 通知：開機（附網址）、做完／失敗、快自動停機、停好了。只用標準函式庫（boot.sh 用系統的 python3 也能跑）。

金鑰在哪：
  1. 環境變數 IMG3D_TG_TOKEN、IMG3D_TG_CHAT（可以放在 RunPod 範本的 Secret 裡）
  2. /workspace/img-to-3d/telegram.json：{"token": "...", "chat_id": "..."}（start.ps1 從電腦的
     %USERPROFILE%\\.img-to-3d\\telegram.json 用 SSH 送上來，chmod 600）
  都沒有 → 通知關閉，其他功能照常。

送出不會卡住生成：send() 只是排進佇列，由一條背景執行緒送；wait=True 才當場送（停機前用，最多等 5 秒）。
有照片就 sendPhoto（multipart，自己組），失敗就改成純文字 sendMessage。逾時 10 秒，網路錯誤重試一次，再失敗就放棄並記紀錄。
紀錄裡絕對不會出現權杖（網址只在一個地方組，紀錄寫 bot<…>/sendPhoto）。

測試用：IMG3D_TG_API（換成本機的假伺服器）、IMG3D_TG_FAKE_DIR（不連網，每則寫成 NNN-<method>.json）。
假模式（app.py --fake）兩個都沒設 → 一律關閉，不會真的傳出去。

指令列（boot.sh 用）：python3 notify.py --file /workspace/img-to-3d/telegram.json --text "…"
"""
import argparse
import json
import os
import queue
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid

API = "https://api.telegram.org"
CAPTION_MAX = 1024
TEXT_MAX = 4096


def _cut(text, n):
    text = text or ""
    return text if len(text) <= n else text[: n - 1] + "…"


def read_config(path):
    """回傳 (token, chat_id)；檔案沒有或壞掉回傳 ("", "")。"""
    try:
        with open(path, encoding="utf-8-sig") as fh:
            d = json.load(fh)
    except (OSError, ValueError):
        return "", ""
    if not isinstance(d, dict):
        return "", ""
    if isinstance(d.get("telegram"), dict):          # paper-trading/notify.json 的格式也吃
        d = d["telegram"]
    return str(d.get("token") or "").strip(), str(d.get("chat_id") or d.get("chatId") or "").strip()


class Notifier:
    def __init__(self, token, chat_id, base_url="", log=print, api=API, fake_dir=None, timeout=10.0,
                 retry_delay=3.0):
        self.token = (token or "").strip()
        self.chat_id = str(chat_id or "").strip()
        self.base_url = base_url or ""
        self.log = log
        self.api = (api or API).rstrip("/")
        self.fake_dir = fake_dir
        self.timeout = float(timeout)
        self.retry_delay = float(retry_delay)
        self.enabled = bool(fake_dir) or bool(self.token and self.chat_id)
        self._q = queue.Queue()
        self._thread = None
        self._lock = threading.Lock()
        self._n = 0
        self.sent = 0
        self.failed = 0

    @classmethod
    def from_env(cls, path, base_url="", log=print, fake=False):
        """環境變數優先，再讀檔案。都沒有 → 關閉的通知器。fake=True 時只有測試用的開關會打開它。"""
        api = os.environ.get("IMG3D_TG_API") or API
        fake_dir = os.environ.get("IMG3D_TG_FAKE_DIR") or None
        if fake and not fake_dir and not os.environ.get("IMG3D_TG_API"):
            return cls("", "", base_url, log)
        token = os.environ.get("IMG3D_TG_TOKEN", "").strip()
        chat = os.environ.get("IMG3D_TG_CHAT", "").strip()
        if not (token and chat) and path:
            ft, fc = read_config(path)
            token, chat = token or ft, chat or fc
        if fake_dir:
            os.makedirs(fake_dir, exist_ok=True)
        return cls(token, chat, base_url, log, api=api, fake_dir=fake_dir)

    # ───────── 對外 ─────────

    def send(self, text, photo=None, button=None, wait=False):
        """排進佇列（不會卡住）。wait=True：當場送，最多等 5 秒，回傳成功與否。"""
        if not self.enabled:
            return False
        job = (text, photo, button)
        if wait:
            return self._deliver(*job, timeout=5.0, retries=0)
        self._ensure_thread()
        self._q.put(job)
        return True

    def drain(self, timeout=10.0):
        """等佇列送完（測試用）。"""
        end = time.time() + timeout
        while time.time() < end:
            if self._q.unfinished_tasks == 0:
                return True
            time.sleep(0.02)
        return False

    # ───────── 內部 ─────────

    def _ensure_thread(self):
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._loop, daemon=True, name="telegram")
                self._thread.start()

    def _loop(self):
        while True:
            job = self._q.get()
            try:
                self._deliver(*job)
            except Exception as e:   # noqa: BLE001 — 通知絕不能弄壞程式
                self._log("Telegram 傳送出錯：%r" % e)
            finally:
                self._q.task_done()

    def _log(self, msg):
        if self.token:
            msg = msg.replace(self.token, "<…>")
        try:
            self.log(msg)
        except Exception:   # noqa: BLE001
            pass

    def _where(self, method):
        return "bot<…>/%s" % method

    def _url(self, method):
        # 權杖只在這裡出現，不會寫進紀錄
        return "%s/bot%s/%s" % (self.api, self.token, method)

    def _fields(self, text, button, caption=False):
        f = {"chat_id": self.chat_id}
        if caption:
            f["caption"] = _cut(text, CAPTION_MAX)
        else:
            f["text"] = _cut(text, TEXT_MAX)
            f["disable_web_page_preview"] = True
        if button:
            label, url = button
            f["reply_markup"] = {"inline_keyboard": [[{"text": label, "url": url}]]}
        return f

    def _fake(self, method, fields, photo=None):
        rec = dict(fields)
        if photo:
            rec["photo"] = photo
            rec["photo_bytes"] = os.path.getsize(photo)
        with self._lock:
            # 編號接著資料夾裡已有的（boot.sh、指令列每次都是新的程序）
            nums = [int(f[:3]) for f in os.listdir(self.fake_dir) if f[:3].isdigit()]
            n = max(nums + [self._n]) + 1
            self._n = n
            path = os.path.join(self.fake_dir, "%03d-%s.json" % (n, method))
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(rec, fh, ensure_ascii=False, indent=1)
        return True, ""

    def _post_json(self, method, fields, timeout):
        data = json.dumps(fields).encode("utf-8")
        req = urllib.request.Request(self._url(method), data=data, method="POST")
        req.add_header("Content-Type", "application/json")
        return self._open(req, timeout)

    def _post_photo(self, fields, photo, timeout):
        boundary = "----img3d" + uuid.uuid4().hex
        parts = []
        for k, v in fields.items():
            if isinstance(v, (dict, list)):
                v = json.dumps(v, ensure_ascii=False)
            parts.append(("--%s\r\nContent-Disposition: form-data; name=\"%s\"\r\n\r\n%s\r\n"
                          % (boundary, k, v)).encode("utf-8"))
        with open(photo, "rb") as fh:
            blob = fh.read()
        name = os.path.basename(photo)
        ctype = "image/png" if name.lower().endswith(".png") else "image/jpeg"
        parts.append(("--%s\r\nContent-Disposition: form-data; name=\"photo\"; filename=\"%s\"\r\n"
                      "Content-Type: %s\r\n\r\n" % (boundary, name, ctype)).encode("utf-8") + blob + b"\r\n")
        parts.append(("--%s--\r\n" % boundary).encode("utf-8"))
        req = urllib.request.Request(self._url("sendPhoto"), data=b"".join(parts), method="POST")
        req.add_header("Content-Type", "multipart/form-data; boundary=%s" % boundary)
        return self._open(req, timeout)

    def _open(self, req, timeout):
        """回傳 (成功, 說明, 值得重試)。"""
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read().decode("utf-8", "replace")
            try:
                ok = bool(json.loads(body).get("ok"))
            except ValueError:
                ok = False
            return ok, ("" if ok else body[:200]), False
        except urllib.error.HTTPError as e:
            try:
                body = e.read().decode("utf-8", "replace")[:200]
            except Exception:   # noqa: BLE001
                body = ""
            return False, "HTTP %d %s" % (e.code, body), e.code >= 500 or e.code == 429
        except Exception as e:   # noqa: BLE001 — 逾時、連不上
            return False, type(e).__name__ + ": " + str(e)[:200], True

    def _try(self, method, fn, timeout, retries):
        for attempt in range(retries + 1):
            ok, why, again = fn(timeout)
            if ok:
                return True
            self._log("Telegram %s 失敗（第 %d 次）：%s" % (self._where(method), attempt + 1, why))
            if not again or attempt >= retries:
                return False
            time.sleep(self.retry_delay)
        return False

    def _deliver(self, text, photo=None, button=None, timeout=None, retries=1):
        timeout = self.timeout if timeout is None else timeout
        if photo and not os.path.exists(photo):
            photo = None
        if self.fake_dir:
            if photo:
                self._fake("sendPhoto", self._fields(text, button, caption=True), photo)
            else:
                self._fake("sendMessage", self._fields(text, button))
            self.sent += 1
            return True
        if photo:
            f = self._fields(text, button, caption=True)
            if self._try("sendPhoto", lambda t: self._post_photo(f, photo, t), timeout, retries):
                self.sent += 1
                return True
        f = self._fields(text, button)
        if self._try("sendMessage", lambda t: self._post_json("sendMessage", f, t), timeout, retries):
            self.sent += 1
            return True
        self.failed += 1
        return False


def main(argv=None):
    ap = argparse.ArgumentParser(description="傳一則 Telegram 訊息（boot.sh 用）")
    ap.add_argument("--file", default=os.path.join(os.environ.get("IMG3D_WS", "/workspace"), "img-to-3d", "telegram.json"))
    ap.add_argument("--text", required=True)
    args = ap.parse_args(argv)
    n = Notifier.from_env(args.file, log=lambda m: print(m, file=sys.stderr))
    if not n.enabled:
        print("沒有 Telegram 設定，略過", file=sys.stderr)
        return 0
    ok = n.send(args.text, wait=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
