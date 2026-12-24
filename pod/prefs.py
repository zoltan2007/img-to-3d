# -*- coding: utf-8 -*-
"""網頁設定存在雲端硬碟上（/workspace/img-to-3d/prefs.json），不是存在瀏覽器裡。

為什麼不用瀏覽器：用網路硬碟（Network Volume）時每次 Deploy 都是新的 Pod 編號，網址跟著換，
瀏覽器存的設定就讀不到了；存在 /workspace 上換幾台 Pod 都在。只有一個使用者，所以不分帳號。

  load(path)            讀檔、蓋在 DEFAULTS 上面；檔案壞掉 → 用預設值（只記一次紀錄），絕不丟例外
  save(path, changes)   把 changes 合併進去、先寫暫存檔再改名（不會寫一半）

這個檔案不放任何金鑰。start.ps1 只上傳 *.py／*.sh，不會蓋掉它。只用標準函式庫。
"""
import copy
import json
import os
import threading

DEFAULTS = {
    "schema": 1,
    # 單張／文字分頁上次用的設定（按「生成」時才存）
    # print_faces（第五輪）：列印用（STL＋GLB）的面數上限；舊的 "faces"（預設 5 萬）讀到也不用、不再寫
    "ui": {"model": "auto", "preset": "draft", "count": 4, "size_mm": 80,
           "print_faces": 400000, "flat": 0, "repair": True, "rnd": False},
    "price_usd_hr": 0,                       # 這台每小時多少美元（其他設定裡填；0 = 不顯示花費）
    "build_mm": [256, 256, 256],             # 印表機（或代印）的最大列印範圍 寬 × 深 × 高
    "polish": "normal",                      # 第九輪：生成後表面磨順（off／light／normal／strong，見 polish.py）
    "price_twd_cm3": 0,                      # 代印每 cm³ 幾元（0 = 列印分析不顯示價錢）
    # 上傳檢查的門檻（第一次的猜測值；累積真照片後再調，見使用手冊）
    "checks": {"border": 0.02, "multi": 0.15, "small": 0.25, "lowres": 512, "blur": 30.0, "mv_scale": 0.25,
               "thin": 0.15},
    # 第五輪：自動評分的權重／門檻（空的 = score.DEFAULTS）；自動優化；前處理
    "score": {},
    # guidance_alt：實驗 E5 決定（null = 只換種子；例如 7.5 = 第 2 輪起單數格用這個 guidance）
    "auto": {"mode": "standard", "usd_twd": 32.0, "guidance_alt": None, "keep_days": 14},
    # preframe：實驗 E3 決定（Hunyuan3D-2.1 的輸入先裁好、抗鋸齒縮成 435 px 放在 512 畫布正中間）
    "prep": {"preframe": True},
    "telegram": {"min_secs": 45, "photo": True, "include_password": True},
}

_LOCK = threading.Lock()
_WARNED = set()


def _merge(base, extra):
    """extra 蓋在 base 上（字典遞迴合併，其他型別直接取代）。回傳新的物件。"""
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _read(path):
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            raise ValueError("不是 JSON 物件")
        return data, None
    except FileNotFoundError:
        return {}, None
    except (OSError, ValueError) as e:
        return {}, e


def load(path, log=print):
    data, err = _read(path)
    if err is not None and path not in _WARNED:
        _WARNED.add(path)
        try:
            log("設定檔 %s 讀不到（%r），先用預設值" % (path, err))
        except Exception:   # noqa: BLE001
            pass
    return _merge(DEFAULTS, data)


def save(path, changes, log=print):
    """合併 changes 後寫回。回傳合併後的完整設定。寫不進去只記紀錄，不丟例外。"""
    with _LOCK:
        data, _err = _read(path)
        data = _merge(data, changes)
        try:
            d = os.path.dirname(os.path.abspath(path))
            os.makedirs(d, exist_ok=True)
            tmp = os.path.join(d, ".%s.tmp" % os.path.basename(path))
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(data, fh, ensure_ascii=False, indent=1)
            os.replace(tmp, path)
            _WARNED.discard(path)
        except OSError as e:
            try:
                log("設定檔 %s 寫不進去：%r" % (path, e))
            except Exception:   # noqa: BLE001
                pass
    return _merge(DEFAULTS, data)
