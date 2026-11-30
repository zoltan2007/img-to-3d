# 第三方模型和函式庫的授權 / Third-party licences

這個專案**不包含**下面任何一個模型或函式庫的程式碼和權重（除了下面「衍生的部分」提到的一小段）。
安裝腳本 `pod/setup.sh` 會在你的機器上，從原作者的 GitHub／Hugging Face／PyPI 下載它們，版本固定在特定的 commit 或版號。
使用它們就要遵守它們各自的授權。這份清單是整理給你參考的，**不是法律意見**；要商用之前請讀原文。

None of the models, weights or libraries below is included in this repository (apart from the small derived part noted at
the end). `pod/setup.sh` downloads them from their authors at pinned versions, and each comes with its own licence. This
list is a convenience, not legal advice.

## 3D 生成模型

| 名稱 | 來源 | 用在 | 授權 | 要注意的 |
|---|---|---|---|---|
| TripoSG | [VAST-AI-Research/TripoSG](https://github.com/VAST-AI-Research/TripoSG)，權重 `VAST-AI/TripoSG` | 單張圖片 | MIT | — |
| Hunyuan3D-2.1（形狀） | [Tencent-Hunyuan/Hunyuan3D-2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1)，權重 `tencent/Hunyuan3D-2.1` | 單張圖片、自動優化 | 騰訊混元 3D 2.1 社群授權 | **不適用於歐盟、英國、南韓**；商用有條件（例如月活躍用戶上限）；產出不能拿去訓練別的 AI 模型 |
| Hunyuan3D-2mv | [Tencent-Hunyuan/Hunyuan3D-2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2)，權重 `tencent/Hunyuan3D-2mv` | 多張圖片 | 騰訊混元 3D 社群授權 | 同上 |
| UltraShape 1.0（選裝） | [PKU-YuanGroup/UltraShape-1.0](https://github.com/PKU-YuanGroup/UltraShape-1.0)，權重 `infinith/UltraShape` | 二次精修 | 騰訊混元 3D 2.1 社群授權 | 同上 |
| TRELLIS.2（選裝） | [microsoft/TRELLIS.2](https://github.com/microsoft/TRELLIS.2)，權重 `microsoft/TRELLIS.2-4B` | 單張圖片 | MIT | 讀圖用的 DINOv3 是 Meta 自己的授權，要在 Hugging Face 上同意才下載得到 |

## 影像模型

| 名稱 | 來源 | 用在 | 授權 | 要注意的 |
|---|---|---|---|---|
| Z-Image-Turbo | `Tongyi-MAI/Z-Image-Turbo` | 文字 → 圖片 | Apache-2.0 | — |
| BiRefNet | [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet) | 去背 | MIT | 用官方的 `trust_remote_code` 載入方式，程式和權重下載一次後固定版本 |
| RMBG-1.4 | `briaai/RMBG-1.4` | 去背（BiRefNet 沒裝或失敗時） | bria RMBG-1.4 授權 | **非商業** |
| Real-ESRGAN | [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) | 主體太小時放大 | BSD-3-Clause | 權重核對 SHA-256 |
| DINOv2 large | `facebook/dinov2-large` | UltraShape 讀圖 | Apache-2.0 | — |
| DINOv3 | `facebook/dinov3-vitl16-pretrain-lvd1689m` | TRELLIS.2 讀圖 | Meta DINOv3 授權 | 需要同意條款 |

## 現場編譯的 CUDA 擴充

| 名稱 | 來源 | 用在 | 授權 | 要注意的 |
|---|---|---|---|---|
| diso | PyPI `diso` 0.1.4（[SarahWeiii/diso](https://github.com/SarahWeiii/diso)） | TripoSG 取出網格 | CC BY-NC 4.0 | **非商業** |
| cubvh | [ashawkey/cubvh](https://github.com/ashawkey/cubvh) | UltraShape 取出網格 | MIT（內附的 Eigen 是 MPL-2.0） | — |
| CuMesh、FlexGEMM | [JeffreyXiang/CuMesh](https://github.com/JeffreyXiang/CuMesh)、[JeffreyXiang/FlexGEMM](https://github.com/JeffreyXiang/FlexGEMM) | TRELLIS.2 | 見各自的儲存庫 | 只有裝 TRELLIS.2 才會用到 |
| nvdiffrast | [NVlabs/nvdiffrast](https://github.com/NVlabs/nvdiffrast) | TRELLIS.2 的 import 需要它 | NVIDIA Source Code License | **非商業**；這個專案只做形狀，實際不會呼叫它 |
| flash-attention | [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention) | 第二套環境的注意力加速（有預編好的才裝） | BSD-3-Clause | — |

## 列印前處理和網頁

| 名稱 | 授權 | 要注意的 |
|---|---|---|
| Gradio 5.50.0 | Apache-2.0 | — |
| PyTorch、diffusers、transformers、accelerate | BSD-3-Clause／Apache-2.0 | — |
| trimesh | MIT | — |
| PyMeshLab | GPL-3.0 | copyleft；簡化網格要用到 |
| pymeshfix 0.18.1 | AGPL-3.0 | copyleft：自己用沒問題；把這套東西架成服務給別人用、或連同它一起再散布之前，請確認要履行的義務。它是選裝的，沒有它只是少一個補洞步驟 |
| manifold3d 3.5.4 | Apache-2.0 | — |
| libigl 2.6.3（選裝） | MPL-2.0 | wheel 另外附了 GPL、Apache 授權檔，是給它可選的子模組；這裡只用核心的 `fast_winding_number` |
| NumPy、SciPy、scikit-image、OpenCV、Pillow | BSD／Apache／HPND 系列 | — |
| spandrel、kornia、timm、einops、omegaconf、pytorch-lightning | MIT／Apache-2.0 | — |

## 衍生的部分

- `pod/hy21.py` 的 `HierDecoder`（只在表面附近計算的解碼器）做的事情跟 Hunyuan3D 裡的 `HierarchicalVolumeDecoding` 一樣，
  是讀了它的做法之後自己寫的（上游的版本在固定的 commit 上有座標型別的錯誤，會直接失敗）。它呼叫的仍然是上游模型的解碼器。
  如果你認為這段受上游授權約束，請照騰訊混元 3D 2.1 社群授權處理。
- `pod/worker_refine.py`、`pod/worker_trellis.py`、`pod/worker_t2i.py` 是照各上游官方範例腳本的呼叫順序寫的包裝程式。

## 你生成的東西

輸出的模型能怎麼用，取決於：輸入圖片的權利（別人的商品照、有版權的角色，生成出來的東西請只自己用）、
以及生成它的那個模型的授權（例如騰訊混元的授權對產出有限制）。
