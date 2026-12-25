# img-to-3d：自架的圖片／文字轉 3D（可列印）

把一張照片（或幾張不同角度的照片、或一段文字）變成 3D 模型，輸出可以直接拿去切片列印的 STL。
跑在你自己租的雲端顯卡上，用手機瀏覽器操作，沒有用量限制，照片和模型都在你自己的機器上。

模型本身不是這個專案做的：這裡是把幾個開源的 3D 生成模型接在一起，加上去背、評分挑選、二次精修、列印前修補、
背景工作、自我檢查這些「讓它真的能用」的部分。

> **English summary.** A self-hosted image/text-to-3D pipeline with a phone-first web UI (Gradio, Traditional Chinese).
> It wraps open models (TripoSG, Hunyuan3D-2.1, Hunyuan3D-2mv, optional TRELLIS.2, Z-Image-Turbo for text → image,
> UltraShape 1.0 as a second-pass refiner) and adds background removal, automatic seed selection by silhouette score,
> print preparation (watertight STL), server-side jobs that survive the browser leaving, a gallery, and a
> doctor / self-test. Tested end to end on rented RTX 4090 and RTX 3090 cards (24 GB) on RunPod on 2026-11-30.
> Geometry only, no textures. The code here is MIT; **the models are not** — several are non-commercial or
> region-restricted, see [THIRD_PARTY.md](THIRD_PARTY.md). UI and manual are in Traditional Chinese.

---

## 功能

- **單張圖片 → 3D**：TripoSG、Hunyuan3D-2.1（TRELLIS.2 選裝，還沒實測）。
- **多張圖片 → 3D**：前／左／後／右，Hunyuan3D-2mv。
- **文字 → 3D**：Z-Image-Turbo 先畫圖（可用中文描述），再轉 3D。
- **自動優化**：自動試幾個隨機種子，把每個結果轉回正面跟照片比輪廓、打分數，留最像的那個。
- **二次精修（超細）**：把第一次的結果和同一張照片交給 UltraShape 再算一次細節（臉、頭髮、衣服皺褶這類東西是在這一步出來的）。
  不滿意可以「換個種子再精修一次」（同一個形狀、換一組亂數，兩件都留著自己挑）。
- **臉部修平**：二次精修有時會把「畫」在臉上的眼睛、嘴巴刻成凹痕（像面具）。在正面圖上點一下臉，
  只在那個範圍裡把凹下去的地方填平，鼻子、嘴唇這些凸出來的不動；不用顯卡，存成新的一件（原本那件留著）。
- **列印前整理**：簡化面數、補洞、去掉漂浮碎塊和內層殼、縮放到指定尺寸、底部貼平，輸出封閉的 STL；
  另外有壁厚分析、超過印表機尺寸時切成兩半加定位銷。
- **背景工作**：按下生成之後可以切到別的 App、關螢幕、關網頁，伺服器照樣做完；回來會自動接上進度。
- **作品庫和生成紀錄**：每次生成一筆，可以重跑、取消、打包下載。
- **自我檢查**：一行一項告訴你這台機器缺什麼、哪個模型沒裝好；出問題時一鍵打包紀錄（金鑰、密碼會自動去掉）。
- **省錢**：閒置 30 分鐘自動把雲端主機停機（只會停機，不會刪除）。

## 介面

手機尺寸，繁體中文。下面是測試模式的截圖（測試模式不載入模型，所以畫面上的形狀是假的）：

| 背景工作（可以離開網頁） | 自動優化（評分挑種子） | 二次精修 | 生成紀錄 |
|---|---|---|---|
| ![背景工作](docs/images/ui-background-job.jpg) | ![自動優化](docs/images/ui-auto-optimise.jpg) | ![二次精修](docs/images/ui-refine-button.jpg) | ![生成紀錄](docs/images/ui-history.jpg) |

## 範例

**只用一句話**（「一台復古底片相機，方正的金屬機身，銳利的邊角，鏡頭和旋鈕」→ 自動畫圖 → 3D；左：第一次生成，右：二次精修）

![復古相機：左邊是第一次生成，右邊是二次精修之後](docs/images/example-camera.jpg)

旋鈕和鏡頭的滾花、觀景窗的框、機身的稜線在二次精修後變清楚。

再來是照片。下面都是這套系統在 RTX 3090 上實際算出來的網格（沒有貼圖，所以是灰色的），輸入是**一張**市售公仔的商品照。
同一個物件，照片裡有細長的燈架、鏈條、毛領，算是偏難的題目。

**一張照片 → 第一次生成（左）→ 二次精修（右）**

![整體：左邊是第一次生成，右邊是二次精修之後](docs/images/example-full.jpg)

**放大看差在哪裡**（上排：第一次生成；下排：二次精修。由左到右：頭部正面、頭部斜側、上半身）

![近照：上排第一次生成，下排二次精修](docs/images/example-closeup.jpg)

第一次生成的臉是一團、毛領是塊狀；二次精修之後有五官、髮束分開、毛領一片一片、看得出胸前的綁帶和腰帶。
代價是在 RTX 3090 上多花約 9 分鐘、顯示記憶體用到約 17 GB。

**自動評分挑種子有沒有用**（左：預設的種子；中：自動評分最高的種子；右：把畫面裡的吊桿去掉、讓主體變大）

![種子比較](docs/images/example-seeds.jpg)

六個種子的分數從 89.8 到 97.1，分數最高的那個用眼睛看也確實比較好（臉看得出鼻子和嘴、燈的形狀比較對）。
最右邊說明另一件事：主體在畫面裡佔得越大，細節越多。

**只拉高解析度沒有用**（上：512；下：768，面數多一倍）

![512 和 768](docs/images/example-resolution.jpg)

這就是為什麼要做二次精修，而不是單純把解析度調高（原因在下面「原理」）。

> 範例的輸入是一張市售公仔的商品照，照片本身沒有放進來。角色和原型的權利屬於原權利人，這裡只用來示範技術；
> 權利人如果有疑慮，請開 issue，會馬上移除。

## 原理

### 整條流程

```mermaid
flowchart TD
    P[照片] --> C[去背<br/>BiRefNet，失敗時 RMBG-1.4]
    T[文字] --> Z[Z-Image-Turbo 畫圖] --> C
    C --> Q[檢查主體大小、置中<br/>太小就用 Real-ESRGAN 放大]
    Q --> M{哪一種}
    M -->|單張| S[TripoSG ／ Hunyuan3D-2.1 ／ TRELLIS.2]
    M -->|多張| V[Hunyuan3D-2mv]
    S --> X[從隱式場取出網格]
    V --> X
    X --> D[簡化到列印用的面數]
    D --> R[修補成封閉的實體]
    R --> E[評分、列印報告、縮圖]
    E --> G[GLB ＋ STL，存進作品庫]
    G -. 選用 .-> U[二次精修 UltraShape]
    U --> D
```

這些 3D 生成模型的共同做法：先把照片編碼成條件，用擴散模型產生一組「潛在向量」（描述形狀的壓縮表示），
再把潛在向量解碼成空間中每一點「在物體裡面還是外面」的數值，最後用 marching cubes 取出表面的三角網格。

### 自動優化

同一張照片換一個隨機種子，模型會給出不一樣的形狀，好壞差很多。自動優化就是把人工挑選這一步自動化：

```mermaid
flowchart LR
    A[同一張照片] --> B[取樣 4 個種子]
    B --> C[每個解成草稿網格]
    C --> D[轉回正面<br/>跟去背圖比輪廓]
    D --> E{比上一輪進步？}
    E -->|有| B
    E -->|沒有／時間到| F[最高分的做成精細]
    F --> G[二次精修<br/>有裝才做]
```

- **評分**只用 CPU：把網格從正面算成剪影，跟去背後的照片比「容許一點邊界誤差的重疊率」，再扣掉列印上的問題（不封閉、太薄、分成好幾塊）。
- **取樣一次、解碼多次**：Hunyuan3D-2.1 的潛在向量會存下來（約 0.5 MB），之後要換解析度只需要重新解碼，不用重抽、保證是同一個形狀。
- 它**不會讓模型變聰明**，只是幫你多試幾次再挑。分數只看輪廓，看不出臉細不細、背面對不對，所以分數很接近時畫面會寫「差不多」讓你自己挑。

### 二次精修為什麼有用

實測發現，把解碼解析度從 512 拉到 768，面數多一倍，但表面最多只差 0.16 mm（以 150 mm 高計），放大看完全一樣：
第一次生成的潛在向量裡本來就沒有那些細節，解析度拉再高也變不出來。

二次精修是另一個模型（UltraShape）的第二次擴散：拿第一次的粗網格當位置的依據、同一張照片當條件，用八倍多的潛在向量（32,768 個）重新算一次表面。
它是重新長細節，所以可能跑掉；做完會再評分一次，輪廓分數掉太多、或要動到最後手段才修得好的，就只當候選、不取代原本的結果。

### 伺服器上怎麼安排

- **顯卡一次只給一個模型**（GPU arbiter）：換模型時，上一個先搬回系統記憶體；系統記憶體不夠就直接放掉、下次再載入。
  二次精修要整張顯卡，做的時候其他模型都會讓開。
- **生成是背景工作**：按鈕只負責排隊，真正的計算在伺服器的工作執行緒裡，狀態寫在硬碟上。
  網頁每兩秒問一次進度，所以瀏覽器斷線、重新整理、甚至程式重開都接得回來。
- **第三方模型的程式碼版本都固定**在特定 commit，並且有一份「上游合約」檢查（讀原始碼，不執行）：我們呼叫的函式名稱、參數順序有變就會被自我檢查抓到。

### 跟 Tripo 比

Tripo 的正式模型是封閉的，公開的只有同一個團隊的研究論文和開源版本，所以下面是「公開資料能看出來的」，不是 Tripo 的內部做法：

- **形狀用很細的格子算**：他們自己說 Tripo 3.0 是建在 SparseFlex（只在表面附近、1024³ 的稀疏格子）上；邊角銳利主要靠這個。
  我們的模型（Hunyuan3D-2.1、UltraShape）是用幾千到幾萬個潛在向量描述整個形狀，邊角天生比較圓。
- **有上色**：上了色的模型，眼睛是「畫」出來的，看起來就是一張臉；我們只有灰色的形狀，畫在臉上的眼睛會被精修模型當成凹凸刻進去。
- **資料**：商業團隊整理了大量（包括很多公仔、角色的）3D 資料，這個沒辦法用程式補。

這一輪做的：**臉部修平**（把刻出來的凹痕填平，只動你點的範圍）、**換個種子再精修**、二次精修前說明「照片裡主體有多大」（照片太小是最便宜就能改善的地方）。
第七輪加了**臉多試幾次**：同一個形狀精修 1–4 次、只把頭並排給你挑，再做成完整的一件。它只能避開壞掉的臉：粗的形狀本來就沒有臉的話，精修再多次也不會有。
第八輪加了**頭單獨重做**：把照片裡的頭裁出來、當成一件單獨的東西生成幾個，挑一個接回身體（見 [操作手冊](docs/manual.md)；三個人物在 RTX 3090 上跑過，一次約 8 分鐘）。

第十二輪加了**分格精修**：照片放大、切成 4 格，每一格跟模型上那一塊一起再精修一次，再拼回一整件（沒有接縫、維持封閉）。全身人像的臉、眼鏡、皮帶扣、手指差最多；RTX 3090 上一件約 35 分鐘。

第十輪加了**把照片上的圖案刻上去**：模型只有形狀，豹紋、商標、衣服花樣這些「畫上去」的東西做出來是平的；按一下就把照片上比較深的地方淺淺刻進表面（不用顯卡，約 1 分鐘，背面不動）。
另一個邊角比較銳利的精修模型（Direct3D-V3）和「只給看的上色」要先在顯卡上試過（`docs/spec-round6.md` §8）才會決定做不做。
**這些都不會讓模型變聰明**，背面一樣是猜的。

更細的設計紀錄在 [docs/](docs/)（英文）：`spec.md`、`spec-tier2.md`、`spec-round4.md`、`spec-jobs.md`、`spec-round5.md`、`spec-round6.md`、`spec-round7.md`、`spec-round8.md`，每份最上面列了實作跟設計不同的地方。

## 環境與裝置需求

### 伺服器（跑模型的那一台）

| 項目 | 需求 | 說明 |
|---|---|---|
| 顯卡 | **NVIDIA，24 GB 顯示記憶體** | 實測過 RTX 4090 和 RTX 3090。compute capability 8.6／8.9 的卡（RTX 30／40 系列、A5000／A6000、L4／L40S）才在支援範圍內 |
| 不支援的顯卡 | RTX 50 系列（Blackwell） | 這裡固定的 PyTorch 2.6 沒有它的核心，安裝腳本會直接擋下來 |
| 系統記憶體 | 建議 48 GB 以上；**最少約 32 GB** | 在容器上限 31 GB 的機器上實測可用，代價是換模型時會重新載入（每次多等不到一分鐘） |
| 硬碟 | **建議 120 GB** | 實測：基本安裝 58 GB，加二次精修 67 GB；TRELLIS.2 再多 10–20 GB |
| 作業系統 | Ubuntu 22.04 | 實測的是 RunPod 映像 `runpod/pytorch:1.6.0-cu1281-torch260-ubuntu2204` |
| Python／PyTorch | Python 3.12、PyTorch 2.6.0（CUDA 12.6） | 用映像內建的，安裝時不會去動它 |
| 編譯工具 | CUDA toolkit 12.x（`nvcc`）、gcc／g++、git | 有兩個 CUDA 擴充要現場編譯（各約 3–5 分鐘） |
| 網路 | 要連得到 GitHub、Hugging Face、PyPI | 第一次安裝會下載約 60 GB 的模型權重 |

**目前只支援 RunPod。** 安裝腳本在一般的 Linux 主機上會停下來（設 `IMG3D_ALLOW_GENERIC=1` 可以硬跑，但沒有測過）。
搬到自己的機器的評估寫在 `docs/spec-round4.md` 第 9 節，還沒有實作。

### 各模型實測用到的顯示記憶體和時間

2026-11-30 在 RunPod 上量的，詳細數字在 [docs/gpu-results-2026-11-30.md](docs/gpu-results-2026-11-30.md)；
第六輪（2026-12-22）的比較在 [docs/gpu-results-round6.md](docs/gpu-results-round6.md)。

| 步驟 | 顯示記憶體高峰 | 時間 | 量的時候用的卡 |
|---|---|---|---|
| TripoSG（精細，一個） | 約 6 GB | 約 1 分鐘 | RTX 4090 |
| Hunyuan3D-2.1（精細，一個） | 約 8.5 GB | 取樣 32 秒＋解碼 5 秒＋簡化修補約 40 秒 | RTX 3090 |
| Hunyuan3D-2.1 解成 768 | 約 12 GB | 解碼 17 秒 | RTX 3090 |
| Hunyuan3D-2mv（草稿，三張） | 約 6 GB | 約 1 分鐘 | RTX 3090 |
| 自動優化・標準（8 個種子＋精細） | 約 8.5 GB | 8 分 51 秒 | RTX 3090 |
| 二次精修 | **約 17 GB** | 8 分 56 秒 | RTX 3090 |
| 安裝（含下載權重） | — | 12–18 分鐘 | — |

沒有量過、或沒有跑過的：TRELLIS.2（官方說至少 24 GB）、Z-Image-Turbo 的顯示記憶體（官方說 16 GB 內）、20 GB 以下的顯卡、二次精修的省記憶體設定。

### 你手上的裝置

| 用途 | 需求 |
|---|---|
| 操作 | 任何手機或電腦的瀏覽器。網頁有密碼保護 |
| 第一次安裝 | 能用 SSH 連到伺服器的電腦。專案附的 `start.ps1`／`fetch.ps1` 是給 Windows 11（PowerShell 5.1＋內建 OpenSSH）用的 |
| 選用 | Hugging Face 帳號和權杖（只有 TRELLIS.2 需要）；Telegram bot（做完通知你） |

## 快速開始（RunPod）

完整步驟、每個分頁怎麼用、怎麼拍照比較好，都在[使用手冊](docs/manual.md)。最短的路徑：

1. 在 RunPod 租一台 24 GB 的 Pod，映像選 `runpod/pytorch:1.6.0-cu1281-torch260-ubuntu2204`，掛 120 GB 的硬碟在 `/workspace`，開 HTTP 埠 7860。
2. 把 `pod/` 資料夾裡的檔案傳到 Pod 的 `/workspace/img-to-3d/`，然後在 Pod 上執行：

   ```bash
   bash /workspace/img-to-3d/install.sh
   ```

   它會在背景安裝（SSH 斷線不會中斷，重跑同一行會接上），第一次裝完會用顯卡把每個模型真的跑一次，最後印出網址和密碼。
   在 Windows 上，`.\start.ps1 -Ssh "root@IP -p 埠"` 會幫你做完上傳和這一步。
3. 用手機開印出來的網址，帳號 `duck`，密碼是印出來的那一串。
4. 出問題：`bash /workspace/img-to-3d/doctor.sh` 看哪一項是 ✘；`bash /workspace/img-to-3d/doctor.sh bundle` 打包紀錄。

> 租用雲端顯卡是要錢的。不用的時候記得停機；RunPod 的社群機停機之後，那張顯卡常常會被別人租走而開不回來（硬碟綁在那台主機上），
> 要長期使用請用網路硬碟（network volume）。

## 目前的狀態和限制

請當成「一個人在用的工具」，不是產品。

**已經在真的顯卡上跑通的**（RTX 4090／3090，2026-11-30）：安裝、自我檢查和自我測試、TripoSG、Hunyuan3D-2.1、Hunyuan3D-2mv、Z-Image-Turbo、
自動優化、二次精修（從指令列和網頁按鈕都跑過）、列印前修補、背景工作、閒置自動停機、系統記憶體只有 31 GB 的機器。
2026-12-24 又用 14 種圖片（人、動物、交通工具、家具、鞋子、樹…）各跑了兩個模型，也跑通了「頭單獨重做」：結果和還做不好的東西在
[`docs/gpu-results-round9.md`](docs/gpu-results-round9.md)。

**還沒有驗證的**：

- `start.ps1`／`fetch.ps1` 沒有在真的 Windows 上跑過（只做過語法層級的檢查，請先跑 `tools\check-ps.ps1`）。
- TRELLIS.2 整條路。
- 臉部修平：在真的公仔上跑過，但那張臉沒有被刻出眼睛，所以還沒證明它修得好它要修的問題。
- 二次精修的省記憶體設定、20 GB 以下的顯卡、對 TripoSG 結果做二次精修。
- RunPod 以外的主機。

**已知的限制**：

- **二次精修看運氣**：同一個公仔做 6 次，有 2 次跑掉（臉上多一條帶子、頭上長出一塊）。系統會量表面離原本多遠，
  超過就自動換種子重做一次（時間加倍），還是不行就留原本那件；沒量出來的小毛病還是要自己看。
- **透明的東西（鏡片、玻璃）會變實心或破掉；很細的東西（輪輻、鬍鬚）會斷；畫在表面的圖案和字很淡。**
- **只有形狀，沒有顏色貼圖。**
- 背面是模型猜的；單張照片看不到的地方不會是對的。
- 細長的東西（桿子、鏈條、帶子）容易太薄，列印前要看壁厚分析。
- 跟商用服務比：姿勢和大形狀接近，硬表面的銳利邊角和整體乾淨程度有差距。
- 二次精修有時會把畫在表面上的圖案（例如動畫角色的眼睛）刻成凹凸：臉上的可以用「臉部修平」填平（只填凹的、只動點的範圍），
  不會幫你雕出眼睛；其他地方的圖案目前沒有工具。

## 專案結構

```
pod/            在伺服器上跑的全部程式（網頁 app.py、背景工作 jobs.py、顯卡排程 gpu_arbiter.py、
                前處理 preprocess.py、列印整理 printprep.py、評分 score.py、自動優化 autoopt.py、臉部修平 facefix.py、
                各模型的背景程式 worker_*.py、安裝 setup.sh／install.sh、自我檢查 doctor.py …）
tests/          tests/test_fake.py：不需要顯卡的測試（140 個）
tools/          tools/check-ps.ps1（檢查 PowerShell 腳本）、tools/r5/、tools/r6/、tools/r7/（上顯卡的實驗腳本）
docs/           使用手冊 manual.md、設計紀錄 spec*.md、實測數字 gpu-results-*.md
start.ps1       Windows：上傳、安裝、啟動
fetch.ps1       Windows：下載作品庫或紀錄包
```

## 開發和測試

所有不需要顯卡的邏輯都可以在「假模式」跑（`python pod/app.py --fake`：不載入任何模型，用假的形狀走完整條流程）。

```bash
python -m venv venv && venv/bin/pip install "gradio==5.50.0" trimesh "numpy<2" scipy scikit-image opencv-python-headless \
    pymeshlab pymeshfix "manifold3d==3.5.4" pillow torch
# 版本最好跟 pod/setup.sh 的 pins-a.txt 一樣（有一個測試會比對）；Linux 上 pymeshlab 要 libOpenGL.so.0（apt-get install libopengl0）
venv/bin/python tests/test_fake.py        # 140 個測試，約 9 分鐘；不會連任何外部服務
```

改了 `pod/` 之後請跑完測試，並用手機尺寸實際點過一次假模式的網頁。

## 授權

這個專案自己的程式碼採用 [MIT 授權](LICENSE)。

**它下載並執行的模型和函式庫各有各的授權，而且不在這個專案裡**（安裝時才從原作者那裡下載）。其中有幾個是**非商業**或**有地區限制**的：
Hunyuan3D-2.1／2mv 和 UltraShape（騰訊混元 3D 社群授權：不適用於歐盟、英國、南韓，商用有條件）、RMBG-1.4（非商業）、diso（CC BY-NC）、
pymeshfix（copyleft）。完整清單和各自的條件在 [THIRD_PARTY.md](THIRD_PARTY.md)。**要商用之前，請自己讀過每一份授權。**

你用它生成的模型，權利歸屬取決於你的輸入圖片和上面那些模型的授權；別人的作品（例如商品照、有版權的角色）生成出來的東西，請只留著自己用。

## 致謝

這個專案只是把別人的成果接起來。真正的工作是這些團隊做的：
[TripoSG](https://github.com/VAST-AI-Research/TripoSG)（VAST AI Research）、
[Hunyuan3D-2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2) 和 [Hunyuan3D-2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1)（騰訊混元）、
[UltraShape 1.0](https://github.com/PKU-YuanGroup/UltraShape-1.0)（PKU-YuanGroup）、
[TRELLIS.2](https://github.com/microsoft/TRELLIS.2)（Microsoft）、
[Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo)（通義）、
[BiRefNet](https://github.com/ZhengPeng7/BiRefNet)、
[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)、
[cubvh](https://github.com/ashawkey/cubvh)、[diso](https://github.com/SarahWeiii/diso)、
[Gradio](https://github.com/gradio-app/gradio)、[trimesh](https://github.com/mikedh/trimesh)、PyMeshLab、MeshFix、manifold、libigl。
