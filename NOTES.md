# Steering — 筆記總整理

無提示詞的 AI 影像回授圓頂影片，準備申請 C-LAB FUTURE VISION LAB 2027（截止 2027-01-04 17:00）。
參考：Ting-Chun Liu 與 Leon-Etienne Kühr〈Steering Through the Inner Residue〉（Expanded 2026, Linz），以及 `ai-hacking` repo。

整理日期：2026-12-18。各系列的原始紀錄還在各自的資料夾裡（見最後的檔案索引）。

---

## 1. 環境與共同做法

| 項目 | 內容 |
|---|---|
| 機器 | Windows 11，RTX 4090 24GB |
| Python | `steering/.venv`：torch 2.11 + cu128、diffusers 0.43、spandrel、triton-windows、imageio-ffmpeg |
| 模型（本機快取，離線 `HF_HUB_OFFLINE=1`） | SD1.5 `stable-diffusion-v1-5/stable-diffusion-v1-5`、SD2.1 `sd2-community/stable-diffusion-2-1-base`、SD-Turbo `stabilityai/sd-turbo`、SDXL `stabilityai/stable-diffusion-xl-base-1.0`、SDXL-Turbo `stabilityai/sdxl-turbo`、SDXL Refiner `stabilityai/stable-diffusion-xl-refiner-1.0`、Sana Sprint 0.6B、`madebyollin/sdxl-vae-fp16-fix` |
| 回授方式 | 空提示詞、guidance 1.0（不用 CFG）、內容過濾換成 dummy（直接放行），img2img 把上一張當下一張的輸入 |
| 計算尺寸 | 每一塊（單格或合併塊）都是自己獨立的 512×512 回授；只有顯示時縮放。合併塊放大超過 1.3 倍時用 Real-ESRGAN x4plus |
| 輸出 | 1920×1920 圓頂母片（dome master，圓形遮罩），30 秒，h264 60fps 檔（`-b:v 6500k`） |
| 加速 | fp16、channels-last、TF32、torch.compile（多模型的聲音版本為了省時間不編譯） |
| 起始畫面 | 柔和彩色雜訊（1/32 解析度再 bicubic 放大） |

---

## 2. 論文對照：為什麼我們的圖跟論文表列的不一樣

論文（Figure 6）的做法：從 Unsplash 照片開始，單張 512，迭代 75 次。模型有 SD1.5、SD2.1、SD-Turbo、SDXL、SDXL Refiner、SDXL Turbo。strength 等於回授增益：0.4–0.6 平順漂移，0.7 以上變化很快。

我們不一樣的原因：
- 從雜訊開始，不是照片。
- 迭代 360 次而不是 75 次，收斂得更徹底。
- 36～37 格縮小到約 320px，還有合併和拆開。
- 有些參數不在論文的表裡。
- VAE 用 fp16-fix 或原版幾乎沒有差別（測過）。

`paper_grid.py` 照論文方式重做（單張 512、75 次、起點是從論文 Figure 4 裁的 4 張照片＋雜訊），結果和 Figure 6 很接近：
SD1.5 0.6/55 → 桃紅；SD2.1 → 藍綠；SDXL → 字形／格線；Turbo → 鳥和蝴蝶。從雜訊開始時 Turbo 0.7/4 會塌成一片綠。
輸出：`out/paper/`（19 組設定 × 5 個起點）、`out/paper_new/`（8 組候選）。

候選測試（`out/paper_new`）：
| 設定 | 結果 |
|---|---|
| sdturbo 0.8/4 | 圖案 → 世界地圖；從照片開始是室內 |
| sdturbo 0.65/6 | 鎖死成條紋 |
| refiner 0.75/30 | 褪成灰色 |
| refiner 0.85/40 | 人臉和物件 |
| sd15 0.85/40 | 一直不穩定（變化最多） |
| sd21 0.65/50 | 街景 |
| turbo 0.9/6 | 只有鳥 |
| sdxl 0.85/25 | 大色塊 |

---

## 3. 影片系列

下載資料夾 `out/share/` 的檔名格式：`系列編號_系列_模型_形狀_strength_steps.mp4`，全部 1920、30 秒。

### 系列 1：Voronoi（`voronoi.py`）
會移動的 Voronoi 格，每格一個獨立回授（來源：`out/vor_runs.txt` 的 6 組 512 跑：Sana 0.5、SDXL-Turbo 0.75、SDXL 0.5，各兩個 seed）。
`--cover` 是每格畫面占整個畫面的比例，所以檔名是 area16pct／area25pct（不是格數）。
- `1_voronoi_area16pct.mp4`、`1_voronoi_area25pct.mp4`

### 系列 2：鳥群（`flock.py`、`hive.py`）
5000 隻鳥、10×10 的版本，平面輸出、外圍補圓，鳥的遮罩用六邊形堆疊。
- `2_birds_hex.mp4`、`2_birds_square.mp4`

### 系列 3：混合拼接（`mosaic.py --plan mix`）
36 格方形／37 格六邊形，隨機合併成 2～4 倍或 3／7／19 格的塊再拆開，258～278 輪整個圓頂合成一張。
| 模型 | strength / steps | 六邊形 | 方形 |
|---|---|---|---|
| SD1.5 | 0.6 / 55 | 54 分 | 46 分 |
| SD2.1 | 0.45 / 55 | 43 分 | 35 分 |
| SDXL-Turbo | 0.75 / 8 | 24 分 | 19 分 |
| SDXL-Turbo | 0.8 / 25 | 55 分 | 46 分 |
| SDXL | 0.5 / 20 | 33 分 | 27 分 |
| Sana Sprint | 0.5 / 4 | 11 分 | 7 分 |

觀察：SD1.5 0.6/55 一片桃紅；SDXL 是細碎的字形雜訊，整個圓頂合一時出現大字形；Sana 是紫紅色浮雕。

### 系列 4：慢速拼接（`mosaic.py --plan calm`，`queue_calm.sh`）
同一份拼接時間表（`CALM`）：0–3 秒全是單格；3 秒出現一個 7 格塊並開始走（每 18 輪＝1.5 秒走一格）；8 秒一個 3 格塊（每 14 輪）；12.5 秒第二個 7 格塊（每 20 輪）；17 秒 3 格塊解散、20 秒再出現；25、29 秒 7 格塊解散。同時最多兩個 7 格塊和一個 3 格塊，不會整個圓頂合一。每走一步都重新從畫布開始。seed 1。

| 檔名 | 模型 | strength / steps（實際步數） | 時間 | 畫面 |
|---|---|---|---|---|
| `4_calm_SD-Turbo_hex_s0.8_4steps` | SD-Turbo | 0.8 / 4（3） | 15 分 | 室內、花草插畫、條紋色塊，明亮，變化最多 |
| `4_calm_SDXL_hex_s0.85_25steps` | SDXL | 0.85 / 25（21） | 59 分 | 鮮豔的方塊和格線 |
| `4_calm_SD21_hex_s0.65_50steps` | SD2.1 | 0.65 / 50（32） | 55 分 | 灰藍、土色的人物、飛機、街景，偏寫實 |
| `4_calm_SD15_hex_s0.85_40steps` | SD1.5 | 0.85 / 40（34） | 57 分 | 人群、房間、商店，暖色，變化多 |
| `4_calm_SDXL-Refiner_hex_s0.85_40steps` | SDXL Refiner | 0.85 / 40（34） | 92 分 | 暗色，人臉和單一物件，像電影劇照 |

### 系列 5：聲音驅動（`sound.py`）
1. **音量 → strength**：每輪算 RMS dB，取第 5–98 百分位正規化成 0–1，上升快、下降慢；strength = 0.35 + 0.6 × 音量。
2. **擊點 → 注入雜訊**：頻譜通量找峰值；每個擊點在隨機位置附近選 1～6 格，混入彩色雜訊（0.4 + 0.45 × 強度）。
3. **拼接延續原圖**：新的格從畫布上現有的畫面開始（轉回自己的方向），前三輪 strength ×0.5／0.7／0.85，畫面以 35%／60%／85% 淡入；移動的合併塊帶著自己的圖走。
4. **方向朝外**：每格的圖旋轉成「上方」朝圓頂外圍，中央那格直立；旋轉後仍完整覆蓋（3 格塊顯示尺寸 896→1028，7 格塊 1344→約 1360 畫布像素）。測試圖：`out/sound/arrows.png`。

模型 SD-Turbo，8 steps，聲音是 `out/audio/test.wav`（30 秒合成：低頻長音、漸強、鼓點、18 秒突然安靜、22 秒後再推到最高）。

| 檔名 | 每秒張數 | 時間 |
|---|---|---|
| `5_sound_SD-Turbo_hex_s0.35-0.95_8steps` | 12 | 17 分 |
| `..._6gps-blend` | 6，前後兩張線性漸變補到 60fps | 9 分 |
| `..._4gps-blend` | 4，漸變 | 6 分 |

慢速版：聲音分析和拼接時間表都以秒對齊，音量平滑也以秒計算，所以反應速度不變，只是每秒變化的次數變少。比較圖 `out/sound/rate_compare.jpg`。

### 系列 6：逐格點亮、補滿換風格（`bloom.py`）
- 只有被聲音點亮的格會變。鼓點點亮 1 格；持續音量也會累積（最大聲每秒 4 格）。
- 被點亮的格接著自己的圖，用當前風格的模型算 0.7～2 秒後停住。
- 下一格優先選已經是當前風格的格旁邊，新風格像一塊區域蔓延開；37 格都換完就換下一個風格。
- 風格：SD-Turbo 0.8/4 → SD1.5 0.85/40 → SD2.1 0.65/50；6 張/秒＋漸變。
- 結果：9 分鐘，點亮 116 格，換風格在 12.3、21.0、28.8 秒。沒用 SDXL-Turbo（當時另一個程式占了約 9GB 顯示卡記憶體）。
- `6_bloom_SD-Turbo-SD15-SD21_hex_6gps-blend.mp4`

### 系列 7、8：批判之後的兩個版本（見第 4 節）

---

## 4. 聲音與影像結構的批判

### 之前三版的缺點
1. **對應不可讀**：聲音只剩音量和有沒有擊點，擊點落在隨機位置。低頻鼓和高頻碎響反應一樣，圓頂空間沒有意義。
2. **擊點沒落在拍上**：bloom 版新點亮的格第一輪 strength 只有一半、淡入 35%，加上漸變，變化高峰比聲音晚 0.5～1 秒。
3. **看不見靜默**：18～21 秒幾乎無聲，但音量平滑釋放太慢，bloom 版仍在點亮，還在 21.0 秒換了風格。
4. **換風格不看曲式**：bloom 版「補滿就換」，跟段落無關。
5. **只控制速度，不控制方向**：模型的吸引子才是主角，聲音只是油門。
6. **測試音軌太單一**：舊音軌只有長音和咚聲。

### 新測試音軌 `out/audio/test2.wav`（`make_test_audio2.py`）
低頻 drone、kick（低）、撥弦（中，300–1500 Hz）、碎響（高）。段落：0 / 6 / 12 / 18（真正靜默）/ 21 / 26 秒。

`listen.py`（分析）：
- 三個頻段：低 20–200 Hz、中 200–2500 Hz、高 2500–16000 Hz，各自算音量和擊點。
- 低頻擊點用「超過前 0.25 秒最高音量」判斷（kick 結束後和 drone 互相干涉的波動不算），間隔至少 0.3 秒、至少最強的 40%。
- 中、高頻用頻譜通量，至少最強的 25%。
- 結果：低頻 25 個（剛好是全部 kick）、中頻 78、高頻 38（只有碎響）。
- 段落：比較前後 1.5 秒的音量與頻段平衡，切在 0 / 5.9 / 11.9 / 17.9 / 21.4 / 25.9 秒，18～21 秒標為靜默。

### 版本 A：頻段＝位置（`rings.py`）→ `7_rings_SD-Turbo_hex_12gps.mp4`
- 低頻 → 中心＋第一圈（7 格），中頻 → 第二圈（12 格），高頻 → 最外圈（18 格）。37 格剛好是 1＋6＋12＋18。
- 每個擊點點亮該圈順時針的下一格，節奏變成繞圈。
- 起音：擊點那格立刻混入雜訊、strength 0.95 算一次，約 1 秒衰減到 0.25 後停住。12 張/秒、不做漸變。
- 持續聲音讓該圈輕輕點亮（每秒最多 1.5 格，strength 0.4）。靜默時完全不動。
- SD-Turbo 8 steps，6 分鐘。
- 看到的：12 秒前外圈都是雜訊，碎響進來外圈才亮；kick 在 0.08 秒內就看得到；18～21 秒靜止。
- 問題：kick 的起音也被算進中頻，第二圈偶爾跟著 kick 動。

### 版本 B：曲式＝風格，靜默時系統自己說話（`form.py`）→ `8_form_SD-Turbo-SD15-SDXL-Turbo-SD21_hex_6gps-blend.mp4`
- 每個非靜默段落換風格：SD-Turbo 0.8/4 → SD1.5 0.85/40 → SDXL-Turbo 0.75/8 → SD2.1 0.65/50 → SD-Turbo。
- 段落第一拍，新風格從中心螺旋擴散到邊緣（約 1.5 秒），每格接著自己的圖換模型。
- 段落內擊點只讓隨機一格在同風格裡輕輕變化（strength ×0.5）。
- 靜默段：全部 37 格以 strength ×0.45 自己慢慢漂移（沒人駕駛的回授）。
- 6 張/秒＋漸變，8 分鐘。
- 看到的：換風格在 5.8 / 11.8 / 21.3 / 26.0 秒，對齊段落；靜默中 SDXL-Turbo 的鳥群和蝴蝶褪成平的淡綠色。
- 問題：靜默後 SD2.1 沒辦法從平色塊重新長出內容，26 秒前有幾格是空的。可以在靜默後第一段加雜訊或提高轉換 strength。

### 版本 C：A＋B，再加亮度（`pulse.py`）→ `9_pulse_SD-Turbo-SD15-SDXL-Turbo-SD21_hex_12gps.mp4`
- 段落換風格（B）＋頻段對應圈、擊點落在下一格（A），12 張/秒、不做漸變。
- 亮度：每圈亮度跟著自己頻段的音量（快起慢落，0.35～0.9），擊點那格閃亮後衰減；只加在輸出畫面，不回到回授。靜默時整個圓頂變暗。
- 靜默後的第一波先注入雜訊（0.4）：SD2.1 這次長得出內容。
- 中頻擊點落在 kick 同一張或前一張時不算（去掉 7 個）。
- 25 分鐘。圓頂示意圖：`out/dome_shots/pulse/`（`dome_shots.py`）。

---

## 5. 指令

```
# 慢速拼接
sh queue_calm.sh                         # 讀 out/calm/runs.txt
# 聲音驅動
.venv/Scripts/python sound.py out/sound/<名字> <聲音檔> --model sdturbo --steps 8 --low 0.35 --high 0.95 --gps 6
.venv/Scripts/python bloom.py out/bloom/<名字> <聲音檔> --gps 6 --rate 4
.venv/Scripts/python rings.py out/rings/<名字> <聲音檔>
.venv/Scripts/python form.py out/form/<名字> <聲音檔>
# 輸出影片（加聲音；gps 小於 12 時自動漸變補到 60fps）
bash encode_sound.sh <影格資料夾> <聲音檔> <輸出.mp4> <每秒張數>
# 測試音軌
.venv/Scripts/python make_test_audio.py out/audio/test.wav
.venv/Scripts/python make_test_audio2.py out/audio/test2.wav
```

---

## 6. 檔案索引

| 檔案 | 用途 |
|---|---|
| `feedback.py` | 載入 SDXL 系列／Sana 的 pipeline |
| `mosaic.py` | 方形／六邊形拼接（mix、calm 兩種時間表）、`Model` 類別 |
| `voronoi.py`、`flock.py`、`hive.py`、`upscale_run.py` | Voronoi、鳥群、放大 |
| `paper_grid.py` | 論文 Figure 6 方式的單張測試 |
| `sound.py` | 聲音驅動（音量→strength、擊點→雜訊、朝外、拼接延續） |
| `bloom.py` | 逐格點亮、補滿換風格 |
| `listen.py` | 頻段音量、頻段擊點、段落切分 |
| `stage.py` | 37 格朝外六邊形的共用畫布 |
| `rings.py`、`form.py` | 版本 A、B |
| `encode_sound.sh`、`queue_calm.sh`、`queue.sh`、`encode.sh` | 編碼與排程 |
| `out/share/` | 所有 1920 影片（整理好的檔名）＋這份筆記 |
| `out/calm/params.md`、`out/sound/params.md`、`out/bloom/params.md`、`out/av/critique.md` | 各系列原始紀錄 |
| `out/*/sheet.jpg`、`out/av/*_sheet.jpg` | 抽樣比較圖 |

---

## 7. 還沒決定或還沒做的

- 3 分鐘 Voronoi DEMO 的尺寸。
- 六邊形之間要不要細黑縫。
- 申請文件、DEMO、空間模擬圖，以及找聲音設計師合作。
- 換成真的聲音檔重跑 A／B；B 版靜默後的補救。
- 所有影片都只用抽樣畫面檢查過；用了 SD1.5、SD2.1 和 Refiner 的影片放大看過，沒有裸露。
