# 聲音驅動六邊形（sound.py）

## 這版做了什麼
1. **音量 → strength**：每輪（1/12 秒）算 RMS dB，取第 5–98 百分位正規化成 0–1，上升快、下降慢。
   strength = low + (high − low) × 音量。安靜時接近 low（慢慢漂移），大聲時接近 high（快速改變）。
2. **擊點 → 注入雜訊**：頻譜通量（spectral flux）找峰值，間隔至少 0.15 秒。每個擊點在隨機位置附近
   選 1～6 格（越強越多），把該格的圖混入柔和彩色雜訊（混合比例 0.4 + 0.45×強度）。
3. **拼接延續原圖**：新合併或拆出的格，從畫布上現有的畫面開始（轉回自己的方向），
   前三輪 strength 乘 0.5／0.7／0.85，畫面以 35%／60%／85% 疊在舊畫面上淡入。
   移動中的合併塊帶著自己的圖一起走，不再每走一步重來。
4. **方向朝外**：每格的圖在合成時旋轉，讓圖的「上方」朝向圓頂中心以外；正中央那格保持直立。
   旋轉後每格仍完整覆蓋（3 格塊的顯示尺寸從 896 放大到 1028 畫布像素，7 格塊 1344→約 1360）。

## 這支的參數
| 項目 | 值 |
|---|---|
| 模型 | `stabilityai/sd-turbo` |
| steps | 8（strength 0.35–0.95 → 實際 2–7 步） |
| strength low / high | 0.35 / 0.95 |
| 擊點最多格數 | 6 |
| 拼接時間表 | calm（同上一批），seed 1，移動塊帶著自己的圖 |
| 聲音 | `out/audio/test.wav`，30 秒合成測試音軌（`make_test_audio.py`）：低頻長音、漸強、鼓點、18 秒突然安靜、22 秒後再推到最高 |
| 輸出 | 1920，12 張/秒，60fps h264 + AAC 256k |

換成真的聲音：
```
.venv/Scripts/python sound.py out/sound/<名字> <聲音檔> --model sdturbo --steps 8 --low 0.35 --high 0.95
bash encode_sound.sh out/sound/<名字> <聲音檔> out/dome/sound_<名字>_1920.mp4
```
`sound.png` 是每支的聲音數據圖（灰：音量，藍：strength，紅：擊點）。

## 結果
- 跑了 1034 秒（17 分），360 張，平均每輪 2.9 秒（strength 越高越慢）。
- 影片：`out/dome/sound_sdturbo_s0.35-0.95_8steps_hex_1920.mp4`（分享檔名 `5_sound_SD-Turbo_hex_s0.35-0.95_8steps.mp4`），含 AAC 立體聲。
- 比較圖：`out/sound/sheet.jpg`；聲音數據圖：`out/sound/sdturbo_s0.35-0.95_8steps_hex/sound.png`。

## 慢速版：每秒張數（gps）＋ 漸變輸出
- `sound.py --gps 6` 或 `--gps 4`：每秒只算 6 或 4 輪，聲音分析、拼接時間表都用秒對齊（拼接表從 12/秒取樣），
  音量平滑改成以秒計算，所以 strength 的反應速度和 12/秒版一樣，只是畫面每秒改變的次數變少。
- `encode_sound.sh <資料夾> <聲音> <輸出> <gps>`：gps 小於 12 時，中間的影格是前後兩輪的線性混合（ffmpeg framerate 濾鏡，60fps），不是重複畫面。
- 6/秒：180 輪，542 秒（9 分）。4/秒：120 輪，375 秒（6 分）。strength 仍是 0.35–0.95。
- 檔名：`5_sound_SD-Turbo_hex_s0.35-0.95_8steps_6gps-blend.mp4`、`..._4gps-blend.mp4`。比較圖：`out/sound/rate_compare.jpg`。
