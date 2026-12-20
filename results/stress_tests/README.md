# 干擾測試與壓力測試（實驗紀錄 §9d 事先登記，結果見 §3g）

兩個模型都用最後 checkpoint、推論 50 步：D1 = `act-cup-stacking-r1-improve3-dart`，r1-improve3 = `act-cup-stacking-r1-improve3`（訓練 seed 1000）。
同一個測試裡兩個模型的場景與雜訊完全相同，可逐局配對（`scripts/analysis/paired_mcnemar.py`）。

| 測試 | 檔案 | seed | 局數 | D1 | r1-improve3 | D1 獨贏 / r1-improve3 獨贏 | p (exact McNemar) |
|---|---|---|---|---|---|---|---|
| 干擾（AR(1)，σ 0.05 rad，前 4 秒） | `*_perturb005_seed3002*` | 3002 | 100 | 88 | 20 | 70 / 2 | 1.1e-18 |
| 杯子位置放寬到 ±0.15 m | `*_widepose_seed3001*` | 3001 | 50 | 40 | 33 | 11 / 4 | 0.12 |
| 燈光放寬 | `*_widelight_seed3001*` | 3001 | 50 | 49 | 39 | 10 / 0 | 0.002 |

範圍外（至少一個杯子超出公開 ±0.10 m／燈光超出公開範圍）：
- 位置：D1 29/39（74%，Wilson 59–85%），r1-improve3 22/39（56%）；超出訓練範圍 ±0.12 m：D1 21/29、r1-improve3 13/29（10 / 2，p = 0.039）。
- 燈光：D1 27/28（96%），r1-improve3 23/28；超出訓練範圍：D1 22/22、r1-improve3 19/22。

`*_outcomes.jsonl` 是每局失敗類型（`rollout_save_frames.py` 產生）。評測檔：干擾測試用課程評測檔；位置與燈光用 `stress_eval/` 的副本。
