# 組內更新（2026-12-17）：疊杯子資料與工具

分支：fork 的 `claude/modest-mccarthy-a3hhby`
完整紀錄（做法、數據、分析、參考文獻）：`docs/experiments/cup_stacking_experiment_log.md`

## 一、結論先講

| 模型 | 資料 | 評測（eval/cup_stacking_eval.py，seed 42，50 局） |
|---|---|---|
| ACT r1 | cup-stacking-r1（79 集） | 0/50 |
| ACT r1-improve2 | cup-stacking-r1-improve2（190 集，杯子位置涵蓋評測範圍） | **28/50（56%，95% CI 42–69%）** |

- r1 失敗的主因是**杯子位置**，不是燈光：同一個 r1 模型在訓練範圍內 8/8；只把燈光放寬仍 11/12；
  但評測的 50 局沒有一局兩個杯子都落在 r1 的訓練範圍。
- r1-improve2 在資料有涵蓋的格子 28/36 成功，沒涵蓋的 0/14（藍杯遠側角落的 3 格與粉杯 1 格角落）。
  → **涵蓋率直接決定成功率。**

## 二、我加了哪些 code（原本的檔案都沒改）

課程原本的任務 `HCIS-CupStacking-SingleArm-v0`、狀態機 `cup_stacking.py`、`rollout.py` **維持原樣**，
你們原本的指令照用不受影響。我的改動都是新檔案，或是預設關閉的選項。

| 檔案 | 用意 | 怎麼用 |
|---|---|---|
| `tasks/cup_stacking/cup_stacking_g3_env_cfg.py`，任務 `HCIS-CupStacking-SingleArm-g3-v0` | 錄資料用的寬範圍版本：杯子中心 = 評測中心（藍 8.90,6.48／粉 9.10,6.48）±0.12 m，燈光 2000–8500、2800–6800 K | `generate.py --task HCIS-CupStacking-SingleArm-g3-v0 ...` |
| `datagen/state_machine/cup_stacking_tuned.py` | 修過的狀態機（g3 任務自動使用）：①夾之前多等手到定位（遠的位置原本會把杯子推走）②成功判定改成跟評分一樣（xy 2 cm）③先原地張開夾爪再抬手（原本邊開邊抬會把杯子帶走） | 同上，自動套用 |
| `scripts/qc_dataset.py`（擴充） | 每集檢查：評分是否成功、夾前推動杯子、碰到粉杯、夾爪開關次數、動作跳動、平順度、和相近起始位置集數的一致性 | `.venv/bin/python scripts/qc_dataset.py datasets/<org>/<name> --json outputs/qc/<name>.json`，最後印出可直接給 lerobot-train 的 `--dataset.episodes` |
| `scripts/viz/qc_report.py`、`episode_snapshot_sheet.py` | QC 報告 + 截圖：每種問題挑最嚴重的幾集，開始/夾取/抬起/放下/結束 × 前方/腕部相機 | `.venv/bin/python scripts/viz/qc_report.py <dataset> --qc-json <qc.json> --out-dir outputs/qc_report/<name>` → 看 `report.md` |
| `scripts/datagen/fill_coverage_gaps.py` | 讀 `my_specs/object_pose.ttl`，找出集數不夠的格子，只在那些格子生成杯子補錄（有評測紀錄時，先補評測失敗過的格子） | `--dataset datasets/<org>/<name> --spec my_specs/object_pose.ttl --dry-run` 先看要補哪些 |
| `datagen/dart_noise.py` + `generate.py --dart_noise_std` | DART：錄製時對手臂加小擾動，但存的是狀態機的乾淨動作，讓模型學會偏掉後拉回來（預設關閉） | `--dart_noise_std 0.01 --dart_phases 0,3,4` |
| `scripts/rollout_save_frames.py` | `rollout.py` 的複製版（結果完全相同，已驗證），多存每局的畫面與失敗類型（沒夾起來／掉落／放歪／時間到還拿著） | 原 rollout 指令把腳本換掉，加 `--save_frames_dir outputs/rollout_frames/<名稱>` |
| `scripts/flywheel/eval_model.sh` | 一個模型評測多個 seed，自動存圖、分類、登記 | `scripts/flywheel/eval_model.sh <名稱> <checkpoint> "42 7"` |
| `scripts/analysis/eval_summary.py` | 所有評測彙整：成功率 + 信賴區間、各格成功率、失敗類型、兩個模型逐局比較（McNemar） | `--spec my_specs/object_pose.ttl --run A=<rollout.jsonl> --run B=...` |
| `scripts/flywheel/record_dataset.sh` | 一輪資料：錄製 → 補缺口 → QC → verify → 資料說明 | `scripts/flywheel/record_dataset.sh <資料集名> <嘗試次數> <seed>`（**還沒完整跑過**） |
| `scripts/datagen/dataset_card.py` | 把資料怎麼錄的（commit、任務、狀態機、seed、QC）寫進 `meta/g3_provenance.json` 與 HF 說明頁 | 見檔案開頭 |

模擬器相關的指令要先 `source scripts/sim_env.sh`；若遇到 `/tmp/isaaclab` 權限錯誤，先 `export TMPDIR=~/tmp`。

## 三、測試時的發現（可能對你們也有用）

1. **原狀態機在遠側角落幾乎錄不到**：手還沒移到定位就夾，把杯子推走（角落 0/8）。多等一下後 9/16。
2. **原狀態機會存下「評分不通過」的示範**：它的成功判定是 xy 5 cm，評分是 2 cm。r1-improve2 有 6/190 集。
3. **原狀態機常在最後把杯子帶掉**：張開夾爪和抬手同時做。改成先開再抬後良率明顯提升。
4. 幾乎每集夾取前都會把杯子推動 1–1.5 cm（方向固定），是狀態機的系統性偏差。
5. DART 擾動不能太大：0.02 rad 全程加 → 0/16 成功；0.01 rad 只在移動階段加 → 8/16。
6. 評測一次只看 50 局，誤差約 ±14 個百分點；差距小於約 20 點時不能說哪個比較好。
7. 截圖要和數值交叉確認：我的截圖工具第一版就曾取錯幀，看起來像失敗。

## 四、我接下來要做的（避免重複）

| 項目 | 狀態 |
|---|---|
| `cup-stacking-r1-improve3`：新狀態機錄 400 次 + 補角落 + QC | 錄製中，預計今晚完成 |
| ACT 訓練 r1-improve3，評測 seed 42 + seed 7 | 錄完接著跑 |
| DART 版本資料集（同設定加擾動）+ 訓練 + 比較 | 之後 |
| 同一個模型只改推論步數（100 → 50 / 20），看會不會更穩 | 之後，不用重新訓練 |
| r1-improve2 在 seed 7 的評測（保留 seed，用來公平比較） | 進行中 |

## 五、需要幫忙

- **HF 權限**：我的帳號在 `physical-ai-g3` 組織沒有建立 repo 的權限（403），r1-improve2 資料集和模型還傳不上去。
  請組織管理員把我的角色設成 write 以上，或先幫我建好 `physical-ai-g3/cup-stacking-r1-improve2`（dataset）和
  `physical-ai-g3/act-cup-stacking-r1-improve2`（model）兩個 repo。
- 如果你們也在錄評測範圍的資料（例如 r2），可以直接用 g3 任務，或先拿 r1-improve2 試，免得重錄同樣的東西。
