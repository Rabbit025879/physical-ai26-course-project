# 疊杯子（Cup Stacking）ACT 實驗紀錄

> 組別：physical-ai-g3　任務：`HCIS-CupStacking-SingleArm-v0`　評測：`eval/cup_stacking_eval.py`
> 機器：Pro6000（RTX PRO 6000 Blackwell，96 GB）　分支：`claude/modest-mccarthy-a3hhby`
> 本文件記錄每一輪 Data Flywheel 的做法、數據、發現的問題、分析方式與下一步，供之後寫報告使用。
> 數字皆來自 `outputs/logs/`、`outputs/rollout/`、`stores/` 中的實際紀錄；檔名列在各節。

---

## 0. 總覽

| 版本 | 資料集 | 集數 | 杯子位置範圍 | 燈光範圍 | 訓練 | 評測（50 局，seed 42） |
|---|---|---|---|---|---|---|
| r1 | `physical-ai-g3/cup-stacking-r1`（組員錄製） | 79 | 藍杯約 ±5 cm、粉杯約 3 cm | 強度 4500–5500、色溫 5300–5900 K | ACT 100k 步 | **0/50** |
| r1-improve | `cup-stacking-r1-improve` | 83 | 同 r1 | 2000–8500、2800–6800 K | 取消（見 §2） | — |
| r1-improve2 | `cup-stacking-r1-improve2` | 190 | 評測中心 ±0.12 m | 同 r1-improve | ACT 100k 步 | **28/50（56%）** |
| r1-improve3 | `cup-stacking-r1-improve3`（錄製中） | 目標 ≥200 | 同 r1-improve2 + 缺口補錄 | 同上 | 待訓練 | 待測 |

評測環境（`eval/cup_stacking_eval.py`）：藍杯中心 (8.90, 6.48)、粉杯中心 (9.10, 6.48)，x、y 各 ±0.10 m；
燈光強度 2500–8000、色溫 3000–6500 K；指令以名稱或顏色描述各半（ACT 不讀文字，不受影響）。

共同的訓練設定（`scripts/act/train_act.sh`）：`--policy.type=act --policy.chunk_size=100 --policy.n_action_steps=100
--batch_size=32 --steps=100000 --save_freq=20000`，約 5.1 step/s，一次約 5.5–5.9 小時。

---

## 1. r1：基準

### 做法
- 使用組員錄好的 r1（79 集、47,005 幀、60 fps）。
- ACT 先跑 2000 步煙霧測試（loss 1.14，無錯誤），再正式訓練 100k 步（tmux `act-r1`）。

### 結果
| 測試 | 條件 | 結果 | 紀錄 |
|---|---|---|---|
| 評測（20k checkpoint） | 評測環境 | 0/20 | `outputs/logs/rollout_r1_020000_*.log` |
| 分佈內測試（20k） | 訓練任務、r1 燈光 | **8/8** | `rollout_r1_020000_indist_*.log` |
| 只放寬燈光（20k） | 訓練任務位置、燈光 2000–8500 / 2800–6800 K | **11/12** | `rollout_r1_020000_widelight_*.log` |
| 評測（100k，最終） | 評測環境 | **0/50** | `eval50_act_r1_b32_*.log`（組員另測亦為 0/50） |

### 分析
- 先確認「模型本身會不會做」：把 rollout 的 `--task` 換成訓練任務 `HCIS-CupStacking-SingleArm-v0`，
  在訓練分佈內 8/8 成功，排除訓練流程錯誤。
- 再分開兩個因素：只放寬燈光仍有 11/12，**燈光不是主因**。
- 比對 20 局評測的起始位置：**沒有一局**兩個杯子同時落在 r1 的訓練範圍內 → **杯子位置的分佈差異是主因**。
- 涵蓋率（`store.py verify`，規格 `my_specs/object_pose.ttl`、`my_specs/image_augmentation.ttl`）：
  藍杯 5/16 格、粉杯 2/16 格、燈光 1/9 格。

---

## 2. r1-improve：只放寬燈光（中止）

- 設定：`cup_stacking_env_cfg.py` 燈光改為強度 2000–8500、色溫 2800–6800 K（涵蓋評測範圍並留餘量），位置不變，
  目的是單獨測燈光這一軸（commit `e4fa77d`）。
- 錄製：狀態機 8 環境平行，成功率約 65–70%，共 83 集、49,385 幀；燈光實際範圍 2001–8396、2883–6779 K。
- **中止原因**：§1 的「只放寬燈光」測試顯示 r1 對燈光已經很穩健（11/12），而位置才是 0 分的原因；
  繼續訓練只放寬燈光的版本預期無法改善評測，因此取消訓練，資源轉給 r1-improve2。

---

## 3. r1-improve2：位置涵蓋評測範圍

### 做法
- 杯子初始中心改為評測中心，x、y 各 ±0.12 m（比評測多 2 cm 餘量）；燈光沿用 r1-improve（commit `dfc68de`）。
- 狀態機錄 400 次 → 183 集（成功率約 46%）。
- `verify` 發現離機器人最遠的角落缺資料；暫時縮小生成範圍到缺口補錄 64 次 → 只成功 7 次 → 共 **190 集、113,050 幀**。
- 涵蓋率：藍杯 13/16、粉杯 15/16、燈光 **9/9**。
- 決定先用 190 集訓練（GPU 空閒），同時調查狀態機在角落失敗的原因。

### 結果
- 評測 **28/50（56%）**（`eval50_act_r1-improve2_b32_*.log`，rollout 紀錄 `outputs/rollout/20261217-143712.jsonl`）。
- `store.py compare`（訓練資料涵蓋 vs 評測各局）：
  - 杯子在資料涵蓋的格子內：**28/36 成功（78%）**
  - 不在涵蓋內：**0/14**，全部位於藍杯格 (0,2)、(0,3)、(1,3) 與粉杯格 (3,3)——正是狀態機錄不到的遠側角落。
- 結論：**涵蓋率直接決定成功率**。下一步就是補齊那幾格。

### 資料品質（`scripts/qc_dataset.py`）
| 資料集 | 通過 / 總數 | 評分成功條件不符 | 夾取前推動杯子 > 2 cm | 粉杯被碰動 > 1 cm | 動作不一致 |
|---|---|---|---|---|---|
| r1 | 74/79 | 1 | 3 | 1 | 1 |
| r1-improve2 | 163/190 | 6 | 17 | 6 | 5 |

（一致性檢查在 code review 後改過：排除第 7 關節，因為狀態機每集刻意隨機轉動夾爪 ±0.15 rad；
鄰居改成「兩個杯子各自距離 ≤ 4 cm」。修改前 r1-improve2 只有 18 集能比較，修改後 100 集。）

- 狀態機原本判斷成功的標準是 xy ±5 cm，比評分的 ±2 cm 寬，所以有 6 集「評分算失敗」的示範被存進資料。
- 181/190 集夾取前杯子被推動超過 1 cm，方向固定：+y 約 1–1.5 cm、−x 約 0.6 cm（標準差僅 3–5 mm）→ 系統性對準偏差。

### 案例截圖（`outputs/snapshots/r1-improve2/`）
| 集數 | QC 結果 | 看到的現象 |
|---|---|---|
| 0、1、2 | 通過 | 正常疊好，作為對照 |
| 5、17 | 夾前推動 > 2 cm | 夾取前藍杯被推移 |
| 12 | 粉杯被碰動 | 放置時碰到下層杯 |
| 30 | 評分失敗（dxy = 2.1 cm） | 已疊上但偏 1 mm 超出 ±2 cm，屬於邊界案例 |
| 31 | 動作不一致 | 正常疊好；和起始位置相近的集數比，手臂路徑差異較大 |
| 183 | 評分失敗（dxy = 4.0 cm） | 結束時藍杯倒在粉杯旁 |

**注意：截圖工具曾有錯誤**：第一版取最後一幀時，ffmpeg 的時間取整會跳到下一集的第一幀，
看起來像「杯子沒疊上」（ep31）。比對狀態數據（第 585–594 幀藍杯都在粉杯上方 9.2 cm）後發現是工具問題，
已修正（往前偏 1/4 幀取圖）並重新產生所有截圖。**教訓：截圖結論要和數值交叉確認。**

一次產生整份報告：`scripts/viz/qc_report.py`（每種問題挑最嚴重的幾集 + 隨機幾集通過的對照，輸出 `report.md`）。

產生方式：`.venv/bin/python scripts/viz/episode_snapshot_sheet.py <資料集> --episodes ... --qc-json outputs/qc/<名稱>.json --out-dir outputs/snapshots/<名稱>`

---

### 保留 seed 7 的評測與失敗分類（2026-12-17，`scripts/flywheel/eval_model.sh`）
- seed 7：**28/50（56%）**，與 seed 42 相同 → 56% 不是 seed 42 特別簡單造成的。
- 22 次失敗**全部是「沒夾起來」**（藍杯最多只升高 5 mm）；沒有任何一次是夾起後掉落或放歪。
  → 只要夾得起來，後面的搬運與放置都會成功；問題集中在夾取。
- 失敗位置：藍杯離機器人最遠的一排（j=3）i=0–2 共 0/10、j=2 的 i=0–1 共 1/8，與 seed 42 的角落相同。
- 失敗分佈（兩個 seed）：藍杯最遠的兩排（j=2、3）佔失敗的 17/22（seed 42）與 18/22（seed 7），約 8 成；
  其餘分散在其他格（例如 seed 7 的 i=0、j=0 為 0/3）。
- 注意：seed 42 是用原版 `rollout.py` 跑的，**沒有失敗分類**；「失敗全是沒夾起來」只對 seed 7 成立。
- 失敗截圖（ep1）：手臂 4 秒到杯子旁，之後 16 秒一直在杯子周圍移動，杯子始終沒進到兩指之間。
- 推論：主因仍是遠側角落資料不足（H1），r1-improve3 補錄正是針對這裡；推論步數（H3）可能是次要因素。

---

## 3b. r1-improve3：修正後的狀態機 + 自動補缺口（2026-12-17）

- 錄製：400 次嘗試 → 192 集（48%），`fill_coverage_gaps.py` 補 11 集（3 輪）→ **203 集、143,115 幀**，每集 705 幀。
- 品質（與 r1-improve2 比較）：評分成功 **203/203**（184/190）、夾前推動 > 2 cm **1**（17）、QC 全通過 **197/203**（163/190）。
- 涵蓋（`store.py verify`）：藍杯 16/16、粉杯 16/16、燈光 9/9，全部達標。遠側角落在主要錄製中就已錄到，
  需要補的是兩個近側格子。
- 小問題：補缺口有兩輪「新增 1 集」但該格數量沒增加（新集數落到相鄰格），第三輪補足。待查。
- 訓練：排隊中，等 GPU 空出來就開始（全部 203 集，設定與 r1-improve2 相同）。

## 3c. 推論步數測試（H3，同一個 r1-improve2 模型，seed 7，各 50 局）

| 每次執行步數 | 成功 | 與 100 步逐局比較 |
|---|---|---|
| 100（原設定） | 28/50（56%） | — |
| 50 | 35/50（70%） | 只有 50 步成功 9 局、只有 100 步成功 2 局，McNemar p = 0.065 |
| 20 | 34/50（68%） | 8 對 2，p = 0.109 |

失敗仍幾乎全是「沒夾起來」（100 步 22/22、50 步 14/15、20 步 16/16）。
結論：兩種較短的步數都比較好、方向一致，但**未達 p < 0.05**，只能說是趨勢。
下一步：50 步也跑 seed 42，合計 100 局配對再判斷。

---

## 4. 狀態機（state machine）問題分析與修正

所有診斷都用 `CUP_STACKING_SM_DEBUG=1`：在每個階段結束時印出手的位置、藍杯相對手的位置、藍杯高度與手指開度。

| # | 現象 | 如何發現 | 原因 | 修正 | 效果 |
|---|---|---|---|---|---|
| 1 | 遠側角落幾乎錄不到 | 補錄 64 次只成功 7 次；角落測試 0/8 | 階段 1（下降到杯子上方）只有 80 步，伸遠時還沒收斂就夾：手偏高 3.5–5.7 cm、水平偏 1–2.5 cm，夾爪把杯子推開（關節角度遠離極限，非伸不到） | 階段 1 改 160 步 | 下降誤差 ≤3 mm；角落 0/8 → 9/16 |
| 2 | 評分失敗的示範被存入 | QC 檢查最後一幀 | 狀態機成功判定 xy ±5 cm | 改成與評分相同：xy ±2 cm、高度差 8–10 cm | 試錄 8/8 符合評分；但良率降到 25–37% |
| 3 | 良率低（杯子掉落） | 印出失敗局最終位置：藍杯離粉杯 6–38 cm、常掉到下層 (z≈0.90)；逐階段追蹤：杯子在搬運中握得很穩，放下時已疊好 (z=1.056) | 「張開夾爪」與「抬手」在同一階段同時做，手指尚未放開就上拉，把杯子帶走 | 新增階段 6「原地張開夾爪」30 步，抬手改為階段 7 | 成功率 62.5%（15/24，95% CI 43–79%）；另一次 42%（10/24，CI 24–61%）。樣本小，要看 r1-improve3 的 400 次錄製才有可靠數字 |
| 4 | 抬手時撞倒杯子 | 同上分類 | 推測抬手太快（約 1 m/s） | 嘗試讓抬手目標線性升高 | 13/32（41%）。和修正 3 的兩次結果（62%、42%）信賴區間重疊，**看不出有改善 → 已還原**（也不能說它有害） |

目前剩下的失敗類型（32 次試跑中）：放下時沒完全疊上（高度 < 1.05）、張開夾爪時滑落、抬手時被撞倒。

試錄紀錄：`outputs/logs/sm_diag*.log`、`sm_debug_release_*.log`、`sm_test_slowlift_*.log`、`datagen_pilot_v3_*.log`。

---

## 5. 依論文設計的工具

| 工具 | 檔案 | 參考 | 用途 | 驗證狀態 |
|---|---|---|---|---|
| 資料品質檢查 | `scripts/qc_dataset.py` | [4] | 每集檢查：評分成功、夾前推動、粉杯碰動、夾爪次數、動作跳動、長度、NaN、**平順度**、**動作一致性**（起始位置相近的集數，動作是否差異過大）；輸出可直接用的 `--dataset.episodes` | 已在 r1、r1-improve2、兩份試錄資料上執行 |
| 涵蓋率自動補錄 | `scripts/datagen/fill_coverage_gaps.py` + `cup_stacking_g3_env_cfg.py` 的 `CUP_STACKING_SPAWN_AREAS` | [5] | 讀規格算每格集數，只在缺口格生成杯子並 `--resume` 補錄；有 rollout 紀錄時優先補失敗過的格子；補錄前自動備份 | `--dry-run` 與 `store.py compare` 一致；模擬器內把藍杯限制在最難的角落格：10/16 成功，全部落在該格內；完整補錄流程將在 r1-improve3 首次執行 |
| DART 擾動錄製 | `packages/simulator/src/simulator/datagen/dart_noise.py`、`generate.py --dart_noise_std/--dart_noise_smoothing/--dart_phases`、recorder 的 `recorded_action_override` | [1] | 執行加了時間相關雜訊的動作，但資料記錄狀態機的乾淨動作，讓模型學到「偏掉後怎麼拉回來」 | 見下表 |
| 關鍵時刻截圖 | `scripts/viz/episode_snapshot_sheet.py` | — | 每集一張圖：開始/夾取/抬起/放下/結束 × 前方/腕部相機，標題附 QC 結果 | 已產生；`qc_report.py` 一次產生整份報告 |

DART 試錄：

| 設定 | 結果 | 說明 |
|---|---|---|
| 0.02 rad，所有階段 | 0/16 | 夾取與放下需要毫米級精度，雜訊太大 |
| 0.01 rad，只在階段 0、3、4（移動） | 8/16 | 精細階段不加雜訊，讓專家在那之前修正回來 |

驗證記錄的是乾淨動作：「記錄動作 vs 下一刻實際關節位置」的平均差從 0.0118 增加到 0.0135 rad（手臂確實被擾動），
而記錄動作的平順度（二階差分）僅 0.00049 → 0.00060（若記錄到雜訊，會大數倍）。

---

### 評測失敗截圖
`scripts/rollout_save_frames.py`：課程 `rollout.py` 的複製版（原檔未修改），多了 `--save_frames_dir`，
每集存一張圖（每 2 秒一格 + 結束前最後一格）。煙霧測試：r1-improve2、seed 42、前 5 局，
結果與原本的評測完全相同（3/5，每局成敗與杯子位置一致），確認存圖不影響評測。
第 2 局失敗圖：手臂 4 秒時到達藍杯上方，之後直到 20 秒一直在藍杯附近來回，沒有完成夾取
→ 看起來像「偏掉後救不回來」（DART 想解決的類型），但只有 1 局，需要 50 局全部存圖後統計才能下結論。

---

## 6. 環境與流程問題

| 問題 | 症狀 | 解法 |
|---|---|---|
| `/tmp/isaaclab` 屬於機器上另一位使用者 | Isaac Sim 啟動時 `PermissionError` | 執行前 `export TMPDIR=~/tmp` |
| Python 輸出緩衝 | 導到檔案的 log 沒有 `[Data Usage]` 等輸出 | `python -u` |
| Claude 工作環境重啟 | 背景工作中斷 | 所有長時間工作一律放在 tmux |
| `store.py verify --json` | `Decimal is not JSON serializable` | 不使用；`fill_coverage_gaps.py` 自行讀規格計算 |
| HF token | 組織資料集 404 | 需 fine-grained token 並勾選 `physical-ai-g3` 組織權限 |

---

## 7. 程式版本：原版與 g3 版分開

原本直接改課程/組員共用的狀態機與環境設定；現在拆成兩個版本，**原檔恢復成與上游 `60e3e6e` 完全相同**。

| | 原版（未修改） | g3 版（新增檔案） |
|---|---|---|
| 任務 ID | `HCIS-CupStacking-SingleArm-v0` | `HCIS-CupStacking-SingleArm-g3-v0` |
| 環境設定 | `tasks/cup_stacking/cup_stacking_env_cfg.py` | `tasks/cup_stacking/cup_stacking_g3_env_cfg.py`（繼承原版，只換杯子位置與燈光範圍） |
| 狀態機 | `datagen/state_machine/cup_stacking.py` | `datagen/state_machine/cup_stacking_tuned.py`（§4 的修正） |
| 每集長度 | 約 595 幀 | 約 705 幀 |

g3 版模擬器驗證（16 次，藍杯限制在角落格）：每集 705 幀（確認用的是調整後的狀態機）、
燈光 2568–8414 / 2842–6747 K、粉杯在 ±0.12 m 內、QC 9/10 通過。

其他對共用檔案的改動（都是新增、預設關閉，不影響原本的用法）：
- `scripts/datagen/generate.py`：註冊 g3 任務；`--dart_noise_std` 等 DART 參數（預設 0 = 關閉）。
- `utils/lerobot_recorder.py`：只有在 DART 開啟時才用乾淨動作取代記錄動作。
- `scripts/qc_dataset.py`：新增檢查項目。
- `scripts/rollout.py`：**未修改**；存圖版本是另一個檔案 `scripts/rollout_save_frames.py`。

**r1-improve3 的資料**：主要的 400 次錄製在拆分前啟動，任務 ID 寫的是 `HCIS-CupStacking-SingleArm-v0`，
但當時載入的是 g3 版設定（寬範圍 + 調整後狀態機）；補缺口用 g3 任務 ID。兩者設定相同（每集 705 幀可佐證）。

---

## 8. 結論的可信度（95% Wilson 信賴區間）

| 結果 | 成功率 | 95% CI | 可以下的結論 |
|---|---|---|---|
| r1 評測 0/50 | 0% | 0–7% | |
| r1-improve2 評測 28/50 | 56% | 42–69% | 與 r1 差異顯著：**位置涵蓋有效**（但燈光、集數也同時改變） |
| r1-improve2 涵蓋內 28/36 vs 涵蓋外 0/14 | 78% vs 0% | 62–88% vs 0–22% | 顯著：沒涵蓋的格子完全做不到 |
| r1 只放寬燈光 11/12 | 92% | 65–99% | 燈光影響小（樣本小） |

**50 局的誤差約 ±14 個百分點**：之後的比較若差距小於約 20 點，50 局不夠。做法：
1. 每個模型評測 seed 42 + 一個沒調過參的 seed（例如 7），共 100 局；選模型、調參只看 seed 7。
2. 相同 seed 的局面一樣，可以逐局配對比較（McNemar 檢定），比單看成功率更靈敏。
3. 一次只改一個因素：DART 與非 DART 用同一批設定、同樣集數，只差雜訊。
4. 每個設定只訓練了一次（一個訓練 seed），模型間的差異也包含訓練隨機性，報告時要註明。

---

## 9. 事先約定的規則（在看到 r1-improve3 / DART 結果之前寫下，2026-12-17）

**訓練資料**：只排除評分不通過的集數（QC 的 `success` 問題）。「夾前推動」「粉杯碰動」「不一致」只當參考，不排除
（它們仍是成功的示範，排除會讓資料量與涵蓋率跟著變）。

**訓練設定**：固定 `scripts/act/train_act.sh` 的設定（ACT、chunk 100、batch 32、100k 步、seed 1000），
一輪只改資料。

**評測與選模型**：
- 每個模型評測 seed 42（公開評測）與 seed 7（保留），各 50 局：`scripts/flywheel/eval_model.sh`。
- 選 checkpoint、選推論設定（`--policy_action_horizon`）**只看 seed 7**；seed 42 只用來回報。
- 比較兩個模型用逐局配對（McNemar，`scripts/analysis/eval_summary.py`），p < 0.05 才說「比較好」。

**假設**：
- H1：r1-improve3（補齊角落 + 調整後的狀態機）在 seed 7 贏過 r1-improve2，主要差在藍杯遠側角落格。
- H2：DART 版本（同設定加 0.01 rad 擾動）的失敗中「沒夾起來」與「放歪」比例下降。
- H3：同一個 r1-improve2 模型，推論步數 100 → 50 / 20 時成功率不下降，且「沒夾起來」減少。

## 10. 新增的流程工具

| 工具 | 用途 |
|---|---|
| `scripts/flywheel/record_dataset.sh` | 一輪資料：錄製 → 補缺口 → QC → verify → 資料說明（固定 g3 任務、明確 seed） |
| `scripts/flywheel/eval_model.sh` | 評測一個模型的多個 seed，存圖與失敗分類，登記到 `outputs/eval_runs.tsv` |
| `scripts/analysis/eval_summary.py` | 成功率 + 信賴區間、各格成功率、失敗類型、逐局配對比較 |
| `scripts/datagen/dataset_card.py` | 把錄製來源（commit、任務、狀態機、seed、QC）寫進 `meta/g3_provenance.json` 與 HF 說明頁 |
| `scripts/rollout_save_frames.py` 的 `outcomes.jsonl` | 每局失敗類型：沒夾起來 / 掉落 / 放歪 / 時間到還拿著，以及是否撞到粉杯 |

---

## 11. 下一步

1. r1-improve3：新版狀態機錄 400 次 → 自動補缺口 → QC → verify → 訓練 ACT → 評測，與 r1-improve2 比較。
2. DART 版本：與 r1-improve3 相同設定加 0.01 rad 擾動，訓練後比較評測，看是否更能從偏差中恢復。
3. 若失敗多為「偏掉救不回來」再考慮 DAgger [2]（需先把狀態機改成依狀態判斷階段）。
4. 評測多加一個 seed 當驗證集，避免只對公開評測的 50 局調參（§8）。
5. 不重新訓練、只改推論：同一個 r1-improve2 模型用 `--policy_action_horizon` 50 / 20 評測（目前一次執行 100 步才重新看畫面）。

---

## 參考文獻

1. M. Laskey, J. Lee, R. Fox, A. Dragan, K. Goldberg. *DART: Noise Injection for Robust Imitation Learning.* CoRL 2017. arXiv:1703.09327
2. S. Ross, G. Gordon, J. A. Bagnell. *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning.* AISTATS 2011. arXiv:1011.0686
3. A. Mandlekar et al. *MimicGen: A Data Generation System for Scalable Robot Learning using Human Demonstrations.* CoRL 2023. arXiv:2310.17596
4. S. Belkhale, Y. Cui, D. Sadigh. *Data Quality in Imitation Learning.* NeurIPS 2023. arXiv:2306.02437
5. F. Lin et al. *Data Scaling Laws in Imitation Learning for Robotic Manipulation.* 2024. arXiv:2410.18647
6. C. Agia et al. *CUPID: Curating Data your Robot Loves with Influence Functions.* 2025. arXiv:2506.19121
7. T. Z. Zhao, V. Kumar, S. Levine, C. Finn. *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware*（ACT）. RSS 2023. arXiv:2304.13705
