# r1 與 r2-balanced 的截圖用評測（只為了失敗類型的圖）

r1 與 r2-balanced 原本的評測在截圖工具之前，沒有畫面。這裡各補跑 10 局（seed 42，模型設定的預設推論步數 100），只用於報告 Figure 16 的失敗類型圖，**不作為成功率結果**。
- r1（`outputs/train/act_r1_b32` 最後 checkpoint）：0/10，沒夾起來 9、掉落 1。
- r2-balanced（組員 HF `act-cup-stacking-r2`，tag r2）：4/10，沒夾起來 5、掉落 1。
