# 错误预测案例清单（由 `scripts/evaluate.py` 生成）

| # | ECG ID | 类型 | 真实标签 | 预测标签 | 漏诊 (FN) | 误报 (FP) | 图 |
|---:|---:|---|---|---|---|---|---|
| 1 | 1186 | NORM 被误判为多类病理（假阳性，报告与标签不一致） | NORM | MI,STTC,HYP | NORM | MI,STTC,HYP | [ecg_01186.png](ecg_01186.png) |
| 2 | 10766 | 多标签 STTC+CD+HYP 全部漏诊，误判为 NORM | STTC,CD,HYP | NORM | STTC,CD,HYP | NORM | [ecg_10766.png](ecg_10766.png) |
| 3 | 8872 | 无诊断代码记录（全 0 标签）被预测为 MI/STTC/HYP | - | MI,STTC,HYP | - | MI,STTC,HYP | [ecg_08872.png](ecg_08872.png) |
| 4 | 1447 | ASMI likelihood=15 的 MI+HYP 被预测为 NORM | MI,HYP | NORM | MI,HYP | NORM | [ecg_01447.png](ecg_01447.png) |
| 5 | 10563 | STTC+CD+HYP 漏诊 STTC/HYP，误增 MI | STTC,CD,HYP | MI,CD | STTC,HYP | MI | [ecg_10563.png](ecg_10563.png) |
| 6 | 4979 | NORM+NST_（likelihood=0）被预测为 MI+CD | NORM,STTC | MI,CD | NORM,STTC | MI,CD | [ecg_04979.png](ecg_04979.png) |
| 7 | 3486 | NORM+CD+HYP 部分命中 CD，漏诊 NORM/HYP 并误增 MI | NORM,CD,HYP | MI,CD | NORM,HYP | MI | [ecg_03486.png](ecg_03486.png) |
| 8 | 4656 | MI+STTC+HYP 漏诊 MI，误增 CD | MI,STTC,HYP | STTC,CD,HYP | MI | CD | [ecg_04656.png](ecg_04656.png) |

> 说明：年龄 300 为 PTB-XL 原始数据中的缺失/无效记录，展示为缺失。
