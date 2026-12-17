# U-Mamba+Skip五折结果与消融结论（2026-07-16）

## 1. 实验标识

- 模型：U-Mamba+Skip Calibration
- Trainer：`nnUNetTrainerUMambaEnc_SkipCalibration_150epochs`
- 结果目录：`nnUNetTrainerUMambaEnc_SkipCalibration_150epochs__nnUNetPlans__3d_fullres`
- 数据集：BraTS2020，Dataset705
- 折次：f0-f4，共369例验证病例
- 目的：比较`U-Mamba+Skip`与`U-Mamba`，检验Skip Calibration在无ETSM、无阶段感知解码条件下的独立作用。

## 2. 五折Dice

| 折次 | WT/% | TC/% | ET/% | Mean/% |
| --- | ---: | ---: | ---: | ---: |
| f0 | 91.6061 | 88.8880 | 83.0030 | 87.8324 |
| f1 | 91.2154 | 86.8404 | 76.4103 | 84.8220 |
| f2 | 91.0689 | 86.0697 | 78.2714 | 85.1366 |
| f3 | 90.1467 | 85.6912 | 71.7610 | 82.5330 |
| f4 | 91.3092 | 86.4209 | 74.2261 | 83.9854 |
| 五折均值±标准差 | 91.07±0.55 | 86.78±1.25 | 76.73±4.27 | **84.86±1.94** |

标准差为五个fold级结果的样本标准差（`ddof=1`）。

## 3. 五折HD95

| 折次 | WT/mm | TC/mm | ET/mm | Mean/mm |
| --- | ---: | ---: | ---: | ---: |
| f0 | 6.0285 | 4.4601 | 3.5990 | 4.6959 |
| f1 | 5.0253 | 4.7315 | 4.4393 | 4.7320 |
| f2 | 4.9895 | 5.1736 | 3.7164 | 4.6265 |
| f3 | 5.7510 | 6.3183 | 5.9305 | 6.0000 |
| f4 | 3.2127 | 4.2757 | 2.9837 | 3.4907 |
| 五折均值±标准差 | 5.001±1.097 | 4.992±0.815 | 4.134±1.130 | **4.709±0.889** |

HD95单位为mm，区域均值仅统计有限病例；Mean为每折WT、TC和ET区域均值的算术平均。

## 4. HD95空掩膜统计

| 区域 | finite/例 | NaN/例 | Inf/例 | 总例数 |
| --- | ---: | ---: | ---: | ---: |
| WT | 369 | 0 | 0 | 369 |
| TC | 369 | 0 | 0 | 369 |
| ET | 340 | 4 | 25 | 369 |

NaN表示真实标注和预测均为空，Inf表示仅一侧为空。现有HD95脚本未进一步区分Inf属于“真实标注非空但预测为空”还是“真实标注为空但预测非空”。

## 5. 与U-Mamba比较

| 方法 | Mean Dice/% | Mean HD95/mm |
| --- | ---: | ---: |
| U-Mamba | 85.27±2.13 | 4.606±0.556 |
| U-Mamba+Skip | 84.86±1.94 | 4.709±0.889 |
| 差值（U-Mamba+Skip - U-Mamba） | -0.41个百分点 | +0.103 mm |

逐折比较显示，U-Mamba+Skip的Mean Dice在f0-f3均低于U-Mamba，仅f4提高约0.22个百分点；Mean HD95仅在f1和f4降低，在f0、f2和f3升高，其中f3升高约1.127 mm。因此，性能下降并非仅由单个fold造成。

## 6. 当前消融结论

单独在U-Mamba基线上引入Skip Calibration未改善五折汇总性能，Mean Dice下降约0.41个百分点，Mean HD95增加约0.103 mm。该结果不支持“Skip可作为独立模块稳定提升U-Mamba”的结论，更适合解释为Skip的效果依赖编码端ETSM及阶段感知解码提供的特征语义环境。

结合已完成的`ETSM+Skip`五折结果，联合比较以下三组：

1. `U-Mamba`与`U-Mamba+Skip`；
2. `ETSM`与`ETSM+Skip`；
3. `ETSM+Stage`与`ETSM+Stage+Skip`。

联合结果表明，Skip直接加入U-Mamba时为负向变化，而在ETSM条件下使Mean Dice提高0.51个百分点、Mean HD95降低0.046 mm。因此，论文将其定位为依赖ETSM特征环境的条件协同模块，不表述为稳定独立增益；修订稿表6及正文解释已同步更新。

## 7. 数据来源与归档

- Dice：各fold的`validation/summary.json`。
- HD95：`/hy-tmp/hd95/U-Mamba_Skip/fold_0.json`至`fold_4.json`及对应CSV。
- 完整云端备份：`U-Mamba_Skip_complete_20260716.tar`。
- 机器可读汇总：`U-Mamba_Skip五折结果_20260716.json`。
