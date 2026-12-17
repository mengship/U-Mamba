# 表 5a　BraTS2020 视图与参数共享消融

本补丁在现有 U-Mamba 项目中增加两个训练器、共用配置和一个启动脚本。它沿用完整模型的 150 轮训练日程、优化器、深监督、编码端 8×8 窗口、解码端 D0 和 D1 的全局扫描与跳跃标定。原完整模型保持不变。

| 参数 | 模型 | 设置 | 七个 ETSM 层合计的 SS2D 参数量 |
|---|---|---|---:|
| `single` | 单视图 | 沿深度轴平均投影，单分支扫描，沿深度轴广播，移除跨视图反馈和门控融合 | 3,085,056 |
| `independent` | 三视图独立参数 | 同层三个方向各用一套 SS2D 权重，保留跨视图反馈和门控融合 | 9,255,168 |
| 原有对照 | 三视图共享参数 | 同层三个方向共用一套 SS2D 权重 | 3,085,056 |

单视图配置使用 `share_weights=True` 调用现有实现中的单模块分支，只有轴向投影参与计算。该比较同时改变视图数量和依赖多视图的融合操作。独立参数与共享参数之间只改变扫描权重共享方式。

## 1　云 GPU 试跑

使用原来的 U-Mamba 完整项目和训练环境。在包含 `umamba/` 的项目根目录下，上传本补丁后执行以下命令。压缩包只有两个新训练器、共用配置、启动脚本和本说明。若安装过上一版，`unzip -o` 会更新这五个文件。请先保留你对这些文件的自定义修改。

```bash
unzip -o U-Mamba_table5a_150epochs_v2.zip
python umamba/scripts/run_view_ablations.py --smoke --folds 1
```

试跑先预检数据和模型，再用第 1 折的实际数据，分别对两个模型做一次成功的参数更新和一个验证批次。试跑用单进程加载数据，批大小为 2，每个样本是 4×128×128×128。日志保存在隔离的临时目录，结束后清理。试跑不改正式权重，不生成论文指标。

确认最后出现 `All smoke tests passed`，并检查两个 `GPU smoke OK` 行中的显存峰值。试跑只涵盖训练和验证数据块，整例滑窗验证、并行加载、HD95 和正式检查点仍需通过正式一折验证。只做环境检查可改用 `--check`。不带参数只预览训练计划。

### 环境和数据

- 预处理目录默认为 `data/nnUNet_preprocessed/Dataset705_BraTS2020`，结果目录默认为 `data/nnUNet_results/Dataset705_BraTS2020`。若设置了 `nnUNet_preprocessed`、`nnUNet_results` 环境变量，它们应分别指向上述数据集目录的上一级。先核对启动时打印的路径。
- 预处理目录中应有 `splits_final.json`、`nnUNetPlans.json`、`dataset.json`、`dataset_fingerprint.json`、`gt_segmentations/` 及 3d_fullres 计划指向的病例文件。预检核对 369 例的原始分折、训练与验证集合、模态及区域顺序、NPZ 文件目录、已有 NPY 缓存的形状和长度。预检不逐个解压所有图像。
- 项目中若有 `umamba/splits_final.json`，也会与预处理目录中的名单核对。缺少项目副本时，脚本会用内置摘要核对预处理目录中的原始分折。出现不一致先核对数据来源，请勿重新随机划分或直接重排标签。
- 需保留原项目的 `umamba/0607/compute_brats_hd95.py`、完整模型、训练器、VMamba 代码以及兼容的 CUDA、PyTorch、Triton、Mamba、nibabel、SciPy 等依赖。压缩包没有数据、权重或完整训练环境。若 SS2D 导入失败，脚本会中止，避免误用占位网络。

## 2　正式训练

先运行 f1，确认两个模型都能正常训练、验证、导出预测并计算 HD95。

```bash
python umamba/scripts/run_view_ablations.py --run --folds 1
```

完成 f1 后，以下命令会跳过已有验证汇总的折，继续其余折。两种配置共 10 个任务，串行执行。

```bash
python umamba/scripts/run_view_ablations.py --run
```

- 只跑一种配置可加 `--models single` 或 `--models independent`。请勿让多个任务同时写入同一训练器的同一折。
- 沿用项目训练结束时的默认验证流程，使用最终检查点。正式比较前核对原完整模型是否也使用最终检查点。
- 已有 `validation/summary.json` 的折跳过训练。只有最终检查点、没有验证汇总时执行验证。未训练结束时优先从 `checkpoint_latest.pth` 续训，缺少它时从 `checkpoint_best.pth` 恢复到该次保存的轮次。仅有其他文件时先核查，避免覆盖已有日志。
- 预检通过但正式训练发生数据加载进程内存不足时，可减少 `nnUNet_n_proc_DA`，例如设为 2。若发生 CUDA 显存不足，请先检查其他 GPU 进程和显存容量。应保持与原实验相同的批大小和输入块尺寸。

## 3　汇总表 5a

训练脚本在每折生成 `validation/summary.json`、预测文件和折目录下的 `hd95.csv`。已有结果可以单独读取。

```bash
python umamba/scripts/run_view_ablations.py --collect
```

只读取 f1 时加 `--folds 1`。脚本按 WT、TC、ET 顺序输出 Dice 百分数和 HD95 毫米值，检查病例名单和逐例 Dice 与汇总值的一致性。每折对三区域取算术平均，HD95 只纳入各区域的有限值。五折齐全才输出等权均值和折间样本标准差。若重新生成预测，请保留旧结果的独立备份，避免沿用不同批次的 HD95。单折结果不能标为五折结果。
