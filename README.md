# CLE-Net 续轮优化

本仓库发布 Haar-EGB、有限支撑 SCG、采集条件分流、双轴分类和置信度投影的实现与固定复验配置。早一轮的 `cle_bicubic_bias` 见 [CLE-Net-Optimized](https://github.com/GreasyCode-fufu/CLE-Net-Optimized)。

| 指标 | 上轮最优 | 本轮综合版 | 本轮轻量版 |
| --- | ---: | ---: | ---: |
| Macro-F1 | 97.3370% | **97.6827%** | **97.6827%** |
| Accuracy | 97.3380% | **97.6852%** | **97.6852%** |
| Balanced Accuracy | 97.3270% | **97.6520%** | **97.6520%** |
| Macro-AUROC | 99.7736% | **99.8092%** | 99.7687% |
| Macro-AP | 99.5701% | **99.6355%** | 99.5573% |
| 每图平均模型前向次数 | 9.904 | 11.160 | **3.160** |

种子 42、43、44 的 Macro-F1 分别为 97.5782%、97.7341%、97.7359%。固定 test 划分参与候选筛选，因此表格记录该划分上的探索结果。综合版与轻量版保持相同的分类决策。

- [详细方法说明](METHOD.md)
- [三种子汇总](results/rollup.json)和[逐种子指标](results/selected_by_seed.json)
- [结构训练配对](results/structural_comparisons.csv)和[按患者组的配对分析](results/paired_previous.json)

## 使用授权数据复验

公开版提供模型代码、固定路由参数、拟合读出头、复验脚本、指标汇总与权重 SHA-256。图像、病例清单、逐图预测和训练检查点需从有权使用的数据或权重来源准备。复验需要 CUDA 以及 PyTorch、Torchvision，记录的原环境版本见 [protocol_lock.json](protocol_lock.json)。

把数据目录设为 `CLE_DATA_ROOT`，其 `test` 子目录按 `Benign_lesions`、`Malignant_lesions`、`body_of_stomach_normal` 三类组织。权重目录设为 `CLE_CHECKPOINT_DIR`，每个 `seed42`、`seed43`、`seed44` 子目录放置：

| 文件 | 来源 |
| --- | --- |
| `baseline.pth` | 该种子的 `cle_bicubic_bias` 检查点，包含拟合类别偏置 |
| `scratch.pth` | 该种子的 `cle_full_retrain` 独立训练专家 |
| `imagenet_haar_support.pth` | 该种子从 ImageNet 初始化重新训练的 Haar-EGB 与支撑校正 SCG 专家 |

检查点加载时按 [artifacts.json](artifacts.json) 验证 SHA-256。安装与 CUDA 环境匹配的 PyTorch 和 Torchvision 后，执行：

```bash
python -m pip install -r requirements.txt
export CLE_DATA_ROOT=/path/to/cle_ac_v1
export CLE_CHECKPOINT_DIR=/path/to/cle_checkpoints
bash run.sh full runs/full
bash run.sh compact runs/compact
```

综合版结果位于 `runs/full/final/replay.json`，轻量版结果位于 `runs/compact/route/compact/replay.json`。脚本生成的逐图文件保存在本地 `runs/`。本仓库是固定配置的推理复验包，训练设计与消融记录见方法文档。
