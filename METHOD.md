# CLE-Net 续轮优化方法

CLE-Net 建立在 ConvNeXt-T 上。EGB 调制卷积激活，SCG 用轴向条带补充上下文。本轮分别修改两者，并将联合改进版作为独立专家重新训练。最终系统还包含训练拟合的语义读出头、验证集校准的按图分流，以及保持类别决策的概率投影。

## 1. Haar 相干边缘门控

对特征图逐通道计算重叠的 $2\times2$ Haar 响应，得到水平、垂直和对角细节 $d_x,d_y,d_{xy}$。步长为 1，右侧和底部用复制边界补齐。对 $d_x^2,d_y^2,d_xd_y$ 分别做局部 $3\times3$ 平均，形成 $J_{xx},J_{yy},J_{xy}$。方向相干度为：

```math
c = \operatorname{clip}_{[0,1]}\!
\left(\frac{\sqrt{(J_{xx}-J_{yy})^2+4J_{xy}^2+10^{-10}}}
{J_{xx}+J_{yy}+10^{-5}}\right)
```

将对角能量按 0.4 加入局部总细节能量 $E$，再做相对归一化：

```math
P=\frac{E-\overline E}{E+\overline E+10^{-5}},\qquad
p'=p+0.65\tanh$g$cPp(1-p).
```

$p$ 是原 PFESA 门值，$g$ 是零初始化的可训练通道参数。乘上 $p(1-p)$ 使修正在门值饱和时衰减，并保持原门值范围。参考小波卷积中的频带分解思想，此处使用重叠网格上的局部方向统计。 [Wavelet Convolutions，ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/07137.pdf)

## 2. 有限支撑 SCG

SCG 的 19 点条带在深层小尺寸特征图上经常越过有效边界。对每个位置 $u$ 计算实际覆盖的核权重绝对值之和，并对无偏置卷积响应做校正：

```math
a$u$=\operatorname{clip}_{[1,1.45]}
\left(\frac{\sum_k |w_k|+\epsilon}{\sum_{k:u+k\in\Omega}|w_k|+\epsilon}\right),
\qquad S_{\rm adj}$u$=a$u$(S$u$-b)+b .
```

两个轴向卷积依次使用该校正。校正路径与原路径使用相同条带核，进入最终 (1\times1) 投影前加上去均值差分：

```math
S'=S+0.55\tanh$g_s$\left((S_{\rm adj}-S)-\overline{S_{\rm adj}-S}\right).
```

$g_s$ 为零初始化的逐通道参数。条带方向建模可参照 [Strip Pooling，CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/papers/Hou_Strip_Pooling_Rethinking_Spatial_Pooling_for_Scene_Parsing_CVPR_2020_paper.pdf)。

两项改动的实现位于 [cle_phase_strips.py](models/optimize/cle_phase_strips.py)。从同一 ImageNet ConvNeXt 权重启动的结构对照使用种子 42、43、44、14 个 epoch、批量 24、AdamW 和余弦调度。监督损失采用标签平滑交叉熵，并用部分翻转或转置视图约束分类一致性，由 val 四视图 Macro-F1 及 NLL 选模。原结构与联合改动的单视图测试 Macro-F1 分别为 **95.0140%** 和 **96.1546%**。该对照衡量重新训练后的结构效应。

## 3. 采集条件分流和双轴分类

在原图上构造 128×128 灰度图。物理描述量包括前景对比度、暗像素比例、中心区域梯度方向相干度，以及二阶与一阶差分能量比。每个维度用 val 的中位数和四分位距标准化，并裁剪到 $[-4,4]$。固定复验配置的分流分数为：

```math
s=z_{\rm contrast}-z_{\rm dark}-0.35z_{\rm coherence}+0.20z_{\rm fine}.
```

分流阈值取 val 分数的 70% 分位数。低于阈值的图像采用已有的单视图读出和条件专家路径。达到阈值的图像进入新专家路径，按早期分类边际决定是否追加独立 CLE 专家和 Haar-EGB/SCG 专家。对被追加的专家采用原图、翻转和转置组成的八视图组。阈值和系数固定在公开配置中，模型仅对实际分流到的子集执行相应专家计算。

在新路径中将三分类分成两个条件轴：

```math
n=P(\mathrm{Normal}), \qquad m=P(\mathrm{Malignant}\mid\mathrm{Lesion}),\qquad
(p_B,p_M,p_N)=((1-n)(1-m),(1-n)m,n).
```

专家融合在两个赔率轴上用验证集拟合。融合特征包括专家相对原模型的赔率差、置信差及支持方向的一致程度。独立的双轴语义头由 train 标签拟合，输入为三个深层阶段的空间均值特征。选中的新路径将双轴头概率与稀疏专家概率按 0.65 与 0.35 混合。相关代码见 [采集分流](tools/cle_resume_acquisition_gate.py)、[稀疏专家](tools/cle_resume_sparse_odds.py)和[双轴读出](tools/cle_resume_axis_student.py)。

## 4. 标签固定时校准置信度

设分流选中的类别为 $c$，参考读出产生概率 $q$。以 (log q) 为参考，在对数分数空间做欧氏投影：

```math
z^*=\arg\min_z \|z-\log q\|_2^2
\quad\text{s.t.}\quad z_c-z_j\ge m_0\quad(j\ne c).
```

最后对 $z^*$ 做 softmax。综合版使用八视图的语义参考头，最终领先量 $m_0=0.30$。轻量版复用分流过程已经算过的单视图语义特征。投影保持两版的逐图类别一致，主要影响 AUROC 和 AP。综合版的前向计算量包含该独立语义参考过程。见 [投影实现](tools/cle_followup_projection.py)。

## 5. 实验口径

CLE_ac_v1 的 train、val、test 分别为 2077、427、576 张图像，固定种子 42、43、44。模型与语义读出在 train 学习；模型轮次、赔率系数和分流阈值使用 val；固定 test 参与候选结构和投影配置筛选。测试指标的配对区间按患者组重采样。报告中的训练结构对照与最终多路径推理结果使用各自对应的计算口径。
