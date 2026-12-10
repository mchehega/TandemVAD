# 三篇基线的本地评测协议

[主结果](README.md) · [逐帧评测](../../three_eval.py) · [配对重采样](../../paired_auc.py)

## 输入与评价

Ped2 为 12 段视频、2,010 帧，Avenue 为 21 段视频、15,324 帧。沿用项目的区间标注和完整原帧序列。每秒抽取两帧，每四个采样点构成一个窗口，末尾不足四点并入前窗。每窗取四张等间隔画面给视觉语言模型。视觉前端处理全部采样点，包括合并的尾部。窗口互不跨视频。

主表按原始视频帧拼接计算 ROC AUC 和 AP，未按片段单独归一化。视觉分数延续到下个采样点，大模型分数回填整个窗口。主表没有跨窗的未来帧平滑。窗口结束后才可得到完整判断，帧级回填仅用于排序。summary.csv 的 window_mean_auc 把每个方法都压成每窗一个分数再回填，保留原始帧长权重。

报警按窗口计算。报警与真实区间重叠即命中，及时命中还要求窗口结束不晚于真实事件结束。时延未计推理耗时。误报率是被报警覆盖的正常帧数除以全部正常帧数。下述报警门槛来源不同，事件数须结合误报率一起看。主指标 AUC 和 AP 不使用这些门槛。

## 视觉记忆库

[AnomalyDINO，WACV 2025](https://openaccess.thecvf.com/content/WACV2025/papers/Damm_AnomalyDINO_Boosting_Patch-Based_Few-Shot_Anomaly_Detection_with_DINOv2_WACV_2025_paper.pdf) 原任务是图像异常检测。本次按采样帧迁移，使用 DINOv2-small 的 336×224 末层特征和 Train001、Train002 各 24 张正常帧。保留全景，关闭旋转和物体掩膜。每个图块在全库中查找最近邻，按[作者取整方式](https://github.com/dammsi/AnomalyDINO/blob/main/src/post_eval.py)取 384 个余弦距离中最高的 3 个求均值。没有大模型复核。报警采用项目的纯视觉规则，窗口过半采样点高于 Train003–010 正常分数第 99 百分位。复算直接读取所有图块距离，逐帧核对历史前端分数。

## 关键词与三个视图

[AnyAnomaly，WACV 2026](https://openaccess.thecvf.com/content/WACV2026/papers/Ahn_AnyAnomaly_Zero-Shot_Customizable_Video_Anomaly_Detection_with_LVLM_WACV_2026_paper.pdf) 参考[作者的 Qwen 多关键词实现](https://github.com/SkiddieAhn/Paper-AnyAnomaly)。在每个窗口单独运行 OpenAI CLIP ViT-B/32。每词按余弦相似度选主帧，生成空间注意力和时间拼图。240×240 输入使用 48、80、240 三种边长的不重叠图块。空间图用 21 个文本模板和类别 softmax，时间图固定跨帧相似度最高的图块位置和尺度。4 张候选图替代原代码默认的 24 张，每组只有一张时，四格时间图保留全部四张。

- Avenue 取作者配置的 too_close、bicycle、throwing、running、dancing。Ped2 参照项目场景说明取 bicycle、skateboard、skates、cart、motor vehicle。
- 本地 Qwen3-VL-8B-Instruct 分别判断每个词在三个视图中的可见程度，限制贪心输出为 0.0 到 1.0 的一位小数，省略理由。每个视图先对 5 个词取最大值，再按主帧 0.6、注意力 0.3、时间拼图 0.1 加权，保留同分。没有在测试标注上搜索权重或平滑参数。
- 每窗 15 个独立图文输入，共 6,030 次，批量执行。报警门槛为本地约定的 0.5。另报按片段在原帧上做 σ=15 的双向高斯平滑。原论文表 5 的 Avenue 87.3% 属于其自有协议，不能拿本地适配的排序直接判断论文胜负。

[视图生成](../../three_views.py) · [提示与解码](../../three_any.py) · [Ped2 逐词输出](ped2/any/) · [Avenue 逐词输出](avenue/any/)

## 注意力头与监督来源

[HeadHunt-VAD，AAAI 2026](https://ojs.aaai.org/index.php/AAAI/article/download/39066/43028) 参考[作者实现](https://github.com/CebCai/HeadHunt-VAD)。用冻结的 Qwen3-VL-8B-Instruct，每窗输入四张独立图片，替代默认的 InternVL3 和 48 帧取 16 张。截取最后一个输入 token 在每层输出投影前的特征，得到 36 层 × 32 头 × 128 维。对作者粗、细两种提示分别计算 Fisher 分离度、对称 KL、RBF MMD 和几何归一化互信息。每种指标跨头做最小最大归一化，取四项均值。按两种提示均值减 0.5 倍标准差选 5 头。粗提示的 640 维特征用于逻辑回归和推理，liblinear、C=1、种子 42。报警要求分数大于 0.65。另报作者 σ=1.5 窗的双向高斯平滑，边界按其代码补零。

原训练集只含正常片段。主表分别独立拟合两个跨场景模型，来源为另一数据集有标注的测试片段。Avenue 的 190 个正常窗和 113 个异常窗用于预测 Ped2，Ped2 的 15 个正常窗和 84 个异常窗用于预测 Avenue。窗口含至少一帧异常就记为阳性。目标标签不参与该方向的选头或拟合。另做同场景奇偶视频两折诊断，每折都重新选头和拟合，验证视频整段留出。合并两折会比较两套分类器的输出，其数值可能与两折均值不同。该诊断用到了目标场景部分测试标签。

主表每个目标窗只计粗提示一次前向。两套数据的双提示特征实际共提取 804 次，粗提示缓存既供目标推理也供相反方向的离线校准使用。校准开销单列于 [calibration.csv](calibration.csv)，不与测试查询数累加。

[特征提取](../../three_infer.py) · [选头与拟合](../../three_heads.py) · [Ped2 选头](ped2/heads.json) · [Avenue 选头](avenue/heads.json)

## 快慢系统与复算

R4 逐位置相乘全局近邻距离、同位置近邻距离和帧间距离，取最高 30 个图块求均值。R6 沿用原冻结库触发器和四窗冷却，只将 R4 用于连续排序。已送审窗给分数增加 (2p−1)σ，其中 p 是带历史参考的 Qwen 对 Yes 和 No 归一化后的 Yes 分数，σ 来自 Train003–010 的正常分数。报警只认已送审且 p ≥ 0.5。R6 在看过两套测试流后组合，未针对这三次比较重新调整。配对区间按整段视频有放回重采样 2,000 次，固定原检测决策和分类器，不含选型、调参与重新拟合的不确定性。

从项目根目录进入 `fast_slow_vad/`。轻量复算使用 Python 3.10+、NumPy、SciPy、scikit-learn、Pillow 与 Matplotlib。完整推理需要项目原有 RGB 采样缓存、Qwen、CLIP 和已存的 R6 记录。复算包保留逐词分数、选头指标、已选特征、距离和历史 logits，不含视频、完整模型或所有头的原始张量。

```bash
PYTHON=python3 bash run_three.sh metrics
# 以下命令用于拥有原始缓存的项目工作区
bash run_three.sh fit
CUDA_VISIBLE_DEVICES=0 bash run_three.sh full
```

metrics 直接检查原始输出、重新选头和拟合已选特征、核对 R6 与视觉分数、重算表格和区间。fit 从本地所有头的特征重新计算四种指标。full 按配置签名复用已有缓存，缺失时才启动对应 GPU 推理。CLIP 缺失时可单独运行 [fetch_clip.py](../../fetch_clip.py) 获取并检查权重 SHA-256。
