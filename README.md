# TandemVAD 视频异常检测

《计算机视觉》课程设计 · 廖杨旭（2026310768）、隋晓航（2026310734）

一段监控里，大多数时候只有行人走过，偶尔会有人踩着滑板穿过步道。如果只能请大模型看几个片段，该选哪几秒？

可以先用浏览器打开 [离线演示](demo/index.html)。第一段视频里，系统跳过了开头的行人，把这次机会留到了滑板出现的时候。

选片段的代码在 [fast_slow_vad](fast_slow_vad/)。DINOv2 每秒看两帧，把画面分成小块，跟同一机位的正常画面比较。某个位置出现少见的东西，而且连续几帧都有变化，这段视频就值得多看一眼。调度器优先选中信号强的片段。信号弱时，就先省下这次调用，等后面出现更明显的运动。

同时，[运动分支](tandem/motion.py) 逐帧跟踪画面里的点。它把当前轨迹和正常视频里的轨迹做比较，连续两帧超过阈值就直接报警。一个片段结束时，如果运动分支已经在报警，就可以省掉这次复核。其余选中的片段交给 Qwen3-VL-8B，它会对照同一机位的正常画面做判断。统计报警时间时，要等模型真的返回答案。

## 先看报警效果

仓库里带了 Ped2 和 Avenue 的运动分数、模型回答和推理耗时。用 Python 3.10 至 3.12 在项目根目录运行，普通电脑就能回放。

```bash
python -m pip install -r requirements-metrics.txt
python tandem/evaluate.py
```

先看 Ped2 的 `combined` 和 `skip` 两行。运动分支报警时跳过复核，大模型调用次数从 22 次降到 8 次。再对照 `recall` 和 `delay`，看看帧召回率和首次报警延迟的中位数变了多少。

想看选窗的影响，可以对照 [三种方法与原版的结果](fast_slow_vad/results/three/README.md) 和 [调整选窗后的结果](fast_slow_vad/results/r7/README.md)。运行 `python reproduce.py` 可以核对论文表 1 到表 4。三段视频的报警时间线（图 2）保存在 `build/fig2_cases.pdf`，补充的预算曲线在 `build/budget_curve.pdf`。[图 1](analysis/fig1/fig1.html) 可以直接用浏览器打开。

## 从视频跑一遍

准备好 [Ped2](http://www.svcl.ucsd.edu/projects/anomaly/dataset.htm) 和 [Avenue](https://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/dataset.html) 的逐帧图片。下面假设两套数据分别放在 `data/ped2` 和 `data/avenue`，每套都有 `training/frames/01/000.jpg` 和 `testing/frames/01/000.jpg` 这样的路径，帧号从零开始。

把 DINOv2-Small 和 Qwen3-VL-8B-Instruct 的权重分别放进 `fast_slow_vad/models/dinov2-small` 和 `fast_slow_vad/models/qwen3-vl-8b`。大模型推理用的是 CUDA 11.8 版的 PyTorch。

```bash
python -m pip install -r requirements.txt
python tandem/prepare.py ped2 data/ped2
python tandem/prepare.py avenue data/avenue
python tandem/infer.py route ped2 avenue
python tandem/infer.py judge ped2 avenue
python tandem/evaluate.py outputs
```

为了比较两种策略，`judge` 也会补跑被跳过的片段。`skip` 只统计实际保留的调用。

选窗主要看两处参数。[fast.py](fast_slow_vad/fast.py) 里，采样分数连续 `consecutive` 帧超过 `threshold` 才能触发候选。默认要连续两帧。[r7_route.py](fast_slow_vad/r7_route.py) 里，`RESERVE.weak` 控制哪些候选可以推迟，`RESERVE.strong` 越高，后面就需要越明显的运动才能用掉省下的次数。
