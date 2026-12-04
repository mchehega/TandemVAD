# 哪些异常没送到大模型面前？

我们把同一批视频切成相同的时间窗，对比了四种做法。AnomalyDINO 看图块和正常画面有多像，AnyAnomaly 按异常类别逐个提问，HeadHunt-VAD 用注意力头的特征打分。项目早期的 R6 先筛选片段，再请大模型复核。

Avenue 上，AnyAnomaly 报出了 9 个 R6 漏掉的事件。把 [events.csv](events.csv) 里的 `dataset` 筛成 `avenue`，再看 `only_any_vs_r6` 为 1 的行，会发现这 9 行的 `r6_sent_for_review` 全是 0。大模型根本没看到这些片段。
