# 分层局部雅可比与参数可辨识性运行报告

- 抽样：20 道开发集工况（Train-47 + Val-12），D/W 范围 0.2702–0.9144。计算仅使用开发集。
- 试算：234 条记录，唯一记录 234；ON 20/20 组完整。
- OFF 对照：3 道 × 两种展开点。有效组 4/6；另 2 组基准触及 8000 K/材料表限制，未计算 Jacobian。
- 结果状态：217 complete、13 temperature_limit、4 solver failures。
- 求解器累计耗时 2895.3 s；全量批次墙钟 2580.6 s，另有先行 pilot 323.1 s。

## Evap ON 按熔化模式分组
- conduction，c_local_2D：n=8，中位数 0.2519，IQR 0.4367（Q1=0.0258, Q3=0.4625）。
- conduction，c_local_4D：n=8，中位数 0.3439，IQR 0.8966（Q1=-0.1617, Q3=0.7349）。

- transition，c_local_2D：n=12，中位数 0.7574，IQR 0.1044（Q1=0.6841, Q3=0.7885）。
- transition，c_local_4D：n=12，中位数 0.7898，IQR 0.0552（Q1=0.7552, Q3=0.8104）。

## 限制

OFF 组出现焓表溢出或峰温达到/超过 8000 K。此类场未进入雅可比和 SVD；OFF 中位数仅基于两个有效工况，不能代表稳健的模式级比较。局部系数是当前标定点和指定有限差分步长下的数值敏感度，不是全局物理常数。

详见 `local_jacobian_summary.csv`、`local_jacobian_raw_trials.jsonl`、`matrices.json`、`group_stats.csv` 与 `metadata.json`。