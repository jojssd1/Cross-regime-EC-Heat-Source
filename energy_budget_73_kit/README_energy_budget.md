# 73 道次全对称域能量收支批量运行工具包

本工具包用于直接调用你现有 GPU-FVM 求解器（`warp_solver.py`）中**已内置的 `float64` 能量诊断通道**（`energy_diagnostics=True`），在完全不改动物理模型和数值离散（`dx = 5 μm`, `dt = 1 μs`, `substeps = 8`, 8000 K 焓表）的前提下，一键导出全部 73 条道次（`Train-47` + `Val-12` 标定参数 + `Holdout-14` 锁定 M3 预测参数）的完整能量收支表与离散守恒残差。

## 文件清单

- `run_energy_budget_73.py`：批量运行脚本（沿用 `run_ablation.py` 的 `WarpEvaluatorFinal` 接口）
- `energy_budget_73_input.csv`：全部 73 条道次的输入参数表（已核验无缺失值）

## 使用方法

将解压后的文件夹 `energy_budget_73_kit/` 放到你的项目根目录 `ROOT` 下（与 `evap_ablation_5tracks/`、`pure-final/`、`data-pure/` 同级），然后运行：

```bash
# 1. 先跑 3 条代表道次做 5 秒钟快速自检（P50_V1700, P150_V2000, P300_V2300）
python energy_budget_73_kit/run_energy_budget_73.py --subset pilot3

# 2. 自检通过后，跑完全部 73 条道次（GPU 约 2 分钟）
python energy_budget_73_kit/run_energy_budget_73.py --subset all
```

如果把文件夹放在其他目录，可通过 `--root` 显式指定项目根目录：

```bash
python run_energy_budget_73.py --root /你的项目根目录 --subset all
```

## 输出文件（生成在 `results/` 子目录）

1. `energy_budget_all_results.csv`：可直接用于画图与统计的扁平数据表，所有能量项均已自动乘以对称域倍数（`×2.0`）换算为**全对称域焦耳值（J）**，核心字段包括：
   - 能量收支项：`E_inc_J`、`E_surf_J`、`E_vol_J`、`E_abs_J`、`E_evap_J`、`E_conv_top_J`、`E_boundary_other_J`、`delta_U_J`
   - 守恒校验项：`energy_residual_J`、`energy_residual_rel`、`eta_source`（应与 `eta` 高度一致）
   - 物理比例项：`f_evap_abs = E_evap / E_abs`、`f_evap_inc = E_evap / E_inc`、`eta_net_in = (E_abs - E_evap - E_conv_top) / E_inc`、`eta_eff_c045 = eta * (1 - 0.45 * chi)`、`eta_eff_minus_net_in`
   - 温度峰值：`T_surf_max_K`、`T_cell_max_K`、`inversion_K`
2. `energy_budget_all_raw.jsonl`：每条道次完整的原始 `energy_diagnostics` 字典留档。
3. `energy_budget_all_summary.json`：自动汇总的最大守恒残差、传导/过渡区蒸发损失中位数，以及 $\eta_{\mathrm{eff}}$ 与 $\eta_{\mathrm{net,in}}$ 的 Pearson 相关系数、MAE 和平均偏差。

跑完后把 `energy_budget_all_results.csv` 和 `energy_budget_all_summary.json` 发回来，我就可以立刻帮你分析结果并决定第 2 步（等高线扫描 + 局部雅可比）的具体参数边界与画图方案。
