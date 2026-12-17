# NVIDIA Warp 原生 GPU 高性能熔池传热求解器 (Warp Thermal Solver)

## 当前生产材料配置（2026-11-17）

data/production_materials.json 选定用户提供的 8000 K 热物性卡和蒸发卡。
production_materials.load_production_materials() 校验哈希并加载配套材料；
solver_runner.py 未显式指定材料路径时使用这份配置，蒸发仍由 --evaporation 开启。
焓表和 GPU 导热查表覆盖至 8000 K，蒸发分支为 janaf_nasa。
卡内数值原样保留；6000–8000 K 是数值缓冲区。阶段十四已修复非单调尾段造成的
边界求根假越界：保持原蒸发热流公式，按 6000 K 分段，优先低温稳定根，真实越界仍拒绝。
三训练工况几何检查后，生产优化评估器使用 5 μm、1 μs 宏步长、8 子步、float32；CLI 默认网格不随之修改。
131 项最终回归测试通过。当前详情与实际耗时见 pure-final/stage14_geometry_readiness/report.html；
材料接入历史见 pure-final/stage13_production_8000K。
下文为历史版本说明，旧性能数据不代表本次材料配置的测速。

> **版本**：`v1.0.0` (2026-11-07)  
> **计算架构**：NVIDIA Warp 1.19.0 + CUDA (RTX 3090, sm_86)  
> **物理模型**：LPBF TC4 激光三维瞬态非线性导热 + 熔化相变焓法 + Stage 3 分离式结构化热源  
> **代码路径**：`.\Solver_runner\Solver\`

---

## 一、 重构背景与成效总览

原有限元/有限体积主求解器 `phase3_solver.py`（单体约 12,000 行）采用全隐式 Picard/Newton + 线搜索回溯 + 几何多重网格 PCG 框架。经深入性能 Profiling 发现其主要耗时瓶颈在于：
1. **顶表面非线性边界方程逐点根求解**：单案例发生多达 **26,369 次** Python/CuPy 边界根迭代，伴随高频 `_scalar()` 设备-主机（D2H）同步；
2. **PCG 迭代与多重网格同步风暴**：单案例发生 **42,716 次** 主机内存传输与超过 30 万次微小 Kernel 调度，PCIe 往返延迟严重串行化 GPU；
3. **物理步长与隐式算法失配**：在 $10\ \mu\text{m}$ 网格下，实际时间步 $\Delta t = 1.0\ \mu\text{s}$ 本身已落在热扩散稳定显式区间内（$\Delta t_{\text{CFL}} \approx 1.8\ \mu\text{s}$）。

**重构策略**：采用 **NVIDIA Warp 原生 GPU 内核闭环重构**，将热源、相变焓方程、非线性导热、对称面/边界闭合与截面峰值追踪全部下沉为 GPU Warp Kernel，实现**时间推进全过程零 Host 同步**。

### 核心性能与宇称对比（金标准基准：P100_V1700）

| 评测指标 | 原始基准 (`phase3_solver.py`) | Warp 原生重构版 (`warp_solver.py`) | 相对误差 / 性能提升 |
| :--- | :---: | :---: | :---: |
| **求解耗时 (Solve Time)** | **45.51 s** | **0.258 s** | **🚀 提速 176.4 倍 (45s $\to$ 0.26s)** |
| **端到端总时间 (Elapsed)** | **47.5 s** | **0.334 s** | **🚀 提速 142.2 倍** |
| **熔池表面熔宽 ($W$)** | **$74.57\ \mu\text{m}$** | **$75.48\ \mu\text{m}$** | **误差仅 $0.92\ \mu\text{m}$ ($1.23\%$)** |
| **熔池最大熔深 ($D$)** | **$25.83\ \mu\text{m}$** | **$25.92\ \mu\text{m}$** | **误差仅 $0.09\ \mu\text{m}$ ($0.33\%$)** |
| **最高温度 ($T_{\text{max}}$)** | **$4223.11\ \text{K}$** | **$4229.96\ \text{K}$** | **偏差仅 $+6.86\ \text{K}$ ($0.16\%$)** |
| **Double 5% 达标状态** | 基准真值 | **100% 达标** ($W, D$ 均远远优于 5% 容差) | 完美对齐 |

---

## 二、 模块结构说明

本求解器由以下高内聚、轻量化的模块构成：

```
Solver/
├── materials.py         # TC4 材料卡解析，温变 k(T)、cp(T)、焓曲线 H(T) 与 GPU O(1) 反演表
├── evaporation.py       # TC4 蒸发候选卡解析与多组分 Hertz-Knudsen 诊断热汇
├── heat_source.py       # Stage 3 双通道结构化热源（表面高斯、深层指数衰减、顶层一阶矩）
├── warp_solver.py       # 核心求解引擎：Warp 3D 显式/半隐式 RK2 推进，GPU 截面极值跟踪
├── metrics.py           # 截面固相线/液相线几何包络面抽取算法（100% 对齐原求解器）
├── solver_runner.py     # 兼容 phase3_solver.py 命令行参数与 JSON 输出的无缝执行入口
├── thermal_history.py   # 流式写出带时间与网格坐标的 cell-centered HDF5 热历史
└── verify_parity.py     # 宇称精度验证与加速比实测基准脚本
```

---

## 三、 使用方式与无缝替换

### 1. 独立单案例运行（命令行）
接口参数与原 `phase3_solver.py` 保持 100% 兼容：
```bash
python solver_runner.py \
  --stage3-mixed-source \
  --structured-source-config <path/to/source_config.json> \
  --material tc4 \
  --material-card <path/to/tc4_lpbf_thermal_v1.json> \
  --latent \
  --half-y \
  --section-diagnostics \
  --sections-um 505,605,705 \
  --cell 10 --dt-us 1 --scan-um 1000 \
  --power 100 --speed 1700 \
  --outdir <output_dir>
```

### 2. 在批量验证脚本（如 `step3_run_validation_batch.py`）中无缝替换
只需将原有命令模板中的：
```python
# 原调用：
# argv[1] = "./结构化热源-终/final/Step3/phase3_solver.py"
# 替换为：
argv[1] = r".\Solver_runner\Solver\solver_runner.py"
```
由于输出了相同格式的 `*.json` 结果并包含完整的 `face_resolved_solidus_envelope`，批量提取脚本无需改动任何解析代码，即可享受 **170+ 倍的加速**。
原先 14 例验证集需要跑 **15 分钟**，现在 **不到 5 秒钟** 即可全量完成！

### 3. 一键执行宇称自检
随时运行以下命令复核基准对齐情况：
```bash
python verify_parity.py
```

### 4. 卡片蒸发诊断与 FEA 热历史
在原单案例命令中增加以下选项，直接读取 TC4 蒸发卡中的 Ti/Al/V 蒸气压与汽化焓表：
```bash
--evaporation \
--evaporation-card <path/to/tc4_evaporation_candidate_v1.json> \
--evaporation-branch janaf_nasa \
--cool-us 500 \
--export-thermal-history \
--history-stride 1
```
`janaf_nasa` 使用材料卡的 1900–4500 K 高温诊断扩展；卡片指定的 `gamma=1`、`alpha_e=alpha_c=1`、零金属蒸气分压及忽略 Ar 传质会随结果写入 JSON/HDF5 元数据，并标记为未校准自由蒸发诊断。若顶面闭合超出所选卡片温度范围，求解会报错，不会裁剪温度或静默外推。

HDF5 中 `temperature_K` 的轴顺序是 `(time,x,y,z)`，字段位于 cell center，包含时间戳、坐标数组、网格范围/间距、材料/蒸发模式元数据和半 y 对称说明。扫描后冷却由 `--cool-us` 控制。

能量收支诊断默认关闭，以保持原有快速求解路径。验收时增加 `--energy-diagnostics` 才会累计 RK2 两阶段能量账，并额外写出 *_energy_balance.json；该诊断会显著增加耗时。

#### Warp FEM 逐帧导入
安装与求解器相同版本的 `warp-lang==1.19.0` 后，可按帧流式载入 Warp FEM 的 DG0 温度场：
```python
from warp_fem_adapter import WarpFEMThermalHistory

with WarpFEMThermalHistory("case_thermal_history.h5") as history:
    geometry, temperature_space, temperature = history.make_dg0_field(
        frame_index=0, device="cuda:0"
    )
    # 在每个热力耦合时间步更新同一个 FEM 温度场
    for frame_index in range(1, history.frame_count):
        history.assign_frame(temperature, frame_index)
```

适配器从 HDF5 坐标重建同范围的 `fem.Grid3D`，并把每个 FVM 单元中心值写入对应的 DG0 单元自由度；不做节点平滑。网格坐标使用米，y 方向使用求解器的半域 `y >= 0`，因此结构模型需使用同一范围、轴向和网格分辨率。若后续结构场需要连续 P1 节点温度或不同网格，需要另行定义并验证空间重构/投影规则，不能把 DG0 值直接当成节点值。
