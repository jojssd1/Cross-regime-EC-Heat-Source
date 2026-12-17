# TC4 温变热物性文献依据与生产卡液态导热设置

**用途：** 论文 Methods / Supplementary Methods 的材料属性说明。  
**核对日期：** 2026-11-25  
**材料：** Ti-6Al-4V（TC4 / Ti64）  
**核对范围：** 项目当前生产热物性卡、Warp FVM 读卡实现，以及可核对的固态、液态热物性文献。

## 先看结论

本项目当前启用的 TC4 热卡采用温度相关的比热容和热导率表，并将 `k_xy`、`k_z` 按
\[
k_{\mathrm{iso}}(T)=\frac{2k_{xy}(T)+k_z(T)}{3}
\]
折算为各向同性标量。液相区没有额外乘上的“液态导热增强系数”；导热能力只由这条材料卡曲线决定。当前卡在液相线附近给出约 **28.62 W·m⁻¹·K⁻¹**；这一数值和斜率几乎复现 Boivineau 等的 Wiedemann–Franz 估算关系（1928 K 附近约 28.6，斜率约 0.0183 W·m⁻¹·K⁻²），而不是 Watanabe 等的直接液态导热测量。

这项设置需要与较新的直接液态测量区分：Watanabe 等（2025）在抑制熔体对流的条件下测得，液态 TC4 的热导率在 1928 K 附近约为 **37.0 W·m⁻¹·K⁻¹**，拟合范围为 1841–2015 K。按双方液相线附近的数值比较，当前卡约低 **22.6%**。同一文献在 1928 K 给出的液相比热约 **1073 J·kg⁻¹·K⁻¹**，当前卡在液相线采用的液相比热平台则为 **830 J·kg⁻¹·K⁻¹**；后者与 Mills 推荐的 0.83 J·g⁻¹·K⁻¹ 相同。Mohr 等的微重力实验报告约 930 ± 20 J·kg⁻¹·K⁻¹，显示液相比热本身也存在方法和数据差异。生产卡热导率与 Boivineau 等早期通过 Wiedemann–Franz 关系估算的曲线数值高度一致；二者均低于 Watanabe 等的直接测量。因此，论文可以如实报告“仿真使用的生产卡”，但不应声称当前液态曲线已与最新直接液态测量一致或已由其验证。

## 可直接改写进论文的英文 Methods 段落

> Temperature-dependent thermophysical properties of Ti-6Al-4V were represented using the production material card employed by the Warp finite-volume solver. The tabulated specific heat capacity and thermal conductivity were evaluated by piecewise-linear interpolation. Published solid-state and liquid-state property studies provide comparison data [1–4], but the production card is reported here as the adopted model input rather than as a curve validated point-by-point against all of these datasets. The solver used an isotropic conductivity, calculated from the card values as \(k_{\mathrm{iso}}=(2k_{xy}+k_z)/3\). The reference density for volumetric energy storage was fixed at 4405 kg m\(^{-3}\), and the enthalpy included a fusion latent heat of 286 kJ kg\(^{-1}\) [6] distributed between the solidus (1878.15 K) and liquidus (1928.15 K) using a smooth liquid-fraction function. In the active card, the liquid heat capacity was held at 830 J kg\(^{-1}\) K\(^{-1}\), numerically equal to the recommended value of Mills [7], and the liquid conductivity was 28.62 W m\(^{-1}\) K\(^{-1}\) at the liquidus. This conductivity is close to the earlier Wiedemann–Franz estimate of Boivineau et al. [2], whereas the direct measurement by Watanabe et al. [4] gives approximately 37.0 W m\(^{-1}\) K\(^{-1}\) near 1928 K. We therefore treat the active liquid conductivity as the production model assumption and explicitly report its difference from the newer measurement. Above 2223.15 K, the active conductivity table continues approximately linearly to 6000 K; values beyond the 2700 K upper limit of the cited Boivineau estimate are engineering extrapolations. From 6000 to 8000 K, conductivity is held constant as a numerical guard band, not as an experimentally validated material relation.

若正文方法篇幅较紧，可将最后两句放到 Supplementary Methods，并在补充材料中列出完整温度节点、物性值及卡片来源。

## 可直接使用的中文方法表述

本研究采用 Warp 有限体积求解器配套的 Ti-6Al-4V 生产热物性卡描述温度相关材料属性。比热容及导热率通过分段线性插值获得；求解器将材料卡中的面内与垂向导热率按 \(k_{\mathrm{iso}}=(2k_{xy}+k_z)/3\) 折算为各向同性标量。体积能量储存采用固定参考密度 4405 kg·m⁻³；熔化潜热取 286 kJ·kg⁻¹，并通过固相线 1878.15 K 至液相线 1928.15 K 之间的平滑液相分数函数并入焓；该潜热值与 90Ti-6Al-4V 合金的脉冲加热实测值相对应 [6]。生产卡在液相区采用 830 J·kg⁻¹·K⁻¹ 的比热平台；液相线处的热导率约为 28.62 W·m⁻¹·K⁻¹。Watanabe 等在 10 T 静磁场抑制对流后直接测得的液态导热拟合在 1928 K 约为 37.0 W·m⁻¹·K⁻¹ [4]，比当前卡高约 22.6%；因此本文报告的是实际采用的生产卡输入，不将其表述为已由该直接测量验证。卡片在 2700–6000 K 的线性延伸及 6000–8000 K 的数值保护段均不代表已验证的高温实测物性。

## 当前生产卡和求解器实际设置

生产清单 [production_materials.json](../Solver_runner/Solver/data/production_materials.json) 指向 [tc4_lpbf_thermal_extrapolated_8000K.json](../Solver_runner/Solver/data/tc4_lpbf_thermal_extrapolated_8000K.json)。生产读卡器及插值实现在 [production_materials.py](../Solver_runner/Solver/production_materials.py) 与 [materials.py](../Solver_runner/Solver/materials.py)。生产卡的 SHA-256 为：

```text
A5CECC0B322FAC10E57021E8B32BFDA50AC6BD190BCE7E7CFDDA58445AD14969
```

| 项目 | 生产卡/求解器采用值 | 论文口径 |
|---|---:|---|
| 固相线 | 1878.15 K | 卡片输入值 |
| 液相线 | 1928.15 K | 卡片输入值 |
| 固定参考密度 | 4405 kg·m⁻³ | 用于体积焓；不是随温度更新的密度 |
| 熔化潜热 | 286 kJ·kg⁻¹ | 在固相线—液相线区间由平滑液相分数加入 |
| 液相比热 | 830 J·kg⁻¹·K⁻¹ | 当前卡采用平台值；与 Watanabe et al. 2025 的液相线附近直接测量拟合不同 |
| 热导率形式 | \((2k_{xy}+k_z)/3\) | 固相各向异性输入被近似为各向同性标量；液相两方向表值相同 |
| 液相导热增强乘数 | 无 | 不存在额外的液态增强系数或独立对流增强项 |
| 焓表温度范围 | 250–8000 K | 6000–8000 K 为数值 guard band，不应作为实测有效范围 |

材料的显热体积焓按固定参考密度计算，并叠加熔化潜热：
\[
H(T)=\rho_{\mathrm{ref}}\int_{T_{\mathrm{sub}}}^{T}c_p(\theta)\,d\theta
+\rho_{\mathrm{ref}}L_f\left[f_L(T)-f_L(T_{\mathrm{sub}})\right],
\]
其中 \(T_{\mathrm{sub}}=300\,\mathrm K\)，\(L_f=286\,\mathrm{kJ\,kg^{-1}}\)，且
\[
f_L(T)=s^2(3-2s),\qquad
s=\operatorname{clip}\!\left(\frac{T-T_s}{T_l-T_s},0,1\right).
\]
卡片虽保存密度表，但此生产热求解路径使用固定 \(\rho_{\mathrm{ref}}\)，没有启用变密度能量存储。卡片记录的 \(\alpha\!\leftrightarrow\!\beta\) 转变焓不叠加到本次熔化潜热中；汽化焓与蒸发边界由单独的蒸发卡处理。

### 生产卡的热导率关键节点

| 温度 (K) | 当前卡 \(k_{xy}\) | 当前卡 \(k_z\) | 当前卡 \(k_{\mathrm{iso}}\) (W·m⁻¹·K⁻¹) | 说明 |
|---:|---:|---:|---:|---|
| 1878.15 | 插值 | 插值 | 23.241 | 固相线处 |
| 1923.15 | 28.53 | 28.53 | 28.53 | 卡片表格节点，液相线以下 5 K |
| 1928.15 | 插值 | 插值 | **28.622** | 生产卡液相线值 |
| 1973.15 | 29.45 | 29.45 | 29.45 | 表格节点 |
| 2223.15 | 34.02 | 34.02 | 34.02 | 后续高温延伸的基准节点 |
| 3000 | 48.24 | 48.24 | 48.24 | 表格延伸值 |
| 4500 | 75.69 | 75.69 | 75.69 | 工程外推值 |
| 6000 | 103.14 | 103.14 | 103.14 | 线性延伸上界 |
| 6000–8000 | 103.14 | 103.14 | 103.14 | 数值保护平台，不是实测曲线 |

在 2223.15–6000 K，活动表格的延伸斜率约为
\[
0.0183016\ \mathrm{W\,m^{-1}\,K^{-2}},
\]
Boivineau 等液态 Wiedemann–Franz 关系的表列上限为 2700 K；因此该近似直线在 2700–6000 K 的延伸属于超出该来源范围的工程外推。卡片元数据将高温线性段标注为候选工程外推且未获实验验证。6000–8000 K 则将 \(k\) 保持在 103.14 W·m⁻¹·K⁻¹，属于数值 guard band。报告温度若进入这些区间，不能把对应材料参数解释为已验证的 TC4 高温实测物性。

## 文献依据及适用范围

| 文献 | 测量/数据内容 | 对本研究的作用与边界 |
|---|---|---|
| Milošević & Aleksić (2012) [1] | 固相 Ti-6Al-4V；250–1700 K 测比热和电阻率，190–1530 K 测热扩散率，再由实验数据计算热导率 | 支持固相温变曲线的实验背景；范围没有覆盖液态区 |
| Boivineau et al. (2006) [2] | 脉冲加热研究固相与液相热物性，涵盖电阻率、热容、熔化、热扩散率和热导率，重点讨论 2000 K 以上液态 | 生产卡 provenance 所列来源之一。Watanabe et al. 2025 表 4 汇总的 Boivineau 液态热导率关系为 \(\kappa=28.6+0.0183(T-1928)\)，方法为由电导率通过 Wiedemann–Franz 关系计算，文献表列范围为 1950–2700 K。生产卡液相线附近值及线性斜率与该关系高度吻合；但不能据此把高温延伸段或生产卡所有节点说成逐点直接测得 |
| Mohr et al. (2020) [3] | ISS 微重力电磁悬浮；调制量热测得液相比热约 930 ± 20 J·kg⁻¹·K⁻¹；热导率按 Wiedemann–Franz 关系由电阻率计算，1933 K 约 29.8 W·m⁻¹·K⁻¹ | 液态基准研究。作者指出，扩散率研究另报 1919 K 下 33.3 W·m⁻¹·K⁻¹，说明液态热导结果依赖测量/推算方法 |
| Watanabe et al. (2025) [4] | 电磁悬浮、激光调制量热法；在 10 T 静磁场抑制熔体对流后直接测量液态热导率和比热 | 对液态导热的关键最新直接测量对照；给出 1841–2015 K 拟合。不得将该式无验证外推到 2015 K 以上 |
| Strumza et al. (2022) [5] | L-PBF 与 E-PBF 制备材料；室温至约 1000 °C 测比热、热膨胀与热扩散率，计算热导率，并讨论方向、孔隙及组织影响 | 适合作为增材制造态固相材料的补充来源；未覆盖熔池液态温度区 |
| McClure & Cezairliyan (1992) [6] | 微秒脉冲法测量 90Ti-6Al-4V 合金熔化潜热，报告 286 J·g⁻¹，最大估计不确定度约 ±6% | 与生产卡 286 kJ·kg⁻¹ 相对应；实验合金名义成分与常用 Ti-6Al-4V 表述接近，但应保留原论文成分及不确定度说明 |
| Mills (2002) [7] | 商业合金热物性的推荐值汇编章节；液态比热推荐值为 0.83 J·g⁻¹·K⁻¹ | 当前生产卡的 830 J·kg⁻¹·K⁻¹ 与该推荐比热数值相同；这是工程推荐值，不等同于对本项目材料的独立测量 |

## 液态导热与比热的直接对比

Watanabe et al. [4] 对液态 Ti64 的拟合为：
\[
\kappa_{\mathrm{W}}(T)=37.0+0.018(T-1928),
\quad 1841\le T\le2015\ \mathrm K,
\]
其中 \(\kappa\) 的单位为 W·m⁻¹·K⁻¹。该研究报告的液相比热拟合为：
\[
c_{p,\mathrm{W}}(T)=1073+0.513(T-1928),
\quad 1841\le T\le2015\ \mathrm K,
\]
其中 \(c_p\) 的单位为 J·kg⁻¹·K⁻¹。两个式子均只应在文献报告范围内使用。

| 液相线附近量 | 项目生产卡，1928.15 K | Watanabe et al. 2025 拟合，约 1928 K | 生产卡相对文献拟合 |
|---|---:|---:|---:|
| 热导率 | 28.622 W·m⁻¹·K⁻¹ | 37.003 W·m⁻¹·K⁻¹ | 低约 22.6% |
| 比热容 | 830 J·kg⁻¹·K⁻¹ | 1073 J·kg⁻¹·K⁻¹ | 低约 22.6% |

因此，当前生产卡的液相线值与线性斜率可追溯到早期基于 Wiedemann–Franz 关系推算的 Boivineau 曲线口径；Watanabe 等在 10 T 磁场下直接测量的结果更高；论文指出，Wiedemann–Franz 估算未计入原子热振动对液态热导的贡献。该文报告的热导率扩展不确定度约为 3.3–4.9%，比当前卡与直接测量间约 22.6% 的差距小得多。值得区分的是，Boivineau 文献表列的液态范围为 1950–2700 K；生产卡把该近似直线继续延伸到 6000 K，因此 2700 K 以上仍属工程外推。比较的是生产卡值与文献关系，不是本项目试样的独立测量。

## 推荐的论文表述边界

1. **可写：**“本文计算采用生产卡中的温度相关比热与导热率；液态导热系数由表格插值，求解器未额外施加液相增强乘数。”
2. **可写：**“当前卡在液相线处采用约 28.62 W·m⁻¹·K⁻¹；较新的静磁场抑制对流实验在 1928 K 附近测得约 37.0 W·m⁻¹·K⁻¹，说明液态 TC4 导热率存在数据/测量方法差异。”
3. **必须限定：**“生产卡 2700–6000 K 的延伸是超出所引液态数据范围的工程外推；6000–8000 K 为数值保护平台，均不是已经验证的高温实测曲线。”
4. **不要写：**“生产卡与所有 TC4 文献测量完全一致”“8000 K 范围均来自 TC4 实测”或“求解器对液态导热做了增强”。
5. **来源可追溯性：**生产卡记录的上游输入文件为 `.\tc4_lpbf_cfd.md`，并保存其 SHA-256；该输入文件目前在本机原路径未找到。Downloads 中另有一份 `tc4_ti_6al_4v_lpbf.md`，但 SHA-256 与卡片记录不同，不能在没有额外证据时称其为当前生产卡原始输入。建议投稿时把实际使用的生产卡和哈希放入补充材料/代码归档，并把逐项物性来源映射补齐。

## 参考文献

1. Milošević, N., & Aleksić, I. (2012). Thermophysical properties of solid phase Ti-6Al-4V alloy over a wide temperature range. *International Journal of Materials Research*, 103(6), 707–714. [https://doi.org/10.3139/146.110678](https://doi.org/10.3139/146.110678)
2. Boivineau, M., Cagran, C., Doytier, D., Eyraud, V., Nadal, M.-H., Wilthan, B., & Pottlacher, G. (2006). Thermophysical properties of solid and liquid Ti-6Al-4V (TA6V) alloy. *International Journal of Thermophysics*, 27(2), 507–529. [https://doi.org/10.1007/PL00021868](https://doi.org/10.1007/PL00021868)
3. Mohr, M., Wunderlich, R., Novakovic, R., Ricci, E., & Fecht, H.-J. (2020). Precise measurements of thermophysical properties of liquid Ti–6Al–4V (Ti64) alloy on board the International Space Station. *Advanced Engineering Materials*, 22, 2000169. [https://doi.org/10.1002/adem.202000169](https://doi.org/10.1002/adem.202000169)
4. Watanabe, M., Funada, S., Ohtsuka, M., Adachi, M., & Fukuyama, H. (2025). Density, normal spectral emissivity, heat capacity, and thermal conductivity of the Ti6Al4V melt measured by electromagnetic levitation with a static magnetic field. *International Journal of Thermophysics*, 46, 52. [https://doi.org/10.1007/s10765-025-03521-9](https://doi.org/10.1007/s10765-025-03521-9)
5. Strumza, E., Landau, P., Kimmel, G., Ganor, Y. I., Yeheskel, O., & Hayun, S. (2022). Thermophysical properties of Ti-6Al-4V fabricated by powder bed fusion methods. *Additive Manufacturing*, 58, 103045. [https://doi.org/10.1016/j.addma.2022.103045](https://doi.org/10.1016/j.addma.2022.103045)
6. McClure, J. L., & Cezairliyan, A. (1992). Measurement of the heat of fusion of titanium and a titanium alloy (90Ti-6Al-4V) by a microsecond-resolution transient technique. *International Journal of Thermophysics*, 13(1), 75–81. [https://doi.org/10.1007/BF00503357](https://doi.org/10.1007/BF00503357)
7. Mills, K. C. (2002). Ti: Ti-6Al-4V (IMI 318). In *Recommended Values of Thermophysical Properties for Selected Commercial Alloys* (pp. 211–217). Elsevier. [https://doi.org/10.1533/9781845690144.211](https://doi.org/10.1533/9781845690144.211)

## 本机复核文件

- 活动生产卡：[tc4_lpbf_thermal_extrapolated_8000K.json](../Solver_runner/Solver/data/tc4_lpbf_thermal_extrapolated_8000K.json)
- 生产卡选择及哈希校验：[production_materials.json](../Solver_runner/Solver/data/production_materials.json)
- 材料插值、各向同性折算和焓计算：[materials.py](../Solver_runner/Solver/materials.py)
- Warp 导热率查表：[warp_solver.py](../Solver_runner/Solver/warp_solver.py)
- 本地来源审计：`.\1105\lpbf_native_solver\geometry_review\paper_source\tc4_material_audit.md`









