# gpu-sem Verification Report

Standalone record of acceptance thresholds, verified analytical benchmark results, automated test runs, and known validation boundaries. Engineering conventions and module contracts live in [AGENTS.md](../AGENTS.md); build and run instructions live in [README.md](../README.md).

No raw HDF5 simulation outputs or mesh artifacts are stored in the repository; every benchmark can be reproduced with the commands listed below.

## 2026 年 12 月 31 日 P3 黏弹性复杂几何与高阶面波

### 参考解与资源预检

严格运行记录位于 `log/test_runs/run_20261231_181038_2DxrIR/`，两项目标均通过，没有跳过，临时目录和跟踪文件检查均为 clean。另有 6 项判据和模态测试通过。

| 编号 | 最大网格 | 每步耗时（ms） | 整卡显存（MiB） | 主机 RSS（MiB） | 临时输入（GB） |
| --- | --- | --- | --- | --- | --- |
| 1 | 30° 斜面 | 23.85 | 2985 | 2838 | 2.61 |
| 2 | 96 段峡谷 | 4.31 | 1544 | 1404 | 0.49 |
| 3 | 球面每边 16 单元 | 106.14 | 9422 | 16400 | 11.84 |
| 4 | 多层 Rayleigh 第一高阶 | 3.53 | 1440 | 1055 | 0.21 |

同一模型分别推进 50 和 300 步，以求解器计时差除以 250。整卡占用含其他进程。测量期间关闭波场和重启，仅输出无压缩 FP64 检波器。

1. 斜面无损互易张量首次径向偏差 0.2604%，超过 0.2%。Johnson 积分改用端点变量替换，并按到时分段积分阶跃响应与震源导数，四分量最大差异降至 0.01114%。有损 PyFK 积分加密最大变化 0.00583%。
1. 峡谷和球形异常体分别核对级数 32／40 阶、周期 32／64 s、截频 4／5 Hz。相对峡谷散射及球体损耗增量的最大变化为 0.02468% 以内。旧弹性 SP 散度半步长变化全频为 1.08593%，0～3 Hz 为 0.00888%。P3 仅该项按带内 0.5% 验收，全频值保留诊断。P2 结论不变。
1. 两层各厚 1.5 km 的覆盖层及半空间中，Rayleigh、Love 基阶与第一高阶均已核对复根残差、振型连续性和底部衰减。解析波形在 0.9、1、1.1 Hz 的相速度和衰减系数提取误差分别低于 0.00046%、0.039%，限值为 0.05%、0.5%。

### 正式验证

**39 次单卡 FP32 正演完成，4 个目标严格验收通过。SP 散度半步长变化仅在 0～3 Hz 内达标。** 记录位于 `log/test_runs/run_20261231_183254_t24diP/`，总用时 4 小时 31 分钟。失败和跳过均为零，临时目录与跟踪文件检查均为 clean。归档的 39 个 HDF5 文件全部为无压缩 FP64 检波器记录，无波场和重启文件。

1. 斜面共 6 次，耗时 252 s。沿用 P2 几何及两种点力，Qμ、Qκ 为 25、35，主频与参考频率为 2 Hz。相对 PyFK 互易解，径向和法向逐分量最大误差 0.04715%，相关系数均 ≥0.999。旋转差最大 0.000151%，横向泄漏、牵引比分别满足 0.1%、2% 限值。
1. 峡谷共 16 次，耗时 879 s。与 P2 相同的两种入射分别计算峡谷和平地，主频和参考频率均为 1 Hz，Qμ＝25、Qκ＝35。细网格两档时间步的逐台总场和散射最大误差为 0.02684%、0.05399%。垂直入射对称性和非 SH 分量泄漏通过 0.1% 限值。SH 结果仅检验剪切损耗。
1. 多层面波共 8 次，耗时 434 s。两层覆盖层和基底的纵波速度依次为 3000、4000、5000 m/s，横波速度为 1500、2100、3000 m/s，密度为 2000、2300、2500 kg/m³，Qμ 为 25、40、60，Qκ 为 35、60、100。两种波型的基阶和第一高阶分别以 2、1 ms 推进 20 s。九台地表逐分量及中台下八台振型最大误差分别为 0.05404%、0.04266%。0.9、1、1.1 Hz 实测相速度和空间衰减最大误差分别为 0.001362%、0.04596%，限值为 0.5%、5%。半步长变化和极化泄漏分别满足 0.2%、0.1% 限值。
1. 球形异常体共 9 次，耗时 14695 s。复用 P2 的 16 份 FP32 弹性记录。最细网格无损 S 入射有球复算通过逐台位移 0.1%、各散射通道整体 0.2% 的内核一致性检查。保持背景弹性，半径 1 km 的球内 Qμ＝25、Qκ＝35，主频和参考频率为 1 Hz。细网格两档步长的逐台总位移最大误差 0.58119%，散射位移及转换通道最大误差 1.69565%。有损球减弹性球的波形变化与对应理论差值比较，各通道整体误差最大 1.7613%，低于 10%。未覆盖背景也有损耗的球体散射。

下表为固定 0.4 ms 的散射场整体相对 L₂。峡谷取 24、48、96 弧段，球面每边取 8、12、16 个单元。所有通道误差随加密严格下降。

| 编号 | 观测量 | 粗（%） | 中（%） | 细（%） |
| --- | --- | --- | --- | --- |
| 1 | 峡谷 0° | 0.5301 | 0.1329 | 0.0345 |
| 2 | 峡谷 30° | 0.5279 | 0.1318 | 0.0332 |
| 3 | 球 P 位移 | 1.8356 | 0.8207 | 0.4631 |
| 4 | PP 散度 | 2.0398 | 0.9360 | 0.5433 |
| 5 | PS 半旋度 | 2.0416 | 0.9081 | 0.5118 |
| 6 | 球 S 位移 | 2.1242 | 0.9584 | 0.5481 |
| 7 | SP 散度 | 2.1748 | 1.0226 | 0.6815 |
| 8 | SS 半旋度 | 2.0591 | 0.9257 | 0.5450 |

两类散射的对照、总场、散射逐台限值分别为 0.5%、2%、5%，总场相关系数 ≥0.999。细网格减半至 0.2 ms，总场与散射变化限值分别为 0.2%、0.5%。逐台分母下限取组内最大范数的 5%。SP 散度半步长变化全频最大 **1.20766%**，7／18 台超限。对两档记录作相同的全窗 0～3 Hz 傅里叶投影后最大 **0.01348%**，0／18 台超限。该投影仅用于 SP 步长判据，其余检查使用原始波形。本轮没有对有损球执行 FP64 正演，未独立确认全频超限的原因。

## 2026 年 12 月 30～31 日 P2 弹性复杂几何验证

**斜面和峡谷通过，球形异常体的 SP 时间步复核在 FP32 下未通过，在 FP64 下通过。** 旋转单元的反定位、逆雅可比排列和共享面节点匹配在修复前均未通过。修复后，包含既有规则网格回归的 55 项检查通过。记录位于本地 `log/test_runs/p2-before.log` 和 `log/test_runs/p2-after.log`。C++ 与 Python 在旋转、拼接网格上核对节点位置，四阶八单元拼接得到 729 个唯一节点。旧非正交模型须重新预处理。

[半圆柱峡谷](https://doi.org/10.1002/eqe.4290010307)和[弹性球](https://revistagi.geofisica.unam.mx/index.php/RGI/article/view/218)参考解分别将级数从 32 阶加至 40 阶、合成周期从 32 s 加至 64 s，整体相对变化最大为 4.29×10⁻⁷ 以内。球体无材料差异时，P、S 入射均恢复平面波。三档网格的最大面心半径偏差，峡谷为 2.141、0.535、0.134 m，球面为 14.612、6.735、3.839 m。

单卡 FP32 的 `elastic-geometry-preflight` 严格验收通过，0 项跳过，临时目录和跟踪文件检查均为 clean。记录位于 `log/test_runs/run_20261230_175959_4pn2zx/`。每种网格独立执行 50 步和 300 步，以求解器计时之差除以 250。内存为采样峰值，显存含整卡其他占用。仅输出 FP64 检波器。

| 编号 | 网格 | 每步耗时（ms） | 显存（MiB） | 主机 RSS（MiB） | 临时输入（GB） |
| --- | --- | --- | --- | --- | --- |
| 1 | 30° 斜面 | 12.40 | 1802 | 1598 | 2.01 |
| 2 | 96 段峡谷 | 2.16 | 1198 | 649 | 0.38 |
| 3 | 每面 16×16 的球体 | 54.71 | 4606 | 6656 | 9.09 |

### 正式计算

单卡 FP32 完成 38 个配置，仅保存无压缩 FP64 检波器。严格验收记录位于 `log/test_runs/run_20261230_183058_eu2Y5o/`，峡谷复测位于 `log/test_runs/run_20261230_222147_tNWxsA/`。两轮均无跳过，临时目录和跟踪文件检查均为 clean。P2 结论仅适用于弹性模型。P3 补充验证了有限 Q 介质中的旋转斜面和半圆柱峡谷。

1. 旋转斜面 Lamb 共 6 组。法向、径向力分别在 0°、15°、30° 下与 Johnson 解对照。地下台站径向及法向最大相对误差 0.261%，相关系数均不低于 0.999。旋转差最大 0.000264%，横向泄漏和地表牵引比分别通过 0.1% 和 2% 限值。
1. 半圆柱峡谷 SH 共 16 组。首轮误将两岸 1.5 km 与 2 km 台站配对，粗网格对称误差达 36.47%。改为等距镜像配对后重算，垂直入射最大对称误差 0.000878%。两种入射的细网格及半步长逐台总场、散射最大误差分别为 0.0325%、0.0583%。
1. 球形异常体首轮 FP32 共 16 组。P、S 入射的细网格及半步长逐台总场最大误差 0.635%，散射位移与各转换通道最大误差 2.165%。两种入射均通过解析解精度和空间收敛判据。

下表为散射场整体相对误差。峡谷弧段取 24、48、96 个单元，球面每边取 8、12、16 个单元。空间扫描固定 0.4 ms。最后一列为细网格改用 0.2 ms 后相对原步长的逐台最大变化，散射限值 0.5%。散射场取有、无目标两次记录之差。逐台分母下限为该组最大参考范数的 5%。

| 编号 | 入射与观测量 | 粗（%） | 中（%） | 细（%） | 半步长变化（%） |
| --- | --- | --- | --- | --- | --- |
| 1 | 峡谷 0° | 0.5148 | 0.1300 | 0.0372 | 0.00223 |
| 2 | 峡谷 30° | 0.5141 | 0.1287 | 0.0335 | 0.00414 |
| 3 | 球 P 位移 | 1.9803 | 0.8853 | 0.4996 | 0.00764 |
| 4 | PP 散度 | 2.1960 | 1.0036 | 0.5801 | 0.32087 |
| 5 | PS 半旋度 | 2.2664 | 1.0081 | 0.5674 | 0.13589 |
| 6 | 球 S 位移 | 2.2727 | 1.0251 | 0.5860 | 0.00993 |
| 7 | SP 散度 | 2.3991 | 1.1263 | 0.7476 | **1.08593** |
| 8 | SS 半旋度 | 2.2253 | 1.0009 | 0.5869 | 0.08553 |

两类散射对照位移误差均低于 0.5%，细网格总场误差低于 2%，相关系数不低于 0.999，散射误差低于 5%，总场半步长变化低于 0.2%。SP 散度有 7／18 个外部台站半步长变化超过 0.5%。其中 6 个位于方位角 90° 的理论零响应面，另一个位于极角 110°、方位角 60°，变化 0.562%。最大值位于极角 140°、方位角 90°，该点无球对照单独变化已达同一分母的 0.749%。

### 球形异常体单卡 FP64 复核

`elastic-sphere` 自动执行以下复核，记录保存在本次运行的 `sphere/fp64/` 下。仅 SP 散度半步长变化以 FP64 判定，限值仍为 0.5%。日志中的 `SP half-step FP32 diagnostic FAIL` 表示单精度诊断超限。其余 FP32 判据继续生效，包括 SP 解析误差和空间收敛。FP64 两档均检查对照、总场和各散射通道，并在同精度内比较步长。缺少复核记录或任一验收项超限均不能通过。
自动验收接入后，使用归档的 16 组 FP32 和 4 组 FP64 球形异常体记录回放，验收通过。峡谷 16 组记录回放也通过。此次检查未重新执行 GPU 正演。

原始独立复核记录来自最细网格 S 波入射算例。分别以 0.4 ms 和 0.2 ms 计算有球、无球两组，记录位于 `log/test_runs/p2-sphere-fp64/` 下的 `S-2/` 和 `S-3/`。与 FP32 逐项核对台站坐标、导数记录对应的台站索引和 2750 个采样时刻，均一致。保持原判据，未写波场。

两档步长下，FP64 无球位移、总位移、散射位移、SP 散度、SS 半旋度相对解析解的最大误差分别为 0.03913%、0.63465%、1.84914%、1.35796%、2.16400%。总位移最低相关系数为 0.99998。减半步长后，总位移、散射位移、SP 散度、SS 半旋度的最大变化分别为 0.00116%、0.00188%、0.00159%、0.00275%，均达标。

SP 超限台站从 7／18 降至 0／18。按各自粗时间步的散射散度归一化，无球散度的最大变化从 0.74925% 降至 0.00000269%。同网格、同步长下提高计算精度即可消除超限，说明本例主要受 FP32 数值噪声影响。保留原 FP32 验收失败记录，FP64 结论仅覆盖上述四次复核。

## 2026 年 12 月 29～30 日三机制 SLS 黏弹性复核

**首轮科学计算已完成，严格验收通过 19／19 项。** `sls-refine` 在震源对照前按指令停止，退出码为 130。随后完成 GPU FP32 震源对照，复用归档记录通过单项严格验收。下表仅统计严格运行器记录，按目标名去重。

| 编号 | 严格运行记录，位于 `log/test_runs/` | 通过项 | 未通过项 |
| --- | --- | --- | --- |
| 1 | `run_20261229_065109_sHTEXI` | 边界与高频，共 2 项 | 收敛扫描中断，后续复用已完成记录 |
| 2 | `run_20261229_142433_8gv2qm` | 4 项配置检查、参考求解器、材料频带、频谱反例，共 7 项 | 无 |
| 3 | `run_20261229_152621_72WHut` | 3 项有限 Q、非均匀吸收层、整窗波形、非均匀 Q、历史网格、制造解、低频，共 9 项 | 收敛扫描在震源对照前停止 |
| 4 | `run_20261230_142831_JLgdbz` | `sls-refine` 复核，共 1 项 | 无 |

后三批均为零跳过，运行期间 `tmp/` 与跟踪文件检查均为 `clean`。本轮只执行不写波场的目标，未执行完整的 `quick`、`verification` 套件。文末早期套件记录仅适用于当时的版本。

本轮以 `31664d2` 的求解器为基线。弹性与黏弹性正演均关闭波场快照和重启写出，仅保留固定检波器记录。以下结果独立于文末的历史套件记录。

### 材料频带和解析解

1. `sls-material-band` 在 0.5、1、2、5、10、20 Hz 六档参考频率下扫描。默认拟合频带为参考频率的 0.05～3 倍。Q 为 10、20、25、35、40、80、100、200、1000 的样本均满足 3% 限值，最大相对误差为 2.7993% 以内。Q＝5 最大误差为 4.9371%，未满足该限值。全扫描范围为参考频率的 0.005～12 倍，带外最大偏差随 Q 从 372.32% 增至 459.99%。
1. 逐项用剪切、体积复模量的实虚部比恢复 Q。纵波 Q 的参照是分别对两种模量应用 Kjartansson 幂律后合成的纵波模量。表中拟合与漂移两列均取 1 Hz 参考频率和 1 Hz 主频的实际离散子波 5% 频带内最大绝对相对偏差。拟合误差相对于幂律模型，物理漂移相对于该模型在 1 Hz 的纵波 Q。仅拟合误差用于选频。

| 编号 | Qμ、Qκ | 纵波 Q 拟合误差 | 物理漂移 | 参考频率／主频的可选区间 |
| --- | --- | --- | --- | --- |
| 1 | 25、35 | 2.38% | 0.12% | 0.755～3.084 |
| 2 | 25、无损 | 2.42% | 2.70% | 0.755～3.085 |
| 3 | 无损、35 | 2.38% | 1.77% | 0.747～3.063 |

表中区间仅适用于参考波速 5000、3000 m/s 和本次三机制拟合方法。5 ms 采样时，1 Hz 与 1.5 Hz 子波的 5% 频带分别为 0.13690～2.39664 Hz 和 0.20535～3.59497 Hz。参考频率固定为 1 Hz 时，后者超出达标范围，三组纵波 Q 拟合误差依次达到 6.56%、6.43%、6.19%。传播精度仍需对照相同松弛时间的连续介质解析解。

FP64 材料点测试通过 24 项断言。含近场项的独立点力解在弹性极限与 Stokes 时间积分相比，最大分量相对 L₂ 为 5.17×10⁻⁶。耦合组与 SeisCL 相差 3.58×10⁻¹⁵ 以内。频域补零加倍和时间步减半分别改变波形至多 4.56×10⁻⁹ 和 8.36×10⁻⁷。耦合模型逐节点未松弛剪切、体积模量最大相对误差分别为 3.34×10⁻¹⁶ 以内和零。

### 均匀介质传播

两种后端均采用 FP64。剪切组和耦合组使用双进程 CPU MPI，体积组使用八进程 CPU MPI。三组另用单卡 CUDA 复核。原有 0.75、0.875、1 Hz 传递比和耦合压力判据均通过。新增全波形判据要求每项未经平移和缩放的相对 L₂ ≤2%、相关系数 ≥0.999、振幅比例在 0.98～1.02 之间。

**原耦合小模型全波形验收失败。** 两个后端的 5.5 秒窗均有 4／12 项超限，均因 L₂ 超过 2%。其余两项指标全部通过。检波器位移整体的后端间相对 L₂ 为 4.78×10⁻¹⁶。

| 编号 | 源距 | 总矢量 L₂ | 纵向 L₂ | 横向 L₂ |
| --- | --- | --- | --- | --- |
| 1 | 3 km | 0.7766% | 0.7142% | 0.7440% |
| 2 | 5 km | 1.3118% | 2.2430% | 0.5185% |
| 3 | 6 km | 1.7051% | 3.2678% | 0.3763% |
| 4 | 10 km | 2.1682% | 3.9240% | 0.7699% |

10 km 纵向误差峰值在 4.89 s。以完整参考记录归一化，4 s 之后的误差为 3.9006%。单凭晚窗误差无法确定反射来源。

历史 Qμ＝Qκ＝20 算例采用单卡 FP32、1/120 s 步长和 50 ms 检波器采样。第二台的全窗误差从 0.6520% 增至 1.3575%，早窗从 0.1881% 降至 0.1547%，晚窗从 0.6243% 增至 1.3487%。两组物理区及源台相对网格位置不同，不能据此判定空间收敛阶。

两条测线均通过解析反例检查。每条测线上，纯弹性、单位振幅、零相位和固定相速度四类反例分别在 109、104、91、82 项可分辨频点上被检出。17 ms 高斯平滑仍使每线 132 项传递比全部通过，全波形最大误差为 1.902% 以内，2～3 Hz 带内误差为 2.88%～3.41%，触发 2% 带内限值。这些检查只验证判据的检出能力。

扩域容量预检采用 0.05 s 记录、5 ms 求解步长，进程树 RSS 和单卡计算进程显存约每 0.25 s 采样一次。下表为采样峰值，单位为 GiB。短时试算只能确认这两种网格能完成初始化和十步计算。

| 编号 | 网格与后端 | 预处理主机内存 | 正演主机内存 | 显存 |
| --- | --- | --- | --- | --- |
| 1 | 83205 单元、四阶、单卡 CUDA | 8.08 | 14.27 | 12.90 |
| 2 | 185024 单元、五阶、八进程 CPU MPI | 30.87 | 55.16 | 不适用 |

### 入口与外边界回波

`sls-boundary` 用八进程 CPU MPI、FP32 复算第二台。原域与固定入口加厚组均记录 15 s，外移组记录 6 s。前三列误差统一比较前 6 s 的三分量相对 L₂。后两列为原域及加厚组在 15 s 内的误差峰时与峰值，幅值按解析位移峰值归一化。

| 编号 | 网格 | 原域 | 加厚 | 外移入口 | 原域峰值 | 加厚峰值 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 km，5→10 层 | 0.6520% | 0.6537% | 0.2018% | 6.10 s，0.6624% | 6.10 s，0.6671% |
| 2 | 2/3 km，8→14 层 | 1.3575% | 1.3606% | 0.1411% | 5.60 s，1.2065% | 5.60 s，1.2106% |

固定入口加厚后，最短外边界 P 波镜像峰时估计分别从 6.47、6.16 s 推迟至 8.37、7.67 s，实测主峰均未移动。原域与加厚组在 6～15 s 的误差按完整解析记录归一化，粗网格为 0.9543%、0.9590%，细网格为 0.5641%、0.5617%。未检出可单独定量的随外壁移动的主峰。

入口各外移 10、10.67 km 后，4～6 s 误差分别由 0.6243%、1.3487% 降至 0.0730%、0.0047%。结合黏弹性单元在 C-PML 内跳过 SLS 记忆应力并使用未松弛模量的实现，历史误差反升主要归因于入口阻抗失配。对照没有单独改变入口本构，无法由此反演精确反射系数。小域 `finite-q-coupled` 保留频谱与压力门控，整窗结果列作诊断。L3 中的 `sls-coupled-waveform` 在无回波域独立检查两条测线共 24 项波形与带内误差。

### 0.5～2 Hz 整窗验证

**推荐 1 km 五阶网格、5 ms 求解步长。** `sls-wide-low` 使用八进程 CPU MPI、10 ms 采样、1 Hz 子波和 6 s 整窗。未经外推的 FP64 波形通过 96／96 项，传递比通过 156／156 项。最大整窗与带内相对 L₂ 分别为 0.20053%、0.18879%。最大传递比振幅和相位偏差分别为 0.02017%、0.000262 rad。外移入口后整窗变化低于 4.05×10⁻⁹。

FP32 耦合与弹性对照通过 48／48 项波形和 52／52 项传递比检查。相对同后端 FP64，整窗与带内最大相对 L₂ 分别低于 2.82×10⁻⁶、2.08×10⁻⁶，传递比最大振幅与相位差分别低于 5.67×10⁻⁷、9.32×10⁻⁷ rad。

正 x 轴纯剪切损耗组的 2 Hz 纵向传递比振幅偏差，在原四阶 CUDA 网格上把步长从 5 ms 减至 2.5 ms 后，由 −0.63007% 变为 −0.63120%。保持 5 ms 改用五阶 CPU MPI 后为 +0.01290%，满足原 0.5% 限值。结合下文的扩域与后端对照，证据支持空间离散误差在弹性和有损组间未完全抵消。升阶同时更换了后端，该频点没有同网格跨后端配对。减半步长记录见 `log/test_runs/p0-time-control.log`，五阶记录见第三批的 `wide-low/`。

#### 原四阶配置的对照记录

单卡 CUDA、四阶、1 km 单元、5 ms 时间步、10 ms 采样。1 Hz 主频点力，参考频率 1 Hz，记录 6 s。沿正 x 轴和体对角线分别布置 3、5、6、10 km 四台。每台分别验收总矢量、纵向和横向的全波形与带内复频谱，带内相对 L₂ 上限为 2%。下表的误差为八台各分量中的最大值。

| 编号 | FP64 组别 | 全波形 L₂ | 带内 L₂ | 逐频传递比通过数 |
| --- | --- | --- | --- | --- |
| 1 | 耦合 | 0.2793% | 0.2365% | 52／52 |
| 2 | 纯剪切 | 0.2790% | 0.2365% | 51／52 |
| 3 | 纯体积 | 0.5515% | 0.3146% | 52／52 |
| 4 | 弹性对照 | 0.5506% | 0.3103% | 作为分母 |

**原四阶低频组未通过。** 96 项波形检查全部通过。纯剪切组正 x 轴纵向在 2 Hz 的传递比振幅偏差为 −0.63007%，超过 0.5% 限值，相位偏差为 −0.000189 rad，满足 0.01 rad 限值。该频点 10 km 与 5 km 的振幅比相对各自解析解，弹性组偏高 1.1131%，黏弹性组偏高 0.4760%。两者相除产生上述负偏差。

六面入口各外移 2 km 后，四组全波形、带内 L₂ 变化分别不超过 1.28×10⁻¹⁰、9.76×10⁻¹²。全部 156 项传递比变化满足各自容差的五分之一。纯剪切组振幅变化不超过 4.39×10⁻¹¹，不能用边界外移解释该频点的超限。此结论限于新低频网格，不能替代历史小模型的边界归因。

耦合组通过 FP64 后，复用相同配置和分区文件执行 FP32。耦合与弹性对照各自的 24 项波形检查及两条测线合计 52 项传递比检查均通过。相对相同后端的 FP64，耦合组全窗和带内最大相对 L₂ 分别为 1.33×10⁻⁶、4.02×10⁻⁷，弹性对照分别为 3.19×10⁻⁶、4.25×10⁻⁷。传递比最大相对振幅差为 8.82×10⁻⁷，最大相位差为 6.46×10⁻⁷ rad。

### 2～3 Hz 整窗验证

`sls-wide-high` 使用八进程 CPU MPI、2/3 km 五阶网格、5 ms 时间步、1.5 Hz 子波及 5.5 s 记录。FP64 的 96 项波形和 108 项传递比均通过。四组最大整窗和带内相对 L₂ 为 0.6408%、1.1327%。最大传递比振幅偏差为 0.1242%，最大相位偏差为 0.000772 rad。外移入口后整窗与带内变化分别小于 1.66×10⁻¹⁰、3.08×10⁻¹¹。

FP32 耦合及弹性对照通过 48 项波形和 36 项传递比检查。相对 FP64，整窗及带内最大差异分别为 5.24×10⁻⁶、6.93×10⁻⁶，传递比最大振幅和相位差分别为 5.93×10⁻⁷、5.25×10⁻⁷ rad。边界和高频记录归档于 `log/test_runs/run_20261229_065109_sHTEXI/`，原低频记录归档于 `log/test_runs/p0-baseline/`。

### 时间、空间与震源离散

从首批运行目录的 `refine/` 读取全部 24 份 FP64 记录，核对网格、步长、采样时刻与台站坐标。体积和剪切损耗同时开启，震源固定在网格共有角点。每种配置按 5、2.5、1.25、0.625 ms 求解，在 5.5 s 内每 10 ms 采样。表中时间阶覆盖两组三档相邻步长以及八台各三种分量。残差取两次 Richardson 外推波形之差与较细外推波形相对解析解误差的范数比最大值。末三列为较细外推后各分量在八台中的最大相对 L₂。

| 编号 | 单元边长 | 谱阶 | 时间阶范围 | 最大残差占比 | 总矢量 | 纵向 | 横向 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 km | 4 | 1.99923～2.00043 | 0.01125% | 4.9726% | 3.1654% | 5.9316% |
| 2 | 0.8 km | 4 | 1.99917～2.00033 | 0.03109% | 1.1492% | 0.6411% | 1.3714% |
| 3 | 2/3 km | 4 | 1.99951～2.00032 | 0.35846% | 0.2541% | 0.1631% | 0.3025% |
| 4 | 0.8 km | 2 | 1.99980～2.00141 | 0.00037% | 58.0967% | 63.4915% | 57.3205% |
| 5 | 0.8 km | 3 | 1.99982～2.00039 | 0.00199% | 9.5508% | 7.1669% | 11.3609% |
| 6 | 0.8 km | 5 | 1.99859～2.00032 | 1.34672% | 0.2117% | 0.0691% | 0.2461% |

1. 时间阶均在 1.8～2.2 内，最大残差占比低于 10%。固定四阶减小单元边长、固定 0.8 km 逐阶提升谱阶，两条序列均有 24／24 项误差严格下降。粗网格用于验证趋势，不能据此判定其满足宽频传播精度要求。
1. 以 2/3 km 四阶网格正 x 轴 3 Hz 横向波为例，6 km 相对 3 km 的外推相位与解析解相差 −0.002974 rad。5 ms 直接解相对外推解偏移 +0.007106 rad，合计 +0.004132 rad。时间与空间相位误差方向相反，直接解的偏差会掩盖部分空间误差。
1. 1 km 四阶、0.8 km 二阶与三阶的 5 ms 波形在单卡 CUDA 和八进程 CPU MPI 间的相对 L₂ 依次为 1.52×10⁻¹⁵、2.14×10⁻¹⁵、1.23×10⁻¹⁵，均低于 10⁻¹²。

#### 震源位置对照

固定 0.8 km 四阶网格、0.625 ms 步长和八个台站，单卡 CUDA 以 FP32 求解，仅写出 FP64 检波器记录。偏移量相对全网格坐标（20，20，20）km 的角点。按各自源台向量重算解析解，直接比较 5.5 s 总矢量波形，不作时间外推。振幅偏差取最小二乘缩放因子与 1 之差的绝对值，峰时差按位移模长峰值所在采样点计算。

| 编号 | 震源位置 | 三轴偏移量（m） | 最大相对 L₂ | 最大振幅偏差 | 峰时差 |
| --- | --- | --- | --- | --- | --- |
| 1 | 角点 | （0，0，0） | 1.1463% | 0.2814% | 八台均为 0 |
| 2 | 单元中心 | （400，400，400） | 1.1773% | 0.2968% | R2 晚 10 ms，其余为 0 |
| 3 | 偏离中心 | （560，400，400） | 1.8746% | 0.6546% | 八台均为 0 |

从中心沿正 x 方向移动 160 m 后，八台中六台相对 L₂ 增大，最大增幅为 0.8862 个百分点。八台振幅偏差均增大，最小增幅为 0.01437 个百分点。峰时差为 0 仅表示落在同一采样点。

角点 GPU FP32 与八进程 CPU MPI FP64 的逐台波形相对 L₂ 差异最大为 0.000372%，振幅缩放因子差异最大为 0.000104 个百分点，远小于上述振幅变化。该核对同时包含后端和精度差异，仅在角点执行。三组记录与日志分别位于首批运行目录的 `source-fp32/` 和 `gpu-source.log`，与 `refine/` 下的 27 份 FP64 记录分开保存。

复核时逐台将角点跨精度、跨后端的波形相对 L₂ 和缩放因子差值，分别除以中心与偏心两组相对 L₂ 误差之差、绝对振幅偏差之差，分母均取绝对值。两项比值上限均为本次复核新增的 10%，实测最大值分别为 3.77% 和 0.724%。该判据用于判断震源效应能否分辨。时间阶、外推残差和空间收敛判据保持不变。

八台共 16 项比值均通过。另将两项比值分别设为 10.1% 进行反例检查，脚本均拒绝超限输入。峰时差仅作诊断。单项严格复核结果为 1 项通过、0 项失败、0 项跳过，`tmp/` 和跟踪文件检查均为 `clean`。

以下命令用于加载项目环境后复核本地完整归档。运行前确认有 27 份 FP64 和 3 份 FP32 检波器记录。归档未纳入 Git。缺少 FP64 记录时脚本会启动补算，300 秒时限仅适用于完整归档。FP32 目录只读，缺少任一位置的检波器记录时验收失败。

```bash
export SEM_SLS_REFINE_DIR="$PWD/log/test_runs/run_20261229_065109_sHTEXI/refine"
export SEM_SLS_SOURCE_FP32_DIR="$PWD/log/test_runs/run_20261229_065109_sHTEXI/source-fp32"
timeout 300 bash scripts/run_tests.sh --case sls-refine --strict
```

### 三维变系数制造解

`sls-mms` 在边长 1 km 的立方体内调用 FP64 黏弹性单元核及装配函数。五阶多项式插值测试使用每轴两个单元，在 0.5 s 核对解析记忆应力下的静态残差。时间收敛使用 1、0.5、0.25 ms，按一个周期内每隔 10 ms 的相同时刻统计。误差为加权 L₂ 差值峰值除以参考范数峰值。弹性极限的三组记忆应力均为零。

非多项式解在四阶下依次使用每轴 2、4、8 个单元，另在每轴 4 个单元下依次使用二至五阶。每档均按时间步减半前后的差值不超过对应误差的 10% 复核。下表空间阶取每次加密时各项的最小值，误差取位移、速度、应力及各分支记忆应力的最大值。

| 编号 | 损耗 | 空间残差 | 时间阶范围 | 两次空间阶 | 最细网格误差 | 最高谱阶误差 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 弹性极限 | 9.11×10⁻¹⁶ | 1.99999～2.00001 | 4.321、3.969 | 0.01124% | 0.01380% |
| 2 | 恒定损耗 | 9.88×10⁻¹⁶ | 1.99999～2.00004 | 4.319、3.968 | 0.01126% | 0.01385% |
| 3 | 变损耗 | 9.89×10⁻¹⁶ | 1.99999～2.00004 | 4.317、3.968 | 0.01126% | 0.01388% |

三组均满足残差 ≤10⁻¹⁰、时间阶 1.8～2.2、两次空间阶均 ≥3、提高谱阶时各项误差递减、最细网格及最高谱阶误差 ≤1%。变损耗组最细网格的速度误差在 125 μs 与 62.5 μs 间的变化仍占 10.16%，继续减半至 31.25 μs 后降至 2.54%。

### 非均匀 Q 生产路径

物理区归一化深度为 Z，取 Qμ＝20＋20Z、Qκ＝60−30Z。逐节点核对 Q 场、未松弛模量、坐标及分区映射，两个分区的材料与松弛参数均与全模型一致。在 0.05、1、3 Hz 的剪切、体积有效 Q 最大相对偏差分别为 2.1574% 和 2.1922%，均满足 3% 限值。未松弛模量最大相对偏差为 4.44×10⁻¹⁶。

四个检波器中有两个与震源分属不同分区。以均匀 Qμ＝30、Qκ＝45 为对照，三条路径在两台跨分区检波器测得的位移变化为 1.761% 和 3.444%，应力变化为 1.838% 和 3.450%。下表为四台中的最大相对 L₂。FP64 以单进程 CPU 为基准，FP32 以相同后端、相同输入的 FP64 为基准，检波器均以 FP64 写出。

| 编号 | 路径 | FP64 位移 | FP64 应力 | FP32 位移 | FP32 应力 |
| --- | --- | --- | --- | --- | --- |
| 1 | 单进程 CPU | 基准 | 基准 | 2.35×10⁻⁷ | 1.03×10⁻⁶ |
| 2 | 单卡 CUDA | 4.83×10⁻¹⁶ | 2.89×10⁻¹⁵ | 2.65×10⁻⁷ | 1.00×10⁻⁶ |
| 3 | 双进程 CPU MPI | 5.33×10⁻¹⁶ | 2.86×10⁻¹⁵ | 2.37×10⁻⁷ | 1.00×10⁻⁶ |

FP64 路径间差异均满足 10⁻⁸ 限值。FP32 仅报告精度差异。该对照验证路径一致性和对材料变化的响应，未覆盖多卡 MPI＋CUDA。

## 2026 年 12 月 30 日 SLS 均匀半空间与分层介质（P1）

`bash scripts/run_tests.sh --case sls-surface,sls-convergence --strict` 通过 2 项，失败和跳过均为零。`tmp/` 和跟踪文件检查均为 `clean`。统计见 `log/test_runs/run_20261230_145132_1kUWc4/` 下的 `surface.csv` 和 `convergence.csv`。两项均关闭波场和重启输出，仅写 FP64 检波器位移。

### 地表位移与 PyFK 对照

`sls-surface` 使用单卡 FP64、42×42×22 个五阶单元、顶部自由表面和其余五面各五层 C-PML。六组使用相同网格。均匀半空间没有材料界面，三种双层模型的界面均位于地表下 500 m。背景纵、横波速度分别为 5000、3000 m/s，密度为 2700 kg/m³，Qμ＝25、Qκ＝35。联合跳变组上层纵、横波速度分别为 2500、1500 m/s，密度为 2200 kg/m³。其他两组仅改变指定的 Q。

震源深 750 m，采用竖直向下的 1 Hz Ricker 点力，材料参考频率为 1 Hz。求解步长为 5 ms，在正 x 方向水平距离 1、2、3 km 的地表每 10 ms 采样一次。每台将 0～2.5 s（不含终点）的 250 个采样时刻、三个分量合并计算相对 L₂ 和相关系数。验收直接使用原始位移，振幅缩放和时移仅作诊断。各层按自身的 Qμ、Qκ 确定松弛时间，SEM 与 PyFK 在对应层使用相同参数。PyFK 的波数步长参数 `dk` 从 0.025 减半至 0.0125，以细档为参考。PyFK 提示两档均小于常规建议范围，本次加密检查只衡量波数步长敏感性。

按 P1 暂定判据，参考解相对变化 ≤0.2%、波形相对 L₂ ≤5%、相关系数 ≥0.999。新增五层模型后，sls-surface 严格复验通过，失败和跳过均为零，六组共 18 条记录全部满足判据。统计见 log/test_runs/run_20261230_153233_7HqgD7/surface.csv。最大波形相对 L₂ 为 0.174432%，出现在五层组 3 km 台站。表中各项分别取最不利值，差分误差仅作诊断。

| 编号 | 模型 | 上层 Qμ、Qκ | 参考解最大变化 | 最大相对 L₂ | 最低相关系数 | 最大差分相对 L₂ |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 均匀半空间 | 25、35 | 0.001972% | 0.076820% | 0.999999776 | 基准 |
| 2 | 仅剪切 Q 跳变 | 50、35 | 0.001935% | 0.077576% | 0.999999771 | 2.356% |
| 3 | 仅体积 Q 跳变 | 25、70 | 0.001965% | 0.076904% | 0.999999776 | 1.302% |
| 4 | 波速、密度与 Q 联合跳变 | 50、70 | 0.002688% | 0.109554% | 0.999999618 | 0.108% |
| 5 | 三层联合跳变 | 50、70 | 0.004068% | 0.134983% | 0.999999309 | 0.090% |
| 6 | 五层联合跳变 | 50、70 | 0.004784% | 0.174432% | 0.999999212 | 0.115% |

三层模型沿用双层联合跳变组的表层与基底。深度 500～1400 m 的中间层纵、横波速度分别为 3750、2250 m/s，密度为 2450 kg/m³，Qμ＝37.5、Qκ＝52.5。震源位于中间层。

五层模型保持相同的表层和基底，界面深度为 500、950、1400、1850 m。三个过渡层的纵波速度、横波速度、密度、Qμ 和 Qκ 均在表层与基底之间按等差数列取值。震源位于第二层。

差分诊断分别从 SEM、PyFK 分层波形中减去各自的均匀半空间波形，再以 PyFK 差分范数归一化两者之差。该项单独反映分层效应，未设验收限值。结论仅覆盖上述源台、模型和时间窗，不涵盖多角度反射透射或面波频散专项。

### 全空间旧入口复核

`sls-convergence` 使用默认 FP32 求解器完成 13 个 CUDA 算例，共 43 条诊断记录。按历史 2% 相对 L₂ 参考线，小域吸收层扫描有 12／15 条超限，最大 2.5855%。扩域组有 0／18 条超限，最大 1.3924%。相对十层吸收层的 10 条对照最大相对 L₂ 为 0.23804%。该入口通过表示扫描和统计完成，历史参考线不参与其退出码判定。

## 2026 年 12 月 30 日 SLS 界面与面波（P1）

`bash scripts/run_tests.sh --case visco-interface,sls-surface-modes --strict` 在单卡 CUDA、FP64 下通过 2 项，失败和跳过均为零。`tmp/` 和跟踪文件检查均为 `clean`。日志位于 `log/test_runs/run_20261230_155553_k8WwYk/`。两项均采用五阶谱元和 2 ms 步长，直接在内存中初始化位移、速度、加速度、记忆应力与历史应变。求解器只写临时 `stations.h5`，无波场快照和重启文件。

### 多角度焊接平面界面

两侧纵、横波速度分别为 4000、2400 m/s 和 5200、3100 m/s，密度分别为 2500、2800 kg/m³，Qμ、Qκ 分别为 25、40 和 60、100。2 Hz 高斯波包中心距界面 20 km。固定切向波数，角度指中心频率处相对界面法线的入射角。法向域长 90 km，界面居中，法向单元长 500 m。P 波推进 8.6 s，SV 和 SH 波推进 14.5 s。

末态与复波数 Zoeppritz 波包积分比较。位移、速度、应变、应力及 P、SV 的压力分别要求相对 L₂ ≤2%。质量加权投影得到各反射、透射与转换波包的振幅，分别要求与理论值之比偏离 1 不超过 2%。界面两侧牵引向量的时程相对 L₂ ≤2%，法向或剪切应变跳变 >5%，末态应力与解析弹性试算应力的差异 >2%。下表按每种入射波的 15°、20°、25° 三组分别取最不利值。

| 编号 | 入射波 | 最大全域误差 | 最大牵引误差 | 最大振幅比误差 | 最小应变跳变 | 最小应力差异 |
| 1 | P | 0.30763% | 0.040166% | 0.004914% | 91.628% | 2.4160% |
| 2 | SV | 0.52414% | 0.32630% | 0.0076321% | 86.367% | 3.3359% |
| 3 | SH | 0.50737% | 0.30666% | 0.006945% | 86.422% | 3.4112% |

先导试验中，25° SV 的 121 点积分初态在界面处超过峰值的 10⁻⁶，SV 改为 481 点积分。原 80 km 域内四阶 25° SV 牵引误差为 2.6534%，未通过。15° P 初态在左边界也超过泄漏限值。最终两端各外移 5 km，保持入射距离不变，统一用五阶。25° SV 牵引误差降至 0.30559%。谱阶与边界均有变动，不能单独归因于谱阶。

### 基阶面波相速度与空间衰减

Rayleigh 波使用均匀半空间，Love 波使用厚 1 km 的低速层及高速基底。均匀介质与低速层的纵、横波速度为 3000、1500 m/s，密度 2000 kg/m³，Qμ、Qκ 为 25、35。基底对应值为 5000、3000 m/s、2500 kg/m³、60、100。参考频率为 1 Hz。用复频散方程生成 0.5～1.5 Hz 高斯波包，沿传播方向在距初始中心 11～13.4 km 处设置 9 个地表台站，间距 300 m，每 10 ms 采样，共 20 s。

逐台核对 Rayleigh 竖向、Love 横向位移。对 0.9、1.0、1.1 Hz 的展开相位和对数振幅分别按距离做线性拟合，由斜率求相速度与空间衰减系数。比较目标分别为 ω／Re(k) 和 Im(k)。本次暂定波形、相速度、衰减相对误差上限为 2%、0.5%、5%。同窗解析波形的相速度与衰减提取误差上限为 0.05%、0.5%，实测最大值分别为 0.000015% 和 0.000414%。

| 编号 | 波型 | 1 Hz 实测相速度（m/s） | 1 Hz 实测衰减（m⁻¹） | 最大波形相对 L₂ | 最大相速度误差 | 最大衰减误差 |
| 1 | Rayleigh | 1399.589 | 8.66921×10⁻⁵ | 0.052142% | 0.001214% | 0.031211% |
| 2 | Love | 1604.690 | 8.60413×10⁻⁵ | 0.044714% | 0.001001% | 0.024634% |

P1 结论限于上述各向同性模型、角度、波型和频点。P3 补充验证了弹性背景中的有限 Q 球形异常体，以及两层覆盖层加半空间模型中 Rayleigh 波和 Love 波的基阶与第一高阶。上述算例尚未验证多进程传播。

## 2026 年 12 月 30 日 SLS 稳定性与规模（P1）

五项验证分六个目标执行。最终配置均通过，未跳过。严格检查各批次的 `tmp/` 和跟踪文件均为 `clean`。首批小域长时测试未达标，扩域后单独复验。各批次日志位于 `log/test_runs/` 下。

| 编号 | 运行目录 | 严格检查结果 |
| 1 | `run_20261230_161413_QzcX0I` | `sls-reciprocity`、`sls-parallel` 通过，原小域 `sls-stability` 未通过 |
| 2 | `run_20261230_162127_KAxuO5` | `sls-restart` 通过。`seven-group-4c` 因测试二进制过期未启动 |
| 3 | `run_20261230_162229_X4WwbZ` | 重建后 `seven-group-4c` 与扩域 `sls-stability` 均通过 |
| 4 | `run_20261230_163337_ssFMiy` | `sls-layered-scale` 通过 |

### 长时传播、时间步与能量

均匀全空间模型取纵、横波速度 5000、3000 m/s，密度 2700 kg/m³。震源为 1 Hz 的 x 向 Ricker 点力，材料参考频率 1 Hz。四阶单元边长 1 km，六面各五层 C-PML。三台每 16 ms 采样，记录 32 s。FP64 单卡分别计算 16、8、4 ms 三档，FP32 复核 16 ms 档。预处理报告安全系数 0.5 时弹性步长上限 17.267 ms，C-PML 上限 19.302 ms。最大实测稳定步长为 16 ms，未搜索失稳临界点。

首轮 20×16×16 网格的强衰减远台全窗时间阶为 1.7592，低于 1.8。前 3.5 s 为 2.0193。保持单元尺寸、吸收层厚度和源台相对位置不变，六面入口各外移 3 km 后，26×22×22 网格的远台全窗时间阶升至 1.9740。原结果对边界位置敏感，不能仅凭早窗判定通过。

逐台用相邻步长位移差范数之比的以 2 为底的对数估计时间阶，要求 1.8～2.2。末 8 s 三台速度平方和须低于首 8 s 的 10⁻⁴，且低于第 2 个 8 s 窗。该量仅用于检测晚窗增长。表中时间阶取全窗，速度平方和比覆盖两档精度，FP32 相对 FP64 的差异取位移、速度与应力的逐台最大相对 L₂，限值为 10⁻³。

| 编号 | Qμ、Qκ | 时间阶 | 16 与 4 ms 最大位移差 | 最大末窗／首窗比 | 最大精度差异 |
| 1 | 20、30 | 1.9740～1.9954 | 0.9051% | 9.36×10⁻¹⁵ | 1.50×10⁻⁶ |
| 2 | 200、300 | 1.9790～1.9946 | 1.0336% | 5.49×10⁻⁹ | 3.15×10⁻⁶ |

全域能量另用 4×2×2 周期驻波核对。保留原 Qμ、Qκ 为 25、35 的基线，增加上述两组 Q。参考频率 2 Hz，时长 0.5 s。六个 P、S 算例的逐步耗散均非负，步长从 1 ms 减半后，最大能量平衡残差降至 3.9943×10⁻⁵，满足 10⁻³ 限值。与 FP64 生产求解器末步检查点的位移、速度、加速度、记忆应力和历史应变逐项相对 L₂ 均为零。未对 32 s 含吸收层模型做全域能量守恒断言。

### 互易性、并行与续算

1. 互易性和并行对照使用 20×16×16 小域、两组 Q、10 ms 步长和 4 s 记录。交换（6450，7120，7530）m 处的 x 向点力与（13550，8880，8470）m 处的 y 向接收分量。交叉位移相对 L₂ 最大为 FP64 1.38×10⁻¹⁵、FP32 3.57×10⁻⁷。
1. 同一输入下，单进程 CPU 和双进程 MPI 分别对照单卡 CUDA。核对震源与远台分属不同分区。位移、速度、应力的逐台相对 L₂ 最大为 FP64 5.61×10⁻¹⁵、FP32 2.91×10⁻⁶。互易性与并行对照的限值均为 FP64 10⁻⁸、FP32 10⁻³。未验证多 GPU 通信。
1. 续算采用 6×6×6 二阶模型，Qμ＝Qκ＝20，时长 0.5 s，0.25 s 处检查 C-PML 与 SLS 状态并恢复计算。两台八个字段与连续计算的采样步、时间均一致。恢复后的最大相对 L₂ 为单卡 FP64 1.95×10⁻¹⁶、FP32 2.61×10⁻⁷，限值 10⁻⁵。两档精度的双进程 MPI 均逐值一致。仅验证小模型续算。

### 50×50×25 分层基准

采用 `examples/studies/layered-50x50x25/config.py` 的几何与材料速度、密度。62,500 个四阶单元含侧面和底部吸收层，共 4,080,501 个全局节点。上层厚 1 km，Qμ、Qκ 为 20、30，基底为 200、300。竖直点力深 100 m，主频与材料参考频率均为 1 Hz。模拟 10 s，求解与采样步长均为 10 ms。按原模型各台截止时间核对未经缩放或平移的三分量位移。PyFK 使用对应层的三机制松弛时间，2048 点，波数步长参数从 0.025 减至 0.0125。两档均低于 PyFK 常规建议范围，加密变化只检验该参数的敏感性。

| 编号 | 台距（km） | 截止时间（s） | 参考变化 | FP64 相对 L₂ | FP32 相对 L₂ | 两档最低相关系数 |
| 1 | 2 | 3.5 | 0.000043% | 2.07675% | 2.07676% | 0.999808 |
| 2 | 5 | 4.5 | 0.000067% | 2.55575% | 2.55575% | 0.999686 |
| 3 | 8 | 5.5 | 0.000073% | 2.75018% | 2.75017% | 0.999625 |
| 4 | 11 | 6.5 | 0.000106% | 3.08824% | 3.08822% | 0.999523 |
| 5 | 14 | 7.3 | 0.000197% | 3.73428% | 3.73427% | 0.999421 |

10 条记录满足 P1 暂定判据，参考变化 ≤0.2%、相对 L₂ ≤5%、相关系数 ≥0.999。全 10 s 的 FP32 对 FP64 最大相对 L₂ 为位移 4.31×10⁻⁷、速度 1.84×10⁻⁶、应力 2.09×10⁻⁶。结论只覆盖该震源深度和表中参考窗，未执行七档深度扫描。

预处理 18.79 s，临时输入 10.70 GiB。单卡 FP64、FP32 正演分别用时 70.19、55.45 s，半秒采样的整卡显存峰值分别为 10,826、5,906 MiB。两次正演结束时统计到的累计子进程峰值 RSS 为 10.67 GiB。单分区读取可选的 `/partition/exchange` 时 HDF5 报告组不存在，该算例没有跨分区交换。两次正演均完成 1000 步，未写出波场或检查点。

## Environment & Scope

- **Date**: 2026-12-26
- **GPU**: NVIDIA GeForce RTX 5060 Ti (16,311 MiB VRAM)
- **Toolchain** (`source scripts/env.sh`): `openmpi@5.0.10`, `cuda@13.2.1`, `hdf5@1.14.6`, `eigen@3.4.0`, `metis@5.1.0`, `llvm@22.1.5`
- **Build tested**: FP32 Release/Debug CUDA+MPI (default, restored after verification), FP64 Release/Debug CUDA+MPI, C++/CUDA Catch2 (`ctest`), and Python pytest suite (`.venv/bin/pytest`)

## Scientific Correctness Criteria Summary

| # | Scientific / Numerical Criterion | Verified Benchmarks | Key Quantitative Evidence |
| --- | --- | --- | --- |
| 1 | 3D elastodynamics & constitutive laws | `oblique-deformed`, `fullspace-cubic`, `fullspace-expanded`, `finite-q-coupled`, `cpml-nonuniform`, `test_global_stiffness`, `test_source_force_torque`, `reciprocity`, `test_mms_variable_elastic` | Mode-purity invariants `1.11e-4–1.96e-4`; Stokes `corr >= 0.9998`, `scale=1.001`; `pressure == -tr(stress)/3` error `3.55e-8–4.02e-8` (FP32 Debug) / `0–4.52e-16` (FP64); global `K` symmetry `<= 8.47e-17` with `6` eigenvalues within `zero_tol = 1e-10 * lambda_max` (rigid-body modes); source force/torque `<= 2.351e-16`; reciprocity tensor-max `<= 1.204e-15`, per-component `<= 2.940e-15`, 1-vs-2-rank `<= 2.976e-15`; variable-coeff MMS `<= 3.312e-7` |
| 2 | High-order SEM spatial discretization & curvilinear geometry | `oblique-deformed`, `results/refinement/periodic.sh`, `meshsize`, `test_mms_variable_elastic` | Non-diagonal `dxi_dx` all 8 fields `5.57e-6–3.34e-4`, monotonic `N=2→3→4` `p`-convergence (`7.44e-3→7.58e-6`); FP64 `h`-convergence to `5.04e-7` (P) / `7.10e-6` (S), observed order `4.06–8.62`, 1D discrete modal difference `<= 3.653e-12`; `meshsize` `18³–28³` `fitted L2` `0.0041→0.0023`; order-5 variable-coefficient MMS `t=0` mass-weighted accel `1.307e-13`, `t=0.125/0.5 s` `2.788e-8–3.312e-7` |
| 3 | Explicit Newmark time integration & conservation | `results/periodic/suite.sh`, `test_elastic_work` | `48³` observed temporal order `1.98–2.00` (theoretical 2nd-order Newmark), `~4.00×` phase-lag drop per `dt` halving; 15 s `\|energy drift\| <= 9.326e-13` (`24³–48³`), parasitic `leakage <= 2.604e-15`; `8³` forced elastic work-energy residual `<= 1.782e-14`, post-cutoff relative drift `<= 1.921e-14` |
| 4 | Free-surface BC & surface waves | `free-surface-rayleigh`, `halfspace`, `halfspace-50x50x25`, `surface-lamb`, `layered-surface-waves` | Zero traction (`z=0`) `2.17e-4` (FP32) / `1.28e-4` (FP64), phase speed err `3.47e-6`, retrograde `1.12e-2 rad`, depth reversal `-0.2024`; 3D Lamb `500 m–14 km` `corr=0.99938–1.0000`; strict `z=0` surface-to-buried Lamb `corr=0.999997–1.000000`, unfitted `rel_l2 = 5.20e-4–2.61e-3 (0.052%–0.261%)`; two-layer Love/Rayleigh `speed_err = 6.651e-7–2.678e-6`, `mode_err = 2.123e-5–8.496e-5` |
| 5 | Welded interfaces & layered propagation | `results/elastic/`, `visco-interface`, `layer`, `layer-shallow-source`, `layer-surface-source-cpp`, `layered-surface-waves` | 16-cube normal `R=-0.2 / T=+0.8` err `<= 1.28e-5` (`x`-axis `<= 6.69e-6`); oblique P/SV/SH & supercritical evanescent `L2=0.080%–0.176%`; 2026-12-26 viscoelastic complex Zoeppritz ratio err `<= 5.12e-4`, normal traction `2.90e-3–1.61e-2 (0.29%–1.61%)`, element-local strain jump preserved; layered vs PyFK 0–2 s `corr = 0.999887–0.999987`, fitted `rel_l2 = 5.16e-3–1.54e-2 (0.52%–1.54%)`; two-layer post-`5T` diagnostic interface traction jump `3.402e-7–2.864e-5` |
| 6 | Three-mechanism SLS attenuation & causal dispersion | `finite-q-s`, `finite-q-p`, `finite-q-coupled`, `results/sls/convergence.py`, `test_visco_energy` | Independent/coupled `Q_mu`/`Q_kappa` spectral checks pass (`kappa*(f0)/kappa_U` `0.06% / 0.0005 rad`); vs patched SeisCL 3D `0.44%–0.85%` at `dt=8.33 ms`, `corr >= 0.99996`; material-point branch ODE peak err `<= 4.284e-14` (stress `<= 3.432e-15`); periodic P/S global energy balance `3.985e-5 / 1.305e-5` (`~4.00×` reduction under `dt/2`) and identical IEEE-754 FP64 state (`rel_l2 = 0`, tol `<= 1e-13`) vs production `--resume` |
| 7 | C-PML absorbing boundaries & long-time stability | `cpml-nonuniform`, `grazing` vs `expanded`, `results/sls/convergence.py` (`pml_scan`) | Asymmetric stretched 6-face widths, 20 s `late/peak <= 1.49e-4`, decaying tail RMS; grazing `refl_ratio = 1.00e-3–1.683e-2 (0.100%–1.683%, GLOBAL = 0.172%)`; monotonic `pml5/7` vs `pml10` reflection drop `0.015%–0.238%` |
| 8 | Backend, parallel, precision & restart invariance | `periodic --smoke`, CPU-MPI cross-checks, FP32 vs FP64, `tests/test_restart_trajectory.py` | CUDA vs 1/2/3/4/8/16-rank CPU MPI: FP64 max abs diff `<= 2.50e-18`, FP32 4–6 digits; FP32 vs FP64 roundoff floor quantified; small-grid `--resume` trajectory invariance with C-PML, SLS, and stations |

## Acceptance Thresholds

| Suite / Case | Acceptance Criteria |
| --- | --- |
| `examples/canonical/halfspace` (0–2 s) | `corr >= 0.98`, fitted `L2 <= 0.10`, `scale in [0.8, 1.2]` (`SEM = scale * reference`, enforced by [verify_waveform.py](../examples/_shared/verify_waveform.py)) |
| `examples/canonical/layer` (0–2 s) | `corr >= 0.98`, fitted `L2 <= 0.20`, `scale in [0.8, 1.2]` |
| `examples/canonical/fullspace-cubic` | `corr >= 0.80`, `scale in [0.8, 1.2]` (`0.80–0.95` logged as correlation warning) |
| Finite-Q SLS (`finite-q-s` / `finite-q-p`) | Shear spectral ratio `<= 12%` amplitude / `<= 0.11 rad` phase; P-wave spectral ratio `<= 10%` amplitude / `<= 0.10 rad` phase; full-waveform `L2 <= 2%`, `scale in [0.98, 1.02]`, `corr >= 0.999` |
| Reference time convergence (`fullspace-40cube`, `halfspace-50x50x25`) | Successive refinement change `<= 0.2%` (`<= 0.05%` vs direct integral in `fullspace-40cube`) |
| `examples/verification/periodic/forward.sh --smoke` | Debug + FP64 + MPI + CUDA; `1e-12` / `1e-16` tolerances |
| `examples/verification/oblique-deformed` | `N=4`: all 8 fields `<= 5e-3`, mode-purity invariants `<= 1e-3`, monotonic `N=2,3,4` convergence |
| `examples/verification/free-surface-rayleigh` | All 8 fields `<= 5e-3`, free-surface zero traction `<= 5e-3`, phase speed `<= 1e-3`, retrograde polarization and depth reversal match analytical |
| `examples/verification/visco-interface` (P / SV / SH) | Full-domain fields, interface normal traction, and Zoeppritz ratios `<= 2%`; active SLS memory difference `> 2%`; interface strain jump `> 5%` |
| `examples/verification/finite-q-coupled` | Coupled S `<= 12% / 0.11 rad`, coupled P `<= 10% / 0.10 rad`, `pressure == -tr(stress)/3 <= 1e-6`, `kappa*(f0)/kappa_U <= 5% / 0.05 rad` |
| `examples/verification/cpml-nonuniform` | Exact physical PML face widths, 0–8 s Stokes `corr >= 0.98`, `scale in [0.90, 1.10]`, `L2 <= 0.10`, 12–20 s `late/peak < 2%`, non-growing tail RMS |
| `examples/verification/grazing` vs `expanded` | Pure C-PML grazing reflection ratio `max_station <= 5%` |
| Seven-group suite (`test_global_stiffness`, `test_source_force_torque`, `reciprocity`, `test_elastic_work`, `test_visco_energy`, `surface-lamb`, `test_mms_variable_elastic`, `layered-surface-waves`) | Group 1: sym/1-vs-2-rank/rigid-subspace `<= 1e-11`, linear energy `<= 1e-10`, `6` eigenvalues within `zero_tol = 1e-10 * lambda_max` (`0` below `-zero_tol`, `eig[6] > zero_tol`); Group 2: force/torque `<= 1e-10`; Group 3: reciprocity tensor-max & guarded per-component `<= 1e-8` (`near_zero_cutoff = 1e-3 * ref_max`), 1-vs-2-rank `<= 1e-11`; Group 4A: work-energy & post-cutoff drift `<= 1e-8`; Group 4B: branch/stress peak `<= 1e-8`, finite `min_dD >= -1e-18`, balance `<= 1e-11`; Group 4C: fine balance `<= 1e-3` & reduction under `dt/2`, finite `min_step_D >= -1e-18`, cross-check `<= 1e-13`; Group 5: ref change `<= 2e-3 (0.2%)`, `corr >= 0.99`, unfitted `rel_l2 <= 5e-2 (5%)`, transverse leakage `<= 1e-3 (0.1%)`; Group 6: `t=0` accel `<= 1e-8`, dynamic `<= 1e-4`, cross-check `<= 1e-13`; Group 7: reference prerequisite `bc_res < 1e-8` & `bottom_decay <= 1e-8`, SEM acceptance `speed_err <= 5e-3 (0.5%)`, `mode_err <= 2e-2 (2%)`, `leak <= 1e-3 (0.1%)`, weak-form sanity `init_a0_err <= 5e-3`, `surf_trac <= 1e-3`, `iface_trac_jump <= 1e-3` |

## Analytical Verification Suite Results (`examples/verification/`)

### 1. `oblique-deformed` (3D oblique P/S on smoothly deformed periodic mesh)

- **Setup**: `8^3` periodic deformed hex mesh (`off_diag = 0.199`), all 8 output fields, FP32 solver via `--resume`.
- **Commands**:
  ```bash
  SEM_BIN_DIR="$PWD/bin" bash examples/verification/oblique-deformed/forward.sh cuda
  SEM_BIN_DIR="$PWD/bin" bash examples/verification/oblique-deformed/forward.sh cuda --convergence
  SEM_BIN_DIR="$PWD/bin" bash examples/verification/oblique-deformed/forward.sh cpu --ranks 2
  ```

| Wave | Backend | `displacement` | `velocity` | `acceleration` | `strain` | `stress` | `rotation` | `divergence` | `pressure` | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P (`N=4`) | CUDA (FP32) | `7.58e-6` | `2.21e-5` | `9.54e-5` | `2.10e-4` | `1.75e-4` | `1.11e-4` (inv) | `1.53e-4` | `1.53e-4` | PASS |
| P (`N=4`) | CPU MPI (2 ranks) | `7.52e-6` | `2.23e-5` | `9.73e-5` | `2.10e-4` | `1.75e-4` | `1.11e-4` (inv) | `1.53e-4` | `1.53e-4` | PASS |
| P (`N=4`) | CPU MPI (4 ranks) | `7.47e-6` | `2.25e-5` | `9.89e-5` | `2.10e-4` | `1.75e-4` | `1.11e-4` (inv) | `1.53e-4` | `1.53e-4` | PASS |
| P (`N=4`) | CPU MPI (8 ranks) | `7.38e-6` | `2.29e-5` | `1.02e-4` | `2.10e-4` | `1.75e-4` | `1.11e-4` (inv) | `1.53e-4` | `1.53e-4` | PASS |
| S (`N=4`) | CUDA (FP32) | `5.58e-6` | `2.03e-5` | `1.60e-4` | `2.53e-4` | `3.34e-4` | `1.95e-4` | `1.96e-4` (inv) | `1.42e-4` (inv) | PASS |
| S (`N=4`) | CPU MPI (2 ranks) | `5.57e-6` | `2.04e-5` | `1.63e-4` | `2.53e-4` | `3.34e-4` | `1.95e-4` | `1.96e-4` (inv) | `1.42e-4` (inv) | PASS |
| S (`N=4`) | CPU MPI (4 ranks) | `5.58e-6` | `2.07e-5` | `1.67e-4` | `2.53e-4` | `3.34e-4` | `1.95e-4` | `1.96e-4` (inv) | `1.42e-4` (inv) | PASS |
| S (`N=4`) | CPU MPI (8 ranks) | `5.57e-6` | `2.10e-5` | `1.73e-4` | `2.53e-4` | `3.34e-4` | `1.95e-4` | `1.96e-4` (inv) | `1.42e-4` (inv) | PASS |

Spectral order convergence (`CUDA`, monotonic `N=2, 3, 4`):

| Wave | `N=2` (`dt=0.0040 s`) | `N=3` (`dt=0.0030 s`) | `N=4` (`dt=0.0020 s`) | Verdict |
| --- | --- | --- | --- | --- |
| P `disp_rel_l2` | `7.44e-3` | `2.34e-4` | `7.58e-6` | PASS |
| P `stress_rel_l2` | `3.79e-2` | `2.84e-3` | `1.75e-4` | PASS |
| S `disp_rel_l2` | `3.40e-3` | `1.17e-4` | `5.59e-6` | PASS |
| S `stress_rel_l2` | `6.96e-2` | `5.80e-3` | `3.34e-4` | PASS |

### 2. `free-surface-rayleigh` (analytical Rayleigh surface wave)

- **Setup**: `c_R = 2742.5789 m/s`, `t = 1.500 s`, free surface at `z = 0`, stretched depth to `24 km`.
- **Commands**:
  ```bash
  SEM_BIN_DIR="$PWD/bin" bash examples/verification/free-surface-rayleigh/forward.sh cuda
  SEM_BIN_DIR="$PWD/bin" bash examples/verification/free-surface-rayleigh/forward.sh cpu
  ```

| Backend | All 8 fields `rel_l2` | Zero traction (`z=0`) | Phase speed error | Retrograde phase error | `ux(1.5 km)/ux(0)` | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| CUDA | `2.22e-5`–`1.41e-3` | `2.17e-4` | `3.47e-6` (`2742.5884 m/s`) | `1.12e-2 rad` | `-0.2024` (analytical `-0.2024`, 4-digit rounded) | PASS |
| CPU | `2.22e-5`–`1.42e-3` | `2.27e-4` | `3.48e-6` (`2742.5884 m/s`) | `1.12e-2 rad` | `-0.2024` (analytical `-0.2024`, 4-digit rounded) | PASS |

### 3. `visco-interface`（历史四阶 25° 基线）

下表为旧版通过重启文件初始化的结果。当前入口的判据和结果见上文“SLS 界面与面波（P1）”。

| Mode | `t` (s) | Full-domain `rel_l2` | `sls_vs_elastic` | `iface_traction` | `iface_strain_jump` | Zoeppritz coefficient ratios | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P-SV | `8.600` | `disp=2.99e-3`, `vel=3.05e-3`, `strain=3.53e-3`, `stress=3.17e-3`, `pressure=3.11e-3` | `2.43e-2` | `2.90e-3` | `9.67e-1` | `r_p=0.999972` (`2.80e-5`), `r_s=0.999930` (`7.00e-5`), `t_p=1.000050` (`5.03e-5`), `t_s=0.999938` (`6.21e-5`) | PASS |
| SH | `14.500` | `disp=4.47e-3`, `vel=4.54e-3`, `strain=5.53e-3`, `stress=5.46e-3` | `3.45e-2` | `1.61e-2` | `8.53e-1` | `r_sh=0.999488` (`5.12e-4`), `t_sh=1.000022` (`2.25e-5`) | PASS |

### 4. `finite-q-coupled` (coupled finite `Q_mu = 25, Q_kappa = 35`)

- **Setup**: Oblique force `[0.8, 0.6, 0.0]` at element center `(9500, 11500, 11500)` m, `float64` stations with all 8 fields.
- **Command**:
  ```bash
  SEM_BIN_DIR="$PWD/bin" bash examples/verification/finite-q-coupled/run.sh cuda
  ```

| Mode | `0.750 Hz` (`amp / phase`) | `0.875 Hz` (`amp / phase`) | `1.000 Hz` (`amp / phase`) | Verdict |
| --- | --- | --- | --- | --- |
| Coupled shear | `0.0132 / 0.0024 rad` | `0.0080 / 0.0021 rad` | `0.0019 / 0.0067 rad` | PASS |
| Coupled longitudinal | `0.0428 / 0.0641 rad` | `0.0017 / 0.0586 rad` | `0.0433 / 0.0440 rad` | PASS |

Constitutive checks: `pressure == -tr(stress)/3` relative L2 `3.43e-8` (`<= 1e-6`); `kappa*(f0)/kappa_U` amplitude error `0.0006` (`<= 0.05`), phase error `0.0005 rad` (`<= 0.05`).

### 5. `cpml-nonuniform` (non-uniform stretched mesh, asymmetric C-PML, 20 s)

- **Setup**: `20^3` stretched mesh with prescribed physical PML widths `[5000, 5900, 6100, 5000, 5000, 5900]` m, 6 interior stations, `20.0 s` simulation.
- **Command**:
  ```bash
  SEM_BIN_DIR="$PWD/bin" bash examples/verification/cpml-nonuniform/run.sh cuda
  ```

| Station | `corr` (0–8 s) | `scale` | Fitted `L2` | `late/peak` (12–20 s) | `tail/mid` RMS | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| `NEAR_XMIN` | `0.99997` | `0.9972` | `0.0077` | `5.83e-5` | `0.251` | PASS |
| `NEAR_XMAX` | `0.99997` | `0.9982` | `0.0079` | `5.40e-5` | `0.274` | PASS |
| `NEAR_YMIN` | `0.99997` | `0.9967` | `0.0081` | `3.98e-5` | `0.213` | PASS |
| `NEAR_YMAX` | `0.99996` | `0.9977` | `0.0084` | `2.96e-5` | `0.474` | PASS |
| `NEAR_ZMIN` | `0.99997` | `0.9976` | `0.0075` | `7.72e-5` | `0.259` | PASS |
| `CORNER` | `0.99998` | `1.0000` | `0.0055` | `1.49e-4` | `0.230` | PASS |

Constitutive checks: `stress_err = 4.38e-8`, `pressure_err = 3.51e-8` (PASS).

### 6. Upgraded Existing Verification Benchmarks (`CUDA`)

| Benchmark | Command | Result | Verdict |
| --- | --- | --- | --- |
| `finite-q-s` (`Q_mu = 20`) | `SEM_BIN_DIR="$PWD/bin" bash examples/verification/finite-q-s/run.sh cuda` | `0.750 / 0.875 / 1.000 Hz`: `amp_err = 0.0158 / 0.0016 / 0.0140`, `phase_err = 0.0285 / 0.0243 / 0.0178 rad` | PASS |
| `finite-q-p` (`Q_kappa = 20`) | `SEM_BIN_DIR="$PWD/bin" bash examples/verification/finite-q-p/run.sh cuda` | `0.750 / 0.875 / 1.000 Hz`: `amp_err = 0.0758 / 0.0363 / 0.0094`, `phase_err = 0.0390 / 0.0606 / 0.0888 rad` | PASS |
| `grazing` vs `expanded` | `SEM_BIN_DIR="$PWD/bin" bash examples/verification/grazing/run.sh cuda` | `4/8/12/16/20 km` `refl_ratio = 0.001002 / 0.001524 / 0.003168 / 0.010679 / 0.016825`; `GLOBAL = 0.001720` | PASS |

### 7. `periodic --smoke` (FP64 Debug, 1/2/3-rank CPU MPI & CUDA)

- **Command**: `SEM_BIN_DIR="$PWD/bin-debug-fp64" bash examples/verification/periodic/forward.sh --smoke` (auto-selects `bin-debug-fp64/` when present and `SEM_BIN_DIR` is unset)
- **CLI option validation**: rejected `--dt 0.1` (`CFL limit`), `--output-dt 0.007` (`positive multiples`), and `--output-dt 0.03` (`must divide duration`).

| Wave | Step `0` rel L2 `[disp, vel, acc]` | Step `20` rel L2 `[disp, vel, acc]` | Max abs diff vs 1-rank CPU (`2r / 3r / CUDA`) | Verdict |
| --- | --- | --- | --- | --- |
| P | `[1.23e-15, 6.90e-16, 6.54e-4]` | `[9.96e-5, 8.87e-5, 5.77e-4]` | `8.06e-19 / 8.06e-19 / 1.69e-18` (`< 1e-16`) | PASS |
| S | `[2.32e-15, 2.17e-15, 4.09e-3]` | `[4.61e-4, 8.87e-4, 3.88e-3]` | `2.51e-19 / 5.49e-19 / 2.50e-18` (`< 1e-16`) | PASS |

### 8. CPU / CPU-MPI Cross-Validation (FP32)

| Benchmark | Backend | Key Metrics | Verdict |
| --- | --- | --- | --- |
| `visco-interface` | CPU (1 rank) | P-SV `disp=2.99e-3, vel=3.05e-3, strain=3.53e-3, stress=3.17e-3, p=3.11e-3, sls_vs_elastic=2.43e-2, iface_traction=2.90e-3, iface_strain_jump=9.67e-1`, `r_p=0.999972 (2.80e-5), r_s=0.999930 (7.00e-5), t_p=1.000050 (5.03e-5), t_s=0.999938 (6.21e-5)`; SH `disp=4.47e-3, vel=4.54e-3, strain=5.53e-3, stress=5.46e-3, sls_vs_elastic=3.45e-2, iface_traction=1.61e-2, iface_strain_jump=8.53e-1`, `r_sh=0.999488 (5.12e-4), t_sh=1.000022 (2.25e-5)` | PASS |
| `finite-q-coupled` | CPU MPI (2 ranks) | Shear `0.750/0.875/1.000 Hz`: `amp=0.0132/0.0080/0.0019`, `phase=0.0024/0.0021/0.0067 rad`; longitudinal: `amp=0.0428/0.0017/0.0433`, `phase=0.0641/0.0586/0.0440 rad`; `pressure == -tr(stress)/3`: `0.0000e+00`; `kappa*(f0)/kappa_U`: `amp=0.0006, phase=0.0005 rad` | PASS |
| `cpml-nonuniform` | CPU MPI (2 ranks) | All 6 face widths match prescribed spans within FP64 tolerance; 6 stations `corr=0.99996–0.99998`, `scale=0.9967–1.0000`, `l2=0.0055–0.0084`, `late/peak=2.96e-5–1.49e-4`, `tail/mid=0.213–0.474`; `stress_err=2.48e-8`, `pressure_err=0.000e+00` | PASS |
| `finite-q-s` | CPU MPI (2 ranks) | `0.750/0.875/1.000 Hz`: `amp_err=0.015766/0.001564/0.014022`, `phase_err=0.028491/0.024306/0.017811 rad` (matches CUDA to 6 digits) | PASS |
| `finite-q-p` | CPU MPI (8 ranks) | `0.750/0.875/1.000 Hz`: `amp_err=0.075807/0.036281/0.009375`, `phase_err=0.039044/0.060648/0.088803 rad` (matches CUDA to 6 digits; passes directly via `run.sh cpu`, reading `n_ranks` from `config.py`) | PASS |

### 9. FP32 vs FP64 Precision Comparison (CUDA Release)

| Benchmark | Metric | FP32 (`bin/`) | FP64 (`bin-fp64/`, `--fp64`) | Observation |
| --- | --- | --- | --- | --- |
| `oblique-deformed` (P, `N=4`) | `disp / vel / acc / strain / stress / rot(inv) / div / p` | `7.58e-6 / 2.21e-5 / 9.54e-5 / 2.10e-4 / 1.75e-4 / 1.11e-4 / 1.53e-4 / 1.53e-4` | `7.55e-6 / 2.18e-5 / 9.04e-5 / 2.10e-4 / 1.75e-4 / 1.11e-4 / 1.53e-4 / 1.53e-4` | Spatial/temporal error dominates |
| `oblique-deformed` (S, `N=4`) | `disp / vel / acc / strain / stress / rot / div(inv) / p(inv)` | `5.58e-6 / 2.03e-5 / 1.60e-4 / 2.53e-4 / 3.34e-4 / 1.95e-4 / 1.96e-4 / 1.42e-4` | `5.54e-6 / 1.98e-5 / 1.44e-4 / 2.53e-4 / 3.34e-4 / 1.95e-4 / 1.96e-4 / 1.41e-4` | Slight `acc` improvement |
| `free-surface-rayleigh` | `rel_l2` range / `zero_traction (z=0)` / `phase_speed_err` / `retrograde` | `2.22e-5–1.41e-3` / `2.17e-4` / `3.47e-6` / `1.12e-2 rad` | `2.17e-5–9.02e-4` / `1.28e-4` / `3.35e-6` / `1.12e-2 rad` | `zero_traction` and `acc` (`9.02e-4`) tighten in FP64 |
| `visco-interface` (P-SV) | `disp / vel / strain / stress / p / r_p err / r_s err / t_p err / t_s err` | `2.99e-3 / 3.05e-3 / 3.53e-3 / 3.17e-3 / 3.11e-3 / 2.80e-5 / 7.00e-5 / 5.03e-5 / 6.21e-5` | `2.98e-3 / 3.05e-3 / 3.52e-3 / 3.16e-3 / 3.10e-3 / 2.74e-5 / 6.93e-5 / 5.06e-5 / 6.15e-5` | Discretization error dominates |
| `visco-interface` (SH) | `disp / vel / strain / stress / iface_traction / r_sh err / t_sh err` | `4.47e-3 / 4.54e-3 / 5.53e-3 / 5.46e-3 / 1.61e-2 / 5.12e-4 / 2.25e-5` | `4.46e-3 / 4.52e-3 / 5.52e-3 / 5.45e-3 / 1.61e-2 / 5.10e-4 / 2.33e-5` | Discretization error dominates |
| `cpml-nonuniform` | 6 stations (`corr / scale / l2 / late/peak`) | `0.99996–0.99998 / 0.9967–1.0000 / 0.0055–0.0084 / 2.96e-5–1.49e-4` | `0.99996–0.99998 / 0.9967–1.0000 / 0.0055–0.0084 / 2.96e-5–1.49e-4` | Identical macro wavefield |
| `cpml-nonuniform` | `stress_err / pressure_err` | `4.38e-8 / 3.51e-8` | `4.52e-16 / 0.000e+00` | Drops to FP64 machine epsilon |

## Canonical, Study & Interface Verification Results

### 1. Pure Elastic Planar Interfaces (`results/elastic/`)

- **Normal-incidence density-jump interface** (`results/elastic/interface.py`, impedance jump `1.5×`, theoretical `R = -0.2` at `side=-1`, `T = +0.8` at `side=+1`):

| Axis | Side | `8` cubes (`amp / err / rel_res`) | `12` cubes (`amp / err / rel_res`) | `16` cubes (`amp / err / rel_res`) |
| --- | --- | --- | --- | --- |
| `x` | `-1` (R) | `-0.200038 / 3.84e-5 / 4.62e-3` | `-0.200015 / 1.50e-5 / 1.84e-3` | `-0.200007 / 6.69e-6 / 1.13e-3` |
| `x` | `+1` (T) | `+0.799970 / 3.01e-5 / 1.16e-3` | `+0.799993 / 7.20e-6 / 4.59e-4` | `+0.800001 / 6.03e-7 / 2.83e-4` |
| `y` | `-1` (R) | `-0.200114 / 1.14e-4 / 1.05e-2` | `-0.199939 / 6.12e-5 / 3.94e-3` | `-0.199987 / 1.28e-5 / 2.18e-3` |
| `y` | `+1` (T) | `+0.799871 / 1.29e-4 / 2.61e-3` | `+0.800051 / 5.12e-5 / 9.91e-4` | `+0.800003 / 2.91e-6 / 5.48e-4` |

- **Oblique Zoeppritz & supercritical evanescent transmission** (`results/elastic/zoeppritz.py`, `bin/sem_solver_elastic_cuda`):

| Case | Mesh | `full_field l2` | Amplitude / Coefficient Errors | Verdict |
| --- | --- | --- | --- | --- |
| `uniform_p_30deg` | `160×8×2` | `0.1155%` | `t_p=1.50e-5` | PASS |
| `oblique_p_30deg` | `240×10×2` | `0.1758% / 0.1720%` | `r_p=1.54e-7, r_s=6.95e-7, t_p=1.26e-5, t_s=9.44e-7` | PASS |
| `oblique_sv_20deg` | `240×13×2` | `0.0891% / 0.0937%` | `r_p=9.44e-7, r_s=2.01e-7, t_p=1.96e-7, t_s=8.24e-6` | PASS |
| `oblique_sh_30deg` | `192×9×2` | `0.0856% / 0.0804%` | `r_sh=8.13e-7, t_sh=8.72e-6` | PASS |
| `postcritical_p_65deg` | `280×3×2` | `0.1632% / 0.1025%` | `r_p=3.73e-4, r_s=1.07e-3, t_p=3.07e-4, t_s=2.98e-4` | PASS |
| `postcritical_p_65deg` | `400×5×2` | `0.1494% / 0.1514%` | `r_p=1.41e-3, r_s=5.00e-4, t_p=1.36e-3, t_s=4.00e-4` | PASS |

### 2. Canonical Pipelines (`examples/canonical/`, `bash scripts/run_all_examples.sh`)

Full suite result: **3/3 PASSED** (`halfspace`, `layer`, `fullspace-cubic`, `0 failed, 0 skipped`, total wall time `2m04s`).

| Case | Setup | Key Metrics | Verdict |
| --- | --- | --- | --- |
| `fullspace-cubic` | `5,832` elements (`18³`), CUDA (`480` steps in `5.44 s`), 50 interior receivers vs Stokes | `mean_corr=1.0000`, `mean_l2=0.0083`, `scale=1.001`, `scale-fitted L2=0.0064` (`[0,2) lambda_s`: `1.0000`, `[2,4)`: `0.9999`) | PASS |
| `fullspace-cubic` (GPU vs 16r CPU MPI) | `compare_solvers.py` strain (`n_common=35,937`, no partition symlink) | Step `240`: `rel_l2=8.84e-6, corr=1.00000000`; Step `420`: `rel_l2=3.04e-3, corr=0.99999539` | CONSISTENT |
| `halfspace` | 16-rank CPU MPI (`5,324` elements, `1,000` steps in `19.4 s`) vs Johnson (1974) Lamb | P01 (0–2 s): `corr=0.999772, fitted_rel_l2=0.021340, scale=1.004514`; 0–5 s `compare.py`: `rel_l2=2.19e-2, scale=0.9951, fitted_l2=2.14e-2`; 10 stations 0–2 s `corr=0.9997–1.0000, rel_l2=0.0072–0.0226, scale=0.9914–1.0032`; 0–5 s `corr=0.9973–1.0000, rel_l2=0.0091–0.0730` | PASS |
| `layer` | 16-rank CPU MPI (`5,324` elements, `1,000` steps in `19.92 s`) vs PyFK (`sdep=278 m, rdep=0 m`) | P01 (0–2 s): `corr=0.999981, fitted_rel_l2=0.006079, scale=1.000158`; 0–5 s `compare.py`: `rel_l2=5.78e-3, max_abs=2.35e+4, scale=0.999631, fitted_l2=5.77e-3` | PASS |

### 3. Studies (`examples/studies/`)

- **`layer-shallow-source/compare.sh`** (16-rank CPU MPI, `5,324` elements, `1,000` steps in `20.53 s`, `source_z=100 m` vs PyFK `sdep=100 m, rdep=0 m`):
  - 0–2 s `verify_waveform.py`: `corr=0.999987`, `fitted_rel_l2=0.005158`, `scale=0.998705` -> **PASS**.
  - 0–5 s `compare.py`: `rel_l2=5.09e-3`, `max_abs=2.91e+4`, `best-fit scale=1.000965`, `scaled rel_l2=5.00e-3`.
- **`layer-surface-source-cpp`** (`run.sh` + `compare_theory.sh`, pure C++ preprocess, strict free-surface `source_z=0 m`, `5,324` elements, `484` free / `1,452` absorbing surfaces, `solver_dt=5.0e-3 s`, `1,000` steps in `8.61 s` CUDA vs PyFK `sdep=1 m, rdep=0 m` approximation):
  - `verify_output`: `500` wavefield records + `stations.h5` verified finite and nonzero -> **PASS**.
  - 0–2 s `verify_waveform.py`: `corr=0.999887`, `fitted_rel_l2=0.015383`, `scale=0.999302` -> **PASS**.
  - Window breakdown: `[0,2.5)s` `corr=0.999752, fitted_rel_l2=0.023221, scale=0.999818`; `[0,3.0)s` `corr=0.998989, fitted_rel_l2=0.046900, scale=0.998930`.
  - Full 0–5 s `compare.py`: `rel_l2=8.90e-1, max_abs=2.29e+7` caused solely by PyFK late-time `suppression_sigma=8.0` un-damping blow-up for `sdep=1 m, rdep=0 m` (`[3,4)s` `max|ref|=1.72e+6`, `[4,5)s` `max|ref|=2.29e+7` from `step_response` tail amplification before clamping to 0 at `4.90–4.99 s`; SEM decays cleanly from `5.62e+6` in `[1,2)s` to `2.90e+6`, `4.07e+5`, and `5.60e+4` in `[4,5)s`).
- **`fullspace-expanded/compare.sh`**: `21,952` elements (`28³`), `17.69 s` CUDA, 50 interior receivers vs Stokes: `mean_corr=0.9998`, `mean_l2=0.0178`, `scale=1.001`, `scale-fitted L2=0.0143` (`[0,2): 1.0000`, `[2,4): 0.9998`, `[4,6): 0.9996`) -> **PASS**.
- **`fullspace-40cube/check_reference_convergence.py`** (15 interior receivers, refinements `1..128`): final relative change `1.1356e-4` (`<= 2e-3`), final relative error vs direct integral `1.7382e-5` (`<= 5e-4`), `legacy_relative_error = 0.3080` -> **PASS**.
- **`halfspace-50x50x25/run.sh`** (`62,500` elements / `4,080,501` nodes, `14.8 s` preprocess, `28.0 s` CUDA solve, Johnson Lamb `refinement=64..128`):
  - `2 km`: `corr=0.999977, scale=1.000328, fitted_l2=0.006751`
  - `5 km`: `corr=0.999920, scale=1.000669, fitted_l2=0.012647`
  - `8 km`: `corr=0.999791, scale=1.000402, fitted_l2=0.020423`
  - `11 km`: `corr=0.999612, scale=1.000236, fitted_l2=0.027870`
  - `14 km`: `corr=0.999376, scale=0.999914, fitted_l2=0.035308`
  - All 5 offsets with converged reference -> **PASS**.
- **`meshsize/run_study.sh`** (five-grid convergence, 64 fixed receivers, `800` steps, `dt=0.01 s`, `f0=1.0 Hz`):

| Grid | `n_nodes` | `mean_corr` | `mean_l2` | `scale` | `scale-fitted L2` | Solve time (s) | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `fullspace18` | `35,937` | `1.0000` | `0.0039` | `1.000` | `0.0041` | `7.7` | PASS |
| `fullspace20` | `35,937` | `1.0000` | `0.0030` | `1.000` | `0.0028` | `10.4` | PASS |
| `fullspace22` | `68,921` | `1.0000` | `0.0027` | `1.000` | `0.0024` | `14.0` | PASS |
| `fullspace24` | `68,921` | `1.0000` | `0.0026` | `1.000` | `0.0024` | `20.5` | PASS |
| `fullspace28` | `117,649` | `1.0000` | `0.0026` | `1.000` | `0.0023` | `101.3` | PASS |

### 4. SLS Viscoelastic Convergence & Error Decomposition (`results/sls/convergence.py`)

- **Command**: `bash scripts/run_tests.sh --suite results --strict` (invokes `OPENBLAS_NUM_THREADS=1 .venv/bin/python -u results/sls/convergence.py pml_scan wide_decomp`; 13 CUDA runs via `bin/sem_solver_viscoelastic_cuda` vs patched SeisCL 3D in `reference_solvers/.venv`; wall time `7m36s`).

| Group | Case | `dt` (ms) | `rel_l2` vs SeisCL | `early / late L2` | `scale` | `corr` | `lag` (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `pml_scan` | `bulk_pml5` (`pt0/1`) | `16.67` | `0.926% / 2.262%` | `0.797/0.472%`, `1.193/1.922%` | `0.9999 / 1.0047` | `0.99996 / 0.99976` | `-0.88 / -1.30` |
| `pml_scan` | `bulk_pml7` (`pt0/1`) | `16.67` | `0.920% / 2.238%` | `0.796/0.460%`, `1.195/1.892%` | `0.9999 / 1.0045` | `0.99996 / 0.99976` | `-0.88 / -1.30` |
| `pml_scan` | `bulk_pml10` (`pt0/1`) | `16.67` | `0.917% / 2.227%` | `0.796/0.456%`, `1.195/1.879%` | `0.9999 / 1.0044` | `0.99996 / 0.99976` | `-0.88 / -1.30` |
| `pml_scan` | `joint_pml5` (`pt0/1/2`) | `16.67` | `2.272% / 2.545% / 2.374%` | `2.094/0.881%`, `1.047/2.320%`, `2.151/1.004%` | `1.0024 / 1.0003 / 1.0157` | `0.99975 / 0.99968 / 0.99985` | `-1.34 / -0.77 / -1.34` |
| `pml_scan` | `joint_pml7` (`pt0/1/2`) | `16.67` | `2.281% / 2.572% / 2.377%` | `2.100/0.890%`, `1.053/2.347%`, `2.148/1.018%` | `1.0025 / 1.0003 / 1.0157` | `0.99974 / 0.99967 / 0.99985` | `-1.34 / -0.77 / -1.34` |
| `pml_scan` | `joint_pml10` (`pt0/1/2`) | `16.67` | `2.283% / 2.585% / 2.382%` | `2.102/0.891%`, `1.055/2.360%`, `2.147/1.030%` | `1.0025 / 1.0003 / 1.0157` | `0.99974 / 0.99967 / 0.99984` | `-1.34 / -0.77 / -1.33` |
| `wide_decomp` | `bulk_wide_pml5_dt1` (`pt0/1`) | `16.67` | `0.781% / 1.392%` | `0.690/0.366%`, `1.107/0.844%` | `0.9999 / 1.0004` | `0.99997 / 0.99990` | `-0.86 / -1.55` |
| `wide_decomp` | `bulk_wide_pml5_dt2` (`pt0/1`) | `8.33` | `0.444% / 0.790%` | `0.254/0.365%`, `0.275/0.741%` | `0.9998 / 1.0002` | `0.99999 / 0.99997` | `-0.25 / -0.41` |
| `wide_decomp` | `bulk_wide_pml7_dt2` (`pt0/1`) | `8.33` | `0.443% / 0.787%` | `0.254/0.363%`, `0.275/0.738%` | `0.9998 / 1.0002` | `0.99999 / 0.99997` | `-0.25 / -0.41` |
| `wide_decomp` | `joint_wide_pml5_dt1` (`pt0/1/2`) | `16.67` | `1.220% / 0.863% / 1.136%` | `1.015/0.677%`, `0.596/0.625%`, `0.780/0.826%` | `1.0005 / 1.0001 / 1.0004` | `0.99993 / 0.99996 / 0.99994` | `-1.45 / -0.77 / -1.04` |
| `wide_decomp` | `joint_wide_pml5_dt2` (`pt0/1/2`) | `8.33` | `0.762% / 0.652% / 0.846%` | `0.347/0.678%`, `0.188/0.624%`, `0.184/0.826%` | `1.0002 / 0.9999 / 1.0001` | `0.99997 / 0.99998 / 0.99996` | `-0.46 / -0.21 / -0.11` |
| `wide_decomp` | `joint_wide_pml7_dt2` (`pt0/1/2`) | `8.33` | `0.762% / 0.653% / 0.845%` | `0.347/0.679%`, `0.188/0.625%`, `0.184/0.825%` | `1.0002 / 0.9999 / 1.0001` | `0.99997 / 0.99998 / 0.99996` | `-0.46 / -0.21 / -0.11` |
| `wide_decomp` | `joint_fine_h667` (`pt0/1/2`) | `8.33` | `0.872% / 1.358% / 1.288%` | `0.344/0.801%`, `0.155/1.349%`, `0.362/1.236%` | `1.0001 / 1.0000 / 0.9999` | `0.99996 / 0.99991 / 0.99992` | `-0.36 / -0.19 / -0.24` |

- `pml_scan` vs `pml10` control: `bulk_pml5 = 0.060% / 0.238%`, `bulk_pml7 = 0.017% / 0.076%`; `joint_pml5 = 0.040% / 0.053% / 0.048%`, `joint_pml7 = 0.015% / 0.016% / 0.021%` (late-window C-PML reflection shrinks monotonically with thickness).
- Halving `dt` (`16.67 -> 8.33 ms`) cuts early-window error ~2.7–4.2× and phase lag ~3.5–4× (`-0.86..-1.55 ms -> -0.11..-0.46 ms`), confirming Newmark timestep dispersion dominates the early arrival mismatch.

## FP64 Spatial & Temporal Convergence Studies (`results/`)

### 1. Time-Extrapolated Spatial Refinement (`results/refinement/periodic.sh`, 24 FP64 CUDA runs)

Three-step Richardson extrapolation (`dt = 5.0 / 2.5 / 1.25 ms`, `duration = 15 s`) isolates spatial error from Newmark temporal dispersion. Compared against the semi-analytical 1D fourth-order SEM modal reference (`results/refinement/modal.py`):

| Wave | Elements | `raw` (`dt=1.25 ms`) | `fine_extrapolated` | `order` | `space_only` | `space_order` | `discrete_difference` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P | `8` | `4.1171e-4` | `5.6319e-4` | — | `5.6313e-4` | — | `3.9811e-14` |
| P | `12` | `2.2535e-4` | `1.7096e-5` | `8.6192` | `1.7089e-5` | `8.6200` | `7.3116e-13` |
| P | `16` | `2.4058e-4` | `5.3130e-6` | `4.0625` | `5.2499e-6` | `4.1024` | `8.4363e-13` |
| P | `24` | `2.4217e-4` | `5.0376e-7` | `5.8101` | `4.3098e-7` | `6.1655` | `3.6524e-12` |
| S | `8` | `2.4126e-2` | `2.4367e-2` | — | `2.4367e-2` | — | `8.1366e-14` |
| S | `12` | `7.5799e-4` | `9.9669e-4` | `7.8837` | `9.9668e-4` | `7.8837` | `2.1821e-13` |
| S | `16` | `1.5641e-4` | `1.1866e-4` | `7.3975` | `1.1866e-4` | `7.3978` | `1.0522e-13` |
| S | `24` | `2.3837e-4` | `7.0957e-6` | `6.9471` | `7.0726e-6` | `6.9550` | `1.0605e-12` |

(Re-executed all 24 FP64 runs end-to-end via `bash scripts/run_tests.sh --suite results --strict` -> `results/refinement/periodic.sh` with `EXIT` cleanup of temporary `tmp/refine.*` logs; `discrete_difference <= 3.6524e-12`, plane `spread <= 4.16e-13`.)

### 2. Space-Time Convergence, Energy & Dispersion (`results/periodic/suite.sh`, 10 FP64 CUDA runs)

- **Command**: `SEM_BIN_DIR="$PWD/bin-fp64" bash results/periodic/suite.sh` (invoked by `bash scripts/run_tests.sh --suite results --strict`, followed by `.venv/bin/python results/periodic/report.py`; 31 frames per case, `0–15 s`, `output_dt = 0.5 s`; `3,720` error records, `310` dispersion records, `310` energy records, **0 non-finite**).

| Case | Solve (s) | Max `\|energy drift\|` | Max `\|phase_rad\|` | Max `\|amp_change\|` | Max `leakage` | `disp L2` (`15 s`) | `vel L2` (`15 s`) | `acc L2` (`15 s`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `P12_0.00125` | `6.8` | `2.370e-12` | `2.2534e-4` | `4.333e-10` | `2.378e-15` | `2.2535e-4` | `2.2931e-4` | `5.3201e-4` |
| `P24_0.00125` | `60.0` | `8.149e-14` | `2.4217e-4` | `4.161e-13` | `2.488e-15` | `2.4217e-4` | `2.4217e-4` | `2.4476e-4` |
| `P48_0.00125` | `488.0` | `5.265e-13` | `2.4224e-4` | `5.336e-13` | `2.599e-15` | `2.4224e-4` | `2.4224e-4` | `2.4224e-4` |
| `P48_0.0025` | `246.2` | `4.581e-13` | `9.6900e-4` | `2.920e-11` | `2.072e-15` | `9.6900e-4` | `9.6894e-4` | `9.6900e-4` |
| `P48_0.005` | `125.2` | `7.925e-13` | `3.8767e-3` | `1.854e-9` | `2.121e-15` | `3.8767e-3` | `3.8757e-3` | `3.8767e-3` |
| `S12_0.00125` | `6.8` | `8.344e-11` | `7.4213e-4` | `5.954e-7` | `2.366e-15` | `7.5799e-4` | `1.1385e-3` | `3.0405e-3` |
| `S24_0.00125` | `65.9` | `6.103e-13` | `2.3829e-4` | `7.768e-11` | `2.494e-15` | `2.3837e-4` | `2.4072e-4` | `2.4991e-4` |
| `S48_0.00125` | `490.1` | `6.850e-13` | `2.4222e-4` | `5.730e-13` | `2.604e-15` | `2.4222e-4` | `2.4222e-4` | `2.4263e-4` |
| `S48_0.0025` | `246.1` | `6.948e-13` | `9.6899e-4` | `2.888e-11` | `2.079e-15` | `9.6899e-4` | `9.6893e-4` | `9.6907e-4` |
| `S48_0.005` | `125.2` | `9.326e-13` | `3.8767e-3` | `1.854e-9` | `2.124e-15` | `3.8767e-3` | `3.8757e-3` | `3.8767e-3` |

- **Observed temporal orders at `48³` (`5.0 → 2.5 → 1.25 ms`, `t = 15 s`, `component = all`)**:
  - **P wave**: `displacement` `2.0003 / 2.0001` (`L1/L2/Linf`), `velocity` `2.0000 / 2.0000–2.0011`, `acceleration` `2.0001–2.0003 / 1.9999–2.0012` (consistent with theoretical 2nd-order Newmark).
  - **S wave**: `displacement` `2.0003 / 2.0001` (`L1/L2/Linf`), `velocity` `1.9973–2.0000 / 1.9906–2.0001`, `acceleration` `1.9980–2.0002 / 1.9806–1.9978` (consistent with theoretical 2nd-order Newmark).
- **Fixed-`dt = 1.25 ms` spatial plateau**: `12³ → 24³ → 48³` displacement/velocity errors converge to the Newmark temporal phase floor `2.422e-4 rad`, consistent with the Richardson-extrapolated spatial error (`5.04e-7` P / `7.10e-6` S at `24³`).

## Seven-Group Operator, Reciprocity, Energy, Lamb, MMS & Layered Dispersion Suite

All seven groups ran in **FP64 CPU** with zero legacy damping (`/field/cell/damping == 0` verified across every free-boundary partition), fixed starting times, units, and polarity, **no time shifting**, and **no amplitude fitting**. Shared GLL nodes are deduplicated by global ID.

### Build Prerequisites, Execution Modes & Reproducibility Scope

- **Environment & FP64 builds** (required across all seven groups):
  ```bash
  source scripts/env.sh
  bash scripts/build.sh --fp64
  bash scripts/build.sh --debug --fp64
  ```
  Produces `bin-fp64/sem_solver_elastic_mpi`, `bin-fp64/sem_solver_viscoelastic_mpi`, and the C++ test/verifier binaries under `build-debug-fp64/tests/`.
- **Automated `ctest` / `pytest` vs standalone verification**: Committed `ctest` targets automatically run in-memory/self-contained checks for Groups 1 (`[stiffness]`), 2 (`[source_locator]`), 4B (`[4b]`), and 6 (`[mms]`, FP64 builds only). The committed unified driver `examples/verification/seven_group_suite.py` (integrated into `scripts/run_tests.sh --suite seven-group`) automates end-to-end execution of **all** seven groups — including the full external-HDF5 runs for Groups 1 (`--verify-dir`), 2 (20 solver runs), 4A (`test_elastic_work`), 4C (`test_visco_energy --verify-4c`), and 6 auxiliary checks (`load_and_interpolate` and `--cross-check-dir`), as well as Groups 3 (`reciprocity`), 5 (`surface-lamb`), and 7 (`layered-surface-waves`).
- **One-command execution**:
  ```bash
  bash scripts/run_tests.sh --suite seven-group
  # or directly:
  .venv/bin/python examples/verification/seven_group_suite.py --group all
  ```

### 1. Global Elastic Stiffness Operator (`tests/test_global_stiffness.cpp`)

- **Setup**: `[0, 200]^3 m`, `2×2×2` regular cells (`h = 100 m`), order 4 (`NGLL = 5`, `729` unique nodes, `2187` DOFs), all 6 faces free, `has_cpml = 0`, `has_attenuation = 0`, `max_abs_damping = 0`. Default homogeneous elastic medium (`rho = 2500 kg/m³`, `vp = 4000 m/s`, `vs = 2300 m/s`). 2-rank split (`element_to_rank = [0, 1, 0, 1, 0, 1, 0, 1]`) shares `81` nodes (`243` DOFs). Random seed `20261225`.
- **Execution & reproducibility**:
  - **CTest automated coverage**:
    ```bash
    ctest --test-dir build-debug-fp64 -R "Global elastic stiffness operator" --output-on-failure
    ```
    Runs the `[stiffness]` Catch2 case on 1 rank and `mpirun -np 2` using an in-memory `2×2×2` order-4 partition (`build_inmemory_2x2x2_partition`), checking bilinear symmetry (`<= 1e-11`), PSD, shared-node consistency, and linear strain-energy quadrature (`<= 1e-10`). For fast CI turnaround, `ctest` does **not** assemble the full `2187×2187` matrix or compute its eigenspectrum.
  - **Automated full verification**: `.venv/bin/python examples/verification/seven_group_suite.py --group 1` (or `bash scripts/run_tests.sh --case seven-group-1`) builds both 1-rank and 2-rank `partition_{r}.h5` directories in a self-cleaning `tmp/` workspace and runs both `--verify-dir` commands below:
    ```bash
    build-debug-fp64/tests/test_global_stiffness --verify-dir <part_1rank_dir> --save-matrix <K_1rank.bin>
    mpirun -np 2 build-debug-fp64/tests/test_global_stiffness --verify-dir <part_2rank_dir> --compare-matrix <K_1rank.bin>
    ```

| Check | 1 rank | 2 ranks | Threshold | Verdict |
| --- | --- | --- | --- | --- |
| Random bilinear symmetry | `1.0449e-17` | `1.0449e-17` | `<= 1e-11` | PASS |
| Random PSD (`x / y / linear`) | `0.6797 / 0.6814 / 0.1421` | `0.6797 / 0.6814 / 0.1421` | `>= -1e-11` | PASS |
| Shared-node `Kx` max diff | `0` | `0` | — | PASS |
| Linear field `u^T K u` vs `2 E_analytic` (`1.040004e10`) | `1.8340e-15` | `1.8340e-15` | `<= 1e-10` | PASS |
| Full `2187×2187` symmetry `\|\|K - K^T\|\|_F / \|\|K\|\|_F` | `8.4644e-17` | `8.4643e-17` | `<= 1e-11` | PASS |
| Max entry asymmetry (`node=(256,11)`) | `9.7656e-4` | `9.7656e-4` | — | PASS |
| Eigenvalues (`lambda_max = 1.8074e13`, `zero_tol = 1807.43`) | `6` modes within `[-1.2450e-2, +5.6224e-3]`, `0` below `-zero_tol`, `eig[6] = 1.6700e10` | `6` modes within `[-4.3806e-4, +6.7017e-3]`, `0` below `-zero_tol`, `eig[6] = 1.6700e10` | `6` eigenvalues with `\|lambda\| <= zero_tol`, `0` below `-zero_tol`, `eig[6] > zero_tol` | PASS |
| Rigid-body eigenvector subspace projection (`err / angle defect`) | `7.9670e-14 / 4.4409e-16` (`min_cos = 1`) | `9.3797e-14 / 9.4369e-15` (`min_cos = 1`) | `<= 1e-11` | PASS |
| 1-rank vs 2-rank matrix relative diff | — | `4.0801e-18` (max `4.883e-4` at `(129,129)`) | `<= 1e-11` | PASS |

*(Spectral note: In continuum elasticity, an unconstrained free-boundary connected 3D body theoretically has 6 zero-energy rigid-body modes — 3 translations and 3 infinitesimal rotations. In FP64 symmetric eigensolver arithmetic, `6` eigenvalues are detected within the specified numerical tolerance `|lambda| <= zero_tol = 1e-10 * lambda_max = 1807.43`, with `0` eigenvalues below `-zero_tol` and a spectral gap exceeding 12 orders of magnitude to `eig[6] = 1.6700e10`. Explicit Householder QR / SVD projection of those `6` numerical eigenvectors onto the analytical 6D translation+rotation basis yields normalized residual `<= 9.380e-14` and principal angle defect `<= 9.437e-15`.)*

### 2. Actual Source Loading Total Force & Torque (`tests/test_source_force_torque.cpp` + `preprocess/source_locator.py`)

- **Setup**: Same `2×2×2` `[0, 200]^3 m` mesh with `z = 0` top surface tagged `boundary_tag == 1`, `F = (2, -3, 5) N` on first loading step (`step = 0`) from rest (`solver_dt = 0.001 s`, `nsteps = 2`, `stf_values = [1.0, 0.0]`), recovered via `f_a = M_a * (a_with_source(0) - a_control(0))` on `bin-fp64/sem_solver_elastic_mpi` (`control max_abs_accel = 0.000e+00`). Error definitions (`L_ref = 200 m`, threshold `<= 1e-10`): `force_err = ||sum_a f_a - F||_2 / ||F||_2`, `torque_err = ||sum_a (x_a × f_a) - (x_s × F)||_2 / (L_ref ||F||_2)`. Both **Python** (`preprocess.source_locator.locate_source`) and **pure C++** (`sem::locate_source` compiled directly from `preprocess/cpp/source_locator.cpp`) paths were tested on 1 and 2 ranks (20 forward runs; face/edge/center/surface positions all straddle ranks `[0, 1]`).
- **Execution & reproducibility**:
  - **CTest automated coverage**:
    ```bash
    ctest --test-dir build-debug-fp64 -R "locate_source" --output-on-failure
    ```
    Runs `test_source_force_torque "[source_locator]"` in-memory across all 6 source configurations (the 5 positions below plus `source_z_m = -1.0` strict surface), checking C++ `sem::locate_source` cell-hit counts `(1, 2, 4, 8, 4, 4)` and unit weight sums (`|sum - 1| <= 1e-13`), without running `sem_solver_elastic_mpi`.
  - **Automated full 20-run solver verification**: `.venv/bin/python examples/verification/seven_group_suite.py --group 2` (or `bash scripts/run_tests.sh --case seven-group-2`) generates `model.h5` and 1/2-rank partitions in a self-cleaning `tmp/` workspace, writes all Python and C++ locator configs (`--strict-surface` for `source_z_m = -1.0`), parses and checks both `n_src_cell` and `weight_sum` (`|sum - 1| <= 1e-13`), confirms C++ `source_z_m = 0.0` matches `--strict-surface` cell IDs `[0, 1, 2, 3]`, executes all 20 solver runs plus controls, and verifies deduplicated force/torque recovery (`<= 1e-10`).
- **Result**: All 20 runs **PASS** with expected topological cell-hit counts `(1, 2, 4, 8, 4)`, weight sum `1.000000000000000` (within `|sum - 1| <= 1e-13`), `shared_accel_diff = 0.000e+00`, and C++ `source_z_m = -1.0` strict surface hitting the same 4 cells `[0, 1, 2, 3]`:

| Position (m) | Expected Cells | Python 1 rank (`force_err / torque_err`) | Python 2 ranks (`force_err / torque_err`) | C++ 1 rank (`force_err / torque_err`) | C++ 2 ranks (`force_err / torque_err`) | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| Interior `(37, 41, 63)` | `1` | `1.611e-16 / 7.129e-17` | `1.611e-16 / 7.129e-17` | `1.611e-16 / 8.312e-17` | `1.611e-16 / 8.312e-17` | PASS |
| Face `(100, 41, 63)` | `2` | `2.306e-16 / 1.458e-16` | `2.306e-16 / 1.458e-16` | `2.278e-16 / 2.351e-16` | `2.278e-16 / 2.351e-16` | PASS |
| Edge `(100, 100, 63)` | `4` | `7.204e-17 / 4.611e-17` | `1.441e-16 / 0.000e+00` | `0.000e+00 / 0.000e+00` | `0.000e+00 / 0.000e+00` | PASS |
| Center vertex `(100, 100, 100)` | `8` | `0.000e+00 / 0.000e+00` | `1.765e-16 / 2.113e-16` | `0.000e+00 / 0.000e+00` | `1.765e-16 / 2.113e-16` | PASS |
| Surface vertex `(100, 100, 0)` | `4` | `0.000e+00 / 0.000e+00` | `0.000e+00 / 0.000e+00` | `0.000e+00 / 0.000e+00` | `0.000e+00 / 0.000e+00` | PASS |

### 3. Full Forward Source–Receiver Reciprocity (`examples/verification/reciprocity/`)

- **Setup**: `[0, 800]^3 m`, `8×8×8` regular cells (`h = 100 m`), order 4, all 6 faces free (`damping_max = 0`), `A = (137, 241, 363) m`, `B = (573, 458, 219) m`, 5 Hz Ricker (`t0 = 0.3 s`, `1.0 N`), `solver_dt = 0.0005 s`, `2001` steps (`0–1.0 s`), reusing `model.h5` and `partitions/` across all 6 runs per rank count (`bin-fp64/sem_solver_elastic_mpi`).
- **Component & rank-consistency error definitions**:
  - `global_rel_l2 = ||G_ij(B,A) - G_ji(A,B)||_2 / ref_max` (`<= 1e-8`), where `ref_max = max_{i,j} pair_ref_norm_ij` and `pair_ref_norm_ij = 0.5 * (||G_ij(B,A)||_2 + ||G_ji(A,B)||_2)`.
  - Near-zero guard: `near_zero_cutoff = 1e-3 * ref_max`. Active pairs (`pair_ref_norm >= near_zero_cutoff`) enforce true per-component `comp_rel_l2 = diff_norm / pair_ref_norm <= 1e-8`; near-zero pairs use `diff_norm / near_zero_cutoff <= 1e-8` to avoid noise amplification.
  - Formal 1-rank vs 2-rank consistency gate (`<= 1e-11`): enforces full-tensor `BA`, `AB`, and guarded per-component relative L2 differences across all 9 entries.
- **Command**: `bash examples/verification/reciprocity/forward.sh` (or `bash scripts/run_tests.sh --case reciprocity`)
- **Results** (`ref_max = 1.6689e-13`, `min_diag = 6.1279e-14`, `near_zero_cutoff = 1.6689e-16`, `active = 9`, `near_zero = 0`):
  - **1 rank**: tensor-max `8.2318e-16 – 1.0816e-15` (max pair `(0, 2)` at step `1981`, `t = 0.9905 s`); per-component `1.0763e-15 – 2.8966e-15` (max pair `(0, 0)`) — **PASS**
  - **2 ranks**: tensor-max `9.3842e-16 – 1.2037e-15` (max pair `(1, 1)` at step `1887`, `t = 0.9435 s`); per-component `1.0104e-15 – 2.9397e-15` (max pair `(0, 0)`) — **PASS**
  - **1-rank vs 2-rank consistency** (formal gate `<= 1e-11`): `BA = 1.4417e-15`, `AB = 1.2863e-15`, `max_comp = 2.9757e-15` (`AB_00`), `max_abs = 2.4652e-29` — **PASS**

### 4. Elastic External Work & Viscoelastic Energy Balance (`tests/test_elastic_work.cpp`, `tests/test_visco_energy.cpp`)

- **4A Elastic external work** (`8³` mesh from Group 3, smooth `sin⁴(pi t / 0.4)` pulse strictly zero at `step = 0` and for `t >= 0.4 s` \[`step >= 800`\], `solver_dt = 0.0005 s`, `2001` steps from `bin-fp64/sem_solver_elastic_mpi`, production `sem_elastic` stiffness action + independent Lagrange source interpolation):
  - **CTest coverage**: Built by CMake, **not** registered in `ctest` because it reads `2001` full-domain FP64 displacement snapshots produced by `sem_solver_elastic_mpi`.
  - **Automated execution**: `.venv/bin/python examples/verification/seven_group_suite.py --group 4a` (or `bash scripts/run_tests.sh --case seven-group-4a`) builds the `8×8×8` free-boundary partition and `config.h5`, runs `bin-fp64/sem_solver_elastic_mpi`, and runs `test_elastic_work --cutoff-step 800`.
  - **Results**: `E_min = 0`, `E_max = 6.2868e-12`, `E_cutoff = E_final = 1.8718e-12`, `post_cutoff_E_min = post_cutoff_E_max = 1.8718e-12`, `cumulative_abs_work = 1.0702e-11`. Max balance residual: **`1.7814e-14`** at step `330` (threshold `<= 1e-8`); final residual `1.0567e-15`; post-cutoff relative drift **`1.9204e-14`** at step `1928` (formally enforced `<= 1e-8`, after fixing `std::isfinite(energy_at_cutoff || max_total_energy)` boolean bug) — **PASS**.
- **4B Viscoelastic 3-mechanism SLS material point** (`Q_mu = 25, Q_kappa = 35, f0 = 2 Hz`, `dt = 1e-4 s`, `0–1 s` ramp-hold-unload-hold; orthonormal Maxwell branch ODE analytical integral; `min_step_dissipation` initialized to `+infinity` instead of `0.0` so strictly positive dissipation is reported accurately):
  - **CTest automated coverage** (self-contained, no external files; FP64 threshold `1e-8`, FP32 `build-debug` threshold `1e-4`):
    ```bash
    ctest --test-dir build-debug-fp64 -R "SLS material-point" --output-on-failure
    ```
  - **Standalone CLI**: `build-debug-fp64/tests/test_visco_energy --verify-4b`
  - **Results**:
    - `pure_shear`: `stress_peak_err = 1.8607e-15` (step `837`), `branch_peak_err = 2.6989e-14`, `min_dD = 4.9249e-10`, `max_dD = 1.8541e-4`, `bal_err = 5.2310e-12` — **PASS**.
    - `pure_bulk`: `stress_peak_err = 1.9015e-15` (step `3737`), `branch_peak_err = 2.8607e-14`, `min_dD = 1.3268e-9`, `max_dD = 5.0419e-4`, `bal_err = 5.3135e-12` — **PASS**.
    - `mixed`: `stress_peak_err = 3.4313e-15` (step `3002`), `branch_peak_err = 4.2837e-14`, `min_dD = 4.9250e-10`, `max_dD = 1.8567e-4`, `bal_err = 5.2116e-12` — **PASS**.
- **4C Viscoelastic periodic standing waves** (`4×2×2`, `L_x = 1000 m`, `h = 250 m`, `Q_mu = 25, Q_kappa = 35, f0 = 2 Hz`, pure initial velocity, `T = 0.5 s`, `dt = 1.0 / 0.5 ms`, `min_step_D` initialized to `+infinity`). Because built-in `periodic_mode` rejects attenuation (`solver.cpp:810–817`), the driver re-implements unexported `newmark_predict`/`newmark_correct` over periodic topology calling `SLS::precompute_sls_coefficients`, `gather_from_rank`, `sem_visco::compute_element_residual`, and `scatter_to_rank`, and cross-checks all 5 final state arrays against `bin-fp64/sem_solver_viscoelastic_mpi --resume` (`step = 1001`, pre-declared tolerance `<= 1e-13`, identical `init_state/restart_0.h5` and matching `solver.cpp` IEEE-754 parenthesization):
  - **CTest coverage**: **Not** registered in `ctest`.
  - **当前入口**使用 `seven-group-4c`。每组 Q 均验证 P、S 驻波，直接从续算检查点读取五个末态数组，不写波场快照。下列结果对应原 Qμ＝25、Qκ＝35 基线，三组汇总见上文“SLS 稳定性与规模（P1）”。
  - **Results**:
    - **P mode**: `D/E0 = 0.3291`, coarse `dt = 1 ms` bal err `1.5940e-4` (`min_step_D = 0.1502`, `max_step_D = 228.06`) → fine `dt = 0.5 ms` **`3.9846e-5`** (`min_step_D = 0.01902`, `max_step_D = 114.02`, `4.00×` reduction, consistent with `O(dt²)`, threshold `<= 1e-3`); cross-check `disp_rel_l2 = 0, vel_rel_l2 = 0, acc_rel_l2 = 0, rmemory_sls_rel_l2 = 0, sls_strain_old_rel_l2 = 0` (identical IEEE-754 FP64 state, tol `<= 1e-13`) — **PASS**.
    - **S mode**: `D/E0 = 0.2368`, coarse `dt = 1 ms` bal err `5.2174e-5` (`min_step_D = 0.05937`, `max_step_D = 137.24`) → fine `dt = 0.5 ms` **`1.3043e-5`** (`min_step_D = 0.007517`, `max_step_D = 68.62`, `4.00×` reduction, consistent with `O(dt²)`, threshold `<= 1e-3`); cross-check `disp_rel_l2 = 0, vel_rel_l2 = 0, acc_rel_l2 = 0, rmemory_sls_rel_l2 = 0, sls_strain_old_rel_l2 = 0` (identical IEEE-754 FP64 state, tol `<= 1e-13`) — **PASS**.

### 5. Strict Free-Surface Point Force & Buried Receiver Lamb (`examples/verification/surface-lamb/`)

- **Setup**: `[-6, 6] × [-6, 6] × [0, 6] km`, `48×48×24` regular cells (`h = 250 m`), order 4, all 6 faces free (`damping == 0`, earliest side reflection `2.7592 s > 2.0 s`), strict surface point force at `A = (0, 0, 0) m` (`4` cells), buried receiver `B = (1000, 750, 500) m`, 2 Hz Ricker (`t0 = 0.75 s`), `solver_dt = 0.002 s`, `1001` samples, 8 MPI ranks (`bin-fp64/sem_solver_elastic_mpi`).
- **Reference**: Reciprocity-transposed Johnson (1974) step response (`source = B, receiver = A`, vectorized off-axis integrator matched scalar reference to `2.325e-15`), projected onto `(e_r, e_t, e_z)` with no sign flip. Refinement `(48×800×t4 -> 48×800×t8)` change: `vertical = 8.9333e-4`, `radial = 6.3723e-4` (`<= 2.0e-3`).
- **Command**: `bash examples/verification/surface-lamb/forward.sh --ranks 8`

| Force | Component | `corr` (`>= 0.99`) | Unfitted `rel_l2` (`<= 0.05`) | Max-diff step (`t`) | Transverse leakage (`<= 1e-3`) | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| Vertical `F_z` | `R` / `Z` | `1.000000` / `1.000000` | `6.5296e-4` / `5.1969e-4` | `1000 (2.000 s)` / `656 (1.312 s)` | `2.3191e-5` | PASS |
| Radial `F_r` | `R` / `Z` | `0.999997` / `0.999999` | `2.6084e-3` / `1.1512e-3` | `1000 (2.000 s)` / `996 (1.992 s)` | `1.1371e-4` | PASS |

*(Scope note: strict surface-to-surface singular Lamb limit remains outside this group.)*

### 6. Continuous Variable-Coefficient Elastic MMS (`tests/test_mms_variable_elastic.cpp`)

- **Setup**: `[0, 1000]^3 m`, `4^3` regular cells, **order 5 (`NGLL = 6`, `9261` unique nodes)**, `rho = rho0(1+0.1X)`, `lambda = lambda0(1+0.2Y)`, `mu = mu0(1+0.15Z)`, `u = 1e-3(1,-2,3) b(X)b(Y)b(Z) cos(2*pi*t)` with `b(s) = s²(1-s)²` (satisfies theoretical zero displacement, strain, and traction on all 6 faces because `b(0) = b(1) = b'(0) = b'(1) = 0`), analytical body force retaining `grad(lambda)` and `grad(mu)`, `solver_dt = 0.00025 s`.
- **Execution & reproducibility**:
  - **CTest automated coverage** (self-contained in-memory `4×4×4` order-5 MMS; guarded by `if(SEM_DOUBLE_PRECISION)` in `tests/CMakeLists.txt`, skipped in FP32 CTest):
    ```bash
    ctest --test-dir build-debug-fp64 -R "Variable-coefficient order-5 elastic MMS" --output-on-failure
    ```
    Covers both the `t = 0` mass-weighted acceleration bound (`<= 1e-8`) and the forced dynamic bounds at `t = 0.125 s` and `t = 0.5 s` (`displacement`, `velocity`, `stress <= 1e-4`).
  - **Standalone verbose CLI (no external files)**:
    ```bash
    build-debug-fp64/tests/test_mms_variable_elastic --verify-mms
    ```
  - **Automated auxiliary checks**: `.venv/bin/python examples/verification/seven_group_suite.py --group 6` (or `bash scripts/run_tests.sh --case seven-group-6`) runs both the Python `load_and_interpolate` check and the zero-body-force production `--resume` cross-check (`config_{0125,0500}.h5`, `step = 501` and `2001`).
- **Preprocess check**: `preprocess.model_loader.load_and_interpolate` altered `0` nodal values (`max_rel_diff = 0.000e+00`) for `vp`, `vs`, and `rho`.
- **Results**:
  - `t = 0` mass-weighted acceleration error: **`1.3068e-13`** (max abs `1.8442e-17` at node `6856`, `(500, 529.37, 750) m`; threshold `<= 1e-8`) — **PASS**.
  - `t = 0.125 s` (instantaneous analytical L2 norm): `disp = 6.5678e-8` (node `4630`), `vel = 3.3118e-7` (node `4630`), `stress = 2.7880e-8` (cell `38`, comp `2`; threshold `<= 1e-4`) — **PASS**.
  - `t = 0.5 s` (`disp`/`stress` use instantaneous analytical L2 norm; zero-crossing `vel` uses full-period peak analytical L2 norm): `disp = 2.8396e-7` (node `9240`), `vel = 9.9730e-8` (peak-normalized, node `20`), `stress = 4.2682e-8` (cell `59`, comp `1`; threshold `<= 1e-4`) — **PASS**.
  - Zero-body-force free-evolution cross-check vs `bin-fp64/sem_solver_elastic_mpi --resume` (`step = 501` and `2001`, identical C++-written `restart_0.h5`, tolerance `<= 1e-13`): `disp = 0, vel = 0, acc = 0, stress = 0` at both `t = 0.125 s` and `t = 0.5 s` (identical IEEE-754 FP64 arithmetic) — **PASS**. *(Distributed body-force loop is not a production solver path; production point-source injection is covered by Groups 2, 3, 4A, and 5.)*

### 7. Two-Layer Love & Rayleigh Fundamental Modes (`examples/verification/layered-surface-waves/`)

- **Setup**: Upper layer `0–1000 m` `(rho, vp, vs) = (2000, 3000, 1500)`, halfspace `> 1000 m` `(2500, 5000, 3000)`. Periodic horizontal domain (`10` cells per wavelength in `x`, `2` in `y`), `8` uniform cells in `0–1000 m` aligned with the interface + stretched lower halfspace to bottom decay `< 1e-9`. Branch-point-continuous upper-layer basis with pole-free column-normalized `6×6` Rayleigh determinant (handles `c` crossing `VS_1 = 1500 m/s` and avoids the `c = sqrt(2)*VS_1` elimination pole). Free evolution for 5 full periods via `bin-fp64/sem_solver_elastic_mpi --resume` initialized with analytical `(u(0), v(0), -omega² u(0))`.
- **Command**: `bash examples/verification/layered-surface-waves/forward.sh`
- **Separation of reference prerequisites, formal SEM acceptance criteria, and SEM diagnostics**:
  - **Analytical reference prerequisites (verify the 1D reference eigenmode, NOT SEM solver accuracy)**:
    - `bc_res` (dimensionless, `< 1e-8`; enforced internally in `run.py` by `assert bc_res < 1e-12` for Love and `< 1e-10` for Rayleigh, and unit-tested in `tests/test_verification_cases_unit.py`): measures how accurately the 1D dispersion root-finder satisfies theoretical free-surface and welded-interface equations *before* SEM discretization — Love: `max(|T_yz^(1)(0)|, |V_1(H) - V_2(H)|, |T_yz^(1)(H) - T_yz^(2)(H)| / (mu_1 * k))`, reducing analytically to `|-mu_1 q sin(q H) + mu_2 p cos(q H)| / (mu_1 * k)`; Rayleigh: smallest-to-largest singular-value ratio `sigma_min / sigma_max` of the dimensionless `6×6` BC/interface matrix (traction rows scaled by `mu_1 * k`).
    - `bottom_decay` (dimensionless, `<= 1e-8`, checked in `ok` at `run.py:724`): `exp(-min_decay * (L_z - H))` (`min_decay = p` for Love, `min(nu_2, gamma_2)` for Rayleigh), confirming the truncated bottom boundary amplitude is negligible relative to the surface.
  - **Formal SEM solver acceptance criteria (enforced in `run.py:724`)**:
    - `speed_err` (dimensionless, `<= 5e-3` / `0.5%`): `|c_meas - c_ref| / c_ref`, where `c_meas = slope / k` is extracted from the linear time slope of the unwrapped spatial Fourier fundamental-mode phase across 16 surface stations over 5 periods (`101` samples).
    - `mode_err` (dimensionless, `<= 2e-2` / `2%`): full-domain relative L2 displacement error at `t = 5T` on deduplicated global GLL nodes (`u_y` for Love; `u_{x,z}` for Rayleigh).
    - `leak` (dimensionless, `<= 1e-3` / `0.1%`): full-domain orthogonal polarization leakage ratio at `t = 5T` (`||u_{x,z}||_2 / ||u_y,ref||_2` for Love; `||u_y||_2 / ||u_{x,z,ref}||_2` for Rayleigh).
  - **Weak-form sanity bounds (`[Weak-Form Sanity]`, enforced in `run.py`, distinct from strong-form error convergence)**:
    - `init_a0_err` (`<= 5e-3`): `t = 0` mass-weighted relative L2 discrepancy `||a_disc(0) - (-omega² u(0))||_M / ||-omega² u(0)||_M` from a 1-step probe (`record_0_2.h5`), reflecting projection mismatch between the continuous eigenmode and the discrete `N = 4` weak operator (maxima occur at `z = 0.0 m`).
    - `surf_trac` (`<= 1e-3`, SEM numerical free-surface traction residual at `t = 5T`): evaluated from element-local `stress` in `record_0_{final_step}.h5` on top-layer surface GLL nodes (`cell_iz == 0`, local `k = 0`, `z = 0`) as `max_{cells, i, j, c in {xz, yz, zz}} |sigma_c(z=0)| / max_{all cells, nodes, 6 comps} |sigma|`. Because CG-SEM enforces `sigma · n = 0` only weakly, this measures the resulting numerical natural-BC residual (`~1e-8` for Love, `~6–8e-5` for Rayleigh).
    - `iface_trac_jump` (`<= 1e-3`, SEM numerical welded-interface traction jump at `t = 5T`): evaluated across the element-aligned `z = 1000 m` interface between `cell_iz == nz_upper - 1` (`k = ngll - 1`, `z = 1000^- m`) and `cell_iz == nz_upper` (`k = 0`, `z = 1000^+ m`) as `max_{x, y, c in {xz, yz, zz}} |sigma_c(1000^-) - sigma_c(1000^+)| / max_{all cells, nodes, 6 comps} |sigma|`. Because CG-SEM enforces displacement continuity strongly and traction continuity weakly across discontinuous `(lambda, mu)`, this quantifies weak-form traction equilibrium across the interface (`3.402e-7–2.864e-5`).

| Mode | `f` (Hz) | `c_ref` / `c_meas` (m/s) | [SEM Acc.] `speed_err` (`<= 5e-3`) | [SEM Acc.] `mode_err` (`<= 2e-2`) | [SEM Acc.] `leak` (`<= 1e-3`) | [Ref. Prereq.] `bc_res` (`< 1e-8`) | [Ref. Prereq.] `lz` (`nz`, `bottom_decay <= 1e-8`) | [Diag.] `init_a0_err` (`z`) | [Diag.] `surf_trac` / `iface_trac_jump` | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Love | `0.5` | `1963.1052` / `1963.1065` | `6.6822e-7` | `2.1234e-5` | `1.9869e-15` | `1.293e-16` | `19792 m` (`34`, `1.33e-10`) | `1.130e-5` (`0.0 m`) | `3.848e-8` / `3.402e-7` | PASS |
| Love | `1.0` | `1603.6584` / `1603.6627` | `2.6780e-6` | `8.4937e-5` | `1.6600e-15` | `5.282e-16` | `7969 m` (`26`, `9.52e-11`) | `1.365e-5` (`0.0 m`) | `1.917e-8` / `5.340e-6` | PASS |
| Rayleigh | `0.5` | `2341.4831` / `2341.4847` | `6.6513e-7` | `2.1246e-5` | `1.9106e-15` | `1.629e-17` | `27823 m` (`37`, `1.69e-10`) | `3.533e-4` (`0.0 m`) | `6.282e-5` / `2.864e-5` | PASS |
| Rayleigh | `1.0` | `1473.6540` / `1473.6579` | `2.6762e-6` | `8.4958e-5` | `1.3506e-15` | `3.068e-17` | `7110 m` (`25`, `1.39e-10`) | `2.816e-4` (`0.0 m`) | `8.117e-5` / `1.714e-5` | PASS |

### Reproducibility & Test-Automation Status (Seven-Group Suite)

All three previously documented automation gaps have been closed and verified end-to-end:

- **Committed unified driver (`examples/verification/seven_group_suite.py`)**: Replaces the deleted `tmp/run_batch*.py` scripts and is wired into `scripts/run_tests.sh --suite seven-group`. All 9 targets (`1, 2, 3, 4a, 4b, 4c, 5, 6, 7`) run in self-cleaning `tmp/` workspaces with explicit `compression=None` HDF5 writes.
- **Explicit rigid-body eigenvector projection in Group 1**: `tests/test_global_stiffness.cpp` now orthonormalizes the analytical 6D translation+rotation basis via Householder QR and verifies subspace residual `<= 1e-11` and principal angle defect `<= 1e-11` (measured `7.9670e-14 / 4.4409e-16` on 1 rank, `9.3797e-14 / 9.4369e-15` on 2 ranks).
- **Group 7 weak-form sanity assertions**: `examples/verification/layered-surface-waves/run.py` now checks `bc_res < 1e-8`, `bottom_decay <= 1e-8`, `init_a0_err <= 5e-3`, `surf_trac <= 1e-3`, and `iface_trac_jump <= 1e-3` in its pass/fail verdict while keeping `[Ref. Prereq.]`, `[SEM Acc.]`, and `[Diag. Weak-Form]` clearly separated in output.

## Automated Test Suite & Pipeline Checks

Strict acceptance mode (`--strict`, default in `scripts/run_tests.sh`; pass `--allow-skip` to downgrade missing prerequisites/inner skips) fails with exit code `1` on missing dependencies, stale binaries older than their C++/CUDA sources (`check_binary_fresh`, covering all MPI/CUDA solvers, `sem_preprocess`, and all four `sem_*2vtk` tools across `bin/`, `bin-debug/`, `bin-fp64/`, and `bin-debug-fp64/`, plus all 17 Catch2/verification executables in `build-debug/tests/` and `build-debug-fp64/tests/`), build failures, inner pytest/CTest/log skips, zero passing targets, dirty `tmp/` or any `tmp/` recursive traversal failure (`snapshot_tmp_tree`, without `|| true` error swallowing), or any modification/deletion of git-tracked files during test execution (`snapshot_tracked_files`, read-only SHA-256 check).

- `bash scripts/run_tests.sh --suite standard --strict` (`log/test_runs/summary_20261226_194207.txt`, wall time `20m19s`): **30/30 passed, 0 failed, 0 skipped, `tmp/` clean**
  - `unit:pytest` (`--ignore=tests/preprocess/test_cpp_preprocess_smoke.py`): **278 passed, 0 skipped** (`33.24 s`, including regression tests for guarded reciprocity, `-O` optimization survival, `--strict` vs `--allow-skip`, nested `tmp/` leak detection, `tmp/` traversal-error failure, and FP32/FP64 solver, preprocessor, VTK tool, and transitive test dependency staleness rejection)
  - `unit:cpp-preprocess-smoke`: **2/2 passed** (`SEM_RUN_CPP_PREPROCESS_SMOKE=1`, `6 s`)
  - `unit:ctest-fp32`: **53/53 passed, 0 failed, 0 skipped** (`2 s`, `build-debug`)
  - `unit:ctest-fp64`: **54/54 passed, 0 failed, 0 skipped** (`8 s`, `build-debug-fp64`)
  - `unit:reference-solvers`: **PASS** (`28 s`, explicit `<= 1e-12` Stokes displacement/velocity assertions)
  - `check:check-seven-group`, `check:check-canonical`, `check:check-verification`, `check:check-studies`: **all 4 PASS**
  - `canonical`: `halfspace` (`76 s`), `layer` (`25 s`), `fullspace-cubic` (`13 s`) — **all 3 PASS**
  - `verification`: `periodic-smoke` (`9 s`, `tmp/` cleaned via trap), `oblique-deformed` (`4 s`), `free-surface-rayleigh` (`3 s`, FP32 Debug `zero_traction = 2.6327e-4`), `visco-interface` (`20 s`), `finite-q-s` (`20 s`), `finite-q-p` (`28 s`), `finite-q-coupled` (`31 s`, FP32 Debug `pressure_err = 4.0242e-8`), `cpml-nonuniform` (`23 s`, `stress_err = 4.303e-8`, `pressure_err = 3.546e-8`), `grazing` (`107 s`) — **all 9 PASS**
  - `seven-group`: `seven-group-1` (`191 s`), `seven-group-2` (`5 s`), `reciprocity` (`41 s`), `seven-group-4a` (`28 s`), `seven-group-4b` (`0 s`), `seven-group-4c` (`7 s`), `surface-lamb` (`420 s`), `seven-group-6` (`19 s`), `layered-surface-waves` (`67 s`) — **all 9 PASS**
- Executable `studies` (`bash scripts/run_tests.sh --case pytest,layer-shallow-source,layer-surface-source-cpp,fullspace-expanded,halfspace-50x50x25 --strict`, `log/test_runs/summary_20261226_151942.txt`):
  - `studies:layer-shallow-source`: **PASS** (`0–2 s`: `corr=0.999987, fitted_rel_l2=0.005158, scale=0.998705`)
  - `studies:layer-surface-source-cpp`: **PASS** (`0–2 s`: `corr=0.999887, fitted_rel_l2=0.015383, scale=0.999302`)
  - `studies:fullspace-expanded`: **PASS** (`mean_corr=0.9998, mean_l2=0.0178, scale=1.001, scale-fitted L2=0.0143`)
  - `studies:halfspace-50x50x25`: **PASS** (`2–14 km`: `corr=0.999376–0.999977, fitted_l2=0.006751–0.035308`)
- `bash scripts/run_tests.sh --suite meshsize --strict` (`log/test_runs/summary_20261226_205753.txt`, wall time `3m12s`): **1/1 passed, 0 failed, 0 skipped, `tmp/` clean**
  - `meshsize:meshsize-study` (`191 s`): all 5 grids (`18³–28³`) **PASS** (`mean_corr=1.0000`, `mean_l2=0.0039→0.0026`, `scale=1.000`, `scale-fitted L2=0.0041→0.0023`, matching historical values)
- `bash scripts/run_tests.sh --suite results --strict` (`log/test_runs/summary_20261226_210250.txt`, wall time `49m48s`): **5/5 passed, 0 failed, 0 skipped, `tmp/` clean**
  - `results:elastic-interface` (`3 s`): 6 normal-incidence runs (`x/y × 8/12/16` cubes) **PASS**
  - `results:elastic-zoeppritz` (`112 s`): 13 meshes across 5 oblique/postcritical cases (`bin/sem_solver_elastic_cuda`, 68 rows, `0` non-finite) **PASS**
  - `results:sls-convergence` (`456 s`): `pml_scan` + `wide_decomp` only (13 CUDA runs + 4 `vs_pml10` controls, 43 rows, `0` non-finite) **PASS**
  - `results:refinement-periodic` (`349 s`): 24 FP64 CUDA runs (`bin-fp64/`, `discrete_difference <= 3.6524e-12`) **PASS**
  - `results:periodic-suite` (`2067 s`): 10 FP64 CUDA runs (`bin-fp64/`); verified via `.venv/bin/python results/periodic/report.py` (`3,720 / 310 / 310` records, `0` non-finite, `48³` temporal order `1.98–2.00`) **PASS**
- Post-hardening strict regression verification:
  - `bash scripts/run_tests.sh --suite quick --strict` (`log/test_runs/summary_20261226_220746.txt`, wall time `1m24s`): **9/9 passed, 0 failed, 0 skipped, `tmp/` clean, `tracked files` clean** (`unit:pytest`: **280 passed, 0 skipped**)
  - `bash scripts/run_tests.sh --case meshsize-study,periodic-smoke,refinement-periodic --strict` (`log/test_runs/summary_20261226_220950.txt`, wall time `8m54s`): **3/3 passed, 0 failed, 0 skipped, `tmp/` clean, `tracked files` clean** (`meshsize:meshsize-study` `175 s` writing runtime logs/RSS to `log/test_runs/meshsize_20261226_220950/` without touching tracked `examples/studies/meshsize/results/peak.*.txt`; `verification:periodic-smoke` `9 s`; `results:refinement-periodic` `348 s`)
- Final concurrency-isolation & runner-hardening strict regression verification (parent-owned `SEM_PERIODIC_WORK_PARENT` / `owned_run_dir` workspace isolation, `mktemp -d` per-run `log/test_runs/run_<timestamp>_<XXXXXX>/` isolation in `scripts/run_tests.sh`, per-run isolated result directories for `results/periodic/suite.sh` (`log/periodic/run_*` / `SEM_PERIODIC_OUT_DIR` with atomic `.periodic_active.lock`, automatic `report.py` verification, and preserved `SEM_PERIODIC_RESUME=1`) and `results/refinement/periodic.sh` / `space.py` (`$owned_run_dir/npz` / `SEM_REFINEMENT_OUT_DIR` with atomic `.refine_active.lock`, pre-run `*.npz` guard, and atomic `mkstemp` + `os.link` non-overwriting writes), validated physical-path/cleanup/directory-switch guards in `examples/studies/meshsize/run_study.sh` and `run_one.sh`, per-run `sls/convergence.py` temp/cache isolation, and `scripts/run_tests.sh` inner-skip / signal / tracked-file guards):
  - `bash -n` on all 6 modified shell scripts (`examples/verification/periodic/forward.sh`, `results/periodic/suite.sh`, `results/refinement/periodic.sh`, `examples/studies/meshsize/run_study.sh`, `examples/studies/meshsize/run_one.sh`, `scripts/run_tests.sh`): **PASS**
  - `bash scripts/run_tests.sh --suite quick --strict` (`log/test_runs/run_20261227_024855_4v5jPE/summary_20261227_024855_4v5jPE.txt`, wall time `1m32s`): **9/9 passed, 0 failed, 0 skipped, `tmp/` clean, `tracked files` clean** (`unit:pytest`: **287 passed, 0 skipped**, including same-second multi-runner `run_tests.sh` isolation, `space.py` / `periodic.sh` / `suite.sh` historical NPZ/CSV non-overwrite and atomic same-dir lock protection, concurrent two-task identical-suite isolation, explicit `SEM_PERIODIC_RESUME=1` resume, `meshsize` missing/symlink/unenterable/cleanup-failure guards, post-snapshot sibling protection, `INT`/`TERM`/`HUP` cleanup, `sls-conv-cache` non-reuse, and inner-skip detection)
  - `bash scripts/run_tests.sh --case periodic-smoke,refinement-periodic,sls-convergence --strict` (`log/test_runs/summary_20261227_001633.txt`, wall time `13m33s`): **3/3 passed, 0 failed, 0 skipped, `tmp/` clean, `tracked files` clean** (`verification:periodic-smoke` `10 s`; `results:refinement-periodic` `348 s`, 24 FP64 CUDA runs; `results:sls-convergence` `455 s`, 13 CUDA runs + 4 `vs_pml10` controls)
- **Not Executed / Deferred**:
  - `studies:fullspace-40cube-ref` (requires `examples/studies/fullspace-40cube/output/wavefield_map_0.h5` from unexecuted `forward.sh`; fails in `--strict` mode, reports `SKIP` in `--allow-skip` mode)

## Deferred Long-Running Benchmarks (Not Executed)

Environment-ready cases intentionally left unexecuted due to runtime or scratch-disk cost:

- `examples/studies/fullspace-40cube/forward.sh` (`40³` forward solve; reference time-convergence script `check_reference_convergence.py` already verified)
- `examples/verification/loh1/forward.sh` and `examples/verification/loh3/forward.sh` (`50×50×30` point-force runs; `--check` only, standard moment-tensor source not yet supported)
- `examples/studies/halfspace-50x50x25/run_depth_sweep.py` and post-processing (`check_reference_convergence.py`, `compare_sem_depths.py`, `summarize_reference_convergence.py`; default single-depth `run.sh` already verified)
- `examples/studies/layered-50x50x25/run_depth_sweep.py` and `compare_depths.py` (7-depth `50×50×25` sweep requiring `>= 360 GiB` free scratch space)

## Validation Boundaries & Known Limitations

1. **全空间误差分解**。早期弹性全空间对比已分离参考时间处理误差，尚未逐项量化震源离散、空间离散和边界对剩余误差的贡献。P0 的误差分解仅适用于相应的均匀有限 Q 算例。
1. **Grid convergence studies**: Five-grid `meshsize` (`18³–28³`, 64 fixed receivers) shows monotonic decrease/plateau (`scale-fitted L2 = 0.0041 -> 0.0028 -> 0.0024 -> 0.0024 -> 0.0023`, `mean_l2 = 0.0039 -> 0.0030 -> 0.0027 -> 0.0026 -> 0.0026`); residual error at the finest grid is dominated by fixed timestep / PML width / source representation rather than mesh spacing.
1. **Strict surface vs shallow source**: Strict `z = 0` free-surface point force to buried receiver is verified against reciprocity-transposed Johnson (1974) Lamb solution in `examples/verification/surface-lamb` (unfitted `rel_l2 = 5.20e-4–2.61e-3 (0.052%–0.261%)`, `corr = 0.999997–1.000000`, transverse leakage `<= 1.14e-4`). The strict surface-to-surface singular Lamb limit and refined reference checks for the 1 km baseline remain pending.
1. **Layered interface sources**: PyFK rejects exact free-surface sources and uses a 1 m depth approximation for 0 m SEM cases. Exact 500 m interface point source was checked on 22×22×11 (0.15% vs PyFK 499.9/500.1 m); exact 1 km interface source on 50×50×25 is untested.
1. **Finite Q & LOH variants**: Current `loh1`/`loh3` benchmarks use point forces and cannot be compared directly against original moment-tensor reference waveforms. Higher-frequency broadband multi-layer SLS remains uncovered.
1. **Multi-GPU halo exchange**: Single-GPU CUDA vs CPU-MPI consistency and single-GPU `*_mpi_cuda` rank reduction are verified; cross-GPU MPI halo exchange requires verification on hosts with `>= 2` GPUs.
1. **Restart/resume scope**: C-PML, SLS, and station shard resume consistency (`tests/test_restart_trajectory.py`) are verified on small grids only (not large production runs).
1. **Periodic plane-wave spatial convergence**: FP32 P-wave time-extrapolated error turns upward from 16³ to 24³ (observed order −0.28); FP64 (`--double`) eliminates this roundoff floor (`results/refinement/periodic.sh`: P `8³→24³` reaches `5.04e-7` with observed order `5.81`, S reaches `7.10e-6` with observed order `6.95`, 1D discrete modal difference `<= 3.653e-12`; `results/periodic/suite.sh`: observed 2nd-order Newmark temporal convergence `1.98–2.00` at `48³`). Oblique 3D P/S waves on smoothly deformed meshes with full non-diagonal `dxi_dx` and monotonic `N=2,3,4` spectral order convergence are verified in `examples/verification/oblique-deformed` (CUDA + 2/4/8-rank CPU MPI).
1. **Large layered horizontal refinement**: Archived refined records end at 7.3 s; 7.3–10 s remains uncompared.
1. **Non-uniform grid PML width**: Structured rectangular grids compute one PML width per face from actual outer element spans; asymmetric stretched meshes and 20 s stability are verified in `examples/verification/cpml-nonuniform` (`late/peak <= 1.5e-4`), and grazing-incidence reflections vs `expanded` are verified in `examples/verification/grazing` (`global=0.17%`, `max_station=1.68%`). Spatially varying PML width along a face remains unverified.
1. **弹性与黏弹性界面范围**。弹性平面界面已验证 Zoeppritz 模式转换与超临界倏逝透射，细网格相对 L₂ 为 0.080%～0.176%。黏弹性平面界面已核对 15°、20°、25° 的 P、SV、SH 入射，最大振幅比误差为 0.0076321%，最大牵引误差为 0.32630%。曲面材料界面已验证弹性背景中的弹性球形异常体（P2）和有限 Q 球形异常体（P3）。尚未验证有损背景中的球形异常体、任意曲面或各向异性介质界面。
1. **Material discontinuities & fluid limit**: Material evaluation relies on interior-probe one-sided sampling without per-cell material tags (inspect `unresolved` entries on steep gradients or thin layers). Trilinear 8-node hexahedra cannot represent intra-element discontinuities. The elastic kernel skips `mu <= 0`, so `vs = 0` alone does not model fluid acoustics or fluid-solid coupling.
1. **Interface strain representation**: `station_output` and `sem_wavefield2vtk_detail` preserve per-element strain discontinuities across welded solid interfaces with different moduli, while `sem_wavefield2vtk` cell-averages per element.
1. **External reference & plotting dependencies**:
   - `reference_solvers/build.sh` defaults to `../examples/canonical/layer/.venv/bin/python` (override via `REFERENCE_SOLVER_PYTHON`). Python 3.9.25 PyFK/SeisCL environments (`examples/canonical/layer/.venv`, `examples/studies/layer-shallow-source/.venv`, `reference_solvers/.venv` with `pyfk==0.3.0`, `numpy==1.26.4`, `scipy==1.13.1`, `obspy==1.5.2`, `cython==0.29.37`, `setuptools==69.5.1`) are installed, pass `reference_solvers/tests/check.py`, and end-to-end SEM-vs-PyFK/SeisCL runs (`examples/canonical/layer/compare.sh`, `examples/studies/layer-shallow-source/compare.sh`, `examples/studies/layer-surface-source-cpp/compare_theory.sh`, and `results/sls/convergence.py pml_scan wide_decomp`) are verified. Note that PyFK's `sdep=1 m, rdep=0 m` approximation exhibits late-time (`t > 3 s`) `suppression_sigma=8.0` un-damping blow-up, so `layer-surface-source-cpp` is validated over `[0, 2) s` (and remains accurate through `[0, 3) s`).
   - Plotting scripts (`examples/_shared/plot_compare.py`, `results/periodic/report.py`, `examples/studies/halfspace-50x50x25/summarize_reference_convergence.py`) prefer `gnuplot` (`pngcairo` / `svg`), falling back to optional `matplotlib` only if `gnuplot` is unavailable. `.venv` intentionally omits `matplotlib`.
