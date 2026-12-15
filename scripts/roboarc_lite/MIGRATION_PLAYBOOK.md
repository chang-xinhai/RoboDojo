# RoboARC-Lite 迁移调试手册

## 先固定一次可复查的运行

从 seed 0 的公开 `reset()` 开始，保留官方动作的 SHA-256、运行源码快照、实际加载的编译库、GPU 和求解线程。两边各自推进物理。原判首次通过时可以提前停。轨迹耗尽时读取实际成绩。每次成功都注明动作来源。原封不动的官方动作记为 **官轨回放**，Astra 从目标端观测生成全程动作记为 **独立闭环**，其余成功注明 **Astra + 官轨**、**官轨 + 脚本修正** 或 **历史 Astra 动作 + 脚本修正**。同一任务可保留多种成绩。历史成功保留当时的环境条件，当前代码的复现成绩另记。

复查已修正的 Bed Bolt 03、Blanket Fold 04、Cast Keyhole 03/05、Hedgehog 07、Knot 05 时，在 `roboarc-lite prepare` 后运行 `roboarc-lite replay-example`。先比对动作、实际物理代码和编译库，再逐行比较双机状态；记录首次分叉及两台机器各自的终局分数。Hedgehog 07 的 L40 获胜记录与 RTX 5090 对照在前 491 个观测（含初态）一致，控制行 491 首次分叉。两台主机所加载的八个相关仿真库哈希相同。[命令与实测环境](examples/corrected/README.md)

从 RoboExact checkout 运行。将 `ISAAC_PYTHON` 设为该环境的 Python 可执行文件，`ROBOARC_ROOT` 设为固定版本的 RoboARC checkout，`RUNS` 设为实验目录。给每次实验指定新的输出目录。

```bash
task=slotted-post-ring-02
out="$RUNS/debug/slotted-first-run"
bash scripts/robodojo.sh roboarc-lite prepare --task "$task" \
  --roboarc "$ROBOARC_ROOT" --out "$RUNS/instances"
bash scripts/robodojo.sh roboarc-lite native --task "$task" \
  --roboarc "$ROBOARC_ROOT" --instances "$RUNS/instances" --out "$out/native"
bash scripts/robodojo.sh roboarc-lite replay --task "$task" \
  --roboarc "$ROBOARC_ROOT" --instances "$RUNS/instances" --out "$out/isaac"
"$ISAAC_PYTHON" scripts/roboarc_lite/media/pair_reference.py \
  --native "$out/native" --isaac "$out/isaac" --out "$out/paired"
```

默认回放 `privileged` 官轨。在 `native` 和 `replay` 两条命令上同时加 `--reference-mode standard` 可以回放发布的标准动作。30 项 Lite 中，Interlocked Claws 12、Fiber Bundling 09、Rope Threading 06/07、Wire Splicing 01 的标准动作与默认官轨不同。其余 25 项两种模式的动作逐项相等。双引擎视频应比对动作文件哈希，再按物理时间配帧。报告中保留具体轨迹模式、实际执行的控制行和两端的终局判定。

这两个命令都从出生状态执行动作。原生端调用发布的严格轨迹评分器，目标端使用 Isaac Sim 的任务入口。若另行启动标准交互服务执行发布的 `oracle_replay.py`，可将服务实际应用的动作和标准动作逐行比对，另外记录服务结果。

这组命令已在空实验目录实测。Slotted 02 的原版两次都在第 969 行严格通过。RTX 5090 上的 PhysX 回放使用发布的 3.14.0 编译库和 `ecb8e05a` 代码快照，也在第 969 行通过。两端终止时刻为 24.2225 s 和 24.2075 s。双引擎视频包含 122 个同时刻画面和分别保留的两个终止画面。

**对齐评分流程。** 26 项拼图的发布版 verifier 使用 `load_trajectory(..., trusted=False)`，每行按场景自己的控制周期执行，实际终止可发生在行内。22 个动作档另存的 `physics_steps_per_action` 记录了原运行的每行动力学步数，正式打分不读取这列。发布版要求两次从初态回放均成功，至少一次在提交的原行内严格通过，且通过所有适用的接触审查。Flatten、Knot、Rope Threading、Slotted、Orbits、Lock 的原版 verifier 允许末目标额外保持至多 2 s。两次都靠这段保持才成功时得 0 分。四项 IKEA 则在最后一行和随后 1 s 两次检查，并要求两次回放各自的末态、保持末态哈希都可重复。记录中应区分单次严格成功与完整 verifier 复验。

Blanket Fold 04 的同一份动作有三项可独立复查的结果。原版 RoboARC 和 RoboExact 的默认物理配置均在 9,064 行耗尽时得 0 分。公开的 `replay-example` 使用已随库发布的指垫接触与滑轨电机配置，第 8,907 行得 1 分。后者在两台机器完成三次初态回放，逐字节比较覆盖 8,908 个状态边界。复用示例时同时保留动作与运行配置。

## 用目标端实际动作验证任务可解

先从原评分记录找出最后一个已完成的操作，以及下一项未满足的几何、抓持或持续时间条件。可从该操作前的存档试几种末段动作，记录实物姿态、夹爪开度、稳定计时和接触复核。保留同一前缀、同样时长的原命令保持作为对照。正式验收从 seed 0 执行完整动作档，直到原判通过或轨迹耗尽。记录实际执行行数，便于区分提交长度和提前终止。

拼图的 NPZ 至少包含发布任务族 `task`、原布局 `action_layout` 和实际控制矩阵 `actions`。IKEA 沿用该系列的 `ctrl`、`actuators`、`timestep` 和 `substeps`。生成一次提交档，两个引擎读取同一文件。将下列 `actions` 设为它的绝对路径，`method` 按动作生成方式选用 `astra_reference`、`reference_script` 或 `astra_script`。

```bash
actions="$RUNS/trajectory.npz"
method=astra_reference
out="$RUNS/corrected/$task"
mkdir -p "$out"
python - "$actions" "$method" "$out/action-provenance.json" <<'PYTHON'
import hashlib, json, sys
from pathlib import Path
source, method, output = sys.argv[1:]
receipt = {"method": method, "input_sha256": hashlib.sha256(Path(source).read_bytes()).hexdigest()}
Path(output).write_text(json.dumps(receipt) + "\n")
PYTHON
bash scripts/robodojo.sh roboarc-lite native --task "$task" --trajectory "$actions" \
  --roboarc "$ROBOARC_ROOT" --instances "$RUNS/instances" --out "$out/native"
bash scripts/robodojo.sh roboarc-lite replay --task "$task" --trajectory "$actions" \
  --roboarc "$ROBOARC_ROOT" --instances "$RUNS/instances" --out "$out/isaac"
"$ISAAC_PYTHON" scripts/roboarc_lite/media/pair_reference.py \
  --native "$out/native" --isaac "$out/isaac" --out "$out/paired" \
  --action-provenance "$out/action-provenance.json"
```

配帧记录写入两端实际收到的动作散列、各自的终止时刻和得分。提交档可以包含在一端提前终止后才会执行的动作。报告中同时列出沿用的前缀、首次改动行、目标端原判结果和原生独立评分。一次成功可证明该版本在该初态有可行轨迹，跨种子成功率需要另外测量。

## 逐个评分时钟核对静稳

Bed Bolt 03 的一条官方轨迹在 Isaac Sim 中进入方孔、转动 14.71377 圈，终点也满足入座、对齐、啮合和静止。发布判据还要求连续静止 0.500 s。逐个读出最后 200 次 400 Hz 评分，钥匙线速度越线 3 次、角速度越线 10 次，螺栓全程合格；计时停在 0.0575 s，原判 0。原版同一段 200 次全部合格，原判 1。排查同类任务时记录每个受检物体的线速、角速和计时复位时刻，两端都以各自真实终止时间为准。[完整双引擎录像](examples/diagnostics/bed-bolt-03/official-reference.mp4) · [两端最后 200 次原始评分](examples/diagnostics/bed-bolt-03/final-200-ticks.csv) · [阶段与证据说明](examples/diagnostics/bed-bolt-03/README.md)

检查螺旋副时，同时保存源模型的每弧度导程、USD 每度齿比和 PhysX 的 SI 回读。Bed Bolt 03 在 SDK 中读到 −0.000907183159 m/rad。重复 reset 同一个任务对象时，旧关节视图会被替换，上一轮的速度也会影响首步反作用力。两轮从初态分别执行相同的短前缀，可单独验收关节重绑、碰撞叶数量和起始扭矩。

## 从首个分歧往前查

抓错同一根绳的相邻材料节时，先用两端各自实际传入的接触点复算候选集合，再在同一份 CAD 上核对间隙。Knot Untying 07 的原版在第 130 行抓住 234，PhysX PGS 抓住 235。即使从上一行末的原生状态恢复，PhysX 仍在 16.875 ms 内压到 235 的两侧。恢复短窗能区分早期积累的位姿误差和当前接触响应。[双指法向冲量、恢复对照与首抓时刻](examples/diagnostics/knot-untying-07/README.md)

夹爪指令保持时若丢失抓持，逐项检查实际开度、相对位姿、连续无接触时长和约束反力的滑动均值。Fiber 09 的 65 N 阈值由手部和 D6 关节两种读数在同一子步触发，20 ms 均值分别为 66.61296 N 和 66.61291 N。读关节直接力时应核实输出标志、坐标和受力方向。用已知载荷标定，并比较前缀所有状态边界，可判断观察器是否改变了被测动作。[载荷曲线与逐指记录](examples/diagnostics/fiber-bundling-09/README.md)

复现某次成功时，先看该次录像对应的编译器、目标端源码指纹和官方动作哈希。资料包可按任务恢复实测时的源码和输入。Cast Coil 06 的历史版本在 L40 上连续静稳 0.500 秒；两个后续整合版本在 L40 和 PRO 6000 上均为 0.0875 秒，后两次的 8,689 个位置、速度、力矩和工件状态边界完全相同。分别记录历史通过和整合版本复验，可以继续定位同一任务的版本差异。[11 项官轨双引擎录像与源码恢复方法](examples/reference/README.md)

IKEA 公共回放入口先用发布的编译器读入 XML、核对场景文件和初态哈希，再启动 Kit，并把同一个已验证模型交给 PhysX。在 RTX 5090 上，四个 IKEA 场景各自执行 240 行官方动作，两种加载顺序的关节及物体位置、速度和保护后命令在全部 241 个边界逐值相同。KYRRE 的带相机对照延长至 6,800 行，6,801 个边界仍然相同，两次均在第 26,956 个物理步锁定第一条腿。复现某次加载或碰撞差异时，把主机和首个相异控制行一并记录。

1. **出生状态。** 对同名物体读回源模型与运行中 PhysX 的形状、尺寸、位姿、质量、质心和完整惯量。核对地面、重力、时间步和碰撞许可。凸分解后的形状要查每个子形，额外创建的碰撞体也要计入。Buzz Wire 02 中，两套编译库给六个刚体写出的主惯量轴有差异。在同一初态仅替换这六组轴方向，前 4,800 个求解子步的运动和有载接触便逐值一致。
2. **动作和机器人。** 在相同控制行与物理 tick 比较官方输入、保护器处理后的目标、实测关节位置与速度。Fiber Bundling 09 的一组配对录像中，第 6,867 行第六关节已偏逾 1°，第 7,854 行才首次测到目标偏逾 100 µrad 或 10 µm。用逐子步日志继续向首个异常样本之前追踪。力矩应落在同一子步的输入相位。抓取滑动时，测指尖法向冲量、接触点相对速度、传动耦合和旋转阻力。多接触指垫要测同时加载时的力分配。
3. **操作。** 以首次抓住、失手、对孔、释放或进入目标区为界。记录触发前后两侧的物体位姿、距离正负号、姿态角、接触对与载荷。分别把两端测得的同一姿态交给源判据和目标判据，再用原动作短窗检查力和运动，能区分判据输入错误与动力学分歧。
4. **干预与复跑。** 每次改变一个受测参数或一组有物理耦合的参数。保留旧值对照、同值重写对照和独立载荷。记录改变对首次分歧、后续原子操作和终态分别有何影响。正式成绩要重新从出生执行全程。给完全相同参数做独立复跑，可检验主机、编译库或录像条件的影响。

Wire Splicing 01 的两种发布轨迹在旧公开版本都提前松开左手，原生均在第 853 行成眼。按原模型逐对核对法向参数，再在 Isaac 实际注册的线材形状上装配加速度弹簧，恢复了默认官轨前两次取线和首次成眼。多点接触要注明按材料段合并的方式，并在同一对象载荷已改变时检查 reset。[逐行抓线、成眼与 124 行复位对照](examples/diagnostics/wire-splicing-01/README.md)

IKEA 场景启用采样式 USD 发布时，在每次装配约束启用或释放之前，把当前物理位姿发布到 USD。编辑运行中的关节可能触发 PhysX 根据 USD 重建刚体。以 KYRRE 的 5 mm 托盘网格实验为例，两次相同官方前缀都在第 6,708 行锁腿。修正发布顺序后，第 6,800 至 10,000 行的座板位置误差从 2.860 mm 降至 0.0002 mm。定位同类偏移时，保留接合前、接合后第一个物理步和下一次插入时的物体世界位姿，并与全频发布对照。

同一问题也可用一份会触发约束的模型动作复现。KYRRE 的 6,400 行诊断回放关闭相机，第 4,827 行锁腿。旧采样模式的下一行座板相对全频发布偏离 108.457 mm。修正后全部 6,401 个边界的 98 维位置、87 维速度、16 维实际命令都与全频对照逐值相等。

KYRRE 的托盘采用原长宽高的封闭三角面，水平面按最长 5 mm 边长的矩形网格划分，再沿对角线拆分。先量螺钉在托盘上静置时的位置和转角，再追首次抬高 1 mm 及首颗螺钉的轴向与横向误差。细分改善躺放螺钉的接触。PGS 配合相同网格在官轨第 6,708 行锁腿，TGS 单独配合网格到第 9,750 行仍未锁腿。公共入口与单独实验的前 14,500 行官轨在所有控制边界上产生完全相同的实际位置、速度与命令。

STEGESUND 里，两根斜交木支撑的完整凸体会报错接触面。调试时保留当时的夹角，沿真实分离轴移动其中一根，在正间隙和已知深穿两侧分别测量。几何间隙 0.050 mm 时，原 SDK 接触报告穿入 57.306 mm。将每根 395 mm 木支撑沿长轴等分为四个凸体后，同位置测得正间隙 0.052 mm。在同一夹角上制造 15 mm 穿入，两种表示均报告 15.723 mm。公开入口用修订版执行原模型的 23,521 行和 400 行保持，累计报告的最深穿入为 0.541 mm，装配得 0 分。该回放的上下两路装配相机在全部 749 个时刻对齐。[几何与复位检查](../../tests/roboarc_lite/check_ikea_reset.py)

再在同一对支撑的穿入门槛附近密集取样。24 组固定朝向的构型中，四段凸体与原生 18 次同判，八段为 17 次。原生读到 9.700 mm 时，两者分别读到 10.168 和 8.132 mm。应同时核对真实几何包络与求解器给出的穿入量。[原始世界顶点、接触点与可复算的阈值扫描](examples/diagnostics/stegesund/README.md)

## 用独立模型复核开环轨迹的末段

Horseshoe Ring 01 的官方 11,519 行在 PGS 版本上完成抓环，但终态的环边缘仍越过目标区下界 16.05 mm。逐一检查环网格到目标区六个面的距离，能把抓取、搬运、入区和稳定保持分别定位。GPT-6.2 Astra Extra High 在同一冻结版本使用右手支撑马蹄铁、左手移环。目标端在第 1,073 行通过，耗时 26.825 s，全部永久连接完整，连续安静 0.500 s。两次从初态重放这份模型动作均在相同行通过。原生引擎执行同一批动作时，末段连续安静 0.265 s，单次严格评分为 0。视频上方是原生引擎回放，下方是目标引擎的独立模型执行。[同步四机位录像](examples/horseshoe-ring-01-astra.mp4) · [模型实际提交的动作](examples/horseshoe-ring-01-astra.npz)

```bash
bash scripts/robodojo.sh roboarc-lite replay --task horseshoe-ring-01 \
  --roboarc "$ROBOARC_ROOT" --instances "$RUNS/instances" \
  --trajectory scripts/roboarc_lite/examples/horseshoe-ring-01-astra.npz \
  --out "$RUNS/debug/horseshoe-astra"
```

从 RoboExact 公共入口在 RTX 5090 上复验，此样例仍在第 1,073 行通过。动作归档 SHA-256 为 `1d9d4a69e7a7b7dcff54b48704ffb856d90386ce97b867d4a0cb768e282cf118`。启动记录和结果文件都注明 `specified_trajectory`，并保存实际评分的输入校验和。

**Interlocked Claws 10 的末段要同时看放置和静止。** 官方 6,221 行结束时，目标和余件均已进入指定区域，持物角速度使稳定计时不足。在同一初态和官方前缀之后单独打开左手，62 行后通过；继续闭合 160 行仍为 0。这组追加动作定位了放手的作用。独立 Astra 执行时，左手第 128 行抓目标，第 1,596 行放手，第 1,619 行在 Isaac Sim 通过。原生引擎执行同一份提交动作，第 1,412 行仍持物时已经通过。发布规则允许持物。[双引擎录像](examples/interlocked-claws-10-astra.mp4) · [模型动作](examples/interlocked-claws-10-astra.npz)

在 `interlocked_claws_rd_hard` 中，从 55 个工件几何的原始 `solimp`、`solref` 重建零穿入处的法向加速度弹簧，再读回 SDK 的刚度和阻尼。相同 RTX PRO 6000、相同 1,619 行模型动作下，修订前两件均正确放置但只稳定 0.4475 s，修订后稳定 0.5000 s 并得 1 分。公共入口实测的 1,620 个关节位置、速度、力矩边界，以及 126 个物体位姿与速度采样，均与独立运行逐值一致。复验命令沿用上面的 `replay --trajectory` 示例，将任务名和 NPZ 文件替换为本项即可。[运行版本、状态比对与成绩](examples/interlocked-claws-10-astra.json)

### 两爪分离、绳体交接和定向穿孔

**Interlocked Claws 12。** 比对两个完整工件网格的分区间距。Astra 在 L40 上独立执行 1,517 行，37.915 s 时原判通过，间距 177.680 mm，规定最小间距为 10 mm。相同动作在原生引擎上，右手在第 313 行失去抓持，20 ms 窗口的平均力达到 60.197 N，超过 60 N 的脱扣阈值。原生终局间距为 −45.631 mm。追查第二件丢失时，同时保存约束力的原始时间窗和真实抓持状态。 两次在原冻结版本从初态回放都在同一行通过。四机位影片共 119 个时刻，其中 117 个时刻两台引擎均有画面。[双引擎视频](examples/interlocked-claws-12-astra.mp4) · [原始动作](examples/interlocked-claws-12-astra.npz) · [两次复验和公共入口成绩](examples/interlocked-claws-12-astra.json)

**Rope Threading 06 与 07。** 用绳的材料坐标给每次拾取和交接编号，并在每次放手前后记录各孔口的穿越方向。06 的 Astra 回合在第 3,438 行通过，原判要求的顺序为 G1−、A+、G2+、B−、G3−，末段双手释放且持续稳定 0.52 s。06 的目标端第 235 行左手接住材料段 493，右手仍抓段 488。第 240 行的同步观测中，原生端只有右手抓住段 488。这份动作在目标端的两次全长复跑都得 1 分，原生端单次严格复跑得 0 分。[06 的双引擎视频](examples/rope-threading-06-astra.mp4) · [06 的提交动作](examples/rope-threading-06-astra.npz) · [06 的抓持和评分记录](examples/rope-threading-06-astra.json)

07 在第 2,443 行通过，第四个目标是 T−。重放 07 的模型动作时，两引擎在第 272 行都过了 G1。随后 Isaac 在第 374 行接入左手，原生左手未能接住，并在第 392 行丢失 G1。遇到终局少孔，先核对第一次交接时两端实际抓住的绳段，再追后续孔序。[07 的双引擎完整影片](examples/rope-threading-07-astra.mp4) · [07 的模型动作与两次复验](examples/rope-threading-07-astra.json)

Rope Threading 06 的标准官轨说明，应保存每次孔序变化。Isaac 第 2,736 行首次记录 G2+，第 3,016 行又失去这次穿越，之后未记录 B−。只看首次通过孔口会漏掉导致终局零分的退回。[06 的标准官轨录像和孔序变化](examples/diagnostics/rope-threading-06/README.md)

在 Rope Threading 07 的标准官轨中，两端都按顺序通过前四个孔。原生第 3,980 行通过最后的 G3−，Isaac 的 683 个评分采样都没有记录这个穿越，终点时绳体已静止。诊断绳索回放时，把孔序、净空和静止时间分别记录，并注明每端的采样间隔。[四视角标准官轨与穿孔时刻](examples/diagnostics/rope-threading-07/README.md)

布料的候选证据、抓取判定和约束生效各有时钟。对齐物理 tick 后再对照两端的节点编号。Fold 04 的首抓在 Isaac 比原生晚一 tick，旧版证据又比自身判定早记一 tick。校正记录后，可以分别读出两种偏差。[首抓的三个时刻和实际节点](examples/diagnostics/blanket-fold-04/README.md)

Bed Bolt 03 的钥匙静置在两处支承上，两处载荷的转矩会抵消。核算超速时，把接触点和摩擦锚对实际质心的角冲量与两根刚体的角动量变化比较，并另列内部棘轮反力。Bed Bolt 05 还需把关节位置差分与求解后的角速度分开采样。[03 的连续子步与动量闭合](examples/diagnostics/bed-bolt-03/final-key-momentum.json) · [05 的带载与隔离夹具实测](examples/diagnostics/bed-bolt-05/README.md)

对带独立视觉模型的任务，检查两端首帧是否同时显示操作对象。Fiber Bundling 09 的 MuJoCo 简化渲染会保留夹爪与夹具并漏画纤维束。原版三机位应选择发布的 Nyx 渲染器，再用相同控制行和仿真时间配帧；双引擎录像会在原生标题中写明已知渲染器。

### Cast Coil 05 的单步净空差

若连续计时仅差一个评分步，先取最后一个未合格时刻的实测碰撞盒。Cast Coil 05 的两端同跑 8,832 行官方动作，在第 88,120 个评分步只有机器人净空条件不同。用同一评分函数交叉代入两端的机械臂和工件，再逐关节交换，能把这一步的差距具体定位到左侧指垫、银件和左肘。保留直接写盘的子步区间，并在波形上注明由终态时钟推算的尾段。[诊断、完整双引擎影片与实测数值](examples/diagnostics/cast-coil-05/README.md)

遇到同系列的下一项，先读场景的实际参数。05 的 23 个金件几何和 15 个银件几何均与 06 共用同一组 `solref`、`solimp`。把已有材料换算应用到这 38 个几何，保留 PGS 和同一份官方输入。L40 的 3.14.0 整段在第 8,832 行达到 0.5000 s，原判 1，终点平移误差 0.820 mm，角误差 0.00512 rad。上排原版、下排 Isaac，均执行官方动作。[两端成功的 3.14.0 录像](examples/reference/cast-coil-05-contact-response.mp4) · [材料系数和原判](examples/reference/cast-coil-05-contact-response.json)

复验同一提交时，记录两台主机的完整状态与原判。公开提交 `8b8afa4` 在 L40 的 8,833 个状态边界均与成功录像相同，RTX 5090 在第 375 行首次出现差异，终点分别为 0.5000 和 0.4975 秒。用第 8,812 行存档的手臂与工件位姿重算，两台机器的银件净空分别为 5.049429 和 4.934792 mm。保留 5090 手臂、单换 L40 银件，得到 5.049563 mm；反向只换手臂，得到 4.934658 mm。这个临界步可以用实测位姿定位到银件平移。记录中分别标明了重建净空和直接读取的终点时钟。[相同公开提交的双机回执](examples/reference/cast-coil-05-contact-response.json)

### Cast Coil 06 的工件接触与连续稳定时间

完成装配后，按原版 400 Hz 评分时钟检查每一件工件的线速度、角速度和静止计时。3.14.0 编译库与默认接触材料组合在 RTX 5090 上录得金件线速度八次越过 1 mm/s，峰值 1.880 mm/s。工件对桌面的原始接触参数为 `solref=[0.00125,2]`、`solimp=[0.9,0.99,0.001,0.5,2]`。将零压入边界对应的加速度弹簧绑定到该变体的 37 个工件碰撞几何，读回刚度 1,322,314 s⁻²、阻尼 14,545.454 s⁻¹。保持原动作、释放规则与计时，两台机器均在第 8,688 行通过。最终 5090 和 L40 的最高线速度分别为 0.587 和 0.580 mm/s。复查同一材料实现的 Claws 10 时，使用原模型已提交的 1,619 行控制，也在 L40 上通过。[两端材料参数与实测结果](examples/reference/cast-coil-06-contact-response.json) · [3.14.0 双引擎影片](examples/reference/cast-coil-06-contact-response.mp4)

## 已成功案例怎样指导下一项

| 症状 | 用哪个成功案例对照 | 直接测什么 |
|---|---|---|
| 工件看似拼好，松手后掉分 | Cast Coil 05/06 | 物体相对平移、相对转角、桌面支撑与连续静止时间一起看。两份成功记录的末态平移误差约为 **0.740 / 0.187 mm**，都连续满足判据 **0.500 s**。 |
| 穿过孔，但终态位置仍错 | Lock Picking 04、Slotted Post Ring 02 | Lock 分开验同轴、杆体穿过所有转盘和稳定计时。Slotted 分开验目标环所在区域、其余部件所在侧、连接完整性及静止。两项的原判保持时间均为 **0.500 s**。 |
| 球在笼条边缘被卡住 | Hedgehog in Cage 06 | 在运行中的 PhysX 场景逐个查固定笼条的碰撞面与求解器。成功版本将 **262** 个矩形笼条各注册为 **12** 个三角面，使用 PGS。从初态执行 **2,864 / 2,864** 行后，球入区，底座与笼体仍在原侧，连续安静 **2.000 s**，接触审查为空。 |
| 两爪解开后，放置时左腕持续受力 | Interlocked Claws 08 | 导出双肩、双肘的实际求解器参数，分项核对干摩擦驱动、黏滞项和力矩上限，再看腕关节和工件的受力记录。PGS 成功版本的肩、肘力矩上限为 **2.00 / 1.15 N·m**。第 **4,252 / 4,277** 行工件分区和 **0.500 s** 稳定判据同时通过。左腕有 **0.908 s** 的 forcing 记录，原版接触审查为空，评分为 1。 |
| 装配早期正常，末段测试不转 | Clock Assembling 01 | 逐项读两颗螺钉转数、发条卷绕、第四轮转数和保持时间。成功例两颗螺钉分别 **2.00037 / 2.00018 转**，卷绕 **3.57216 rad**。第 **8,046** 个官方动作已通过。 |
| 球和绳到了目标区却少几十毫秒 | Orbits 01 | 对每个桌面子形列出实际许可的绳节和排除的指尖，再以正压入测正法力。修订后的副桌面只与 **53** 个绳节相碰，12 个指尖探针在这一路均为零载。RTX 5090 上的该版本于第 **3,330** 行通过。 |
| 抓到同一片布，后续折叠仍偏 | Blanket Flatten 04、Fold 01 | 比较材料节点编号、首次钉住/释放的物理 tick、手部边界位置及释放后的全部判据。Flatten 的一次成功在第 **2,235** 行，覆盖 **95.77%**、最高 **29.40 mm**，末段连续 **200** 个 tick 达标。Fold 的一次成功在第 **862** 行，另验命名角点、层叠顺序和轮廓。 |
| 走完路线，仍在最后放手时失配 | Buzz Wire 3D 02 | 比较中途放手及末次放手前后杆、夹爪和支承体的位姿与冲量。RTX 5090、3.12 编译库、`f9f4a021` 源码下的成功例为 **3.073 mm / 1.274° / 1 s**。同源码的一次 RTX PRO 6000 录像为 **5.156 mm / 3.285°**，须分别保留成绩和视频。 |

正式包保留 `launch.json`、`code_identity.json`、`source_snapshot.zip`、`result.json` 及逐行动作和状态。通用录像以 `media.json` 标明的相机采样 RGB，关节、物体和评分状态按控制行记录。需要接触力时，在 `replay` 上加 `--contact-wrenches`，保存每个求解子步的接触冲量与摩擦冲量。光学触觉与深度另查独立传感器归档中的实际通道。IKEA 另核末态和最后 1 秒保持。配片通过 `timeline.csv` 对齐实测物理时刻。每个 Astra 成功另记模型、推理强度、输入观测、实际动作和原判成绩。[任务入口](../README.md) · [录像与状态字段](media/README.md) · [官方动作索引](lite.json)

## 保留官轨前缀，重新设计后续动作

| 观察到的现象 | 先检查的量 | 已通过的修正 |
| --- | --- | --- |
| 部件入位，松手时接近规定静稳时长 | 在每个评分 tick 记录连续计时、归零时刻、触发归零的部件和速度 | Hedgehog 07 的官轨执行完后只需再保持 18 行，便满足 2.000 秒。Bed Bolt 03 的首次成功在三个退手阶段各停 200 行，松手后再停 45 行。独立对照从初态走完全部官轨，仅延长末行 396 步也通过。[两个任务的实测静稳曲线](examples/corrected/settling.png) |
| 螺栓已入位，工具仍在运动 | 分别测螺栓深度、工具支点、松手时刻、原判的连续静稳时间及更早的施力事件 | Bed Bolt 05 保留前 1,220 行，再用实际槽位定刀，拧入 14.698 圈，将钥匙杆横放在床架两个支点并撤手。第 42,541 行确认静稳 0.500 秒并得 1 分，整条轨迹有 8 次历史施力事件。[力与静稳时序](examples/corrected/bed-bolt-05-release.png) · [动作与原判](examples/corrected/bed-bolt-05.json) |
| 纤维尖端已经全部过环，护套前缘仍卡住 | 在真实环平面及其前后截面测全部材料点，按实际护套轴线、倾角和孔径纠正横移；受力上升时降低进给，越环后留够静稳时间 | Fiber Bundling 09 在官轨第 8,604 行后首次修正，第 14,756 行从初态通过原判。16 股和 176 个检查点全部通过，最大弯曲 22.396°，静稳 0.500 秒。[动作和原判](examples/corrected/fiber-bundling-09.json) |
| 七项装配完成，碗已放下，最终静稳时钟仍未通过 | 同时保存已接受操作、每只手的支撑力、末态与再保持一秒的最大刚体角速度，以及两个独立承重结果 | IKEA 365+ 在最后一次交接时以左手承担支架载荷，右腕撤出再抓碗。七项操作全部触发后保持末令。两个终点评分分别测得 0.03748 和 0.04458 rad/s，均通过原 2 N 承重。计数中保留早期已经实际执行的 400 行保持。[七项操作与承重](examples/corrected/ikea-ikea365-checks.png) · [原记录](examples/corrected/ikea-ikea365-physics.json) |
| 几何已分离，确认阶段还在运动 | 分开看两只手的目标、谁仍抓持、物体速度和确认时钟 | Cast Keyhole 03 保留全部 12,202 行官轨，把右夹爪目标从 2 mm 改到 37 mm，其余目标保持。Isaac 在后续第 219 行通过。这个结果只证明此动作组合足以通过。[逐项成绩](examples/corrected/cast-keyhole-03.json) |
| 两件分离后仍有深接触复核 | 对齐到同一物理子步和同一凸体对，同时读 PhysX 缓存点、参与求解的接触点和独立几何距离。保留有载和无法归属的观测，用真实交叠的阳性对照复核 | Cast Keyhole 05 的 14,588 个共同边界与前一次物理轨迹相同。纠正接触位置观测后，保留原输入并逐步松开右手，第 14,741 行原判 1。阳性对照仍触发 7.576 mm 的原始深接触复核。[实测来源、原始力矩和复验入口](examples/corrected/cast-keyhole-05-replay.tar.gz) |
| 绳已铺平，手腕收尾仍可能进入净空区 | 同时测活动机器人到绳的净空、绳速、漂移和确认时间 | Knot Untying 05 保留前 2,040 行，固定已松开的右臂，左手完成原轨。第 2,596 行通过时，机器人净空下界 12.784 mm，绳速峰值 0.515 mm/s。[逐项成绩](examples/corrected/knot-untying-05.json) |

一次从初态连续通过就保留一次成功轨迹。登记时写明动作的来源、原封不动的前缀、第一次修正、两端各自的原判终止行和源代码及动作指纹。比较从 checkpoint 得到的对照，可以定位修正生效的动作。正式复现从 seed 0 开始。不同引擎可能在修正开始前后分别达到成功条件，配片应保留各自的末时刻。[修正轨迹、视频与运行方法](examples/corrected/README.md)


## 布料末次抓取

在 Blanket Fold 04 中，先逐行核对实际绑定的布料节点、松手时刻及四角的独立误差。从真实中间态调出的动作在发布初态回放时，左远角偏了约 37 mm，原计划第 8,673 行的抓取落空。保持后续抬腕与放置动作，左手在第 8,734 行夹住邻近的九个合法节点，第 8,811 行实际释放。左远角最终误差 45.3 mm，叠层厚度 30.0 mm。继续模拟到机器人净空、材料漂移和原判的 0.5 秒稳定窗口全部满足，第 8,907 行得到 1 分。调试时记录真实夹持的材料点集合，按角点、叠层、轮廓和释放后的漂移定位下一处问题。[逐行核验与材料记录](examples/corrected/blanket-fold-04-physics.json)

### IKEA 365+ 的机械触觉和采集开销

按控制行、求解子步和相机帧分别存时钟。记下法向冲量和摩擦锚各自的世界作用点，除以该子步时长得到平均力，关于指定原点取力矩；成对刚体上的反力符号相反。传感器加速可以直接读取公开的 PhysX 全接触回调。先与逐点 Python 回调在同一初态、同一动作上比对原始点、摩擦锚和逐指六维载荷，再核对相机深度与已评分回放的所有关节边界。[两种记录器及复核数据](examples/diagnostics/ikea365/README.md#ikea-365-多模态记录)


### Fiber Bundling 09 的终局稳定时间

核对完成股数、过环、最大弯角和绞角后，最后再读两个引擎自己的稳定计时。14,756 行的同一输入在 Isaac 刚好达到 0.5000 秒；原版两次均为 0.4775 秒。另一份预先冻结的 14,885 行输入在两端都通过，Isaac 和原版分别在第 14,717、14,719 行提前结束。将每个输入的散列、评分和录像放在一起，保留各自的真实终帧。异机重复时逐字段核对关节、纤维、控制和时钟。[原版与 Isaac 均通过的记录](examples/corrected/fiber-bundling-09-frozen.json) · [另一输入的异机数据比对](examples/corrected/fiber-bundling-09-cross-host.json)

### 实际握点与多步装配

- 线材按材料段编号比较握点。Wire Splicing 01 在原版开始形成双股绕线时，右手同时支撑红线的两个分支，左手主动移动蓝线。记录卷绕圈数、卷住双股和折尾各自首次通过的行号，可以还原操作顺序。[双手夹点、真实夹距与原判](examples/diagnostics/wire-splicing-01/first-wrap-materials.json)
- 一只手取工具时，检查另一只手中的零件有没有沿指垫滑动。STEGESUND 对同一夹持状态做了两次 4,600 行实验。用右腕约束实测手掌并适度合指，左手拿起钥匙时右手仍有 43.81 N 双侧夹持。[两组指垫载荷](examples/diagnostics/stegesund/first-bolt-and-key-grips.png)
- 螺纹中途需要换腕时，记录开爪、载荷归零、重新双垫承载的完整过程。SVALLET 把右手与灯泡的相对姿态对齐至原生握点后，在原碰撞形状上继续拧到累计 6.328 圈。[换腕后的角位移与指垫力](examples/diagnostics/svallet/regrip-and-continue.png)
- IKEA 家具在第一颗锁住后，后续抓取仍依赖家具在桌面上的绝对位置。KYRRE 实际搬回工作区，保留了两个已激活的原版约束，撤手后桌面承力 14.48 N。存档含每段的起点与控制散列。[放回桌面时的完整原判](examples/diagnostics/kyrre/recentered-seat.json)
- 将卸载动作接回上一步连续执行，核对零件松手后的位置和角度。STEGESUND 的同一组 9,900 行横杆动作在实测夹持存档上通过，但从上一步连续取杆再回放，静置末角差为 2.218°。两个实验在夹持边界的关节位置、速度和实际控制完全相同。[三种放杆方式的分段原判](examples/diagnostics/stegesund/rod-placement.json)

- 对会冻结当前相对位姿的装配件，在触发焊接当步同时运行原版装配几何检查。STEGESUND 的首栓在真实木面承压并锁住时，栓自身合格，层板仍偏出 2.254 mm。冻结控制从最后一次恢复点可逐子步复现；把起点提前后要重新验收。[首栓状态和实测接触面](examples/diagnostics/stegesund/first-fastener-physical-lock.json)
- 放杆之前保留实际取杆过程。在连续取杆形成的握姿上闭环调整下放、调平和张爪，随后从同一直立起点再执行冻结的动作。两次 Isaac 的终态散列一致。[原版与 Isaac 的 371 对同步画面](examples/diagnostics/stegesund/rod-placement-paired.mp4)
- 比较螺距时，取相同回腕相位且夹指已经卸载的样本。KYRRE 的六个样本中座板净支撑为 0.059–0.148 N，拟合获得 0.565 mm/圈。另一次从发布初态执行 136,780 行拼接输入，只锁住第一条腿。[六个样本与从家位复验的原判](examples/diagnostics/kyrre/second-thread-pitch.json)

### 从夹持状态恢复时的对照

用同一实测存档比较原动作和修正动作，再对照前一步连续运行的终态。STEGESUND 从第 375,000 行恢复时，两种松爪方法均通过原版静置。此前从翻架连续运行的同一段原动作却留下 4.040° 横杆偏角。这个结果只确认恢复后的操作可行。解绳时也应保留原始绳面读数，重采样中心线会改变临界间距。[五个实验的原始控制与测量](examples/diagnostics/astra-6.3/README.md)
