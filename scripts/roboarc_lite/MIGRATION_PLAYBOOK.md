# RoboARC-Lite 迁移调试手册

## 先固定一次可复查的运行

从 seed 0 的公开 `reset()` 开始，保留官方动作的 SHA-256、运行源码快照、实际加载的编译库、GPU 和求解线程。两边各自推进物理。原判首次通过时可以提前停。轨迹耗尽时读取实际成绩。每次成功都记录验证方式，可填写 **官方动作回放通过** 或 **Astra 在目标引擎独立闭环通过**。一个任务可以同时有两种记录。历史成功保留当时的环境条件，当前代码的复现成绩另记。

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

这组命令已在空实验目录实测。Slotted 02 的原版两次都在第 969 行严格通过。RTX 5090 上的 PhysX 回放使用发布的 3.14.0 编译库和 `ecb8e05a` 代码快照，也在第 969 行通过。两端终止时刻为 24.2225 s 和 24.2075 s。双引擎视频包含 122 个同时刻画面和分别保留的两个终止画面。

**对齐评分流程。** 26 项拼图的发布版 verifier 使用 `load_trajectory(..., trusted=False)`，每行按场景自己的控制周期执行，实际终止可发生在行内。22 个动作档另存的 `physics_steps_per_action` 记录了原运行的每行动力学步数，正式打分不读取这列。发布版要求两次从初态回放均成功，至少一次在提交的原行内严格通过，且通过所有适用的接触审查。Flatten、Knot、Rope Threading、Slotted、Orbits、Lock 的原版 verifier 允许末目标额外保持至多 2 s。两次都靠这段保持才成功时得 0 分。四项 IKEA 则在最后一行和随后 1 s 两次检查，并要求两次回放各自的末态、保持末态哈希都可重复。记录中应区分单次严格成功与完整 verifier 复验。

## 从首个分歧往前查

1. **出生状态。** 对同名物体读回源模型与运行中 PhysX 的形状、尺寸、位姿、质量、质心和完整惯量。核对地面、重力、时间步和碰撞许可。凸分解后的形状要查每个子形，额外创建的碰撞体也要计入。Buzz Wire 02 中，两套编译库给六个刚体写出的主惯量轴有差异。在同一初态仅替换这六组轴方向，前 4,800 个求解子步的运动和有载接触便逐值一致。
2. **动作和机器人。** 在相同控制行与物理 tick 比较官方输入、保护器处理后的目标、实测关节位置与速度。Fiber Bundling 09 的一组配对录像中，第 6,867 行第六关节已偏逾 1°，第 7,854 行才首次测到目标偏逾 100 µrad 或 10 µm。用逐子步日志继续向首个异常样本之前追踪。力矩应落在同一子步的输入相位。抓取滑动时，测指尖法向冲量、接触点相对速度、传动耦合和旋转阻力。多接触指垫要测同时加载时的力分配。
3. **操作。** 以首次抓住、失手、对孔、释放或进入目标区为界。记录触发前后两侧的物体位姿、距离正负号、姿态角、接触对与载荷。分别把两端测得的同一姿态交给源判据和目标判据，再用原动作短窗检查力和运动，能区分判据输入错误与动力学分歧。
4. **干预与复跑。** 每次改变一个受测参数或一组有物理耦合的参数。保留旧值对照、同值重写对照和独立载荷。记录改变对首次分歧、后续原子操作和终态分别有何影响。正式成绩要重新从出生执行全程。给完全相同参数做独立复跑，可检验主机、编译库或录像条件的影响。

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
