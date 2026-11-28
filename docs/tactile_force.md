# RoboExact 指尖触觉与力输出

基于 RoboExact `d909314`、Isaac Sim 6.2 和仓库锁定的 Isaac Lab 3.0。双臂 X5 的每只夹爪有两个指尖。用常规评测命令加 `--tactile` 启用。自定义配置可设置 `camera.tactile.enabled=true` 和 `camera.tactile.force_enabled=true`。关闭 force_enabled 可单独采光学触觉。

## 将力送入策略

**双臂 X5 的 DP**　使用本仓库的力输入适配器时，四个指尖依次为左臂指 0、左臂指 1、右臂指 0、右臂指 1。每指按压入、图像向右、图像向下排列，单位为 N。在原 `agent_pos` 后拼接这 12 个分量，三路外部相机照常编码。历史堆叠后送入 `predict_action` 的形状为 `[batch, history, original_state_dim + 12]`。输出动作维度由原机器人配置决定。

训练和推理须采用相同的分量顺序、坐标系和状态归一化。适配器需要按扩展输入训练的 DP 检查点。原视觉 DP / RISE 仍可通过原命令运行。下面是使用力适配器的双进程示例，在仓库根目录启动。将示例路径替换为包含编号检查点文件的目录。

```bash
# DP 环境：启动支持力输入的策略服务
export PYTHONPATH="$PWD:$PWD/XPolicyLab:${PYTHONPATH:-}"
python -m src.eval_client.dp_fingertip_force \
  --config-path XPolicyLab/policy/DP/deploy.yml --host 127.0.0.1 --port 19000 \
  --overrides bench_name=RoboDojo task_name=insert_key env_cfg_type=arx_x5 \
  action_type=joint seed=0 checkpoint_path=/path/to/force_trained_run

# 仿真环境：连接同一个端口
bash scripts/robodojo.sh client --task insert_key --policy-name DP \
  --env-cfg arx_x5 --action-type joint --policy-host 127.0.0.1 --policy-port 19000 --tactile
```

**单臂 3D 绕线任务**　`src.buzz_wire_capture.run` 将两个指垫的力放进下一次 `agent.act(obs)` 的 `obs["tactile"][side]`，side 对应场景的 `tactile_mounts`。在有效指垫内累加每个物理子步的接触冲量，除以上一控制区间的实际时长。相反的切向接触可相互抵消。重置帧的 `force_valid` 为 false，后续有效空载区间返回零。每个观测及其时间窗同步写入 trajectory.jsonl，原 HDF5 图像/力幅值网格仍按相机帧率独立记录。冻结的示例控制器保持原算法，支持力的 agent 可直接读取这些字段。

```python
pads = {side: (p["normal_force_n"], *p["shear_force_xy_n"])
        for side, p in obs["tactile"].items() if p["force_valid"]}  # 绕线任务，单位 N
```

双臂 X5 返回整根指节接触合力的瞬时采样，绕线任务返回指垫窗口内接触的区间均值。两种数据的来源分别记为 `physx_rigid_finger_link` 和 `physx_pad_window`。

可分别在仿真和 DP 的 Python 环境执行接口回归：

```bash
python -m unittest discover -s tests -p test_fingertip_force.py -v
python -m unittest discover -s tests -p test_buzz_wire_force_input.py -v
# DP 环境，沿用上面的 PYTHONPATH
python -m unittest discover -s tests -p test_dp_fingertip_input.py -v
```

## 从采集到落盘

1. `env/environment/task_env.py` 在物理场景构建前为目标机器人启用接触报告。每个目标指节挂一个 PhysX ContactSensor 和原有的内部深度相机。
2. `env/camera_manager/capture/tactile_capture.py` 把深度换成光学压入量，再经 Taxim 得到 RGB。接触传感器独立读取该刚性指节所受的接触法向合力与摩擦合力。两项都是世界系下的向量，单位 N。
3. `env/camera_manager/capture/fingertip_force.py` 将两项相加，用本步指节姿态的逆旋转变换到指节系，再投影到本指胶面的图像右、图像下、压向胶内三个方向。分量保留正负号。斜面上的接触法线可能相对胶面倾斜，因此胶面内的分量也可能来自斜面法向反力。
4. `ObsManager.get_obs()` 返回 `obs["tactile"][pad]`。既有 `rgb`、`indentation` 和 `contact` 仍表示光学读数。评测器随指尖视频保存 `episode_*_tactile_force_{success,fail}.csv`。每个视频帧每指一行，同帧的四指共用物理步号；力采样是该次观测对应的物理步，未对两个视频帧之间的力取峰值或均值。

| 每指字段 | 定义 |
| --- | --- |
| normal_force_n | 胶面法向的有符号分量，受压为正，单位 N |
| shear_force_xy_n | 两个有符号胶面切向分量，依次沿触觉图像右方、下方，单位 N |
| force_physics_step / force_sim_time_s | 场景物理步号 / 按固定物理步长换算的仿真时间，单位 s |
| force_source | physx_rigid_finger_link，整个刚性指节上由原生接触传感器报告的合力 |

四指名为 left_finger_0、left_finger_1、right_finger_0、right_finger_1。CSV 分别展开两个切向分量，同一 episode 内可以按 video_frame 和 pad 对齐。仅开启光学触觉时，观测省略力字段，评测器不写力文件。原生摩擦缓冲不可用会报错，避免把缺测写成零。

## 哪些接触可以解释

光学窗口约 6 × 8 mm，机械碰撞面仍是原来的整个指节。已知仅胶面受到单一物体加载时，可以把仿真合力与胶面参考力作对照。指背、指侧、对侧指节或多个物体同时接触时，这些力也可能进入合力。多处大小相同方向相反的力可能抵消。这个接口不提供逐像素压力场。光学接触标志不门控力，空夹自碰或窗口外接触应单独识别。

接触报告的通道以目标版本 PhysX 的支持范围为准。现有 FEM 球图证实的是光学压入。每种软体或布料应与独立加载参考分别验收；在确认力的报告链路前，软体场景的零值不能用作力标签。

## 在 6.2 和真机上的验收

在仓库根目录先跑 `python -m unittest discover -s tests -p test_fingertip_force.py -v` 做 CPU 接口测试。在配置好的 RoboExact 6.2 Python 环境运行 `python -m scripts.check_fingertip_force_physics --device cuda:0`，它单独检查一个 1 kg 刚体的空载、静置法向和正反滑动摩擦，不需要策略权重。脚本打印实测值，条件不满足则以异常退出。这个简化夹具的阈值只用于集成检查。再用 X5 任务跑下表的实际指尖检查；刚体夹具无法代替真实手指安装验证。

| 顺序 | 操作 | 检查 |
| --- | --- | --- |
| 空载 | 张开夹爪，记录四指一段时间；再空夹闭合 | 检查零点和是否发生机械自碰，两段分别记录 |
| 单指法向 | 刚性探头只压一个胶面，逐级施加已知载荷再卸载 | Fn 的符号、斜率、串扰；对照独立参考载荷。其余指保持悬空 |
| 两轴剪切 | 在恒定法向预载下，沿图像左右、上下分别正反向缓慢加载 | 对应 Ft 分量换号，记录另一轴串扰；分别报告粘着和滑动阶段 |
| 姿态与范围 | 旋转手腕后重复同样的胶面局部加载；另做一次指背接触 | 局部力分量在可重复误差范围内一致；指背加载展示整指节读数的范围 |
| 时间 | 对齐物理步、光学帧、参考力和加载动作的开始与结束 | 报告采样间隔、时间偏移、迟滞；按 episode 与手指分组 |

真机使用实际触觉硬件的 pad 编号、时间戳和坐标变换。用经标定的多轴参考力传感器和单指夹具同步取得参考力、触觉图与载荷方向，并统一反作用力符号。若实机直接输出三轴力，将读数去零偏并旋转到上述局部轴系。若实机只输出 RGB，须用同步参考力拟合和独立验证 RGB/图像序列到 Fn、Ft 的估计器，并测试无纹理或无可跟踪剪切形变时的可辨识性。法向力实验不能代替切向标定。实机来源应区分实测和图像估计，实机时间采用采样时间戳及指定时钟域，勿继承仿真物理步号。

建议按指尖和加载轮次留出测试数据，分别报告三轴 MAE、符号、零漂、串扰和延迟，并记录传感器布置、载荷范围和安装方向。阈值按实际硬件与任务公差确定。
