# 双臂触觉任务说明与工件资产

每个任务目录中的 README 包含给执行者的指令、初始布局、随机化规则、允许的观测、成功判据和已有验证范围。配置文件用于环境搭建。评测时，仅把指令表中对应任务的英文指令与本组允许的观测交给策略，避免泄露布局答案和判分状态。

| 任务说明 | 重点检查 | 配置 | 指令 | 工件入口 |
|---|---|---|---|---|
| [C2 湿滑器皿交接](c2_wet_handover/README.md) | 接管后的持续湿滑、独立持稳与单垫过载 | [R21](c2_wet_handover/task.yaml) | [C2](c2_p8_agent_instructions.json) | [试剂瓶](../../assets/usd/c2_gl45_wet_50ml.usda) |
| [P8 遮挡下探查与插接](p8_blind_terminal/README.md) | 首次选组、插接纠偏与不可逆弯针 | [R26](p8_blind_terminal/task.yaml) | [P8](c2_p8_agent_instructions.json) | [接线柱](../../assets/usd/p8_long_pin_r26.usda) |
| [悬空自封袋滑封](upright_silicone_pouch/README.md) | 连续跟踪扣条与松手后回开 | [v3](upright_silicone_pouch/task.yaml) | [自封袋](upright_silicone_pouch_agent_instructions.json) | [袋体](../../assets/usd/upright_silicone_pouch.usda) |
| [双臂穿线与卡滞恢复](cable_buckling_recovery/README.md) | 贯穿、交接与右手独拉的真实进给 | [Newton-1](cable_buckling_recovery/task.yaml) | [穿线](cable_buckling_recovery_agent_instructions.json) | [导套与线缆](../../assets/usd/Cable_Routing.usda) |
| [拉链错位张紧与闭合](zipper_recovery/README.md) | 卸载后逐齿闭合与双臂张力调节 | [ZR-04](zipper_recovery/task.yaml) | [拉链](zipper_recovery_agent_instructions.json) | [拉链与布袋](../../assets/usd/Zipper_Recovery.usda) |

## 查看资产

保留 `assets/usd/layers/` 下的二进制网格和入口文件的相对位置。穿线与拉链默认显示 L2。可打开对应任务说明中的 L1、L2、L3 预览。自封袋三级共用静态袋体。P8 资产单位为毫米，转换至米制舞台时只缩放一次。场景中的动态变形、接触、传感器和双臂均需由运行环境装配。

## 接入范围

五个目录提供设计说明、配置和关键资产。本次未在[任务注册表](../env/task_registry.py)中新增执行入口。统一接入目标遵循[仓库环境](../env/base_env.py)和[输入输出协议](../core/contracts.py)，以 Newton / MJWarp 推进双臂，FlashTac 处理指垫接触，每 1 ms 更新物理，每 40 ms 执行一次动作。具体任务的材料模型和子步耦合见各自说明。

C2 的旧适配器与 P8 的独立双臂原型单独标注。新三项的开发记录来自各自的验证工程。既有对照、参数样例和静态预览均不能替代在当前分支完成的端到端验收。
