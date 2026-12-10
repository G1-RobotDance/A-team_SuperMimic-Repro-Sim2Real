# G1 机器人舞蹈 — 源码提交包

本包包含 G1 机器人舞蹈项目 `[13]` 阶段的核心源码：低转向编舞（v7）、偏移修复、训练与验证脚本。编舞来自**队员自编自录的一段人类跳舞视频**的裁剪拼接。
代码已去除所有写死的绝对路径，改为相对路径，可在任意机器上运行（需自备数据与依赖，见下）。

## 队伍信息

| 项目 | 内容 |
|---|---|
| 报名编号（队伍编号） | `ROBOT261947J` |
| 团队名称 | ITAEM_RobotDance |
| 学校 / 所属单位 | 广东海洋大学 |
| 组别 | 本科组 |
| 指导老师 | 陈小瀚 |
| 队员 | Triste、李佳怡、李柏霖（3 人） |

## 仿真平台与机器人模型（赛题 3.1 / 3.2 要求）

| 项目 | 名称与版本 | 来源 |
|---|---|---|
| 仿真平台 | **mujoco** `~=3.16.0`、**mujoco-warp** `~=3.16.0`（GPU 加速） | 参考 demo 仓库 `supermimic/NJU-SuperMimic/pyproject.toml` |
| 训练框架 | **mjlab** `1.6.0`（基于 MuJoCo Warp 的可微仿真训练框架） | 参考 demo 仓库 `mjlab_research/pyproject.toml` |
| 策略训练方法 | SuperMimic（冻结世界模型上的可微策略梯度，非 PPO） | 参考 demo 仓库 `supermimic/` |
| 机器人模型 | **Unitree G1**（29 关节，50 Hz 控制），模型文件 `g1.xml` | 宇树科技公开模型，经 mjlab `asset_zoo/robots/unitree_g1/xmls/g1.xml` 引入 |

> 说明：平台与模型来自参考 demo 仓库（基线 commit `e4e2b7a`），本队在其上做编舞、奖励、数据修复与验证。完整复现需自备上述依赖、动作数据 `.npz` 与模型权重 `.pt`（见下）。

## 目录结构

```
g1_work/
├── dance_compose/        # 编舞主线：自编自录跳舞视频裁剪成片段、拼接编排、降速、出图
│   ├── choreograph_v7.py      # ★ v7 编舞主脚本：从跳舞视频裁剪的片段中挑 4 段低转向拼接、降速
│   ├── resample_v7.py         # v7 重采样/降速
│   ├── make_v7_val.py         # 生成 v7 验证集
│   ├── choreograph.py / choreograph_v3.py       # 早期编舞版本（保留作迭代记录）
│   ├── compose_*.py           # 合成、分镜、主题化
│   ├── check_balance_*.py     # 检查动作平衡性
│   ├── sheet_*.py             # 出候选对照图
│   └── render_seg_sheets.sh   # 批量渲染分镜
├── fix_quat_sign.py      # ★ 四元数符号跳变修复（消除假角速度尖峰）
├── smooth_yaw.py         # ★ 朝向/偏移平滑修复
├── m_yaw.py / m_yaw2.py  # 偏航角分析
├── fix_ref.py / clean_ref.py / slow_ref.py / build_vfix.py  # 参考动作修正与降速
├── joint_err.py / joint_tune.py / curve.py / curve_one.py   # 关节误差与曲线诊断
├── train_choreo.sh       # 编舞微调训练
├── train_vel.sh / train_vel2.sh / train_vel3.sh  # 速度/奖励重平衡迭代训练
└── verify_choreo.sh      # 训练中定期验证
```

★ 标记的是 `[13]` 阶段的关键改动文件。

> **脚本归属说明**：本队验证视频调用的是参考仓库自带的 `scripts/render_video.py`（正面视角 `--camera front`），量化诊断脚本在服务器端运行并输出评测 JSON；这两个脚本**均不在本源码包内**，本包只含 v7 编舞、数据修复与训练验证脚本。
> **证据链说明**：文档中的末朝向 7.1°、末位置 0.74 m、平均奖励 0.967 等指标来自 `[13]` 记录与服务器评测 JSON，视频仅为**定性对照回放**，指标不是从视频逐帧量得。

## 路径说明

- 所有路径均为相对于 `g1_work/` 目录的路径，不再写死机器绝对路径。
- 训练脚本假定公开 demo 仓库 `ljy_Demo/` 与 `g1_work/` 位于同一级目录。
- 请从 `g1_work/` 目录运行脚本。

## 运行依赖（需自备，本包不含）

- 公开 demo 仓库 `ljy_Demo`（第三方训练框架，需自行获取并放在同级目录）
- 动作数据 `.npz`、模型权重 `.pt`、Python 环境（numpy / scipy / imageio 等）
- 数据、权重体量很大，不属于源码，未随包提交。

## 未包含的内容及原因

- `tmp/` 下的临时诊断脚本、其他课程作业（hw12）脚本：与本项目无关。
- v8 / v8b / v8c / v9 / v10 / v11 / v12 的编舞与训练脚本：属于后续探索实验，不在 `[13]` 阶段范围内。
- jwfw / mrmr 相关脚本、以及 ft2 / tf4 模型对比绘图（`plot_val6/`）：另一条实验支线，与 v7 主线无关。
- v4 / v5 / v6 早期编舞与 `dance_v6` 验证集脚本：v7 之前的迭代版本，非本次交付视频所用。
- LaFan1 原始数据可视化（`data_raw/lafan1/`）：第三方数据集工具，与本队编舞无关。
- `.log` / `.mp4` / `.npz`：日志、视频、数据，不是源码。
