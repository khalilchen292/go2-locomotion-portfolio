# Unitree Go2｜四足强化学习与直行侧偏诊断

这个项目用 Isaac Lab / RSL-RL 训练 Go2 平地速度跟踪策略。先用足端接触时序定位拖脚和同起同落，再分别试验非足端接触、足端防滑和对角步态奖励。策略能走之后，继续追问：**直行跑偏，是机头转了，还是机身相对机头在横移？**

本仓库公开的是**左右镜像增强、离线评估代码和仿真实验数据摘录**。仓内脚本不连接 Go2，也不启动训练或仿真；不包含模型权重、完整训练环境、真机部署代码或外部项目源码。

[![Go2 平地直行仿真，局部跟随视角](media/go2.gif)](media/go2_model1895_cmd08_seed42.mp4)

[查看完整回放（约 10 秒，固定视角）](media/go2_model1895_cmd08_seed42.mp4) · 目标速度 0.8 m/s · `model1895` · `seed42`

动图裁取了前 5.8 秒，并跟随 Go2 移动，方便看落脚。判断直行侧偏时请看原始固定视角和下方的配对数据。

## 实验结果

| 平地直行、目标 vx = 0.8 m/s | 左右镜像增强 B 相比无增强 A |
| --- | --- |
| 相对起始朝向的航向平均绝对误差 | 8/8 个评估配对下降 |
| 机体平均绝对横向速度 `mean(abs(vy))` | 7/8 个评估配对下降 |
| 重置、采样到的非足端触地 | 这 16 条新回放均未观察到 |

两个独立训练种子分别训练 A/B，两组使用相同环境步数预算；B 追加左右镜像样本，不加镜像损失。每对模型在四种匹配初始条件下评估，包括两个评估种子的零速起步以及同评估种子下 `±0.15 m/s` 横向初速度扰动。每条回放 500 步（10 s），取 2.00–9.98 s 分析；使用确定性策略，不加外层航向或横移补偿。8 对是**评估配对**，不是 8 次独立训练。

航向 MAE 是每帧相对开跑方向的包裹角差的绝对值均值；`mean(abs(vy))` 用机体坐标衡量左右移动，不会因正负抵消。路径净侧偏相对开跑方向，通过世界平面速度积分得到，可拆成「沿当前机头前进的侧偏」和「相对机头横移的侧偏」。例如训练 seed 43 左向扰动时，航向误差下降，但机体横向速度从 `0.0549` 增至 `0.0721 m/s`。因此不能只看航向，或只看终点侧偏。

完整表格见 [高速直行 A/B 复验](results/flat_08_initial_state_ab.md)。结论限于此平地配置和起步条件：同指令不代表实际速度相同，结果不代表真机，也不代表其他地形。

## 运行离线实验

Python 3.10 及以上。重算 A/B 指标不需要 GPU 或第三方依赖：

```bash
python summarize_ab.py
python report.py examples/summary.json
python heading_drift_demo.py examples/gait_samples.jsonl
```

`results/rollouts.csv.gz` 只保留 16 条仿真回放计算指标需要的数值字段；`examples/` 是同一实验中的一条回放摘录。CSV 不包含表格中用于参考的历史回放，也不包含足端接触数据。

如需运行全部单元测试，先在独立 Python 环境安装 PyTorch CPU 版（此处用实测的 2.3.1）：

```bash
python -m pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu
python -m unittest discover -v
```

## 代码说明

- `go2_symmetry.py`：48 维观测、12 维动作的左右镜像，支持单条序列和 PyTorch 批量张量。关节按 hip、thigh、calf 分组，每组顺序为 FL、FR、RL、RR；交换左右腿，hip 同时取反。观测还需镜像机体速度、角速度、重力和速度指令中的对应分量。
- `ppo_augmentation.py`：供项目使用的 RSL-RL 数据增强回调摘录，拼接原始批次和镜像批次，仅支持该配置的 `policy` 观测组。对接其他环境前，应重新验证观测段和关节轴顺序。
- `heading_drift_demo.py`、`report.py`：侧偏分解和评估摘要；测试覆盖镜像索引与符号、分析窗口、跨回合重置和输入错误。

方法参考：Mittal 等，[*Symmetry Considerations for Learning Task Symmetric Robot Policies*](https://arxiv.org/abs/2403.04359)（ICRA 2024）。
