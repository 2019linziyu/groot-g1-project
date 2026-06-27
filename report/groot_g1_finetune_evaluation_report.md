# GR00T G1 微调与评测报告

生成时间：2026-06-23 UTC

## 1. 任务与数据概况

本次任务针对 Unitree G1 水果抓取放置数据集对 `groot_g1`/GR00T-N1.7 进行微调，并结合训练 loss 曲线和微调后模型的 open-loop 轨迹预测误差评估性能变化。

说明：任务指南 PDF 位于 `demo/02-人形机器人-发布.pdf`。当前环境缺少 `pdftotext`，且未安装 PyMuPDF/pypdf，`strings` 只能读取到大量压缩对象和图片流，无法可靠抽取 PDF 正文。因此本报告的可复现实证依据来自项目内 README、配置文件、训练日志、checkpoint 状态和实际运行的评测命令。

数据集与处理结果：

| 项目 | 内容 |
| --- | --- |
| 原始数据目录 | `datasets/PhysicalAI-Robotics-GR00T-Teleop-G1` |
| 处理后数据目录 | `datasets/processed/g1_fruit_pick_43d_lerobot` |
| 数据描述 | Unitree G1 上半身水果 pick-and-place 遥操作数据 |
| 任务数 | 4 类：apple、pear、grapes、starfruit |
| episode 数 | 1094 |
| frame 数 | 123689 |
| fps | 20 |
| 状态/动作维度 | 43D 关节状态与 43D 关节动作 |
| 图像模态 | `rs_view` |
| 语言模态 | `annotation.human.task_description` |

4 个任务文本如下：

| task_index | 语言任务 |
| --- | --- |
| 0 | Pick up the red apple and place it on the plate |
| 1 | Pick up the yellow pear and place it on the plate |
| 2 | Pick up the green grapes and place it on the plate |
| 3 | Pick up the yellow starfruit and place it on the plate |

## 2. 微调配置

微调入口为 Isaac-GR00T 的 `gr00t/experiment/launch_finetune.py`，实际训练配置保存于：

`checkpoints/gr00t_n17_g1_43d/g1_fruit_43d_abs_4gpu/experiment_cfg/config.yaml`

关键配置：

| 项目 | 配置 |
| --- | --- |
| base model | `nvidia/GR00T-N1.7-3B` |
| embodiment tag | `new_embodiment` |
| modality config | `configs/g1_joint43_abs_config.py` |
| 训练数据 | `datasets/processed/g1_fruit_pick_43d_lerobot` |
| action representation | absolute joint action |
| action horizon | 16 |
| global batch size | 32 |
| GPU 数 | 4 |
| optimizer | `adamw_torch` |
| learning rate | `1e-4` |
| weight decay | `1e-5` |
| warmup ratio | 0.05 |
| tune LLM | false |
| tune visual | false |
| tune projector | true |
| tune diffusion model | true |
| state dropout | 0.2 |
| image augmentation | brightness 0.3, contrast 0.4, saturation 0.5, hue 0.08 |

训练日志显示模型总参数量约 3.144B，可训练参数约 1.621B，占 51.54%。这说明本次并非全量微调视觉/语言骨干，而是主要微调动作生成相关模块和投影层。

## 3. Loss 曲线分析

可用 checkpoint 包括 `checkpoint-1000`、`checkpoint-4000`、`checkpoint-5000`、`checkpoint-6000`，另有 `checkpoint-7000` 但缺少完整 trainer/processor 状态，因此本报告不把它作为主评测点。

从 `checkpoint-6000/trainer_state.json` 抽取到 600 条 loss 记录，记录间隔为 10 step。关键 loss 点如下：

| step | loss | learning rate |
| ---: | ---: | ---: |
| 10 | 1.4496 | 0.0000018 |
| 100 | 1.1424 | 0.0000198 |
| 500 | 0.4301 | 0.0000998 |
| 1000 | 0.1539 | 0.00009932 |
| 2000 | 0.1246 | 0.00009398 |
| 3000 | 0.0988 | 0.00008388 |
| 4000 | 0.0922 | 0.00009398 |
| 5000 | 0.0985 | 0.00008946 |
| 6000 | 0.1081 | 0.00008387 |

分段统计：

| checkpoint | log 数 | 首条 loss | 最后一条 loss | 最小 loss | 前 10 条均值 | 后 10 条均值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | 100 | 1.4496 | 0.1539 | 0.1426 | 1.27518 | 0.15670 |
| 4000 | 400 | 1.4496 | 0.0922 | 0.0749 | 1.27518 | 0.09202 |
| 6000 | 600 | 1.4496 | 0.1081 | 0.0673 | 1.27518 | 0.08337 |

结论：

1. 前 1000 step loss 从 1.4496 快速下降到 0.1539，说明模型很快学到 43D G1 动作分布与数据集模态对齐。
2. 1000 到 4000 step 继续下降，后 10 条 loss 均值从 0.15670 降到 0.09202，下降约 41.3%。
3. 4000 到 6000 step 的后 10 条均值进一步降到 0.08337，继续下降约 9.4%，但单点 loss 在 5000/6000 附近有小幅波动。
4. 整体看，loss 已从快速下降进入较平稳收敛阶段。checkpoint-6000 的最小 loss 为 0.0673，后段均值仍优于 checkpoint-4000，但收益已经边际递减。

## 4. Open-loop 评测方法

评测脚本：

`repos/Isaac-GR00T/gr00t/eval/open_loop_eval.py`

该脚本在离线数据集上读取观测，调用模型预测 action chunk，并与数据集中真实 action 比较，输出未归一化动作 MSE 和 MAE。

评测设置：

| 项目 | 设置 |
| --- | --- |
| dataset | `datasets/processed/g1_fruit_pick_43d_lerobot` |
| embodiment tag | `new_embodiment` |
| traj_ids | `0 311 575 807` |
| 覆盖任务 | apple、pear、grapes、starfruit 各 1 条 |
| steps | 80 |
| action horizon | 16 |
| denoising steps | 默认 4 |
| device | CUDA，RTX 4090 49GB |

评测命令模板：

```bash
python gr00t/eval/open_loop_eval.py \
  --dataset-path /inspire/hdd/project/embodied-intelligent-robot-system/linziyu-253108590245/groot_g1_project/datasets/processed/g1_fruit_pick_43d_lerobot \
  --model-path <checkpoint-path> \
  --embodiment-tag new_embodiment \
  --traj-ids 0 311 575 807 \
  --steps 80 \
  --action-horizon 16
```

直接评测基座模型 `nvidia/GR00T-N1.7-3B` 时，脚本报错：该 checkpoint 不支持 `NEW_EMBODIMENT`，支持的是内置 tag，例如 `REAL_G1`、`XDOF` 等。因此，本报告采用同一微调流程中的 `checkpoint-1000`、`checkpoint-4000`、`checkpoint-6000` 做可比性能提升评测。

## 5. 评测结果

单轨迹结果：

| checkpoint | apple traj 0 MSE/MAE | pear traj 311 MSE/MAE | grapes traj 575 MSE/MAE | starfruit traj 807 MSE/MAE |
| --- | ---: | ---: | ---: | ---: |
| 1000 | 0.015234 / 0.063992 | 0.020065 / 0.067189 | 0.023320 / 0.076756 | 0.014193 / 0.062950 |
| 4000 | 0.008998 / 0.042920 | 0.005451 / 0.033769 | 0.021893 / 0.063077 | 0.023292 / 0.068239 |
| 6000 | 0.010088 / 0.044484 | 0.007496 / 0.040910 | 0.012588 / 0.050288 | 0.022657 / 0.064130 |

平均结果：

| checkpoint | Avg MSE | Avg MAE | 相对 checkpoint-1000 的 MSE 变化 | 相对 checkpoint-1000 的 MAE 变化 |
| --- | ---: | ---: | ---: | ---: |
| 1000 | 0.018203 | 0.067722 | baseline | baseline |
| 4000 | 0.014908 | 0.052001 | -18.1% | -23.2% |
| 6000 | 0.013207 | 0.049953 | -27.4% | -26.2% |

任务维度观察：

1. apple：checkpoint-4000 最低，checkpoint-6000 略回升，但仍显著优于 checkpoint-1000。
2. pear：checkpoint-4000 最低，checkpoint-6000 略回升，但仍比 checkpoint-1000 好。
3. grapes：checkpoint-6000 大幅优于 checkpoint-1000 和 checkpoint-4000，是后续训练收益最明显的任务。
4. starfruit：checkpoint-1000 已较低，checkpoint-4000/6000 反而更高，说明该任务在所选单条轨迹上没有随着训练单调提升，可能存在任务差异、轨迹难度差异或后续训练对该轨迹的轻微退化。

## 6. 性能提升结论

综合 loss 和 open-loop 评测，微调是有效的：

1. loss 曲线从 step 10 的 1.4496 快速下降到 step 1000 的 0.1539，并在 4000 到 6000 step 维持在约 0.08 到 0.10 区间，说明模型已完成从基座分布到 G1 43D 绝对关节动作分布的适配。
2. 4 任务平均 open-loop MSE 从 checkpoint-1000 的 0.018203 降到 checkpoint-6000 的 0.013207，下降约 27.4%。
3. 平均 MAE 从 0.067722 降到 0.049953，下降约 26.2%。
4. checkpoint-6000 的平均指标优于 checkpoint-4000，说明 4000 到 6000 step 仍有净收益；但部分任务如 apple、pear 单轨迹在 6000 稍差于 4000，说明继续训练的收益并非所有任务单调一致。

推荐选择：

| 用途 | 推荐 checkpoint | 理由 |
| --- | --- | --- |
| 整体平均性能 | `checkpoint-6000` | 4 任务平均 MSE/MAE 最低 |
| apple/pear 单任务演示 | `checkpoint-4000` | 所选 apple/pear 轨迹误差最低 |
| 后续继续训练起点 | `checkpoint-6000` | loss 后 10 条均值最低，仍保留完整状态可继续 resume |

## 7. 风险与后续建议

1. 本次评测是 open-loop imitation 误差，不等价于真实机器人闭环成功率。真实部署仍需在线或仿真闭环评测。
2. 每类水果只抽取了 1 条代表轨迹，适合快速验证趋势，但不足以作为最终统计显著性结论。建议后续每类至少评测 10 到 20 条轨迹，并按任务分别统计均值、标准差和分位数。
3. `checkpoint-7000` 缺少完整 trainer/processor 状态，本报告未采用。若要使用 7000，需要确认其 processor/statistics 与 checkpoint 目录结构完整可加载。
4. 基座模型不能直接用 `NEW_EMBODIMENT` 评测，因此“相对基座”的数值对比不可直接给出。本报告给出的是同一微调任务内从早期到后期 checkpoint 的性能提升。
5. starfruit 单轨迹在后续 checkpoint 上未提升，建议扩大 starfruit 评测集合，检查是否为单轨迹偶然性；如多轨迹也退化，可考虑早停、任务重采样或按任务混合比例调整。

## 8. 产物路径

| 产物 | 路径 |
| --- | --- |
| 微调输出 | `checkpoints/gr00t_n17_g1_43d/g1_fruit_43d_abs_4gpu` |
| 训练日志 | `logs/gr00t_n17_g1_43d` |
| 处理后数据 | `datasets/processed/g1_fruit_pick_43d_lerobot` |
| 轨迹对比图 | `/tmp/open_loop_eval/traj_0.jpeg`, `/tmp/open_loop_eval/traj_311.jpeg`, `/tmp/open_loop_eval/traj_575.jpeg`, `/tmp/open_loop_eval/traj_807.jpeg` |

## 9. 扩展 Open-loop 评测：每类水果随机 10 条轨迹

为降低单条轨迹偶然性，本次在同一评测方法下扩展到每类水果随机抽取 10 条轨迹，共 40 条。抽样使用固定随机种子 `20260623`，因此可复现。

抽样结果：

| 水果类别 | task_index | 轨迹 ID |
| --- | ---: | --- |
| apple | 0 | `5`, `10`, `25`, `71`, `145`, `146`, `198`, `201`, `255`, `270` |
| pear | 1 | `326`, `404`, `416`, `427`, `435`, `436`, `452`, `487`, `514`, `546` |
| grapes | 2 | `585`, `588`, `603`, `619`, `629`, `637`, `651`, `704`, `790`, `791` |
| starfruit | 3 | `847`, `903`, `911`, `974`, `1031`, `1047`, `1052`, `1059`, `1067`, `1080` |

扩展评测设置：

| 项目 | 设置 |
| --- | --- |
| dataset | `datasets/processed/g1_fruit_pick_43d_lerobot` |
| embodiment tag | `new_embodiment` |
| 每类轨迹数 | 10 |
| 总轨迹数 | 40 |
| steps | 80 |
| action horizon | 16 |
| 指标 | 未归一化 action MSE / MAE |
| 评测 checkpoint | `checkpoint-1000`, `checkpoint-4000`, `checkpoint-5000`, `checkpoint-6000` |

### 9.1 checkpoint0 / 未微调基座模型可测性

直接评测未微调基座模型 `nvidia/GR00T-N1.7-3B` 时，模型权重可以加载，但 `Gr00tPolicy` 在初始化 processor/embodiment 时失败：

```text
ValueError: Embodiment tag 'NEW_EMBODIMENT' (value='new_embodiment') is not supported by this checkpoint.
```

该基座 checkpoint 支持 `REAL_G1`、`XDOF` 等内置 embodiment tag，但不支持本次微调数据使用的 `new_embodiment`。当前 43D G1 数据集的 processor、statistics 和 action/state 配置是在微调流程中为 `new_embodiment` 生成的；本地也没有保存训练开始前的 `checkpoint-0` 目录。因此，当前环境不能给出与本数据集同配置、同动作空间完全可比的 checkpoint0 指标。

结论：**不能直接测出 checkpoint0 的可比性能**。若后续必须评测真正的 step 0，需要在训练脚本初始化完 `new_embodiment` processor/statistics 后、执行第一个 optimizer step 前保存一次完整 checkpoint，再用同一评测脚本加载该目录。

### 9.2 40 条轨迹平均结果

| checkpoint | n | Avg MSE | MSE std | Avg MAE | MAE std | 相对 checkpoint-1000 MSE 变化 | 相对 checkpoint-1000 MAE 变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| checkpoint-1000 | 40 | 0.015475 | 0.005092 | 0.062671 | 0.008044 | baseline | baseline |
| checkpoint-4000 | 40 | 0.011494 | 0.005212 | 0.045363 | 0.008280 | -25.7% | -27.6% |
| checkpoint-5000 | 40 | 0.014661 | 0.009381 | 0.050257 | 0.015349 | -5.3% | -19.8% |
| checkpoint-6000 | 40 | 0.010911 | 0.005855 | 0.044421 | 0.010793 | -29.5% | -29.1% |

按类别均值：

| checkpoint | apple MSE/MAE | pear MSE/MAE | grapes MSE/MAE | starfruit MSE/MAE |
| --- | ---: | ---: | ---: | ---: |
| checkpoint-1000 | 0.014643 / 0.061563 | 0.013825 / 0.061063 | 0.019422 / 0.067111 | 0.014010 / 0.060946 |
| checkpoint-4000 | 0.009926 / 0.043787 | 0.013589 / 0.046151 | 0.010849 / 0.044546 | 0.011612 / 0.046969 |
| checkpoint-5000 | 0.009619 / 0.043339 | 0.018242 / 0.053952 | 0.013079 / 0.048102 | 0.017705 / 0.055634 |
| checkpoint-6000 | 0.009070 / 0.041665 | 0.011907 / 0.044817 | 0.011040 / 0.044600 | 0.011627 / 0.046602 |

### 9.3 扩展评测分析

1. 40 条轨迹统计后，微调收益仍然成立。`checkpoint-6000` 相对 `checkpoint-1000` 的平均 MSE 下降 29.5%，平均 MAE 下降 29.1%，比前面 4 条单轨迹评测更稳健。
2. `checkpoint-6000` 是整体平均最优 checkpoint，Avg MSE 为 0.010911，Avg MAE 为 0.044421。
3. `checkpoint-4000` 与 `checkpoint-6000` 很接近，且在 grapes 的 10 条轨迹均值上略优于 `checkpoint-6000`。如果只看 grapes，`checkpoint-4000` 可作为候选；如果看四类整体平均，仍推荐 `checkpoint-6000`。
4. `checkpoint-5000` 出现明显波动，整体 MSE/MAE 均差于 `checkpoint-4000` 和 `checkpoint-6000`，且标准差最大。主要原因是 pear 和 starfruit 中有若干轨迹误差偏高，例如 pear 的 `326`、`546` 和 starfruit 的 `903`、`1047`、`1067`。这说明训练中间 checkpoint 的单点表现并非严格单调。
5. 前文基于每类 1 条轨迹得出的 starfruit 后续训练可能退化，在 10 条轨迹扩展评测中不再明显成立。starfruit 在 `checkpoint-4000` 和 `checkpoint-6000` 上基本持平，且二者都优于 `checkpoint-1000`。这说明单条轨迹结论存在偶然性，扩展抽样更可信。
6. pear 在 `checkpoint-4000` 的 MSE 均值改善不大，但 MAE 已明显下降；到 `checkpoint-6000` 后 MSE 和 MAE 都优于 `checkpoint-4000`，说明 pear 对后续训练仍有收益。

### 9.4 扩展评测结论

综合每类 10 条随机轨迹，推荐仍使用 `checkpoint-6000` 作为当前最佳整体模型。该 checkpoint 在四类水果平均指标上最低，且 apple、pear 的类别均值也最低；grapes 和 starfruit 与 `checkpoint-4000` 非常接近，没有出现显著劣化。

checkpoint0 不能直接作为本数据集的可比基线，因为基座模型不支持 `new_embodiment`，而本地没有训练前保存的完整初始化 checkpoint。后续若需要严格的“未微调模型”基线，应在微调流程完成自定义 embodiment 初始化后立即保存 `checkpoint-0`，再与后续 checkpoint 使用完全相同的 dataset、processor、statistics、steps 和 action horizon 做 open-loop 对比。

扩展评测产物：

| 产物 | 路径 |
| --- | --- |
| 逐轨迹 CSV | `report/groot_g1_extended_open_loop_results.csv` |
| 逐轨迹 JSON | `report/groot_g1_extended_open_loop_results.json` |
| 评测曲线图 | `report/groot_g1_extended_eval_curves.png` |

