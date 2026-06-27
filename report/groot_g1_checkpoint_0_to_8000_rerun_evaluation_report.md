# GR00T G1 checkpoint 0-8000 重新评测报告

生成时间：2026-06-23 UTC

## 1. 评测方法

本次按 `report/groot_g1_finetune_evaluation_report.md` 中的扩展 open-loop 方法重新测评，未复用旧结果。评测脚本逻辑与 `repos/Isaac-GR00T/gr00t/eval/open_loop_eval.py` 保持一致：从离线 LeRobot 数据集中读取观测，模型预测 action chunk，再与数据集真实 action 计算未归一化 action MSE 和 MAE。

关键设置：

| 项目 | 设置 |
| --- | --- |
| dataset | `datasets/processed/g1_fruit_pick_43d_lerobot` |
| embodiment tag | `new_embodiment` |
| 抽样 | 每类水果随机 10 条轨迹 |
| 随机种子 | `20260623` |
| 总轨迹数 | 40 |
| 每条最大步数 | 80 |
| action horizon | 16 |
| 指标 | unnormalized action MSE / MAE |
| 有效评测记录 | 360 / 360 |
| 失败记录 | 0 |

说明：`checkpoint-1000` 到 `checkpoint-8000` 使用 `checkpoints/gr00t_n17_g1_43d/g1_fruit_43d_abs_single_gpu_accum4_saveonly_8k` 下的 checkpoint；该目录没有 `checkpoint-0`，因此 `checkpoint-0` 使用本地可用的 `checkpoints/gr00t_n17_g1_43d/g1_fruit_43d_abs_4gpu/checkpoint-0`。它包含 `new_embodiment` 的 processor/statistics，可作为训练前初始化基线；但它和 1000-8000 不在同一个输出目录，解读 checkpoint0 对比时应保留这个前提。

抽样结果：

| 水果类别 | task_index | 轨迹 ID |
| --- | --- | --- |
| apple | 0 | `5`, `10`, `25`, `71`, `145`, `146`, `198`, `201`, `255`, `270` |
| pear | 1 | `326`, `404`, `416`, `427`, `435`, `436`, `452`, `487`, `514`, `546` |
| grapes | 2 | `585`, `588`, `603`, `619`, `629`, `637`, `651`, `704`, `790`, `791` |
| starfruit | 3 | `847`, `903`, `911`, `974`, `1031`, `1047`, `1052`, `1059`, `1067`, `1080` |

## 2. 总体结果

| checkpoint | n | Avg MSE | MSE std | Avg MAE | MAE std | MSE vs ckpt0 | MAE vs ckpt0 | MSE vs ckpt1000 | MAE vs ckpt1000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| checkpoint-0 | 40 | 0.179848 | 0.010909 | 0.276642 | 0.007204 | baseline | baseline | n/a | n/a |
| checkpoint-1000 | 40 | 0.016251 | 0.007041 | 0.060328 | 0.010890 | -91.0% | -78.2% | - | - |
| checkpoint-2000 | 40 | 0.018199 | 0.010615 | 0.057655 | 0.016751 | -89.9% | -79.2% | +12.0% | -4.4% |
| checkpoint-3000 | 40 | 0.010235 | 0.004244 | 0.045107 | 0.008432 | -94.3% | -83.7% | -37.0% | -25.2% |
| checkpoint-4000 | 40 | 0.009494 | 0.004962 | 0.038423 | 0.007322 | -94.7% | -86.1% | -41.6% | -36.3% |
| checkpoint-5000 | 40 | 0.008628 | 0.005003 | 0.035288 | 0.008355 | -95.2% | -87.2% | -46.9% | -41.5% |
| checkpoint-6000 | 40 | 0.006865 | 0.004210 | 0.030586 | 0.007199 | -96.2% | -88.9% | -57.8% | -49.3% |
| checkpoint-7000 | 40 | 0.005753 | 0.003369 | 0.027428 | 0.005894 | -96.8% | -90.1% | -64.6% | -54.5% |
| checkpoint-8000 | 40 | 0.004995 | 0.003547 | 0.025646 | 0.006293 | -97.2% | -90.7% | -69.3% | -57.5% |

逐 checkpoint 变化：

| 阶段 | Avg MSE 变化 | Avg MAE 变化 |
| --- | --- | --- |
| checkpoint-0 -> checkpoint-1000 | -91.0% | -78.2% |
| checkpoint-1000 -> checkpoint-2000 | +12.0% | -4.4% |
| checkpoint-2000 -> checkpoint-3000 | -43.8% | -21.8% |
| checkpoint-3000 -> checkpoint-4000 | -7.2% | -14.8% |
| checkpoint-4000 -> checkpoint-5000 | -9.1% | -8.2% |
| checkpoint-5000 -> checkpoint-6000 | -20.4% | -13.3% |
| checkpoint-6000 -> checkpoint-7000 | -16.2% | -10.3% |
| checkpoint-7000 -> checkpoint-8000 | -13.2% | -6.5% |

总体观察：

1. `checkpoint-0` 到 `checkpoint-1000` 是最大跃迁，Avg MSE 从 0.179848 降到 0.016251，下降 91.0%；Avg MAE 从 0.276642 降到 0.060328，下降 78.2%。这说明模型在前 1000 step 已完成主要动作分布对齐。
2. `checkpoint-2000` 的 Avg MSE 比 `checkpoint-1000` 高 12.0%，但 Avg MAE 低 4.4%。这属于中间 checkpoint 的波动，尤其 MSE 对少数大误差更敏感。
3. 从 `checkpoint-3000` 开始，总体 MSE/MAE 基本持续改善；`checkpoint-8000` 是本次评测的整体最优点，Avg MSE 为 0.004995，Avg MAE 为 0.025646。
4. 相对 `checkpoint-1000`，`checkpoint-8000` 的 Avg MSE 降低 69.3%，Avg MAE 降低 57.5%。相对 `checkpoint-0`，MSE/MAE 分别降低 97.2% / 90.7%。
5. `checkpoint-7000` 到 `checkpoint-8000` 仍有净收益，MSE 继续下降 13.2%，MAE 下降 6.5%，但边际收益已经小于早期阶段。

## 3. 按水果类别分析

按类别 Avg MSE：

| checkpoint | apple | pear | grapes | starfruit |
| --- | --- | --- | --- | --- |
| checkpoint-0 | 0.181535 | 0.175752 | 0.187831 | 0.174275 |
| checkpoint-1000 | 0.015855 | 0.018961 | 0.013896 | 0.016293 |
| checkpoint-2000 | 0.015037 | 0.017764 | 0.021576 | 0.018418 |
| checkpoint-3000 | 0.009338 | 0.010067 | 0.011078 | 0.010459 |
| checkpoint-4000 | 0.009181 | 0.009335 | 0.010019 | 0.009440 |
| checkpoint-5000 | 0.006939 | 0.008837 | 0.011667 | 0.007070 |
| checkpoint-6000 | 0.006683 | 0.006717 | 0.006528 | 0.007531 |
| checkpoint-7000 | 0.004978 | 0.006559 | 0.005053 | 0.006422 |
| checkpoint-8000 | 0.003936 | 0.004772 | 0.004975 | 0.006298 |

按类别 Avg MAE：

| checkpoint | apple | pear | grapes | starfruit |
| --- | --- | --- | --- | --- |
| checkpoint-0 | 0.277386 | 0.274255 | 0.281383 | 0.273545 |
| checkpoint-1000 | 0.058450 | 0.064511 | 0.057383 | 0.060969 |
| checkpoint-2000 | 0.052653 | 0.055736 | 0.063126 | 0.059107 |
| checkpoint-3000 | 0.042141 | 0.044103 | 0.048092 | 0.046090 |
| checkpoint-4000 | 0.037326 | 0.038056 | 0.040325 | 0.037985 |
| checkpoint-5000 | 0.033153 | 0.035128 | 0.040208 | 0.032662 |
| checkpoint-6000 | 0.030450 | 0.029384 | 0.031616 | 0.030893 |
| checkpoint-7000 | 0.026682 | 0.027313 | 0.027414 | 0.028302 |
| checkpoint-8000 | 0.024513 | 0.024055 | 0.026506 | 0.027509 |

每类最优 checkpoint：

| 水果类别 | 最低 MSE | 最低 MAE |
| --- | --- | --- |
| apple | checkpoint-8000 (0.003936) | checkpoint-8000 (0.024513) |
| pear | checkpoint-8000 (0.004772) | checkpoint-8000 (0.024055) |
| grapes | checkpoint-8000 (0.004975) | checkpoint-8000 (0.026506) |
| starfruit | checkpoint-8000 (0.006298) | checkpoint-8000 (0.027509) |

类别观察：

1. apple：从 `checkpoint-0` 的 MSE 0.181535 降到 `checkpoint-8000` 的 0.003936，是四类中最终 MSE 最低的一类；7000 到 8000 仍明显改善。
2. pear：`checkpoint-8000` 同时取得最低 MSE 和最低 MAE。`checkpoint-2000` 到 `checkpoint-4000` 后误差明显下降，后续持续改善。
3. grapes：`checkpoint-2000` 有明显 MSE 波动，随后恢复下降；最终 `checkpoint-8000` 最优，但其标准差仍相对较高，说明部分 grapes 轨迹仍是主要误差来源。
4. starfruit：`checkpoint-8000` 的 MSE 最低，MAE 最低点在 `checkpoint-6000`。6000 以后 MSE 继续改善，但 MAE 小幅回升，说明少数维度或少数轨迹的绝对误差分布没有完全同步改善。

## 4. 高误差轨迹

`checkpoint-8000` 下 MSE 最高的轨迹：

| 记录 | MSE | MAE |
| --- | --- | --- |
| checkpoint-8000 / grapes / traj 603 | 0.018948 | 0.050751 |
| checkpoint-8000 / starfruit / traj 1067 | 0.016142 | 0.041821 |
| checkpoint-8000 / pear / traj 416 | 0.009779 | 0.029730 |
| checkpoint-8000 / starfruit / traj 847 | 0.008223 | 0.027779 |
| checkpoint-8000 / starfruit / traj 1047 | 0.008166 | 0.032368 |
| checkpoint-8000 / starfruit / traj 1059 | 0.007677 | 0.031216 |
| checkpoint-8000 / pear / traj 326 | 0.007631 | 0.029619 |
| checkpoint-8000 / starfruit / traj 1052 | 0.006771 | 0.030221 |

除 `checkpoint-0` 外全部训练后 checkpoint 中 MSE 最高的记录：

| 记录 | MSE | MAE |
| --- | --- | --- |
| checkpoint-2000 / starfruit / traj 1067 | 0.053121 | 0.104812 |
| checkpoint-2000 / grapes / traj 603 | 0.050156 | 0.110186 |
| checkpoint-2000 / pear / traj 452 | 0.039648 | 0.087478 |
| checkpoint-1000 / pear / traj 326 | 0.036024 | 0.092708 |
| checkpoint-1000 / pear / traj 416 | 0.034234 | 0.087588 |
| checkpoint-2000 / apple / traj 145 | 0.031329 | 0.077360 |
| checkpoint-2000 / pear / traj 326 | 0.031063 | 0.080296 |
| checkpoint-1000 / grapes / traj 603 | 0.027945 | 0.084365 |
| checkpoint-1000 / starfruit / traj 1047 | 0.027550 | 0.078600 |
| checkpoint-2000 / grapes / traj 619 | 0.025806 | 0.070725 |

这些高误差样本主要用于定位后续误差分析重点。整体最优 checkpoint 仍是 `checkpoint-8000`，但 grapes 与 starfruit 中个别轨迹的高 MSE 提示还可以继续检查轨迹长度、动作尖峰、遮挡或标注/执行差异。

## 5. 结论

1. 本次重新测评覆盖 9 个 checkpoint、4 类水果、每类 10 条随机轨迹，共 360 条逐轨迹评测，全部成功。
2. `checkpoint-8000` 是当前整体推荐 checkpoint：Avg MSE=0.004995，Avg MAE=0.025646，也是 apple、pear、grapes 的 MAE/MSE 主要最优点；starfruit 的 MAE 在 `checkpoint-6000` 略低，但总体差距不大。
3. 与 `checkpoint-1000` 相比，继续训练到 8000 step 仍带来显著收益，说明当前 8k 训练没有出现整体过拟合迹象。中间的 `checkpoint-2000` 和部分类别波动不影响 3000 以后总体向好的趋势。
4. 该评测仍是 open-loop imitation error，只衡量动作预测接近真实数据的程度，不等价于真实机器人闭环成功率。部署推荐以 `checkpoint-8000` 为首选，并在真实或仿真闭环任务中验证抓取成功率、放置成功率和安全边界。

## 6. 产物

| 产物 | 路径 |
| --- | --- |
| 本报告 | `report/groot_g1_checkpoint_0_to_8000_rerun_evaluation_report.md` |
| 曲线图 | `report/groot_g1_checkpoint_0_to_8000_rerun_eval_curves.png` |
| 逐轨迹 CSV | `report/groot_g1_checkpoint_0_to_8000_rerun_open_loop_results.csv` |
| 逐轨迹 JSON | `report/groot_g1_checkpoint_0_to_8000_rerun_open_loop_results.json` |
