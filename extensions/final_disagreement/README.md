# 期末拓展：模型分歧与干旱变化幅度

本目录只新增独立分析，不导入旧训练/预测/回退程序，不加载模型，不重新生成旧预测。
论文v7及原数据、配置、权重、预测和结果保持原样。

当前状态：已读取24项封存证据完成真实分析，并通过独立复算。新增CSV、图和核验记录位于`results/`。
功能自检中的合成数据未用于实验结果，原v7和历史实验保持原样。

## 主要结果

- 决策期分歧q75：4周1.881947点，12周2.151092点；测试期高分歧为49/120与48/112起点。
- 原选模型4周高/低分歧MSE为0.086136/0.103365，总体方向不支持“高分歧即高风险”；12周为0.676426/0.404815。
- 4周在平稳、大变化两组内高分歧MSE均略高于低分歧，但与总体方向不同，应结合大变化占比24.49%/35.21%解释样本组成。
- 固定保留50%时，两任务原选模型的分歧排序均不及前13周波动排序；12周有局部信号，但不是稳定优胜者。
- 文本融合在两任务大变化组均降低MSE、MAE，在平稳组均提高两种误差；这不是可提前使用的真实变化门控。
- 仅12起点、15起点的交叉组已标注。当前不建议据此上线统一人工复核提示；没有修改仪表盘。

## 输入与身份

需要主控第14轮外置证据根目录，内部具有 `prepared/`、`models/`、`evaluation/`。
`reference_inputs.json` 列出实际所需的24个原文件及其SHA-256，摘自主控分支
`07f84c8400bb77622833d3088471bdc9c5dd0b51` 的
`team_work/main/round17/registry.json`，不复制大型证据到Git。
`selection_predictions.npz` 必须是封存的全选择期预测，脚本只使用其中decision行设置阈值。
网页demo仅有第1步，不能替代完整H步冻结预测。

主控已将原证据24项ZIP上传至固定提交
`65a9a6405556637d8b57f2c34c26daaf9d46bcf7`：
[下载证据包](https://github.com/duzisezodebe47-maker/SafeFAME-TS/blob/65a9a6405556637d8b57f2c34c26daaf9d46bcf7/extensions/final_disagreement/evidence/SafeFAME-TS_期末拓展_原始证据24项.zip)。
ZIP的SHA-256为`63da51c0fa6edd6a8e0864249fb53decb699620305bac6fc833c4b50c0044879`。
下载后解压到全新目录，不与旧证据目录合并。本人分支不重复提交该ZIP或其中原始文件。

## 运行

分析使用Python 3.12和NumPy；绘图另需Matplotlib，生成Word另需python-docx。使用已有兼容环境即可，不必安装训练依赖。
以下命令在仓库根运行，参数中的路径由使用者提供，不在程序中硬编码：

```powershell
py -3.12 -B extensions/final_disagreement/self_check.py
py -3.12 -B extensions/final_disagreement/analyze.py --data-root <第14轮证据根目录> --out extensions/final_disagreement/results
py -3.12 -B extensions/final_disagreement/plot_results.py --results extensions/final_disagreement/results
py -3.12 -B extensions/final_disagreement/verify_results.py --data-root <第14轮证据根目录> --results extensions/final_disagreement/results
py -3.12 -B extensions/final_disagreement/build_report.py --results extensions/final_disagreement/results --output <新的Word文书路径.docx> --commit <当前代码提交号>
```

输出目录必须位于本拓展目录内且尚不存在；复跑请指定新的 `--out`，避免替换已有新增结果。
输入缺失返回 `BLOCKED_MISSING_INPUTS`、退出码2，不生成空结果冒充实测。
格式、来源哈希或指标不匹配返回失败，不修改旧文件适配。

## 固定口径

- 候选为Last、Ridge、DLinear。先按预测步计算三模型总体标准差（ddof=0），再对H步平均，乘原训练标准差还原为DSCI点。
- H=4和H=12分别使用决策期分歧分数的75%分位（NumPy linear）作为阈值；`score >= threshold` 为高分歧。平分边界不强求25%的高分歧占比。
- 测试真值NPY在阈值确定后才加载。阈值函数只接收决策期预测分数，不接收标签。
- 描述性大变化为 `abs(末周真实DSCI - 起点前最后DSCI) >= 20`，其余为较平稳；真实变化仅在事后分组使用。
- MSE、MAE沿用论文训练标准化尺度，先对每起点H步平均，再对起点平均；组数按起点计，重叠窗口不视为独立重复。
- 保留比例固定10%到100%，向上取整为起点数，低分数优先；分数平分按origin_index升序。
- 波动参照为起点前13周真实观测值的总体标准差（ddof=0），不含目标窗口。
- 随机参照1000次，种子2026，按 `SeedSequence([seed,H])` 区分任务；同一抽样的嵌套前缀用于全部保留率，两模型共享子集。
- 随机带为随机保留误差的2.5%/97.5%蒙特卡洛分位，不是置信区间或显著性检验。
- 小于20起点的组作描述性标记；20不是统计显著性门槛。空组留空，不填零。

## 新增输出

`origins.csv`：逐起点分数、日期、提示、事后变化及两模型误差。
`thresholds.csv`：决策期阈值及口径。
`groups.csv`：高低分歧、大/小变化及交叉分组的样本数和MSE/MAE。
`retention.csv`：两模型、两任务、三个参照的风险—保留率结果。
`audit.json`：原输入哈希、软件版本和检查范围。
`retention.png`、`cross_groups.png`：仅读新增CSV制图。
`verification.json`：使用两两差方差恒等式独立核对分歧、阈值、全部逐起点误差、36行分组和120行保留率，确认输入哈希未变。

本次环境：分析Python 3.12.10、NumPy 2.5.3；制图Python 3.12.10、Matplotlib 3.10.6；文书Python 3.12.14、python-docx 1.2.0。
制图和文书读取已生成的CSV，不重新调用旧模型。图中随机带仅为蒙特卡洛参照分位。

分析核验原始数组origin_index、日期、窗口步数、完整目标同段、训练期标准化、Last恒等性、来源登记哈希、v7全测试期指标，以及高低组加权汇总。
`self_check.py` 的合成数组只验证功能，不能作为实验结果。

## 解释边界

现有测试期已多轮研究，本拓展只能称事后探索。应同时报告不优于随机/历史波动参照的负结果；
不能将人工复核提示写成已实现功能、不确定性保证或干预有效性的证据。
提交仅允许本目录的新增文件，不合并主控分支，不推送主目录改动。
