# Step 2 B：单模板与五模板

[实验报告](deliverables/B实验交付报告.pdf) · [结果与统计工作簿](deliverables/数据与表格/B实验结果与数据统计.xlsx) · [终端截图](deliverables/命令与截图/) · [实验流程图](deliverables/流程图/B实验流程.png) · [结果说明](结果说明.md)

本目录包含固定阈值主实验、患者配对重采样、源域验证集选阈值和冻结模型的同图像对照。四份正式测试预测均逐份核对过 SHA-256，校验记录在 `results/run_metadata.json`。工作簿与报告仅保留汇总统计，逐患者文件和模型资源留在本地。

### 八组原生终端截图

所有截图均在 macOS 终端执行相应命令并结束后用系统窗口截屏保存。每组附同一次运行的标准输出、退出码、耗时和 PNG 的 SHA-256。编号按内容排列，实际时间见 [执行记录](deliverables/命令与截图/execution_log.json)。

| 主实验与病例抽查 | 冻结推理与补充分析 |
|---|---|
| [01 正式预测复算](deliverables/命令与截图/01_命令与结果.png) | [08 六次本地推理](deliverables/命令与截图/08_命令与结果.png) |
| [02 数据统计](deliverables/命令与截图/02_命令与结果.png) | [04 配对区间和阈值](deliverables/命令与截图/04_命令与结果.png) |
| [03 分类指标和纠错](deliverables/命令与截图/03_命令与结果.png) | [05 同图像表征对照](deliverables/命令与截图/05_命令与结果.png) |
| [07 反向变错病例汇总](deliverables/命令与截图/07_命令与结果.png) | [06 推理一致性核验](deliverables/命令与截图/06_命令与结果.png) |

截图中 `tee "$log"` 将输出同时写入本地日志。只复算指标时，可直接执行下面不带管道的命令。若需要自行保存同类记录，在终端设置 `set -o pipefail`，为每次执行指定不同的本地日志名，然后用系统窗口截图功能保留命令和结果。第 08 组将依赖警告单独写入本地 `$log.err`。

`record_terminal.py` 用于核对现有 PNG 和同一次运行的 shell 记录，只生成 TXT 和 JSON。对每个编号 `NN`，脚本从本地 `private/terminal/` 读取 `NN` 的原始标准输出、`NN.command` 的完整命令、`NN.start` 的开始时间戳，以及 `NN.done` 的退出码和结束时间戳。记录来自 zsh 的 `preexec` 和 `precmd` 钩子。窗口截图保存在 `deliverables/命令与截图/NN_命令与结果.png`。

## 补充实验

主表沿用 Step 1 正式预测和 F1 阈值 0.5。配对区间、验证集选阈值与冻结特征对照单列，以免混淆原始评测与本地复跑。

1. 先按下方正式评测流程建立主表和五例病例页。仅有四份正式 CSV 时，可用 `.venv/bin/python step2/member_b/supplement.py --bootstrap-only` 复算目标域配对区间。
2. 按 [冻结推理复现](冻结推理复现.md) 配置隔离的推理环境，再在仓库根目录执行下列命令。第一条使用独立 Python 3.12 环境，其余命令在统计环境运行。需要原始图像、基础模型缓存、四份正式预测和配套元数据。无需 GPU 或 LoRA 权重。

```bash
step2/member_b/private/val_work/.venv/bin/python -u -B step2/member_b/reproduce_frozen.py --brief
.venv/bin/python step2/member_b/supplement.py
.venv/bin/python step2/member_b/frozen_drift.py
.venv/bin/python step2/member_b/audit_supplement.py
.venv/bin/python step2/member_b/check_replay.py
.venv/bin/python step2/member_b/review_regressions.py
```

- `results/supplement/` 下含 1,000 次配对重采样明细、五类与共同四类区间、源域验证集 190 个网格评估值、阈值和两域 F1 对照。
- `results/supplement/drift/` 下含同图像余弦、文本变化、类内与类间距离、域间差异、SVD、散点图和两幅 t-SNE。抽样患者索引仅存入 `private/drift/`。
- `private/cases/adaptive.html` 对原五位患者复核阈值。`private/cases/regressions.html` 另列五位目标域患者，每病种选一例由对变错，排除原五人。依次选择两种预测距离 0.5 的最小值最大的患者，用样本编号打破并列。病例按已知标签筛选，不能用于推断总体发生率。
- `audit_supplement.py` 核验本次指定数据、代码哈希和预期结果。若换模型或输入，不能沿用本次报告中的结论。详见交付包中的 `补充实验/verification.json`。

完成主实验后，`.venv/bin/python step2/member_b/prepare_delivery.py --stats` 生成统计表与工作簿输入，`--summary` 打印分类汇总。工作簿生成脚本需要 Node.js 和 `@oai/artifact-tool`，报告生成脚本需要 `reportlab`、Pillow 与本机 Arial Unicode 字体。

## 本地复现正式评测

在仓库根目录执行：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r step2/member_b/requirements.txt
.venv/bin/python step2/member_b/evaluate_predictions.py \
  --predictions step2/member_b/private/step1_inputs \
  --resources '../step0交接资源'
```

`--predictions` 可指向任意包含以下四份 CSV 的目录，脚本递归查找并要求每份恰好出现一次；`--resources` 是已有原图根目录，包含 `mimic/files/` 和 `chexpert/train/`，用于生成五例病例页。

```text
predictions_experiment_pretrained_mimic_test_100pct_seed42.csv
predictions_experiment_pretrained_chexpert_test_100pct_seed42.csv
predictions_experiment_pretrained_5prompts_mimic_test_100pct_seed42.csv
predictions_experiment_pretrained_5prompts_chexpert_test_100pct_seed42.csv
```

上面的正式评测命令只读取已有预测和病例原图。补充冻结推理另需 Step 0 资源。输入字节哈希须与 `step2/member_a/results/run_metadata.json` 中的四份正式 `frozen_prompts` 记录一致。

脚本检查唯一 `sample_id`、正式运行标识、全部有效测试样本、五类标签与 mask、概率范围及两种模板对齐；随后复用 `src/metrics.py` 重算，并与 Step 1 正式报告及汇总表核对。逐患者预测行数应为 MIMIC 206、CheXpert 762，而不是 manifest 的总行数 500、1000，因为全无效标签行在推理前被跳过。

## 输出

- `results/macro_summary.csv`、`macro_changes.csv`：两域整体指标及五模板减单模板的变化。
- `results/class_summary.csv`、`class_changes.csv`：逐病种指标、标签计数及变化。
- `results/transfer_summary.csv`：MIMIC 减 CheXpert 的有符号差值，并补充相同四类的 AUC。
- `results/five_method_summary.csv`：两种预算下五方法总表。训练方法沿用 Step 1 正式汇总，冻结方法来自本次重算并标记复用。
- `results/paired_error_counts.csv`、`paired_domain_summary.csv`：纠正、变错、两者均正确/错误的配对计数及患者级覆盖。
- `results/run_metadata.json`：来源文件与代码哈希、核验结果、环境版本、病例筛选规则。
- `results/figures/`：三张 PNG 图及对应 SVG。
- `private/cases/index.html`：含本地原图的五例组内病例页，配套 `case_review.csv`、`case_probabilities.csv` 和全量纠错候选表。

病例采用固定排序，优先覆盖不同病种，在 MIMIC 取两例、CheXpert 取三例，各为不同患者；先按错误概率和纠正后概率到 0.5 阈值距离的较小者降序，再按 sample_id 和病种打破并列。案例仅展示确实发生的标注级纠错，全部样本的反向变错同时保留在聚合计数中。原图已附，未据此增加临床诊断结论。

## 统一口径

F1 固定阈值为 0.5，AUPRC 为 Average Precision，缺定义的指标写为 `NA`。冻结方法没有训练预算实验和多种子方差；五方法表在 10% 和 100% 栏复用同一冻结结果，不作为独立运行。Linear Probe 的 Step 1 汇总只有四位小数，输出不声称提升原始精度。MIMIC 肺不张缺少有效阴性，主表 AUC 是源域四类、目标域五类；补充的共同四类 AUC 统一病种集合。

## 仅使用 GitHub 汇总的备用模式

没有逐患者预测时，可以运行：

```bash
.venv/bin/python step2/member_b/build_summary.py
```

备用模式输出到 `aggregate_only/`，不会覆盖正式结果。它只分析已有正式汇总，不完成患者配对、原始概率重算和病例筛选。不会使用 `outputs/` 的 `check16` 接口测试结果。

## 交付范围

公开分支包含代码、复现说明、汇总表、流程图、报告和终端截图。逐患者预测、病例明细、胸片及交接检查记录保存在 Git 忽略的 `private/`。本地运行不会自动提交或推送 GitHub。
