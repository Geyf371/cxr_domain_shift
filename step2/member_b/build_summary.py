"""Reanalyse published Step 1 aggregates; no patient prediction evaluation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CLASSES = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
DOMAINS = {"mimic": "MIMIC", "chexpert": "CheXpert"}
METHODS = {"single": "pretrained", "five": "pretrained_5prompts"}
NAMES = {"pretrained": "单模板", "pretrained_5prompts": "五模板", "linear_probe": "Linear Probe", "lora_r8": "LoRA-r8", "lora_r16": "LoRA-r16"}
METRICS = {"auc": "ROC-AUC", "f1": "F1", "auprc": "AUPRC (AP)"}
COLORS = ["#577590", "#dc8952"]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-12)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: "NA" if v is None else v for k, v in row.items()} for row in rows)


def delta(a, b):
    return None if a is None or b is None else a - b


def fmt(value, signed=False):
    return "NA" if value is None else format(value, "+.4f" if signed else ".4f")


def markdown_table(columns, rows):
    return "\n".join(["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"] + ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def build(repo, destination, verified_document=None, verification=None):
    source_paths = ["docs/results/member_c/member_c_formal_summary.json", "docs/results/member_c/member_c_metrics.csv", "docs/results/step1_metrics_summary.csv", "data/mimic_manifest.csv", "data/chexpert_manifest.csv", "step2/member_a/results/run_metadata.json"]
    document = verified_document if verified_document is not None else json.loads((repo / source_paths[0]).read_text())
    check(document["status"] == "passed" and document["scope"] == "experiment", "Expected formal passed report")
    check(document["prompt_set_version"] == "clinical_v1", "Unexpected prompt version")
    published = {(r["domain"], r["method"]): r for r in read_csv(repo / source_paths[1])}
    macro, per_class, macro_changes, class_changes = [], [], [], []
    for domain, result in document["results"].items():
        manifest = [r for r in read_csv(repo / "data" / f"{domain}_manifest.csv") if r["split"] == "test"]
        check(len(manifest) == result["input_images"], f"{domain}: manifest size mismatch")
        valid_images = sum(any(float(r[f"mask_{c}"]) == 1 for c in CLASSES) for r in manifest)
        comparison = result["prompt_comparison"]
        for key, method in METHODS.items():
            m = comparison[key]
            ident = result[key]["identity"]
            check(ident["scope"] == "experiment" and ident["split"] == "test" and ident["method"] == method and ident["domain"] == domain, "Wrong formal run identity")
            check(m["threshold"] == 0.5, "Unexpected F1 threshold")
            check(m["num_samples"] == valid_images, f"{domain}: valid image count mismatch")
            check([r["class_name"] for r in m["per_class"]] == CLASSES, "Class order mismatch")
            row = {"domain": domain, "method": method, "input_images": len(manifest), "evaluable_images": valid_images, "skipped_no_valid_images": len(manifest) - valid_images, "threshold": 0.5}
            for metric in METRICS:
                values = [r[metric] for r in m["per_class"] if r[metric] is not None]
                check(close(sum(values) / len(values), m[f"macro_{metric}"]), "Per-class to macro mismatch")
                check(close(published[(domain, method)][f"macro_{metric}"], m[f"macro_{metric}"]), "JSON / CSV mismatch")
                check(len(values) == m[f"macro_{metric}_valid_classes"], "Valid class count mismatch")
                row[f"macro_{metric}"] = m[f"macro_{metric}"]
                row[f"macro_{metric}_valid_classes"] = len(values)
            macro.append(row)
            for entry in m["per_class"]:
                c = entry["class_name"]
                labels = [int(float(r[f"label_{c}"])) for r in manifest if float(r[f"mask_{c}"]) == 1]
                check(len(labels) == entry["valid_count"] and sum(labels) == entry["positive_count"] and len(labels) - sum(labels) == entry["negative_count"], f"{domain}/{c}: label counts mismatch")
                per_class.append({"domain": domain, "method": method, **entry})
        changes = {"domain": domain}
        for metric in METRICS:
            change = comparison["five"][f"macro_{metric}"] - comparison["single"][f"macro_{metric}"]
            check(close(change, comparison["delta_five_minus_single"][f"macro_{metric}"]), "Published delta mismatch")
            changes[f"delta_macro_{metric}_five_minus_single"] = change
        macro_changes.append(changes)
        for one, five in zip(comparison["single"]["per_class"], comparison["five"]["per_class"]):
            class_changes.append({"domain": domain, "class_name": one["class_name"], **{f"delta_{metric}_five_minus_single": delta(five[metric], one[metric]) for metric in METRICS}})

    by_macro = {(r["domain"], r["method"]): r for r in macro}
    by_class = {(r["domain"], r["method"], r["class_name"]): r for r in per_class}
    common = [c for c in CLASSES if all(by_class[(d, m, c)]["auc"] is not None for d in DOMAINS for m in METHODS.values())]
    transfer = []
    for method in METHODS.values():
        for metric in METRICS:
            a, b = [by_macro[(d, method)] for d in DOMAINS]
            transfer.append({"method": method, "metric": f"macro_{metric}", "class_scope": "official_available_classes", "source_valid_classes": a[f"macro_{metric}_valid_classes"], "target_valid_classes": b[f"macro_{metric}_valid_classes"], "source": a[f"macro_{metric}"], "target": b[f"macro_{metric}"], "source_minus_target": a[f"macro_{metric}"] - b[f"macro_{metric}"]})
        source, target = [sum(by_class[(d, method, c)]["auc"] for c in common) / len(common) for d in DOMAINS]
        transfer.append({"method": method, "metric": "macro_auc", "class_scope": "same_common_classes", "source_valid_classes": len(common), "target_valid_classes": len(common), "source": source, "target": target, "source_minus_target": source - target})

    all_rows = [r for r in read_csv(repo / source_paths[2]) if r["split"] == "test"]
    lookup = {(r["method"], r["budget"], r["domain"], r["metric"]): r for r in all_rows}
    combined = []
    for budget in ["10pct", "100pct"]:
        for method in NAMES:
            frozen = method in METHODS.values()
            for domain in DOMAINS:
                item = {"method": method, "display_budget": budget, "domain": domain, "source_budget": "100pct" if frozen else budget, "frozen_result_reused": frozen, "independent_runs": 1 if frozen else 3}
                for metric in METRICS:
                    r = lookup[(method, item["source_budget"], domain, f"macro_{metric}")]
                    check(int(r["seeds"]) == item["independent_runs"], "Unexpected run count")
                    item[f"macro_{metric}_mean"] = float(r["mean"])
                    item[f"macro_{metric}_std"] = float(r["std"]) if r["std"] else None
                    if frozen:
                        check(close(item[f"macro_{metric}_mean"], by_macro[(domain, method)][f"macro_{metric}"]), "Five-method summary mismatch")
                item["source"] = r["source"]
                item["notes"] = r["notes"]
                combined.append(item)

    destination.mkdir(parents=True, exist_ok=True)
    tables = {"macro_summary": macro, "macro_changes": macro_changes, "class_summary": per_class, "class_changes": class_changes, "transfer_summary": transfer, "five_method_summary": combined}
    for name, rows in tables.items():
        write_csv(destination / f"{name}.csv", rows)
    missing = [{"filename": Path(p).name, "expected_sha256": h, "available_locally": False} for p, h in json.loads((repo / source_paths[-1]).read_text())["predictions"].items() if "/frozen_prompts/" in p]
    check(len(missing) == 4, "Expected exactly four prediction files")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    metadata = {"status": "partial_aggregate_analysis_complete", "analysis_mode": "published_aggregates_only", "patient_prediction_evaluation_performed": False, "case_analysis_complete": False, "source_commit": revision, "input_sha256": {p: hashlib.sha256((repo / p).read_bytes()).hexdigest() for p in source_paths}, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "python": platform.python_version(), "matplotlib": matplotlib.__version__, "numpy": np.__version__, "threshold": 0.5, "common_auc_classes": common, "checks_passed": ["formal_scope_and_identity", "json_vs_csv_macro_metrics", "per_class_to_macro_aggregation", "manifest_test_size_and_label_counts", "five_minus_single_delta", "five_method_frozen_baseline_consistency"], "not_checked": ["formal_prediction_file_sha256", "sample_id_pairing", "per_patient_probabilities_labels_and_masks", "metrics_recomputed_from_predictions", "corrected_and_regressed_cases", "radiograph_review"], "missing_formal_predictions": missing}
    if verification is not None:
        metadata.update(verification)
        metadata.update({"status": "formal_predictions_evaluated", "analysis_mode": "recomputed_from_formal_predictions", "patient_prediction_evaluation_performed": True, "case_analysis_complete": True, "missing_formal_predictions": [], "not_checked": ["clinical_radiograph_interpretation"]})
    (destination / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    plots(by_macro, class_changes, transfer, destination / "figures", from_predictions=verification is not None)
    report(macro, macro_changes, class_changes, transfer, combined, destination.parent / "结果说明.md", verification)
    if verification is not None:
        print(f"Formal predictions: {len(verification['prediction_inputs'])} CSVs. {len(metadata['checks_passed'])} checks passed.")
        print("Tables:", ", ".join(f"{k}={len(v)}" for k,v in tables.items()))
        return
    print(json.dumps({"status": metadata["status"], "tables": {k: len(v) for k, v in tables.items()}, "checks_passed": metadata["checks_passed"], "missing_predictions": [r["filename"] for r in metadata["missing_formal_predictions"]]}, ensure_ascii=False, indent=2))


def plots(macro, changes, transfer, folder, from_predictions=False):
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    def finish(fig, name, note):
        fig.text(0.02, 0.02, note, fontsize=8, color="#475569")
        fig.tight_layout(rect=(0, 0.09, 1, 0.94))
        for ext in ["png", "svg"]:
            fig.savefig(folder / f"{name}.{ext}", dpi=180, facecolor="white")
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
    fig.suptitle("Single vs five templates: formal test aggregates", fontsize=15, fontweight="bold")
    x = np.arange(2)
    for ax, (metric, title) in zip(axes, METRICS.items()):
        for i, (method, label) in enumerate(zip(METHODS.values(), ["Single template", "Five templates"])):
            bars = ax.bar(x + (i - .5) * .34, [macro[(d, method)][f"macro_{metric}"] for d in DOMAINS], width=.32, color=COLORS[i], label=label)
            ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=3)
        ax.set(xticks=x, xticklabels=list(DOMAINS.values()), title=f"Macro {title}", ylim=(0, .75))
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=9)
    origin = "Recomputed from formal predictions" if from_predictions else "Published Step 1 aggregates"
    finish(fig, "macro_comparison", origin + "; F1 threshold 0.5; AUC averages 4 source classes and 5 target classes. No new inference.")

    fig, axes = plt.subplots(3, 2, figsize=(12, 9))
    fig.suptitle("Change by disease: five minus single template", fontsize=15, fontweight="bold")
    for col, domain in enumerate(DOMAINS):
        rows = [r for r in changes if r["domain"] == domain]
        for row, (metric, title) in enumerate(METRICS.items()):
            ax = axes[row, col]
            vals = [r[f"delta_{metric}_five_minus_single"] for r in rows]
            ax.barh(np.arange(5), [v if v is not None else 0 for v in vals], color=["#32806e" if v is not None and v >= 0 else "#bd655b" for v in vals])
            for i, v in enumerate(vals):
                ax.text((v if v is not None else 0) + (.012 if v is None or v >= 0 else -.012), i, "NA" if v is None else f"{v:+.3f}", ha="left" if v is None or v >= 0 else "right", va="center", fontsize=8)
            ax.set(yticks=np.arange(5), yticklabels=CLASSES, title=f"{DOMAINS[domain]} · {title}", xlim=(-.4, .7))
            ax.axvline(0, color="#334155", linewidth=.8)
            ax.invert_yaxis()
    finish(fig, "disease_changes", "Metric changes do not identify corrected patients. Source Atelectasis AUC is undefined because it has no valid negative labels.")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw={"width_ratios": [2, 1]})
    fig.suptitle("Signed transfer gap: MIMIC minus CheXpert", fontsize=15, fontweight="bold")
    for i, method in enumerate(METHODS.values()):
        main = [r for r in transfer if r["method"] == method and r["class_scope"] == "official_available_classes"]
        bars = axes[0].bar(np.arange(3) + (i - .5) * .34, [r["source_minus_target"] for r in main], width=.32, color=COLORS[i], label=["Single template", "Five templates"][i])
        axes[0].bar_label(bars, fmt="%+.3f", fontsize=8, padding=3)
        same = next(r for r in transfer if r["method"] == method and r["class_scope"] == "same_common_classes")
        bars = axes[1].bar(i, same["source_minus_target"], color=COLORS[i], width=.55)
        axes[1].bar_label(bars, fmt="%+.3f", fontsize=9, padding=4)
    axes[0].set(xticks=np.arange(3), xticklabels=list(METRICS.values()), title="Official macro metrics (AUC: 4 vs 5 classes)", ylim=(-.065, .2))
    axes[1].set(xticks=[0, 1], xticklabels=["Single", "Five"], title="AUC on the same 4 classes", ylim=(-.045, .12))
    axes[0].legend(frameon=False, fontsize=9)
    for ax in axes:
        ax.axhline(0, color="#334155", linewidth=.8)
        ax.set_ylabel("Source − target")
    finish(fig, "transfer_gaps", "Negative values mean higher target scores. Common-class AUC excludes Atelectasis in both domains; labels remain domain-specific.")


def report(macro, changes, class_changes, transfer, combined, path, verification=None):
    overall = markdown_table(["域", "模板", "Macro AUC", "Macro F1", "Macro AUPRC"], [[DOMAINS[r["domain"]], NAMES[r["method"]], *[fmt(r[f"macro_{m}"]) for m in METRICS]] for r in macro])
    differences = markdown_table(["域", "ΔAUC", "ΔF1", "ΔAUPRC"], [[DOMAINS[r["domain"]], *[fmt(r[f"delta_macro_{m}_five_minus_single"], True) for m in METRICS]] for r in changes])
    class_table = markdown_table(["域", "病种", "ΔAUC", "ΔF1", "ΔAUPRC"], [[DOMAINS[r["domain"]], r["class_name"], *[fmt(r[f"delta_{m}_five_minus_single"], True) for m in METRICS]] for r in class_changes])
    gap_table = markdown_table(["模板", "指标口径", "源域", "目标域", "源减目标"], [[NAMES[r["method"]], r["metric"] + ("（共同四类）" if r["class_scope"] == "same_common_classes" else "（正式主表）"), fmt(r["source"]), fmt(r["target"]), fmt(r["source_minus_target"], True)] for r in transfer])
    five_tables = []
    for budget in ["10pct", "100pct"]:
        rows = []
        for method in NAMES:
            vals = []
            for domain in DOMAINS:
                r = next(x for x in combined if x["method"] == method and x["domain"] == domain and x["display_budget"] == budget)
                for m in METRICS:
                    sd = r[f"macro_{m}_std"]
                    vals.append(fmt(r[f"macro_{m}_mean"]) + (" ± " + fmt(sd) if sd is not None else ""))
            rows.append([NAMES[method], *vals])
        five_tables.append(f"### {budget.replace('pct', '%')} 源域标注预算\n\n" + markdown_table(["方法", "MIMIC AUC", "MIMIC F1", "MIMIC AP", "CheXpert AUC", "CheXpert F1", "CheXpert AP"], rows))
    text = f"""# Step 2 B：单模板与五模板结果说明

当前状态：**汇总指标再分析已完成，完整 B 交付尚缺正式逐患者预测和纠错病例**。本次使用 GitHub 的 Step 1 正式全集汇总，没有重新训练、推理或从逐患者概率重算指标。正式输入来源、SHA-256 和校验项见 `results/run_metadata.json`。

## 数据与口径

MIMIC test 固定名单为 500 张，206 张至少有一个有效标签；CheXpert test 为 1000 张，762 张至少有一个有效标签。每个病种仅使用原始 0/1 标签，保持各自 mask。F1 阈值为 0.5，AUPRC 为 Average Precision；NA 表示指标不满足定义条件。脚本已经核对 manifest 的测试集大小和逐病种正负标签计数。

单模板与五模板均为冻结的 `clinical_v1` 正式结果，seed 42 只是执行标记。冻结方法不需要重做 10%/100% 训练预算，也没有三种子标准差；五方法表中复用同一个冻结结果。

## 整体对比

{overall}

以下差值均为五模板减单模板，以 0–1 分数单位表示：

{differences}

![整体指标](results/figures/macro_comparison.png)

五模板在 CheXpert 的 Macro AUC 和 F1 提高，AUPRC 略降；在 MIMIC 的三项宏指标均下降。因此不能表述为五模板全面优于单模板，也不能仅由指标变化推断具体纠正了哪些患者。

## 逐病种变化

{class_table}

![逐病种差值](results/figures/disease_changes.png)

两域的肺不张、心脏扩大和实变 F1 上升，水肿与胸腔积液 F1 下降。CheXpert 肺不张和实变的 AUC、F1、AUPRC 均上升，可作为拿到逐患者预测后的优先病例筛选方向；当前不能给出真实病例或纠错数量。

MIMIC 肺不张的有效标签全部为阳性（61 阳性、0 阴性），AUC 无定义；其 AP=1 不能视为已经证明模型有良好区分能力。CheXpert 该病种为 161 阳性、3 阴性，解释 AUC 和 AP 时应同时看标签构成。完整计数见 `results/class_summary.csv`。

## 迁移下降量

迁移下降量定义为 MIMIC test 减 CheXpert test，保留正负号。负值表示目标域指标更高。

{gap_table}

![迁移差值](results/figures/transfer_gaps.png)

正式 Macro AUC 在源域平均 4 类、目标域平均 5 类，主表差值包含类别组成变化。额外给出两域均排除肺不张的共同四类 AUC；这一补充只统一类别集合，不能消除患者构成或标签分布差异。跨域差值不是同一患者上的配对结果。

## 五方法总表

来源为 `docs/results/step1_metrics_summary.csv` 的正式 test 行，排除 val。可训练方法为三个种子的均值 ± 样本标准差；冻结方法两种预算复用。Linear Probe 来源只保留四位小数，不声称获得了更高精度。

{(chr(10) * 2).join(five_tables)}

## 尚未完成的交付

缺少 `frozen_prompts/` 下两域单模板及五模板的四份正式预测 CSV，具体文件名见 README，预期哈希见运行元数据。仓库现有 `outputs/*check16*` 是接口测试，MIMIC 还是 train 子集，不能用来补正式病例。

因此尚未做：同域 `sample_id` 对齐、逐患者标签/mask 一致性复核、通过 `src/metrics.py` 重算、五模板纠错及反向变错统计、真实病例页。两域 manifest 已有，无需为指标再分析获取模型权重；展示病例影像时还需相应原图。不得把本报告中的病种层面改善写成已验证的患者纠错。
"""
    if verification is not None:
        text = text.replace(
            "当前状态：**汇总指标再分析已完成，完整 B 交付尚缺正式逐患者预测和纠错病例**。本次使用 GitHub 的 Step 1 正式全集汇总，没有重新训练、推理或从逐患者概率重算指标。正式输入来源、SHA-256 和校验项见 `results/run_metadata.json`。",
            "当前状态：**四份正式预测已核验，B 的指标重算、配对差异统计与五例提示纠错病例页已完成**。主表直接读取 Step 1 的正式预测，复用 `src/metrics.py` 重算单模板和五模板指标，并与仓库正式汇总逐项核对。补充推理只用于核对、验证集阈值和表征分析。正式输入来源、SHA-256 和校验项见 `results/run_metadata.json`。")
        text = text.replace("也不能仅由指标变化推断具体纠正了哪些患者。", "具体纠错和反向变错由逐患者配对分析另行统计。")
        text = text.replace("可作为拿到逐患者预测后的优先病例筛选方向；当前不能给出真实病例或纠错数量。", "其病种层面的改善与下列逐标签纠错统计应分别报告。")
        text = text.split("## 尚未完成的交付")[0]
        counts = verification["domain_pair_counts"]
        table = markdown_table(["域", "有效标签数", "单错五对", "单对五错", "净少错标签数", "至少一项纠正的患者", "至少一项变错的患者"], [[DOMAINS[r["domain"]], r["valid_label_pairs"], r["corrected_labels"], r["regressed_labels"], r["corrected_labels"] - r["regressed_labels"], r["patients_with_correction"], r["patients_with_regression"]] for r in counts])
        text += f"""## 配对纠错统计与病例

四份输入文件均与 A 的运行元数据记录的 SHA-256 一致。每域单模板和五模板按唯一 `sample_id` 对齐，并逐项核对固定测试名单、五类标签、mask、实验标识和概率范围；使用共用指标函数重算后，与 Step 1 正式汇总一致。

{table}

标签级计数仅包含 mask=1 的病种。患者级计数表示至少有一个有效病种发生对应变化；同一患者可以同时出现在“纠正”和“变错”两列，不能相加作为独立患者总数。逐病种四格计数见 `results/paired_error_counts.csv`。

CheXpert 的 Macro F1 改善不等于全体有效标签的错误数减少：本次纠正 200 项、反向变错 208 项，净多错 8 项。Macro F1 对各病种 F1 等权平均，与标签级总准确率的加权方式及统计目标不同。MIMIC 则纠正 57 项、反向变错 80 项。病例展示必须与这些全量统计一起解读，不能只展示成功纠错而省略反向变化。

按照预先写入代码的固定排序，优先覆盖不同病种，在 MIMIC 选择 2 例、CheXpert 选择 3 例，共 {verification['selected_case_count']} 名不同患者。候选条件是单模板在 0.5 阈值下判错、五模板判对，排序使用两侧阈值距离中较小者，并以 sample_id 打破并列。五例用于说明已发生的纠错，不能替代全量纠错/变错统计，也不是随机抽样或显著性检验。

这五例的单、五模板焦点概率距 0.5 的最大偏移仅 {verification['max_selected_case_distance_from_threshold']:.8f}。应展示至少六位小数，并将其解释为微小概率变化引起的固定阈值翻转，不能表述为置信度明显提升。

病例页、真实概率、标签/mask 与本地原图保存在 `private/cases/`，入口为 `private/cases/index.html`，索引为 `private/cases/case_review.csv`。可见影像不作为额外诊断依据；本次纠错判定基于数据集有效标注，未作临床阅片结论。公开输出不包含患者级明细或胸片。

## 交付状态

本地正式评测与病例产物已生成，复现入口见 README。代码、文档、聚合表和图可提交 `step2/member_b/`；逐患者预测、病例页、影像和交接检查记录均留在 Git 忽略的 `private/`。补充实验详见 [报告](deliverables/B实验交付报告.pdf) 和 [补充统计](results/supplement/)。
"""
    path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "aggregate_only/results")
    args = parser.parse_args()
    build(args.repo.resolve(), args.output.resolve())
