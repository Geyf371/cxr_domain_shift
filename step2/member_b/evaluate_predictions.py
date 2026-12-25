"""Evaluate the four original frozen-prompt CSVs and write private case pages."""
from __future__ import annotations

import argparse
import copy
import hashlib
import html
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
import sklearn
from PIL import Image

from build_summary import CLASSES, DOMAINS, METHODS, build, check, write_csv

MASKS = [f"mask_{c}" for c in CLASSES]
LABELS = [f"label_{c}" for c in CLASSES]
PROBS = [f"prob_{c}" for c in CLASSES]


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def masks(frame):
    values = frame[MASKS].astype(str).apply(lambda column: column.str.strip().str.lower())
    check(values.isin({"0", "1", "false", "true", "0.0", "1.0"}).all().all(), "Unknown mask values")
    return values.isin({"1", "true", "1.0"})


def manifest(path, domain):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame = frame.loc[frame["split"].eq("test")].copy()
    check(set(frame["domain"]) == {domain}, "Wrong manifest domain")
    frame["sample_id"] = frame[["domain", "patient_id", "study_id", "image_id"]].agg("|".join, axis=1)
    frame = frame.set_index("sample_id").sort_index()
    check(frame.index.is_unique, "Manifest sample_id is not unique")
    frame[MASKS] = masks(frame)
    frame[LABELS] = frame[LABELS].apply(pd.to_numeric, errors="raise")
    return frame


def clean_json(value):
    if isinstance(value, dict):
        return {k: clean_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean_json(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def compare_metrics(actual, expected, location):
    differences = []
    for key, value in expected.items():
        if key == "per_class":
            check(len(actual[key]) == len(value), f"Class count mismatch: {location}")
            for i, (a, b) in enumerate(zip(actual[key], value)):
                differences += compare_metrics(a, b, f"{location}/class{i}")
        elif isinstance(value, (int, float)):
            check(actual[key] is not None and math.isclose(actual[key], value, rel_tol=1e-10, abs_tol=1e-12), f"Metric mismatch: {location}/{key}")
            differences.append(abs(actual[key] - value))
        else:
            check(actual[key] == value, f"Metric mismatch: {location}/{key}")
    return differences


def load_predictions(root, repo, manifests):
    references = json.loads((repo / "step2/member_a/results/run_metadata.json").read_text())["predictions"]
    expected = {Path(p).name: h for p, h in references.items() if "/frozen_prompts/" in p}
    check(len(expected) == 4, "Expected four frozen-prompt references")
    predictions, audits = {}, []
    for name, digest in expected.items():
        matches = list(root.rglob(name))
        check(len(matches) == 1, f"Expected exactly one input named {name}; found {len(matches)}")
        path = matches[0]
        check(checksum(path) == digest, f"SHA-256 differs from A's official input: {name}")
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        columns = ["method", "budget", "seed", "domain", "split", "scope"]
        check(set(columns + MASKS + LABELS + PROBS + ["sample_id"]).issubset(frame.columns), f"Missing prediction columns: {name}")
        identity = frame[columns].drop_duplicates()
        check(len(identity) == 1, f"Mixed run identity: {name}")
        method, budget, seed, domain, split, scope = identity.iloc[0]
        check(method in METHODS.values() and domain in DOMAINS and budget == "100pct" and seed == "42" and split == "test" and scope == "experiment", f"Not the expected formal run: {name}")
        key = (domain, method)
        check(key not in predictions, f"Duplicate formal run: {key}")
        frame = frame.set_index("sample_id").sort_index()
        check(frame.index.is_unique, f"Duplicate sample_id: {name}")
        expected_manifest = manifests[domain].loc[manifests[domain][MASKS].any(axis=1)]
        check(frame.index.equals(expected_manifest.index), f"Test sample set mismatch: {name}")
        frame[MASKS] = masks(frame)
        frame[LABELS + PROBS] = frame[LABELS + PROBS].apply(pd.to_numeric, errors="raise")
        mask = frame[MASKS].to_numpy(bool)
        check(np.array_equal(mask, expected_manifest[MASKS].to_numpy(bool)), f"Mask mismatch: {name}")
        check(np.array_equal(frame[LABELS].to_numpy()[mask], expected_manifest[LABELS].to_numpy()[mask]), f"Valid label mismatch: {name}")
        probabilities = frame[PROBS].to_numpy(float)
        check(np.isfinite(probabilities).all() and ((probabilities >= 0) & (probabilities <= 1)).all(), f"Invalid probabilities: {name}")
        predictions[key] = frame
        audits.append({"filename": name, "sha256": digest, "matches_member_a_reference": True, "domain": domain, "method": method, "rows": len(frame), "bytes": path.stat().st_size})
    check(set(predictions) == {(d, m) for d in DOMAINS for m in METHODS.values()}, "Missing domain/method pair")
    return predictions, audits


def paired_analysis(predictions, manifests):
    per_class, domain_counts, candidates = [], [], []
    for domain in DOMAINS:
        single = predictions[(domain, "pretrained")]
        five = predictions[(domain, "pretrained_5prompts")]
        check(single.index.equals(five.index), "Single/five sample alignment mismatch")
        valid = single[MASKS].to_numpy(bool)
        truth = single[LABELS].to_numpy(int)
        p1, p5 = single[PROBS].to_numpy(float), five[PROBS].to_numpy(float)
        correct1, correct5 = (p1 >= .5) == truth, (p5 >= .5) == truth
        corrected = valid & ~correct1 & correct5
        regressed = valid & correct1 & ~correct5
        both_right = valid & correct1 & correct5
        both_wrong = valid & ~correct1 & ~correct5
        for i, disease in enumerate(CLASSES):
            row = {"domain": domain, "class_name": disease, "valid_labels": int(valid[:, i].sum()), "both_correct": int(both_right[:, i].sum()), "single_wrong_five_correct": int(corrected[:, i].sum()), "single_correct_five_wrong": int(regressed[:, i].sum()), "both_wrong": int(both_wrong[:, i].sum())}
            check(sum(row[k] for k in ["both_correct", "single_wrong_five_correct", "single_correct_five_wrong", "both_wrong"]) == row["valid_labels"], "Paired count partition mismatch")
            per_class.append(row)
            for n in np.flatnonzero(corrected[:, i]):
                sid = single.index[n]
                source = manifests[domain].loc[sid]
                candidates.append({"domain": domain, "class_name": disease, "sample_id": sid, "patient_id": source["patient_id"], "label": int(truth[n, i]), "single_probability": float(p1[n, i]), "five_probability": float(p5[n, i]), "correction_type": "假阴性纠正" if truth[n, i] else "假阳性纠正", "selection_margin": float(min(abs(p1[n, i] - .5), abs(p5[n, i] - .5))), "view_position": source["view_position"], "original_image_path": source["image_path"]})
        # Manifest contract is one image per patient. Verify before calling these patient counts.
        cohort = manifests[domain].loc[single.index]
        check(cohort["patient_id"].is_unique, "Patient counts require one image per patient")
        domain_counts.append({"domain": domain, "evaluable_patients": len(single), "valid_label_pairs": int(valid.sum()), "corrected_labels": int(corrected.sum()), "regressed_labels": int(regressed.sum()), "patients_with_correction": int(corrected.any(axis=1).sum()), "patients_with_regression": int(regressed.any(axis=1).sum()), "patients_with_both_correction_and_regression": int((corrected.any(axis=1) & regressed.any(axis=1)).sum())})
    return per_class, domain_counts, candidates


def write_cases(candidates, manifests, predictions, resources, folder):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "images").mkdir(exist_ok=True)
    selected, seen = [], set()
    for domain, quota in [("mimic", 2), ("chexpert", 3)]:
        options = sorted((r for r in candidates if r["domain"] == domain), key=lambda r: (-r["selection_margin"], r["sample_id"], r["class_name"]))
        diseases, chosen = set(), 0
        for diverse in [True, False]:
            for row in options:
                patient = (domain, row["patient_id"])
                if patient in seen or (diverse and row["class_name"] in diseases):
                    continue
                selected.append({"case_id": f"B{len(selected)+1:02d}", **row})
                seen.add(patient)
                diseases.add(row["class_name"])
                chosen += 1
                if chosen == quota:
                    break
            if chosen == quota:
                break
        check(chosen == quota, f"Not enough corrected patients in {domain}")
    pages, probability_rows = [], []
    for case in selected:
        domain, sid = case["domain"], case["sample_id"]
        original = case["original_image_path"].replace("\\", "/")
        subdir = "files" if domain == "mimic" else "train"
        marker = f"/{subdir}/"
        check(marker in original, "Unrecognised original image path")
        image_path = resources / domain / subdir / original.split(marker, 1)[1]
        check(image_path.is_file(), f"Case image missing for {case['case_id']}")
        with Image.open(image_path) as image:
            image.verify()
        copied = folder / "images" / f"{case['case_id']}{image_path.suffix.lower()}"
        shutil.copyfile(image_path, copied)
        case["local_image"] = str(copied.relative_to(folder))
        case["image_sha256"] = checksum(copied)
        case["image_review_status"] = "原图已附；未作临床阅片结论"
        case["delta_five_minus_single"] = case["five_probability"] - case["single_probability"]
        reference = manifests[domain].loc[sid]
        case["valid_labels"] = json.dumps({c: int(reference[f"label_{c}"]) for c in CLASSES if reference[f"mask_{c}"]}, ensure_ascii=False)
        case["unknown_labels"] = json.dumps([c for c in CLASSES if not reference[f"mask_{c}"]], ensure_ascii=False)
        case["raw_labels"] = json.dumps({c: reference[f"raw_{c}"] for c in CLASSES}, ensure_ascii=False)
        rows = []
        for disease in CLASSES:
            valid = bool(reference[f"mask_{disease}"])
            label = int(reference[f"label_{disease}"]) if valid else "无效/未知"
            values = [float(predictions[(domain, method)].at[sid, f"prob_{disease}"]) for method in METHODS.values()]
            grades = [("正确" if int(p >= .5) == label else "错误") if valid else "不参与判定" for p in values]
            for method, probability in zip(METHODS.values(), values):
                probability_rows.append({"case_id": case["case_id"], "domain": domain, "class_name": disease, "label": label if valid else None, "mask": valid, "method": method, "seed": 42, "probability": probability, "threshold": .5, "decision": int(probability >= .5), "correct": (int(probability >= .5) == label) if valid else None})
            cells = [disease, label, str(valid), f"{values[0]:.6f} ({grades[0]})", f"{values[1]:.6f} ({grades[1]})"]
            rows.append("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in cells) + "</tr>")
        pages.append(f"""<section id="{case['case_id']}"><h2>{case['case_id']} · {DOMAINS[domain]} · {html.escape(case['class_name'])}</h2>
<p>{case['correction_type']}；固定阈值 0.5；体位 {html.escape(case['view_position'])}（manifest）。</p>
<details><summary>组内样本定位</summary><p>{html.escape(sid)}</p></details>
<div class="case"><img src="{case['local_image']}" alt="{case['case_id']} 原始胸片"><div><table><thead><tr><th>病种</th><th>标签</th><th>有效 mask</th><th>单模板概率</th><th>五模板概率</th></tr></thead><tbody>{''.join(rows)}</tbody></table><p>焦点病种的单模板概率为 {case['single_probability']:.6f}，五模板为 {case['five_probability']:.6f}，有效标签为 {case['label']}。概率差为 {case['delta_five_minus_single']:+.6f}，阈值附近的判决翻转不表示高置信度。纠错判定来自数据集标注；原图用于对应病例展示，不据此增加临床诊断结论。</p></div></div></section>""")
    document = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Step 2 B 组内病例页</title><style>body{font:16px/1.6 -apple-system,BlinkMacSystemFont,sans-serif;background:#f4f6f8;color:#172b3a;max-width:1400px;margin:auto;padding:32px}section{background:white;border-radius:12px;padding:24px;margin:24px 0;break-inside:avoid}.case{display:flex;gap:24px;align-items:flex-start}.case img{width:44%;max-height:700px;object-fit:contain;background:#101010}.case div{flex:1}table{border-collapse:collapse;width:100%;font-size:13px}td,th{padding:10px;border-bottom:1px solid #d8e0e8;text-align:left}details{overflow-wrap:anywhere;color:#526475}@media(max-width:850px){.case{display:block}.case img{width:100%}}</style><h1>Step 2 B：五模板纠正单模板错误</h1><p>仅供组内使用。共五名不同患者，源域两例、目标域三例。按固定阈值与有效标注判定，病例用于解释现象；全量变化请同时参阅公开纠错/变错计数。</p>""" + "".join(pages) + "</html>"
    (folder / "index.html").write_text(document, encoding="utf-8")
    write_csv(folder / "case_review.csv", selected)
    write_csv(folder / "case_probabilities.csv", probability_rows)
    write_csv(folder / "all_correction_candidates.csv", candidates)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--resources", type=Path, required=True, help="Existing Step0 image resource root")
    args = parser.parse_args()
    repo = args.repo.resolve()
    sys.path.insert(0, str(repo))
    from src.metrics import compute_multilabel_metrics

    home = Path(__file__).resolve().parent
    manifests = {d: manifest(repo / "data" / f"{d}_manifest.csv", d) for d in DOMAINS}
    predictions, audits = load_predictions(args.predictions.resolve(), repo, manifests)
    source = json.loads((repo / "docs/results/member_c/member_c_formal_summary.json").read_text())
    verified = copy.deepcopy(source)
    maximum_difference = 0.0
    for domain in DOMAINS:
        for name, method in METHODS.items():
            frame = predictions[(domain, method)]
            actual = clean_json(compute_multilabel_metrics(frame[LABELS].to_numpy(float), frame[PROBS].to_numpy(float), frame[MASKS].to_numpy(bool), CLASSES, threshold=.5))
            diffs = compare_metrics(actual, source["results"][domain]["prompt_comparison"][name], f"{domain}/{method}")
            maximum_difference = max(maximum_difference, max(diffs, default=0))
            verified["results"][domain]["prompt_comparison"][name] = actual
    counts, domains, candidates = paired_analysis(predictions, manifests)
    cases = write_cases(candidates, manifests, predictions, args.resources.resolve(), home / "private/cases")
    check(len(cases) == 5, "Expected five distinct case patients")
    verification = {"prediction_inputs": audits, "shared_metrics_script_sha256": checksum(repo / "src/metrics.py"), "max_abs_difference_from_step1_report": maximum_difference, "sklearn": sklearn.__version__, "pandas": pd.__version__, "domain_pair_counts": domains, "selected_case_count": len(cases), "selected_cases_by_domain": {d: sum(r["domain"] == d for r in cases) for d in DOMAINS}, "case_selection_policy": "2 MIMIC + 3 CheXpert; disease diversity within domain, then descending minimum threshold margin, sample_id, class_name; unique patients", "checks_passed": ["four_sha256_match_member_a", "formal_scope_and_identity", "sample_id_unique_and_paired", "complete_expected_valid_test_samples", "labels_and_masks_match_manifest", "probabilities_finite_in_range", "shared_metrics_recomputation_matches_step1", "paired_count_partition", "five_unique_case_patients", "selected_case_images_exist_and_decode"]}
    verification["evaluation_script_sha256"] = checksum(Path(__file__))
    verification["max_selected_case_distance_from_threshold"] = max(abs(case[key] - .5) for case in cases for key in ["single_probability", "five_probability"])
    build(repo, home / "results", verified_document=verified, verification=verification)
    write_csv(home / "results/paired_error_counts.csv", counts)
    write_csv(home / "results/paired_domain_summary.csv", domains)
    (home / "private/recomputed_formal_summary.json").write_text(json.dumps(verified, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for d in domains:
        print("{domain:9} patients={evaluable_patients} labels={valid_label_pairs} corrected={corrected_labels} regressed={regressed_labels}".format(**d))
    print(f"Selected private cases: {len(cases)}")
    print(f"Max absolute metric difference vs Step 1: {maximum_difference}")


if __name__ == "__main__":
    main()
