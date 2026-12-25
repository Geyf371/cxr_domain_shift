"""Reproduce the two frozen branches' representation analysis from local test caches.

Example from the repository root:
    .venv/bin/python step2/member_b/frozen_drift.py

Inputs are private. Only aggregate measures and anonymous plots are exported.
"""
from __future__ import annotations

import argparse
from itertools import combinations_with_replacement
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from threadpoolctl import threadpool_limits

from build_summary import CLASSES, DOMAINS, METHODS, check, write_csv, plt
from evaluate_predictions import LABELS, MASKS, PROBS, checksum, manifest, load_predictions

HOME = Path(__file__).resolve().parent
REPO = HOME.parents[1]
sys.path.insert(0, str(REPO))
from src.feature_analysis import cosine_drift
from src.metrics import compute_multilabel_metrics

BASE, FIVE = METHODS.values()
FEATURES = ("v", "q", "z")
SEED = 42
TOL = 1e-5
COLORS = ["#275C83", "#BE5B27"]
SHORT = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural effusion"]


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    check(np.all(norm > 0), "Zero-length vector in cosine comparison")
    return x / norm


def maxdiff(a, b):
    return float(np.max(np.abs(a - b)))


def load_cache(folder, domain, method, official, official_root):
    tag = f"experiment_{method}_{domain}_test_100pct_seed42"
    path = folder / f"features_{tag}.npz"
    metadata_name = f"metadata_{tag}.json"
    reference = list(official_root.rglob(metadata_name))
    check(len(reference) == 1, f"Expected one original metadata file: {tag}")
    original = json.loads(reference[0].read_text())
    replay = json.loads((folder/metadata_name).read_text())
    for key in ("method", "domain", "split", "scope", "budget", "seed", "evaluation_set_sha256",
                "weights_sha256", "medclip_commit", "feature_layer", "prompts", "prompt_set_version",
                "prompt_protocol", "training_performed", "threshold"):
        check(original[key] == replay[key], f"Replay metadata differs on {key}: {tag}")
    check(replay["prompt_set_version"] == "clinical_v1" and not replay["training_performed"],
          f"Unexpected prompt version or unfrozen method: {tag}")
    check(replay["method"] == method and replay["domain"] == domain and replay["split"] == "test",
          f"Metadata and feature file mismatch: {tag}")
    table = pd.read_csv(folder / f"predictions_{tag}.csv").set_index("sample_id")
    check(table.index.is_unique and len(table) == len(official), f"Prediction index mismatch: {tag}")
    prob = table.loc[official.index, PROBS].to_numpy(float)
    with np.load(path, allow_pickle=False) as cache:
        ids = cache["sample_id"].astype(str)
        index = pd.Index(ids)
        check(index.is_unique and len(ids) == len(official), f"Duplicate or incomplete cache: {tag}")
        sort = index.get_indexer(official.index)
        check((sort >= 0).all(), f"Test identities differ: {tag}")
        check(cache["classes"].astype(str).tolist() == CLASSES, f"Class order mismatch: {tag}")
        for key in ("patient_id", "image_id"):
            check(np.array_equal(cache[key][sort].astype(str), official[key].to_numpy(str)), f"{key} mismatch: {tag}")
        cache_masks = cache["mask"][sort]
        valid = official[MASKS].to_numpy(bool)
        check(np.array_equal(cache_masks, valid), f"Mask mismatch: {tag}")
        check(np.array_equal(cache["labels"][sort][valid], official[LABELS].to_numpy(float)[valid]), f"Label mismatch: {tag}")
        x = {key: cache[key][sort].astype(np.float64) for key in FEATURES}
        text = cache["text_features"].astype(np.float64)
        check(text.shape == (5, 2, 1 if method == BASE else 5, 512), f"Unexpected prompt shape: {tag}")
        if "probabilities" in cache:
            check(np.array_equal(cache["probabilities"][sort], prob.astype(np.float32)),
                  f"Probabilities differ between cache and replay CSV: {tag}")
        check(prob.shape == (len(ids), 5), f"Probability shape mismatch: {tag}")
        if "logits" in cache:
            check(maxdiff(prob, 1 / (1 + np.exp(-cache["logits"][sort].astype(float)))) < 1e-6, "Wrong sigmoid output")
    check(all(np.isfinite(arr).all() for arr in [*x.values(), text, prob]), f"Non-finite feature: {tag}")
    for key, width in zip(FEATURES, [512, 5, 517]):
        check(x[key].shape == (len(ids), width), f"{tag}: wrong {key} shape")
    check(maxdiff(x["z"], np.column_stack([x["v"], x["q"]])) < 1e-7, f"z is not [v,q]: {tag}")
    check(np.allclose(np.linalg.norm(x["v"], axis=1), 1, rtol=0, atol=1e-5), "v must have unit length")
    check(np.allclose(np.linalg.norm(text, axis=-1), 1, rtol=0, atol=1e-5), "Text must have unit length")
    delta = (text[:, 0] - text[:, 1]).mean(axis=1)
    q_error = maxdiff(x["q"], np.einsum("nd,cd->nc", x["v"], delta))
    check(q_error < 1e-5, f"q differs from the mean template score: {tag}")
    official_prob = official[PROBS].to_numpy(float)
    p_error = maxdiff(prob, official_prob)
    flips = ((prob >= .5) != (official_prob >= .5))
    check(p_error <= TOL, f"Replayed probability differs by {p_error:g} from official test: {tag}")
    return x, text, dict(domain=domain, method=method, n=len(ids), file=path.name,
                         sha256=checksum(path), max_abs_prob_diff_vs_official=p_error,
                         valid_threshold_disagreements=int((flips & valid).sum()),
                         weights_sha256=replay["weights_sha256"], prompt_set_version=replay["prompt_set_version"],
                         max_abs_q_reconstruction_error=q_error)


def same_image(domain, feature, a, b):
    drift = cosine_drift(a, b)
    cos = 1 - drift
    return dict(domain=domain, feature=feature, n=len(a), cosine_mean=float(cos.mean()),
                cosine_std=float(cos.std()), cosine_p05=float(np.quantile(cos, .05)),
                cosine_p50=float(np.quantile(cos, .50)), cosine_p95=float(np.quantile(cos, .95)),
                drift_mean=float(drift.mean()), drift_std=float(drift.std()),
                drift_p95=float(np.quantile(drift, .95)), drift_max=float(drift.max()),
                max_abs_diff=maxdiff(a, b), mean_l2=float(np.linalg.norm(a-b, axis=1).mean()))


def text_change(a, b):
    """Compare the mean of unit text vectors without renormalising before differencing."""
    rows = []
    for c, name in enumerate(CLASSES):
        for j, polarity in enumerate(["positive", "negative", "difference"]):
            def select(x):
                return x[c, j] if j < 2 else x[c, 0] - x[c, 1]
            single, five = select(a)[0], select(b)
            vector = five.mean(axis=0)
            rows.append(dict(class_name=name, polarity=polarity,
                             cosine_vs_mean=float(np.clip(unit(single) @ unit(vector), -1, 1)),
                             shared_max_abs_diff=maxdiff(single, five[0]),
                             l2_vs_mean=float(np.linalg.norm(single-vector)),
                             single_norm=float(np.linalg.norm(single)), mean_norm=float(np.linalg.norm(vector))))
    return rows


def choose(n, count, rng):
    return np.sort(rng.choice(n, count, replace=False)) if count < n else np.arange(n)


def draw_indices(positive):
    rng = np.random.default_rng(SEED)
    m = min(len(x) for x in positive.values())
    equal = {d: choose(len(x), m, rng) for d, x in positive.items()}
    by_class = {}
    for domain, pos in positive.items():
        by_class[domain] = []
        for mask in pos.T:
            indices = np.flatnonzero(mask)
            check(len(indices) >= 2, "Need two positives per class for within-class distance")
            by_class[domain].append(indices[choose(len(indices), min(200, len(indices)), rng)])
    return equal, by_class


def dist_rows(x, positive, selected, domain, method, feature):
    """Exclude pairs sharing any observed positive in the between-class analysis."""
    u = unit(x)
    rows = []
    for i, j in combinations_with_replacement(range(len(CLASSES)), 2):
        a, b = selected[i], selected[j]
        distance = 1 - np.clip(np.einsum("id,jd->ij", u[a], u[b]), -1, 1)
        if i == j:
            keep = np.triu(np.ones_like(distance, dtype=bool), k=1)
        else:
            keep = (positive[a].astype(int) @ positive[b].astype(int).T) == 0
        stats = distance[keep]
        rows.append(dict(domain=domain, method=method, feature=feature, class_a=CLASSES[i], class_b=CLASSES[j],
                         relation="within" if i == j else "between", sampled_a=len(a), sampled_b=len(b),
                         comorbid_fraction_a=float((positive[a].sum(1) > 1).mean()),
                         comorbid_fraction_b=float((positive[b].sum(1) > 1).mean()),
                         n_pairs=len(stats), cosine_distance_mean=float(stats.mean()) if len(stats) else None,
                         cosine_distance_std=float(stats.std()) if len(stats) else None))
    return rows


def domain_gaps(x, positive, method, feature):
    rows = []
    for c, name in enumerate(["All", *CLASSES]):
        a, b = [x[d] if c == 0 else x[d][positive[d][:, c-1]] for d in DOMAINS]
        gap = float(np.linalg.norm(a.mean(axis=0) - b.mean(axis=0)))
        covariance = None
        if c == 0:
            covariance = float(np.linalg.norm(np.cov(a, rowvar=False) - np.cov(b, rowvar=False), "fro"))
        rows.append(dict(method=method, feature=feature, class_name=name, source_n=len(a), target_n=len(b),
                         centroid_l2=gap, covariance_frobenius=covariance))
    return rows


def decomposition(x):
    """Right singular vectors of N x D data are the principal feature directions."""
    centered = x - x.mean(axis=0, keepdims=True)
    _, s, vh = np.linalg.svd(centered, full_matrices=False)
    rank = int((s > max(x.shape) * np.finfo(np.float64).eps * s[0]).sum())
    check(rank > 0, "All features identical after centering")
    energy = np.cumsum(s**2) / (s**2).sum()
    check(abs(energy[-1] - 1) < 1e-12, "SVD energy conservation failed")
    return s, vh[:rank], energy


def spectrum(x, equal):
    rows, spectrum_rows = [], []
    for domain in DOMAINS:
        for feature in FEATURES:
            indices = equal[domain]
            for method in [BASE, FIVE]:
                samples = x[domain, method][feature][indices]
                s, basis, energy = decomposition(samples)
                if method == BASE:
                    base = basis
                k = min(10, len(base), len(basis))
                product = np.einsum("id,jd->ij", base[:k], basis[:k])
                overlap = float(np.linalg.norm(product, "fro") ** 2 / k)
                check(-1e-12 <= overlap <= 1+1e-12, "Subspace overlap outside [0,1]")
                if np.isclose(overlap, 1, rtol=0, atol=1e-14):
                    overlap = 1.
                rows.append(dict(domain=domain, method=method, feature=feature, n=len(indices),
                                 energy_10=float(energy[9]) if len(s) >= 10 else None,
                                 energy_50=float(energy[49]) if len(s) >= 50 else None,
                                 dims_90=int(np.searchsorted(energy, .9)+1), rank=len(basis),
                                 overlap_k=k, overlap_vs_single=overlap))
                for j, value in enumerate(s):
                    spectrum_rows.append(dict(domain=domain, method=method, feature=feature, component=j+1,
                                              singular_value=float(value), cumulative_energy=float(energy[j])))
    return rows, spectrum_rows


def figure_spectrum(rows, out):
    frame = pd.DataFrame(rows)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.3))
    for ax, domain, feature in [(axes[i,j], d, f) for i,d in enumerate(DOMAINS) for j,f in enumerate(FEATURES)]:
        for i, method in enumerate([BASE, FIVE]):
            subset = frame[(frame.method == method) & (frame.domain == domain) & (frame.feature == feature)]
            vals = subset.singular_value.to_numpy()
            keep = vals > vals[0]*1e-12
            ax.semilogy(subset.component[keep], vals[keep], color=COLORS[i], lw=2.8 if i==0 else 1.5,
                        linestyle="solid" if i==0 else "dashed", label=["Single","Five"][i])
        ax.set_title(f"{DOMAINS[domain]}   /   {feature}", loc="left", fontsize=11)
        ax.set_xlabel("Principal direction")
        ax.grid(axis="y", color="#DCE4EB", linewidth=.65)
        if feature == "v":
            ax.set_ylabel("Singular value")
        if feature == "q":
            ax.set_xticks(range(1, 6))
    fig.subplots_adjust(left=.08, right=.98, top=.84, bottom=.15, wspace=.28, hspace=.57)
    fig.suptitle("Centered test features  |  Singular-value spectra", y=.97, fontsize=15, fontweight="bold")
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5,.932), ncol=2, frameon=False)
    fig.text(.08,.027,"Equal sample counts per domain. Coincident curves indicate matching spectra. Numerical null directions omitted.",fontsize=9,color="#495F70")
    fig.savefig(out/"svd_spectra.png", dpi=190)
    plt.close(fig)


def figure_embedding(x, positive, equal, out):
    # Colour encodes institution. Markers distinguish mutually exclusive observed-positive groups.
    pooled = np.concatenate([positive[d][equal[d]] for d in DOMAINS])
    n_pos = pooled.sum(axis=1)
    groups = np.where(n_pos == 0, 5, np.where(n_pos > 1, 6, pooled.argmax(1)))
    sources = np.repeat([0, 1], [len(equal[d]) for d in DOMAINS])
    shapes = ["o", "^", "s", "D", "P", "x", "*"]
    titles = SHORT + ["No observed positive", "Multiple positives"]
    from matplotlib.lines import Line2D
    for method in [BASE, FIVE]:
        joined = np.concatenate([x[d, method]["v"][equal[d]] for d in DOMAINS])
        reduced = PCA(n_components=min(50, min(joined.shape)), svd_solver="full").fit_transform(joined)
        # The first two columns are already the deterministic joint PCA scores.
        init = reduced[:, :2].astype(np.float32)
        init *= 1e-4 / init[:, 0].std()
        coords = TSNE(n_components=2, init=init, perplexity=30, random_state=SEED,
                      learning_rate="auto", n_jobs=1).fit_transform(reduced)
        check(np.isfinite(coords).all(), "Invalid t-SNE projection")
        fig, ax = plt.subplots(figsize=(9.6,5.5))
        for domain in range(2):
            for group in range(7):
                subset = (groups == group) & (sources == domain)
                ax.scatter(*coords[subset].T, marker=shapes[group], color=COLORS[domain],
                           s=(45 if group == 6 else 22), alpha=.72, linewidths=.7)
        handles = [Line2D([], [], lw=0, marker="o", color=color, label=label) for color,label in zip(COLORS, DOMAINS.values())]
        handles += [Line2D([], [], lw=0, marker=shape, color="#45596B", label=f"{title}  ({(groups==i).sum()})") for i,(shape,title) in enumerate(zip(shapes,titles))]
        ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02,.5), frameon=False, fontsize=9)
        ax.set(xticks=[], yticks=[], xlabel="t-SNE 1", ylabel="t-SNE 2")
        title = "Single template" if method == BASE else "Five templates"
        ax.set_title(f"{title}   /   Frozen image vectors", loc="left", weight="bold", fontsize=15, pad=12)
        fig.subplots_adjust(top=.87, right=.69, bottom=.17, left=.065)
        fig.text(.063,.04,f"Joint PCA (50D) and t-SNE, seed {SEED}. Each domain contributes {len(equal['mimic'])} images. Axes have no cross-panel meaning.",fontsize=9,color="#495F70")
        fig.savefig(out/f"tsne_{method}.png", dpi=185)
        plt.close(fig)


def figure_auc(same, predictions, out):
    sim = next(r["cosine_mean"] for r in same if r["domain"]=="chexpert" and r["feature"]=="v")
    fig, ax = plt.subplots(figsize=(7.7,4.6))
    for i, method in enumerate([BASE, FIVE]):
        f = predictions["chexpert", method]
        metrics = compute_multilabel_metrics(f[LABELS].to_numpy(),f[PROBS].to_numpy(),f[MASKS].to_numpy(),CLASSES)
        auc = metrics["macro_auc"]
        xx = 1. if i == 0 else sim
        ax.scatter([xx],[auc],s=88, color=COLORS[i], zorder=5)
        ax.annotate(f"{['Single','Five'][i]}   {auc:.4f}", (xx,auc), xytext=(-14,1),
                    ha="right", va="center", textcoords="offset points", color=COLORS[i], weight="bold")
    ax.set(xlabel="Mean image cosine similarity to the single-template baseline",
           ylabel="CheXpert Macro ROC-AUC", xlim=(.96,1.003), xticks=[.96,.97,.98,.99,1], ylim=(.30,.43))
    ax.set_title("Target AUC at fixed visual features", loc="left", fontweight="bold", fontsize=14, pad=12)
    ax.grid(axis="y", color="#DCE4EB", linewidth=.7)
    fig.subplots_adjust(left=.12, right=.95, top=.84, bottom=.24)
    fig.text(.12,.045,"Two frozen settings with coincident x-values. No correlation or trend can be estimated.",fontsize=9,color="#495F70")
    fig.savefig(out/"image_similarity_vs_auc.png", dpi=190)
    plt.close(fig)


def figure_class_gaps(rows, out):
    """Keep v and q on separate scales. Both use all observed positives."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), sharey=True)
    for ax, feature, label in zip(axes, ["v", "q"], ["Image vector v", "Prompt scores q"]):
        for j, method in enumerate([BASE, FIVE]):
            vals = [r["centroid_l2"] for r in rows if r["feature"] == feature
                    and r["method"] == method and r["class_name"] != "All"]
            ax.barh(np.arange(5) + (j - .5) * .34, vals, height=.32, color=COLORS[j],
                    label=["Single", "Five"][j])
        ax.set_title(label, loc="left", weight="bold", fontsize=11)
        ax.set_xlabel("Euclidean distance")
        ax.grid(axis="x", color="#DCE4EB", linewidth=.6)
        ax.set_axisbelow(True)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_yticks(range(5), SHORT)
    axes[0].invert_yaxis()
    axes[1].ticklabel_format(axis="x", style="sci", scilimits=(0,0))
    fig.subplots_adjust(top=.77, bottom=.23, left=.17, right=.96, wspace=.18)
    fig.suptitle("Distance between MIMIC and CheXpert class centroids", y=.97,
                 fontsize=14, fontweight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.5,.917), ncol=2, frameon=False)
    fig.text(.055,.043,"Class means use each domain's observed positives. Horizontal scales differ by feature.", fontsize=9, color="#495F70")
    fig.savefig(out/"class_centroid_gaps.png", dpi=180)
    plt.close(fig)


def figure_changes(text, same, out):
    """Display direction and magnitude separately for near-zero prompt scores."""
    fig = plt.figure(figsize=(12, 5.2))
    a, b, c = [fig.add_axes([left, .26, width, .48]) for left, width in
               [(.14,.205), (.444,.216), (.727,.24)]]
    for ax, title in zip((a,b,c), ("A   Text contrasts", "B   Prompt scores q", "C   Absolute change")):
        ax.set_title(title, loc="left", weight="bold", fontsize=12, pad=14)
        ax.grid(axis="x", color="#DCE4EB", linewidth=.65)
        ax.set_axisbelow(True)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    values = [r["cosine_vs_mean"] for r in text if r["polarity"] == "difference"]
    a.barh(range(5), values, color="#48736F", height=.55)
    a.set(yticks=range(5), yticklabels=SHORT, xlim=(0, 1), xlabel="Cosine similarity")
    a.invert_yaxis()
    for i, value in enumerate(values):
        a.text(value+.025, i, f"{value:.3f}", ha="left", va="center", fontsize=9)
    lookup = {(r["domain"],r["feature"]):r for r in same}
    for j, (domain, label) in enumerate(DOMAINS.items()):
        r, y = lookup[domain, "q"], 1-j
        lo, hi, mean = [r["cosine_"+key] for key in ("p05","p95","mean")]
        b.plot([lo, hi], [y, y], marker="|", ms=10, color=COLORS[j], lw=2)
        b.scatter([mean], [y], s=65, color=COLORS[j], zorder=3)
        b.text(mean, y+.15, f"{mean:.3f}", ha="center", color=COLORS[j], weight="bold")
        b.text((lo+hi)/2, y-.25, f"{lo:.3f} to {hi:.3f}", ha="center", color="#495F70", fontsize=9)
        vals = [lookup[domain,k]["mean_l2"]*1e4 for k in FEATURES]
        bars = c.barh(np.arange(3) + (j-.5)*.32, vals, height=.28, color=COLORS[j], label=label)
        c.bar_label(bars, fmt="%.3f", padding=3, fontsize=9, color=COLORS[j])
    b.set(yticks=[1,0], yticklabels=list(DOMAINS.values()), ylim=(-.51,1.51),
          xlim=(-1.04,1.04), xticks=[-1,-.5,0,.5,1], xlabel="Cosine similarity")
    c.set(yticks=range(3), yticklabels=FEATURES, xlabel="Mean L2 distance  (×10⁻⁴)",
          xlim=(0,max(r["mean_l2"] for r in same)*1.32e4), ylim=(-.55,2.55))
    c.invert_yaxis()
    c.legend(loc="upper right", ncol=2, frameon=False, fontsize=9, handlelength=1.2)
    fig.text(.045,.90,"Single versus five templates  |  Frozen test features", weight="bold", fontsize=16)
    fig.text(.045,.104,"A compares positive-minus-negative text vectors. B shows mean and 5th–95th percentiles across matched images.", color="#495F70")
    fig.text(.045,.054,"C compares the unit image vector v, the five prompt scores q and their concatenation z. A small shift can change the direction of q.", color="#495F70")
    fig.savefig(out/"frozen_changes.png", dpi=190)
    plt.close(fig)


def analyze(folder, official_root, out, private):
    manifests = {d: manifest(REPO / "data" / f"{d}_manifest.csv", d) for d in DOMAINS}
    official, _ = load_predictions(official_root, REPO, manifests)
    x, t, positive = {}, {}, {}
    same, audits, class_rows, gap_rows = [], [], [], []
    for d in DOMAINS:
        for m in METHODS.values():
            x[d,m], t[d,m], audit = load_cache(folder, d, m, official[d,m], official_root)
            audits.append(audit)
        labels = official[d,BASE]
        positive[d] = (labels[LABELS].to_numpy() == 1) & labels[MASKS].to_numpy(bool)
        for feature in FEATURES:
            row = same_image(d, feature, x[d,BASE][feature], x[d,FIVE][feature])
            if feature == "v":
                check(row["max_abs_diff"] <= TOL, f"Frozen visual features changed in {d}")
            same.append(row)
    for m in METHODS.values():
        check(maxdiff(t["mimic",m], t["chexpert",m]) <= TOL, "Text encoding depends on domain")
    text = text_change(t["mimic",BASE], t["mimic",FIVE])
    check(max(r["shared_max_abs_diff"] for r in text) <= TOL, "Shared template text encodings changed")
    equal, by_class = draw_indices(positive)
    for m in METHODS.values():
        for feature in FEATURES:
            per_domain = {d: x[d,m][feature] for d in DOMAINS}
            gap_rows.extend(domain_gaps(per_domain, positive, m, feature))
            for d in DOMAINS:
                class_rows.extend(dist_rows(per_domain[d], positive[d], by_class[d], d, m, feature))
    svd, singular = spectrum(x, equal)
    private.mkdir(parents=True, exist_ok=True)
    selected = {d: {"balanced": official[d,BASE].index[equal[d]].tolist(),
                    "positive": {name: official[d,BASE].index[idx].tolist() for name,idx in zip(CLASSES,by_class[d])}}
                for d in DOMAINS}
    (private/"sample_selection.json").write_text(json.dumps(selected, ensure_ascii=False, indent=2) + "\n")
    out.mkdir(parents=True, exist_ok=True)
    tables = dict(same_image=same, text=text, domain_gaps=gap_rows, svd=svd)
    for name, rows in dict(**tables,class_distances=class_rows, singular_values=singular).items():
        write_csv(out/f"{name}.csv", rows)
    figure_spectrum(singular, out)
    figure_embedding(x, positive, equal, out)
    figure_auc(same, official, out)
    figure_class_gaps(gap_rows, out)
    figure_changes(text, same, out)
    cohorts = [dict(domain=d, n=len(pos), multiple_positive_n=int((pos.sum(axis=1)>1).sum()),
                    multiple_positive_rate=float((pos.sum(axis=1)>1).mean()),
                    no_observed_positive_n=int((pos.sum(axis=1)==0).sum()))
               for d, pos in positive.items()]
    meta = dict(status="validated", scope="Frozen single vs five prompts only. Local CPU test replay, formal prediction comparison.",
                seed=SEED, frozen_tolerance=TOL, balanced_per_domain=len(equal["mimic"]), feature_checks=audits,
                cohorts=cohorts, script_sha256=checksum(Path(__file__)), numpy=np.__version__, sklearn=sklearn.__version__,
                protocol=dict(
                    cosine="Each image matched by full sample_id within its domain. SD uses ddof=0. Drift = 1 - cosine.",
                    text="Compare unit single-template text vectors with means of five unit vectors. Difference = positive minus negative. No image pairing between institutions.",
                    classes="Within: unordered distinct image pairs. Between: no common observed positive. Up to 200 positives per disease; comorbidity = at least two observed positives.",
                    domain_gaps="All valid images and all class-positive images. Euclidean distance of means; overall sample covariance difference (Frobenius, ddof=1).",
                    svd="Equal counts per domain, sorted sample_id then seeded sampling. Column-centered N x D, right singular vectors. Overlap = squared Frobenius norm of basis inner products / min(10,ranks). q has only 5 dimensions.",
                    embedding="Joint PCA(50) then t-SNE on v per method, perplexity 30. Marker for one observed positive, multiple positives or none. Do not interpret coordinate shifts across panels.",
                    scale="v is a unit vector. A small absolute change in q can rotate q substantially while leaving cosine similarity of z=[v,q] close to one.",
                    caveat="The frozen v comparison is an internal control. It cannot test LoRA or estimate a drift-performance correlation. At rank five the q overlap covers the whole space and must equal one."),
                **tables)
    (out/"summary.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    print("Feature caches aligned to the four original test predictions.")
    for row in same:
        print("{domain:9s} {feature}  n={n:3d}  mean_cos={cosine_mean:.10f}  max_abs={max_abs_diff:.8g}".format(**row))
    print(f"Balanced SVD and PCA/t-SNE: {len(equal['mimic'])} images per domain. Seed {SEED}.")
    print(f"Saved {len(class_rows)} class-distance rows and {len(svd)} spectral summaries.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=HOME/"private/val_work/outputs")
    parser.add_argument("--predictions", type=Path, default=HOME/"private/step1_inputs")
    parser.add_argument("--output", type=Path, default=HOME/"results/supplement/drift")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        analyze(args.features, args.predictions, args.output, HOME/"private/drift")
