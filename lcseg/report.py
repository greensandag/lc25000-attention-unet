"""Stage `report`: compute every number of Tables 5-11 and draw the result figures.

Output: <out>/report/results.json (all values), results.md (tables in manuscript order),
and the figures. Numbers in the manuscript should be copied from these files only.

Evaluation conventions (Section III.H)
- Test images with a verified copy in the training set (group audit) are excluded from all metrics
  (EVAL.exclude_leaked). Table 5 is also reported on all test images for reference.
- Pooled metrics sum TP, FP, FN, TN over the images of a subset.
- Empty reference (benign images): recall = TP/(TP+FN) is 0/0 and undefined. Dice, IoU, and precision
  are 0/0 (undefined) when the prediction is also empty, and exactly 0 when the prediction has any
  foreground pixel. These overlap scores are therefore not reported for benign images; the false
  positive share and image-level measures are reported instead. Per image, an empty-reference /
  empty-prediction pair is counted as a correct negative image.
- Per-image Dice is used only for cancer images (non-empty reference).
- Paired comparisons are reported per image and, because augmented copies of one source tile are
  correlated, at the source-group level: Wilcoxon signed-rank test on group-mean differences and a
  cluster bootstrap that resamples source groups.
"""
import csv
import os

import numpy as np

from .config import BENIGN, CANCER, CLASSES
from .evaluate import leaked_test_ids, per_image_dice
from .losses import loss_weights
from .utils import jdump, jload, read_split

VARIANT_NAME = {"unet": "U-Net", "att": "Attention U-Net", "full": "Complete model",
                "full_nofocal": "Complete model, BCE + Dice (0.3, 0.4)",
                "full_norm": "Complete model, BCE + Dice normalized (0.43, 0.57)"}
ORDER = ["unet", "att", "full", "full_nofocal", "full_norm"]
PER_IMAGE_KEYS = ["test_idx", "cls", "counts", "area", "err_tot", "err_band"]


def loss_text(cfg, v):
    wb, wd, wf = loss_weights(cfg["TRAIN"], v)
    s = f"{wb:.2f} BCE + {wd:.2f} Dice"
    return s + (f" + {wf:.2f} focal" if wf else "")


def pooled(c):
    tp, fp, fn, tn = [float(v) for v in np.asarray(c).reshape(-1, 4).sum(0)]
    nan = float("nan")
    return dict(dice=100 * 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else nan,
                iou=100 * tp / (tp + fp + fn) if tp + fp + fn else nan,
                pixel_acc=100 * (tp + tn) / (tp + fp + fn + tn),
                precision=100 * tp / (tp + fp) if tp + fp else nan,
                recall=100 * tp / (tp + fn) if tp + fn else nan,
                fp_share=100 * fp / (tp + fp + fn + tn))


def subset(z, keep):
    z = dict(z)
    for k in PER_IMAGE_KEYS:
        if k in z:
            z[k] = z[k][keep]
    if "counts_grid" in z:
        z["counts_grid"] = z["counts_grid"][:, keep]
    if "prob" in z:
        z["prob"] = z["prob"][keep]
    return z


def load_run(out, variant, seed):
    rdir = os.path.join(out, "runs", f"{variant}_s{seed}")
    if not os.path.exists(os.path.join(rdir, "eval.npz")):
        return None
    z = dict(np.load(os.path.join(rdir, "eval.npz"), allow_pickle=False))
    z["run"] = jload(os.path.join(rdir, "run.json"))
    tpath = os.path.join(rdir, "eval_time.json")
    z["time"] = jload(tpath) if os.path.exists(tpath) else {}
    return z


def run_summary(z):
    cls, c = z["cls"], z["counts"]
    can, ben = np.isin(cls, CANCER), np.isin(cls, BENIGN)
    d = per_image_dice(c)
    r = dict(cancer=pooled(c[can]), all=pooled(c), per_class={})
    for k in CLASSES:
        r["per_class"][k] = pooled(c[cls == k])
        r["per_class"][k]["n"] = int(np.sum(cls == k))
    r["n"] = dict(cancer=int(can.sum()), benign=int(ben.sum()), all=int(len(cls)))
    r["benign_fp_share"] = pooled(c[ben])["fp_share"]
    fp_img = c[ben, 1] > 0
    r["benign_images"] = dict(empty_prediction=int((~fp_img).sum()), nonempty_prediction=int(fp_img.sum()))
    r["per_image_dice_mean"] = 100 * float(d[can].mean())
    if "run" in z:
        r["epochs_run"] = z["run"]["epochs_run"]
        r["best_epoch"] = z["run"]["best_epoch"]
        r["train_hours"] = z["run"]["train_hours"]
        r["params_inference"] = z["run"].get("params_inference")
        r["params_training"] = z["run"].get("params_training")
    return r


def per_image_stats(z, low):
    cls, c = z["cls"], z["counts"]
    can = np.isin(cls, CANCER)
    d = per_image_dice(c)[can]
    cc = cls[can]
    below = d < low
    et, eb = z["err_tot"][can], z["err_band"][can]
    return dict(mean=100 * float(d.mean()), sd=100 * float(d.std(ddof=1)), median=100 * float(np.median(d)),
                min=100 * float(d.min()), max=100 * float(d.max()),
                pct_below=100 * float(below.mean()), n_below=int(below.sum()),
                colon_aca_share_below=100 * float(np.mean(cc[below] == "colon_aca")) if below.any() else float("nan"),
                per_class_mean={k: 100 * float(d[cc == k].mean()) for k in CANCER},
                boundary_error_pct=100 * float(eb.sum() / max(et.sum(), 1)))


def image_level(area, cls, thr):
    from sklearn.metrics import roc_auc_score
    can, ben = np.isin(cls, CANCER), np.isin(cls, BENIGN)
    pos = area >= thr
    return dict(benign_pixels_pct=100 * float(area[ben].mean()),
                benign_images_region_pct=100 * float(pos[ben].mean()),
                sensitivity=100 * float(pos[can].mean()),
                specificity=100 * float((~pos[ben]).mean()),
                auroc=float(roc_auc_score(can[can | ben].astype(int), area[can | ben])))


def paired(za, zb, groups, n_boot, seed):
    """Per-image and source-group-level comparison of per-image Dice (b minus a) on cancer images."""
    from scipy.stats import wilcoxon
    assert np.array_equal(za["test_idx"], zb["test_idx"])
    can = np.isin(za["cls"], CANCER)
    a, b = per_image_dice(za["counts"])[can], per_image_dice(zb["counts"])[can]
    diff = 100 * (b - a)
    g = groups[za["test_idx"][can]]
    ug, inv = np.unique(g, return_inverse=True)
    gsum = np.bincount(inv, weights=diff)
    gn = np.bincount(inv)
    gmean = gsum / gn
    rng = np.random.default_rng(seed)
    boot_img = np.empty(n_boot)
    boot_grp = np.empty(n_boot)
    for i in range(n_boot):
        boot_img[i] = diff[rng.integers(0, len(diff), len(diff))].mean()
        s = rng.integers(0, len(ug), len(ug))                      # resample source groups
        boot_grp[i] = gsum[s].sum() / gn[s].sum()
    pct = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    return dict(mean_diff=float(diff.mean()), n_images=int(len(diff)), n_groups=int(len(ug)),
                ci95_image_bootstrap=pct(boot_img), wilcoxon_p_images=float(wilcoxon(b, a).pvalue),
                ci95_cluster_bootstrap=pct(boot_grp), wilcoxon_p_groups=float(wilcoxon(gmean).pvalue),
                group_mean_diff=float(gmean.mean()))


def mean_sd(vals):
    v = np.asarray(vals, float)
    return dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0, n=int(len(v)), values=v.tolist())


def qc_per_class(out):
    with open(os.path.join(out, "cache", "meta.csv")) as f:
        rows = list(csv.DictReader(f))
    res = {}
    for c in CANCER:
        acts = [r["qc"] for r in rows if r["cls"] == c]
        n = len(acts)
        res[c] = {a: dict(n=int(sum(x == a for x in acts)), pct=100 * sum(x == a for x in acts) / max(n, 1))
                  for a in ["none", "fallback", "eroded"]}
        res[c]["n"] = n
    acts = [r["qc"] for r in rows if r["cls"] in CANCER]
    res["all_cancer"] = {a: dict(n=int(sum(x == a for x in acts)), pct=100 * sum(x == a for x in acts) / max(len(acts), 1))
                         for a in ["none", "fallback", "eroded"]}
    return res


def _git_commit():
    import subprocess
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        r = subprocess.run(["git", "-C", here, "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True)
        return r.stdout.strip() or None
    except Exception:
        return None


def stage_report(cfg, out):
    e = cfg["EVAL"]
    rdir = os.path.join(out, "report")
    os.makedirs(rdir, exist_ok=True)
    R = dict(groups=jload(os.path.join(out, "groups", "group_stats.json")),
             prepare=jload(os.path.join(out, "cache", "prepare.json")),
             qc_per_class=qc_per_class(out))
    g = R["groups"]
    ns = {c: g["groups_per_class"][c] - g["singletons"][c] for c in CLASSES}
    g["summary"] = dict(n_groups=int(sum(g["groups_per_class"].values())),
                        n_singletons=int(sum(g["singletons"].values())),
                        nonsingleton_min=int(min(ns.values())), nonsingleton_max=int(max(ns.values())),
                        median_nonsingleton_min=float(min(np.median([x for x in g["sizes"][c] if x > 1] or [0]) for c in CLASSES)),
                        median_nonsingleton_max=float(max(np.median([x for x in g["sizes"][c] if x > 1] or [0]) for c in CLASSES)),
                        leak_random_pct=100.0 * g["leak_random_frac"],
                        leak_after_pct=100.0 * g["leak_after"] / max(g["n_split"]["test"], 1))
    R["release"] = dict(commit=_git_commit())
    apath = os.path.join(out, "groups", "audit.json")
    if os.path.exists(apath):
        R["audit"] = {k: {kk: vv for kk, vv in v.items() if kk != "ids"} for k, v in jload(apath).items()}
    _, gid = read_split(out)
    leaked = leaked_test_ids(out) if e.get("exclude_leaked", True) else np.array([], np.int64)
    R["excluded_test_images"] = int(len(leaked))

    raw = {v: {s: load_run(out, v, s) for s in seeds} for v, seeds in cfg["RUNS"].items()}
    pending = [f"{v}:{s}" for v, d in raw.items() for s, z in d.items() if z is None]
    R["pending_runs"] = pending
    if pending:
        print("[report] WARNING: runs not finished:", pending)
    done = {v: {s: subset(z, ~np.isin(z["test_idx"], leaked)) for s, z in d.items() if z is not None}
            for v, d in raw.items()}

    main = done.get("full", {}).get(0)
    if main is not None:
        R["table5"] = run_summary(main)
        R["table5_all_test_images"] = run_summary(raw["full"][0])
        R["table6"] = per_image_stats(main, e["low_dice"])
        h = main["run"]["history"]
        vl = [r["val_main_loss"] for r in h]
        R["training"] = dict(epochs_run=main["run"]["epochs_run"], best_epoch=main["run"]["best_epoch"],
                             train_loss_first=h[0]["main_loss"], train_loss_last=h[-1]["main_loss"],
                             val_loss_first=vl[0], val_loss_min=float(min(vl)),
                             val_loss_min_epoch=int(h[int(np.argmin(vl))]["epoch"]),
                             val_dice_first=h[0]["val_dice"], val_dice_best=main["run"]["best_val_dice"],
                             train_hours=main["run"]["train_hours"], gpu=main["run"].get("gpu"),
                             precision=main["run"].get("precision_policy"), tf=main["run"].get("tf"),
                             keras=main["run"].get("keras"), python=main["run"].get("python"))
        R["table7_network"] = image_level(main["area"], main["cls"], e["img_area_thr"])
        grid_dice = [pooled(main["counts_grid"][i])["dice"] for i in range(len(main["grid"]))]
        best = int(np.nanargmax(grid_dice))
        R["table8"] = dict(fixed_thr=e["thr"], dice_all_fixed=R["table5"]["all"]["dice"],
                           best_thr=float(main["grid"][best]), dice_all_best=float(grid_dice[best]),
                           grid=[float(t) for t in main["grid"]], grid_dice=grid_dice)
    gpath = os.path.join(out, "generator", "generator.npz")
    if os.path.exists(gpath):
        g = dict(np.load(gpath))
        keep = ~np.isin(g["test_idx"], leaked) if "test_idx" in g else np.ones(len(g["area"]), bool)
        R["table7_generator"] = image_level(g["area"][keep], g["cls"][keep], e["img_area_thr"])
        R["generator_timing"] = jload(os.path.join(out, "generator", "generator.json"))
    bpath = os.path.join(out, "bench", "bench.json")
    if os.path.exists(bpath):
        R["table9"] = jload(bpath)
        if main is not None:
            R["table9"]["predict_seconds_all_test"] = main["time"].get("predict_seconds_all_test")
    R["table10"] = {}
    for v in ORDER:
        if 0 in done.get(v, {}):
            s = run_summary(done[v][0])
            s["loss"] = loss_text(cfg, v)
            bv = R.get("table9", {}).get(v, {})
            s["gflops"] = bv.get("gflops")
            R["table10"][v] = s
    R["table11"] = {}
    for a, b, name in [("unet", "att", "attention gates"), ("att", "full", "deep supervision"),
                       ("full_nofocal", "full", "focal term (BCE+Dice weights kept)"),
                       ("full_norm", "full", "focal term (BCE+Dice normalized)"),
                       ("full_nofocal", "full_norm", "loss scale only"),
                       ("unet", "full", "all components")]:
        if 0 in done.get(a, {}) and 0 in done.get(b, {}):
            R["table11"][f"{a}->{b}"] = dict(change=name, **paired(done[a][0], done[b][0], gid, e["n_boot"], e["boot_seed"]))
    R["seeds"] = {}
    for v, d in done.items():
        if len(d) > 1:
            S = {s: run_summary(z) for s, z in d.items()}
            R["seeds"][v] = dict(seeds=sorted(d.keys()),
                                 cancer_dice=mean_sd([S[s]["cancer"]["dice"] for s in sorted(S)]),
                                 cancer_iou=mean_sd([S[s]["cancer"]["iou"] for s in sorted(S)]),
                                 per_image_dice=mean_sd([S[s]["per_image_dice_mean"] for s in sorted(S)]),
                                 all_dice=mean_sd([S[s]["all"]["dice"] for s in sorted(S)]),
                                 benign_fp=mean_sd([S[s]["benign_fp_share"] for s in sorted(S)]),
                                 epochs=[S[s]["epochs_run"] for s in sorted(S)],
                                 best_epoch=[S[s]["best_epoch"] for s in sorted(S)])
    common = sorted(set(done.get("unet", {})) & set(done.get("full", {})))
    if len(common) > 1:
        per_seed = {s: paired(done["unet"][s], done["full"][s], gid, e["n_boot"], e["boot_seed"]) for s in common}
        R["seed_comparison_unet_full"] = dict(seeds=common, per_seed=per_seed,
                                              mean_diff=mean_sd([per_seed[s]["mean_diff"] for s in common]))
    bl = os.path.join(out, "baseline", "baseline.npz")
    if os.path.exists(bl):
        z = dict(np.load(bl))
        z = subset(z, ~np.isin(z["test_idx"], leaked))
        info = jload(os.path.join(out, "baseline", "baseline.json"))
        can = np.isin(z["cls"], CANCER)
        pred_c = z["prob"] >= 0.5
        R["baseline"] = dict(summary=run_summary(z), info={k: v for k, v in info.items() if k != "history"},
                             classifier_accuracy=100 * float(np.mean(pred_c == can)),
                             sensitivity=100 * float(pred_c[can].mean()),
                             specificity=100 * float((~pred_c[~can]).mean()),
                             image_level=image_level(z["area"], z["cls"], e["img_area_thr"]))
        d_img = per_image_dice(z["counts"][can])
        ok = pred_c[can]
        R["baseline"]["cancer_correct"] = dict(
            n=int(ok.sum()), n_cancer=int(can.sum()),
            exact_match_pct=100 * float(np.mean(d_img[ok] >= 1 - 1e-12)) if ok.any() else None,
            missed_n=int((~ok).sum()))
    jdump(R, os.path.join(rdir, "results.json"))
    write_markdown(R, os.path.join(rdir, "results.md"))
    try:
        from .figures import make_figures
        make_figures(cfg, out, done, R)
    except Exception as ex:          # figures must never block the numbers
        print("[report] figure error:", repr(ex))
    print("[report] written to", rdir, flush=True)
    return R


def _f(x, d=2):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:,.{d}f}"


def _ms(m, d=2):
    return f"{m['mean']:.{d}f} ± {m['sd']:.{d}f}"


def write_markdown(R, path):
    L = ["# Results (generated by `lcseg report`; copy numbers from here only)", ""]
    g = R["groups"]
    L += ["## Source grouping and leakage audit (Section III.C)", "",
          f"- groups per class: {g['groups_per_class']}",
          f"- singletons: {g.get('singletons')}",
          f"- split: {g['n_split']}; test per class: {g.get('n_test_per_class')}",
          f"- test images with a verified copy in train: {g['leak_after']} (excluded from all metrics: "
          f"{R['excluded_test_images']})",
          f"- random image-level split: {100 * g['leak_random_frac']:.1f}% of test images share a source group with train",
          f"- summary: {g.get('summary')}"]
    for k, v in R.get("audit", {}).items():
        L.append(f"- audit {k.replace('_', ' ')}: {v['n_with_copy']} of {v['n_query']} images ({v['pct']:.2f}%)")
    L += ["", "## Mask generator coverage rule per class (Section III.E)", "",
          "| Class | n | Standard mask | Fallback (<8%) | Eroded (>75%) |", "|---|---|---|---|---|"]
    for c in CANCER + ["all_cancer"]:
        q = R["qc_per_class"][c]
        n = q.get("n", sum(v["n"] for v in q.values() if isinstance(v, dict)))
        L.append(f"| {c} | {n:,} | {q['none']['n']:,} ({q['none']['pct']:.1f}%) | {q['fallback']['n']:,} "
                 f"({q['fallback']['pct']:.1f}%) | {q['eroded']['n']:,} ({q['eroded']['pct']:.1f}%) |")
    L.append(f"\nMean target coverage: cancer images {100 * R['prepare']['coverage_cancer_mean']:.1f}%, "
             f"all images {100 * R['prepare']['coverage_all_mean']:.1f}%\n")
    if "table5" in R:
        for key, title in [("table5", f"Table 5 (complete model, seed 0, threshold 0.5, %, {R['excluded_test_images']} leaked test images excluded)"),
                           ("table5_all_test_images", "Table 5 on all test images (reference only)")]:
            t = R[key]
            L += [f"## {title}", "",
                  "| Class / subset | Type | n | Dice | IoU | Pixel Acc. | Precision | Recall |", "|---|---|---|---|---|---|---|---|"]
            rows = [("Cancer only", "Cancer", t["n"]["cancer"], t["cancer"])]
            rows += [(k, "Cancer", t["per_class"][k]["n"], t["per_class"][k]) for k in CANCER]
            rows += [(k, "Benign", t["per_class"][k]["n"], t["per_class"][k]) for k in BENIGN]
            rows += [("All images", "All", t["n"]["all"], t["all"])]
            for name, typ, n, m in rows:
                if typ == "Benign":
                    L.append(f"| {name} | {typ} | {n:,} | n/a | n/a | {_f(m['pixel_acc'])} | n/a | n/a |")
                else:
                    L.append(f"| {name} | {typ} | {n:,} | {_f(m['dice'])} | {_f(m['iou'])} | {_f(m['pixel_acc'])} | "
                             f"{_f(m['precision'])} | {_f(m['recall'])} |")
            L += ["", f"Benign pixels marked as target: lung_n {_f(t['per_class']['lung_n']['fp_share'])}%, "
                      f"colon_n {_f(t['per_class']['colon_n']['fp_share'])}%. Benign images with an empty prediction: "
                      f"{t['benign_images']['empty_prediction']:,}; with at least one foreground pixel: "
                      f"{t['benign_images']['nonempty_prediction']:,}. (Pooled over a benign class, Dice, IoU and "
                      f"precision are 0 whenever any pixel is predicted; recall is undefined.)", ""]
        s = R["table6"]
        L += ["## Table 6 (per-image Dice, cancer test images)", "", "| Statistic | Value |", "|---|---|",
              f"| Mean ± SD (%) | {_f(s['mean'])} ± {_f(s['sd'])} |", f"| Median (%) | {_f(s['median'])} |",
              f"| Range (%) | {_f(s['min'])} to {_f(s['max'])} |",
              f"| Images with Dice below 85% (%) | {_f(s['pct_below'])} ({s['n_below']} images) |",
              f"| Share of colon_aca among them (%) | {_f(s['colon_aca_share_below'])} |",
              "| Mean per-image Dice lung_aca / lung_scc / colon_aca (%) | "
              + " / ".join(_f(s["per_class_mean"][k]) for k in CANCER) + " |",
              f"| Error pixels within 2 px of a reference boundary (%) | {_f(s['boundary_error_pct'])} |", ""]
    if "table7_network" in R:
        n_, g_ = R["table7_network"], R.get("table7_generator", {})
        L += ["## Table 7 (image-level recognition)", "", "| Measure | Network | Mask generator (no class label) |",
              "|---|---|---|"]
        for k, lab, d in [("benign_pixels_pct", "Benign test images: pixels marked as target (%)", 2),
                          ("benign_images_region_pct", "Benign images with a region ≥ 1% (%)", 2),
                          ("sensitivity", "Image-level sensitivity, cancer images (%)", 2),
                          ("specificity", "Image-level specificity, benign images (%)", 2),
                          ("auroc", "AUROC of the predicted area fraction", 3)]:
            L.append(f"| {lab} | {_f(n_[k], d)} | {_f(g_.get(k), d)} |")
        L.append("")
    if "table8" in R:
        t = R["table8"]
        L += ["## Table 8 (threshold, reference only)", "", "| Threshold | Selected on | Dice, all test images (%) |",
              "|---|---|---|", f"| {t['fixed_thr']:.2f} (fixed) | Not tuned | {_f(t['dice_all_fixed'])} |",
              f"| {t['best_thr']:.2f} (grid 0.20 to 0.85, step 0.05) | Test images (reference only) | {_f(t['dice_all_best'])} |", ""]
    if "table9" in R:
        T9 = R["table9"]
        b = T9.get("full", {})
        gt = R.get("generator_timing", {})
        p = T9.get("protocol", {})
        L += ["## Table 9 (computational cost, complete model)", "", "| Measure | Value |", "|---|---|",
              f"| Parameters (inference graph) | {b.get('params', 0):,} |",
              f"| Parameters (training graph, with auxiliary heads) | {b.get('params_training') or 0:,} |",
              f"| Convolution GFLOPs per 256×256 image | {_f(b.get('gflops'))} |",
              f"| Model file size (MB) | {_f(b.get('size_mb'))} |",
              f"| GPU latency, batch 1 (ms) | {_f(b.get('gpu_ms_b1'), 1)} |",
              f"| GPU throughput, batch 32 (images/s) | {_f(b.get('gpu_img_per_s_b32'), 1)} |",
              f"| GPU peak memory, batch 32 (MB) | {_f(b.get('gpu_peak_mb_b32'), 0)} |",
              f"| CPU latency, batch 1 (ms) | {_f(b.get('cpu_ms_b1'), 1)} |",
              f"| Mask generator, one CPU core (ms/image) | {_f(gt.get('ms_per_image_1core'), 1)} |",
              f"| Prediction time for all test images (s) | {_f(T9.get('predict_seconds_all_test'), 1)} |", "",
              f"Hardware: GPU {T9.get('gpu_name')}; CPU {T9.get('cpu_name')} ({T9.get('cpu_count')} logical cores, "
              f"{p.get('cpu_threads')} threads used); TensorFlow {T9.get('tf')}.",
              f"Protocol: median of {p.get('gpu_reps_b1')} GPU calls at batch 1 after {p.get('gpu_warmup')} warm-up calls, "
              f"{p.get('gpu_reps_b32')} calls at batch 32 after {p.get('gpu_warmup_b32')}, {p.get('cpu_reps')} CPU calls "
              f"after {p.get('cpu_warmup')}; {p.get('input')}. Generator: {gt.get('protocol')}.", ""]
    if R.get("table10"):
        L += ["## Table 10 (ablation, seed 0, %)", "",
              "| Configuration | Loss | Parameters | GFLOPs | Cancer Dice | Cancer IoU | Per-image Dice | All-images Dice | "
              "Benign FP (%) | Epochs (best) | Training (h) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for v in ORDER:
            if v in R["table10"]:
                s = R["table10"][v]
                L.append(f"| {VARIANT_NAME[v]} | {s['loss']} | {s.get('params_inference') or 0:,} | {_f(s.get('gflops'))} | "
                         f"{_f(s['cancer']['dice'])} | {_f(s['cancer']['iou'])} | {_f(s['per_image_dice_mean'])} | "
                         f"{_f(s['all']['dice'])} | {_f(s['benign_fp_share'])} | {s['epochs_run']} ({s['best_epoch']}) | "
                         f"{_f(s['train_hours'], 1)} |")
        L.append("")
    if R.get("table11"):
        L += ["## Table 11 (paired comparison of per-image Dice on cancer test images, seed 0)", "",
              "| Change | Mean Δ (points) | 95% CI, image bootstrap | Wilcoxon p, images | 95% CI, source-group bootstrap | "
              "Wilcoxon p, source groups | n images / groups |", "|---|---|---|---|---|---|---|"]
        for k, p in R["table11"].items():
            a, b = k.split("->")
            ci, cg = p["ci95_image_bootstrap"], p["ci95_cluster_bootstrap"]
            L.append(f"| {VARIANT_NAME[a]} → {VARIANT_NAME[b]} ({p['change']}) | {p['mean_diff']:+.2f} | "
                     f"[{ci[0]:+.2f}, {ci[1]:+.2f}] | {p['wilcoxon_p_images']:.2e} | [{cg[0]:+.2f}, {cg[1]:+.2f}] | "
                     f"{p['wilcoxon_p_groups']:.2e} | {p['n_images']:,} / {p['n_groups']:,} |")
        L.append("")
    if R.get("seeds"):
        L += ["## Repeated runs (mean ± SD across seeds)", "",
              "| Configuration | Seeds | Cancer Dice | Cancer IoU | Per-image Dice | All-images Dice | Benign FP (%) | Epochs (best) |",
              "|---|---|---|---|---|---|---|---|"]
        for v, s in R["seeds"].items():
            ep = ", ".join(f"{a} ({b})" for a, b in zip(s["epochs"], s["best_epoch"]))
            L.append(f"| {VARIANT_NAME[v]} | {s['seeds']} | {_ms(s['cancer_dice'])} | {_ms(s['cancer_iou'])} | "
                     f"{_ms(s['per_image_dice'])} | {_ms(s['all_dice'])} | {_ms(s['benign_fp'])} | {ep} |")
        L.append("")
    if R.get("seed_comparison_unet_full"):
        sc = R["seed_comparison_unet_full"]
        L += ["## U-Net vs complete model for each seed (per-image Dice, cancer test images)", "",
              "| Seed | Mean Δ (points) | 95% CI, source-group bootstrap | Wilcoxon p, source groups |", "|---|---|---|---|"]
        for s in sc["seeds"]:
            p = sc["per_seed"][s] if s in sc["per_seed"] else sc["per_seed"][str(s)]
            cg = p["ci95_cluster_bootstrap"]
            L.append(f"| {s} | {p['mean_diff']:+.2f} | [{cg[0]:+.2f}, {cg[1]:+.2f}] | {p['wilcoxon_p_groups']:.2e} |")
        L += [f"\nMean Δ across seeds: {_ms(sc['mean_diff'])} points", ""]
    if R.get("baseline"):
        B = R["baseline"]
        s = B["summary"]
        L += ["## Two-stage baseline: classifier + mask generator", "",
              f"Classifier: {B['info'].get('backbone')} ({B['info'].get('weights')} weights), "
              f"{B['info'].get('params', 0):,} parameters, {B['info'].get('epochs_run')} epochs.", "",
              "| Measure | Two-stage pipeline |", "|---|---|",
              f"| Classifier accuracy, test images (%) | {_f(B['classifier_accuracy'])} |",
              f"| Sensitivity / specificity (%) | {_f(B['sensitivity'])} / {_f(B['specificity'])} |",
              f"| Cancer-only Dice / IoU (%) | {_f(s['cancer']['dice'])} / {_f(s['cancer']['iou'])} |",
              f"| Per-image Dice, cancer images (%) | {_f(s['per_image_dice_mean'])} |",
              f"| All-images Dice (%) | {_f(s['all']['dice'])} |",
              f"| Benign pixels marked as target (%) | {_f(s['benign_fp_share'])} |", "",
              f"Correctly classified cancer images: {B['cancer_correct']['n']} of {B['cancer_correct']['n_cancer']}; "
              f"two-stage output identical to the reference on {_f(B['cancer_correct']['exact_match_pct'])}% of them; "
              f"missed cancer images (empty output): {B['cancer_correct']['missed_n']}.", ""]
        cb = R.get("table9", {}).get("classifier", {})
        if cb:
            gt = R.get("generator_timing", {})
            L += [f"Classifier cost: {cb.get('params', 0):,} parameters, {_f(cb.get('gflops'))} GFLOPs, GPU "
                  f"{_f(cb.get('gpu_ms_b1'), 1)} ms (batch 1), CPU {_f(cb.get('cpu_ms_b1'), 1)} ms; plus generator "
                  f"{_f(gt.get('ms_per_image_1core'), 1)} ms per cancer-classified image on one CPU core.", ""]
    if R["pending_runs"]:
        L += [f"**Unfinished runs:** {R['pending_runs']}. The numbers above are not final.", ""]
    with open(path, "w") as f:
        f.write("\n".join(L))
