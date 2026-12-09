"""Evaluation (Section III.H) and the comparison with the mask generator (Section IV.C).

All numbers are computed on the test partition only. Per-image pixel counts are stored so
that every table can be recomputed without re-running the network.
"""
import os
import time

import cv2
import numpy as np

from .config import BENIGN, CANCER, SIZE
from .masks import generate_mask
from .utils import jdump, read_meta, read_split, unpack


def counts(pred, ref):
    """Per-image (TP, FP, FN, TN) for binary arrays of shape (N, H, W)."""
    p = pred.reshape(len(pred), -1).astype(bool)
    r = ref.reshape(len(ref), -1).astype(bool)
    tp = (p & r).sum(1)
    fp = (p & ~r).sum(1)
    fn = (~p & r).sum(1)
    tn = p.shape[1] - tp - fp - fn
    return np.stack([tp, fp, fn, tn], 1).astype(np.int64)


def boundary_errors(pred, ref, px=2):
    """Per-image number of error pixels and of error pixels within `px` pixels of a reference boundary."""
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * px + 1, 2 * px + 1))
    tot, band = [], []
    for p, r in zip(pred, ref):
        b = cv2.morphologyEx(r.astype(np.uint8), cv2.MORPH_GRADIENT, k).astype(bool)
        e = p.astype(bool) != r.astype(bool)
        tot.append(int(e.sum()))
        band.append(int((e & b).sum()))
    return np.array(tot), np.array(band)


def test_arrays(out):
    split, _ = read_split(out)
    te = np.where(split == "test")[0]
    X = np.load(os.path.join(out, "cache", "X.npy"), mmap_mode="r")
    Y = np.load(os.path.join(out, "cache", "Y.npy"))[te]
    meta = read_meta(out)
    cls = np.array([meta[i]["cls"] for i in te])
    return te, X, Y, cls


def predict_probs(model, X, rows, batch=32, chunk=256):
    out = []
    for s in range(0, len(rows), chunk):
        x = np.asarray(X[rows[s:s + chunk]]).astype(np.float32) / 255.0
        p = model.predict(x, batch_size=batch, verbose=0)
        if isinstance(p, dict):
            p = p["main"]
        out.append(np.asarray(p, np.float32)[..., 0])
    return np.concatenate(out)


def leaked_test_ids(out):
    """Dataset indices of test images with a verified copy in the training set (group audit)."""
    path = os.path.join(out, "groups", "group_stats.json")
    if not os.path.exists(path):
        return np.array([], np.int64)
    import json
    return np.array(json.load(open(path)).get("leak_after_ids", []), np.int64)


def per_image_dice(c):
    tp, fp, fn = c[:, 0].astype(float), c[:, 1].astype(float), c[:, 2].astype(float)
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), 1.0)


def evaluate_run(cfg, out, variant, seed, model=None):
    from .train import setup_tf
    rdir = os.path.join(out, "runs", f"{variant}_s{seed}")
    if model is None:
        tf, keras = setup_tf()
        model = keras.models.load_model(os.path.join(rdir, "model.keras"), compile=False)
    e = cfg["EVAL"]
    te, X, Yp, cls = test_arrays(out)
    grid = np.array(e["thr_grid"], np.float32)
    n = len(te)
    cnt = np.zeros((n, 4), np.int64)
    cnt_grid = np.zeros((len(grid), n, 4), np.int64)
    area = np.zeros(n, np.float64)
    etot = np.zeros(n, np.int64)
    eband = np.zeros(n, np.int64)
    pred_s = 0.0
    packed = np.zeros((n, SIZE * SIZE // 8), np.uint8)      # predicted masks of all test images
    for s in range(0, n, 256):
        sl = slice(s, min(s + 256, n))
        t0 = time.perf_counter()
        prob = predict_probs(model, X, te[sl])
        pred_s += time.perf_counter() - t0
        ref = unpack(Yp[sl])
        pred = (prob >= e["thr"]).astype(np.uint8)
        packed[sl] = np.packbits(pred.reshape(len(pred), -1), axis=1)
        cnt[sl] = counts(pred, ref)
        for gi, th in enumerate(grid):
            cnt_grid[gi, sl] = counts((prob >= th).astype(np.uint8), ref)
        area[sl] = pred.reshape(len(pred), -1).mean(1)
        etot[sl], eband[sl] = boundary_errors(pred, ref, e["boundary_px"])
    dice = per_image_dice(cnt)

    # images for the figures, chosen by fixed rules on the evaluated images (leaked images excluded):
    #   typical_<class>   median per-image Dice (cancer) or median false-positive area (benign)
    #   worst_<class>_<r> the n_fig_worst images with the lowest per-image Dice in each cancer class
    #   worst_<benign>    the image with the largest false-positive area in each benign class
    keep = np.ones(n, bool)
    if e.get("exclude_leaked", True):
        keep &= ~np.isin(te, leaked_test_ids(out))
    pick = {}
    for c in CANCER:
        ii = np.where((cls == c) & keep)[0]
        pick[f"typical_{c}"] = int(ii[np.argsort(dice[ii])[len(ii) // 2]])
        for r, j in enumerate(ii[np.argsort(dice[ii])[:e.get("n_fig_worst", 2)]]):
            pick[f"worst_{c}_{r + 1}"] = int(j)
    for c in BENIGN:
        ii = np.where((cls == c) & keep)[0]
        pick[f"typical_{c}"] = int(ii[np.argsort(cnt[ii, 1])[len(ii) // 2]])
        pick[f"worst_{c}"] = int(ii[np.argmax(cnt[ii, 1])])
    sel = np.array(sorted(set(pick.values())))
    probs = predict_probs(model, X, te[sel])
    np.savez_compressed(os.path.join(rdir, "eval.npz"), test_idx=te, cls=cls, counts=cnt,
                        counts_grid=cnt_grid, grid=grid, area=area, err_tot=etot, err_band=eband,
                        fig_rows=sel, fig_probs=probs.astype(np.float16),
                        fig_keys=np.array(list(pick.keys())), fig_vals=np.array(list(pick.values())))
    jdump(dict(predict_seconds_all_test=pred_s, n_test=int(n)), os.path.join(rdir, "eval_time.json"))
    np.save(os.path.join(rdir, "pred_masks_packed.npy"), packed)
    write_per_image_csv(out, os.path.join(rdir, "per_image.csv"), te, cls, cnt, area)
    print(f"[eval] {variant} s{seed}: cancer per-image Dice mean "
          f"{100 * dice[np.isin(cls, CANCER)].mean():.2f}", flush=True)


def stage_generator(cfg, out):
    """Apply the mask generator to all test images WITHOUT class labels (Table 7) and time it."""
    gdir = os.path.join(out, "generator")
    if os.path.exists(os.path.join(gdir, "generator.json")):
        print("[generator] exists, skipping")
        return
    os.makedirs(gdir, exist_ok=True)
    te, X, Yp, cls = test_arrays(out)
    cv2.setNumThreads(1)                       # one CPU core
    area = np.zeros(len(te))
    gcnt = np.zeros((len(te), 4), np.int64)
    times = []
    for k, i in enumerate(te):
        rgb = np.asarray(X[i])
        t0 = time.perf_counter()
        m, _ = generate_mask(rgb, cfg["MASK"], qc=True)
        times.append(time.perf_counter() - t0)
        area[k] = m.mean()
        gcnt[k] = counts(m[None], unpack(Yp[k])[None])[0]
    np.savez_compressed(os.path.join(gdir, "generator.npz"), area=area, cls=cls, counts=gcnt, test_idx=te)
    jdump(dict(ms_per_image_1core=1000 * float(np.median(times)),
               ms_per_image_1core_mean=1000 * float(np.mean(times)), n_images=int(len(te)),
               protocol="median over all test images, cached 256x256 RGB input (decoding and resizing "
                        "excluded), cv2.setNumThreads(1)"),
          os.path.join(gdir, "generator.json"))
    print("[generator] done", flush=True)


def stage_bench(cfg, out, variants=("unet", "att", "full", "full_nofocal", "full_norm"), seed=0):
    """Parameters, GFLOPs, file size, GPU/CPU latency, GPU throughput and peak memory (Tables 9, 10).

    Protocol (written to bench.json): random input already in memory as float32, so image decoding and
    resizing are excluded; each call copies the batch to the device and the output back to the host,
    so host-device transfer is included. Medians over the stated repetitions after the stated warm-up
    calls. CPU timing with the CPU thread count stated in bench.json.
    """
    from .model import conv_flops
    from .train import setup_tf
    b = cfg["BENCH"]
    n_threads = b.get("cpu_threads") or (os.cpu_count() or 1)
    tf, keras = setup_tf()
    try:
        tf.config.threading.set_intra_op_parallelism_threads(n_threads)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError:
        pass
    bdir = os.path.join(out, "bench")
    os.makedirs(bdir, exist_ok=True)
    gpus = tf.config.list_physical_devices("GPU")
    res = dict(protocol=dict(b, cpu_threads=n_threads, statistic="median",
                             input="float32 batch in host memory; decoding/resizing excluded; "
                                   "host-to-device and device-to-host copies included"))
    try:
        res["cpu_name"] = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo")
                               if l.startswith("model name"))
    except Exception:
        res["cpu_name"] = None
    res["cpu_count"] = os.cpu_count()
    if gpus:
        try:
            res["gpu_name"] = tf.config.experimental.get_device_details(gpus[0]).get("device_name")
        except Exception:
            res["gpu_name"] = "GPU"
    res["tf"] = tf.__version__

    def timed(fn, x, n, warm):
        for _ in range(warm):
            np.asarray(fn(x))
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            np.asarray(fn(x))
            ts.append(time.perf_counter() - t0)
        return float(np.median(ts))

    def bench_model(m, path):
        r = dict(params=int(m.count_params()), gflops=conv_flops(m) / 1e9, size_mb=os.path.getsize(path) / 1e6)
        x1 = np.random.rand(1, SIZE, SIZE, 3).astype(np.float32)
        x32 = np.random.rand(32, SIZE, SIZE, 3).astype(np.float32)
        if gpus:
            with tf.device("/GPU:0"):
                f = tf.function(lambda x: m(x, training=False))
                r["gpu_ms_b1"] = 1000 * timed(f, x1, b["gpu_reps_b1"], b["gpu_warmup"])
                try:
                    tf.config.experimental.reset_memory_stats("GPU:0")
                except Exception:
                    pass
                r["gpu_img_per_s_b32"] = 32 / timed(f, x32, b["gpu_reps_b32"], b["gpu_warmup_b32"])
                try:
                    r["gpu_peak_mb_b32"] = tf.config.experimental.get_memory_info("GPU:0")["peak"] / 1e6
                except Exception:
                    r["gpu_peak_mb_b32"] = None
        with tf.device("/CPU:0"):
            fc = tf.function(lambda x: m(x, training=False))
            r["cpu_ms_b1"] = 1000 * timed(fc, x1, b["cpu_reps"], b["cpu_warmup"])
        return r

    for v in variants:
        path = os.path.join(out, "runs", f"{v}_s{seed}", "model.keras")
        if not os.path.exists(path):
            continue
        m = keras.models.load_model(path, compile=False)
        res[v] = bench_model(m, path)
        res[v]["params_training"] = jload_safe(os.path.join(out, "runs", f"{v}_s{seed}", "run.json")).get("params_training")
        print("[bench]", v, res[v], flush=True)
    cpath = os.path.join(out, "baseline", "classifier.keras")
    if os.path.exists(cpath):
        m = keras.models.load_model(cpath, compile=False)
        res["classifier"] = bench_model(m, cpath)
        print("[bench] classifier", res["classifier"], flush=True)
    jdump(res, os.path.join(bdir, "bench.json"))


def jload_safe(path):
    import json
    try:
        return json.load(open(path))
    except Exception:
        return {}


def write_per_image_csv(out, path, te, cls, cnt, area):
    """One row per test image: file, class, source group, leak flag, pixel counts, Dice, predicted area."""
    import csv
    meta = read_meta(out)
    _, gid = read_split(out)
    leaked = set(leaked_test_ids(out).tolist())
    d = per_image_dice(cnt)
    with open(path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["idx", "file", "cls", "group", "leaked", "tp", "fp", "fn", "tn", "dice", "pred_area"])
        for k, i in enumerate(te):
            ref_empty = cnt[k, 0] + cnt[k, 2] == 0
            wr.writerow([int(i), meta[i]["file"], cls[k], int(gid[i]), int(i in leaked), *map(int, cnt[k]),
                         "" if ref_empty else f"{d[k]:.6f}", f"{area[k]:.6f}"])
