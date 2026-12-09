"""Two-stage baseline (reviewer request): a lightweight image classifier decides cancer vs benign,
and the deterministic mask generator is applied only to images classified as cancer.

Because the reference masks ARE the generator's output, this pipeline reproduces the reference exactly
on every correctly classified cancer image. Its errors are whole-image errors: a missed cancer image
gives an empty mask (all reference pixels false negative), and a benign image classified as cancer
receives the generator's mask (false positives). The comparison therefore shows what an end-to-end
network adds, or does not add, over a simpler pipeline when the goal is to reproduce the masks.
"""
import math
import os
import time

import numpy as np

from .config import CANCER
from .evaluate import test_arrays
from .utils import jdump, read_meta, read_split


def build_classifier(keras, bcfg, size):
    from keras import layers
    weights = "imagenet" if bcfg.get("imagenet", True) else None
    try:
        base = keras.applications.MobileNetV3Small(input_shape=(size, size, 3), include_top=False,
                                                   weights=weights, include_preprocessing=True)
    except Exception as ex:   # no internet: train from scratch
        print("[baseline] ImageNet weights unavailable, training from scratch:", repr(ex), flush=True)
        weights = None
        base = keras.applications.MobileNetV3Small(input_shape=(size, size, 3), include_top=False,
                                                   weights=None, include_preprocessing=True)
    inp = layers.Input((size, size, 3), name="image")          # uint8-range input, 0..255
    x = base(inp)
    x = layers.GlobalAveragePooling2D()(x)
    out = layers.Dense(1, activation="sigmoid", name="cancer")(x)
    return keras.Model(inp, out, name="classifier"), weights


def stage_baseline(cfg, out):
    from .config import SIZE
    from .train import setup_tf
    bdir = os.path.join(out, "baseline")
    if os.path.exists(os.path.join(bdir, "baseline.npz")):
        print("[baseline] exists, skipping")
        return
    os.makedirs(bdir, exist_ok=True)
    b = cfg["BASELINE"]
    tf, keras = setup_tf()
    keras.utils.set_random_seed(b["seed"])
    meta = read_meta(out)
    split, _ = read_split(out)
    lab = np.array([m["cls"] in CANCER for m in meta], np.float32)
    X = np.load(os.path.join(out, "cache", "X.npy"), mmap_mode="r")
    tr, va = np.where(split == "train")[0], np.where(split == "val")[0]

    base = getattr(keras.utils, "PyDataset", None) or keras.utils.Sequence

    class Data(base):
        def __init__(s, rows, shuffle):
            try:
                super().__init__(workers=4, use_multiprocessing=False)
            except TypeError:
                super().__init__()
            s.rows, s.shuffle = np.array(rows), shuffle
            s.rng = np.random.default_rng(b["seed"])
            s.order = np.arange(len(rows))
            if shuffle:
                s.rng.shuffle(s.order)

        def __len__(s):
            return int(math.ceil(len(s.rows) / b["batch"]))

        def __getitem__(s, i):
            r = s.rows[s.order[i * b["batch"]:(i + 1) * b["batch"]]]
            x = np.asarray(X[r]).astype(np.float32)
            if s.shuffle:                      # flips and 90-degree rotations
                k = s.rng.integers(0, 4)
                x = np.rot90(x, k, axes=(1, 2))
                if s.rng.random() < 0.5:
                    x = x[:, :, ::-1]
            return np.ascontiguousarray(x), lab[r][:, None]

        def on_epoch_end(s):
            if s.shuffle:
                s.rng.shuffle(s.order)

    model, weights = build_classifier(keras, b, SIZE)
    model.compile(optimizer=keras.optimizers.Adam(b["lr"]), loss="binary_crossentropy", metrics=["accuracy"])
    cb = keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=b["patience"],
                                       restore_best_weights=True)
    t0 = time.time()
    h = model.fit(Data(tr, True), validation_data=Data(va, False), epochs=b["epochs"], callbacks=[cb], verbose=2)
    train_s = time.time() - t0
    model.save(os.path.join(bdir, "classifier.keras"))

    te, Xc, Yp, cls = test_arrays(out)
    t0 = time.perf_counter()
    prob = model.predict(np.asarray(X[te]).astype(np.float32), batch_size=64, verbose=0)[:, 0]
    pred_s = time.perf_counter() - t0
    is_cancer_pred = prob >= 0.5
    g = np.load(os.path.join(out, "generator", "generator.npz"))
    assert np.array_equal(g["test_idx"], te)
    # two-stage counts: generator mask where classified cancer, empty mask otherwise
    ref_pos = g["counts"][:, 0] + g["counts"][:, 2]            # reference foreground pixels
    from .config import NPIX
    cnt = np.where(is_cancer_pred[:, None], g["counts"],
                   np.stack([np.zeros_like(ref_pos), np.zeros_like(ref_pos), ref_pos, NPIX - ref_pos], 1))
    area = np.where(is_cancer_pred, g["area"], 0.0)
    np.savez_compressed(os.path.join(bdir, "baseline.npz"), test_idx=te, cls=cls, counts=cnt, area=area,
                        prob=prob, generator_counts=g["counts"])
    hist = {k: [float(v) for v in vals] for k, vals in h.history.items()}
    jdump(dict(backbone=b["backbone"], weights=weights or "none", epochs_run=len(hist.get("loss", [])),
               train_seconds=train_s, predict_seconds_all_test=pred_s, params=int(model.count_params()),
               history=hist), os.path.join(bdir, "baseline.json"))
    acc = float(np.mean(is_cancer_pred == np.isin(cls, CANCER)))
    print(f"[baseline] classifier test accuracy {100 * acc:.2f}%", flush=True)
