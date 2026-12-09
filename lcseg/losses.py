"""Combo loss (Equation 3): L = 0.3 BCE + 0.4 Dice + 0.3 focal (gamma = 2, alpha = 0.25).

Variants of the loss (Table 10):
  full_nofocal  0.3 BCE + 0.4 Dice      focal term removed, other weights unchanged (total weight 0.7)
  full_norm     0.3/0.7 BCE + 0.4/0.7 Dice = 0.4286 BCE + 0.5714 Dice
                same BCE:Dice ratio, rescaled so that the weights sum to 1 as in the Combo loss
Comparing full_nofocal with full_norm separates the effect of the focal term from the effect of
the overall loss scale.
"""


def loss_weights(tcfg, variant):
    """Return (w_bce, w_dice, w_focal) for a variant."""
    w = tcfg["loss_w"]
    if variant == "full_nofocal":
        return w["bce"], w["dice"], 0.0
    if variant == "full_norm":
        s = w["bce"] + w["dice"]
        return w["bce"] / s, w["dice"] / s, 0.0
    return w["bce"], w["dice"], w["focal"]


def make_losses(tcfg, variant):
    import tensorflow as tf
    w_bce, w_dice, w_focal = loss_weights(tcfg, variant)
    g, a = tcfg["focal_gamma"], tcfg["focal_alpha"]
    eps = 1e-7

    def _prep(y, p):
        return tf.cast(y, tf.float32), tf.clip_by_value(tf.cast(p, tf.float32), eps, 1.0 - eps)

    def bce(y, p):
        y, p = _prep(y, p)
        return tf.reduce_mean(-(y * tf.math.log(p) + (1.0 - y) * tf.math.log(1.0 - p)))

    def dice_loss(y, p):
        y, p = _prep(y, p)
        inter = tf.reduce_sum(y * p)
        return 1.0 - (2.0 * inter + 1.0) / (tf.reduce_sum(y) + tf.reduce_sum(p) + 1.0)

    def focal(y, p):
        y, p = _prep(y, p)
        pt = y * p + (1.0 - y) * (1.0 - p)
        at = y * a + (1.0 - y) * (1.0 - a)
        return tf.reduce_mean(-at * tf.pow(1.0 - pt, g) * tf.math.log(pt))

    def combo_loss(y, p):
        loss = w_bce * bce(y, p) + w_dice * dice_loss(y, p)
        if w_focal:
            loss = loss + w_focal * focal(y, p)
        return loss

    def dice_coef(y, p):
        """Soft Dice of a batch (the Keras metric plotted in Figure 4)."""
        y, p = tf.cast(y, tf.float32), tf.cast(p, tf.float32)
        inter = tf.reduce_sum(y * p)
        return (2.0 * inter + 1e-6) / (tf.reduce_sum(y) + tf.reduce_sum(p) + 1e-6)

    return combo_loss, dice_coef
