import numpy as np
from scipy.ndimage import center_of_mass, label
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


class SegmentationMetrics:
    def __init__(self, detection=False):
        self.detection = detection
        self.tp = self.fp = self.fn = 0
        self.pixels = self.targets = self.matched = self.false_alarm_pixels = 0

    def update(self, pred, gt):
        pred, gt = pred.astype(bool), gt.astype(bool)
        self.tp += int((pred & gt).sum())
        self.fp += int((pred & ~gt).sum())
        self.fn += int((~pred & gt).sum())
        if not self.detection:
            return
        structure = np.ones((3, 3))
        p, npred = label(pred, structure)
        g, ngt = label(gt, structure)
        areas = np.bincount(p.ravel())[1:]
        matched = []
        if ngt and npred:
            distance = cdist(center_of_mass(gt, g, range(1, ngt + 1)),
                             center_of_mass(pred, p, range(1, npred + 1)))
            gt_ix, pred_ix = linear_sum_assignment(
                np.where(distance < 3, distance, 3 * (min(ngt, npred) + 1))
            )
            matched = pred_ix[distance[gt_ix, pred_ix] < 3]
        self.matched += len(matched)
        self.targets += ngt
        self.false_alarm_pixels += int(areas.sum() - sum(areas[i] for i in matched))
        self.pixels += pred.size

    def result(self):
        tp, fp, fn = self.tp, self.fp, self.fn
        result = dict(IoU=tp / max(tp + fp + fn, 1), DSC=2 * tp / max(2 * tp + fp + fn, 1))
        if self.detection:
            result.update(Pd=self.matched / self.targets if self.targets else None,
                          Fa=self.false_alarm_pixels / self.pixels if self.pixels else None)
        return result
