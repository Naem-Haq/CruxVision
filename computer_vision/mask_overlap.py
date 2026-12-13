"""Accumulate one-to-one instance mask overlap during YOLO validation."""

import numpy as np
from ultralytics.models.yolo.segment.val import SegmentationValidator
from ultralytics.utils.metrics import mask_iou


class MaskOverlapValidator(SegmentationValidator):
    """Score only predictions above an operating confidence of 0.25."""

    confidence_floor = 0.25
    overlap_floor = 0.50

    def init_metrics(self, model):
        super().init_metrics(model)
        self.overlaps = []
        self.reference_count = 0
        self.prediction_count = 0

    def _process_batch(self, preds, batch):
        selected = preds["conf"] >= self.confidence_floor
        truth = batch["masks"]
        masks = preds["masks"][selected]
        self.reference_count += len(truth)
        self.prediction_count += len(masks)
        if len(truth) and len(masks):
            height, width = truth.shape[1:]
            if masks.shape[1:] != (height, width):
                row_step = masks.shape[1] // height
                col_step = masks.shape[2] // width
                masks = masks[:, row_step // 2 :: row_step, col_step // 2 :: col_step]
                masks = masks[:, :height, :width]
            ious = mask_iou(truth.flatten(1), masks.flatten(1)).cpu().numpy()
            rows, cols = np.where(ious >= self.overlap_floor)
            order = np.argsort(-ious[rows, cols], kind="stable")
            used_truth, used_predictions = set(), set()
            for index in order:
                row, col = rows[index], cols[index]
                if row not in used_truth and col not in used_predictions:
                    self.overlaps.append(float(ious[row, col]))
                    used_truth.add(row)
                    used_predictions.add(col)
        return super()._process_batch(preds, batch)

    def overlap_summary(self):
        matches = len(self.overlaps)
        total = sum(self.overlaps)
        return {
            "confidence_floor": self.confidence_floor,
            "match_iou_floor": self.overlap_floor,
            "reference_masks": self.reference_count,
            "candidate_masks": self.prediction_count,
            "matched_masks": matches,
            "matched_mean_iou": total / matches if matches else None,
            "reference_mean_iou_including_misses": total / max(1, self.reference_count),
        }
