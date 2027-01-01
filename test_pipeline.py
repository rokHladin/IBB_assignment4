"""Small tests of the evaluation rules. Run with python -m unittest."""
import unittest

import numpy as np

from detection import Face, Sample, calibrate, fit_calibration, iou
from recognition import TEMPLATE_112, align_gray, crop, gallery_trials, probe_ranks


class DetectionTests(unittest.TestCase):
    def test_overlap_and_miss(self):
        gt = np.array([0, 0, 6, 6])
        self.assertEqual(iou(None, gt), 0)
        self.assertEqual(iou(Face(gt), gt), 1)
        self.assertEqual(iou(Face(np.array([3, 0, 6, 6])), gt), 1 / 3)

    def test_calibration_keeps_landmarks_and_misses(self):
        face = Face(np.array([1., 2., 10., 20.]), np.ones((5, 2)))
        sample = Sample(1, 1, "train", np.array([2., 4., 8., 14.]))
        params = fit_calibration([sample, sample], [face, None])
        calibrated = calibrate(face, params)
        np.testing.assert_allclose(calibrated.box, sample.gt)
        self.assertIs(calibrated.points, face.points)
        self.assertIsNone(calibrate(None, params))

    def test_crop_rounds_outward_and_clips(self):
        image = np.arange(20).reshape(4, 5)
        box = np.array([-0.5, 1.9, 3.6, 6.1])
        np.testing.assert_array_equal(crop(image, box), image[1:, :4])


class AlignmentTests(unittest.TestCase):
    def test_rotate_scale_and_translate_back_to_grayscale_template(self):
        # A known 90-degree rotation, 2x enlargement and translation.
        target = TEMPLATE_112 * (128 / 112)
        points = np.column_stack((300 - 2 * target[:, 1], 2 * target[:, 0] + 20))
        gray = np.zeros((320, 320), np.uint8)
        for i, (x, y) in enumerate(target.round().astype(int), 1):
            gray[2 * x + 20, 300 - 2 * y] = 40 * i
        aligned = align_gray(gray, points)
        self.assertEqual(aligned.shape, (128, 128))
        for i, (x, y) in enumerate(target.round().astype(int), 1):
            self.assertEqual(aligned[y, x], 40 * i)

    def test_degenerate_landmarks_raise(self):
        with self.assertRaises(ValueError):
            align_gray(np.zeros((128, 128), np.uint8), np.ones((5, 2)))


class RankingTests(unittest.TestCase):
    def test_gallery_probes_disjoint_and_complete(self):
        labels = np.repeat([10, 7, 42, 99, 31], 4)
        for gallery, probes, columns in gallery_trials(labels, 43):
            np.testing.assert_array_equal(np.sort(np.r_[gallery, probes]), np.arange(len(labels)))
            np.testing.assert_array_equal(labels[gallery], np.unique(labels))
            np.testing.assert_array_equal(labels[gallery[columns]], labels[probes])

    def test_misses_stay_in_denominator_and_ties_take_worst_rank(self):
        scores = np.zeros((7, 7))
        scores[3:, :3] = [[.8, .8, .9], [.9, .1, .2], [.4, .5, .6], [.1, .3, .9]]
        found = np.array([True, True, False, True, False, True, True])
        ranks = probe_ranks(scores, found, np.arange(3), np.arange(3, 7), np.array([0, 0, 2, 1]))
        np.testing.assert_array_equal(ranks, [2, np.inf, np.inf, 1])
        self.assertEqual((ranks <= 1).mean(), .25)
        self.assertEqual((ranks <= 3).mean(), .50)
