"""Small tests of the evaluation rules. Run with python -m unittest."""
import unittest

import numpy as np

from detection import Face, Sample, calibrate, fit_calibration, iou
from recognition import crop, gallery_trials, probe_ranks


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
