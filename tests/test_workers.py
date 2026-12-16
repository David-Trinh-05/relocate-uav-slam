from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import unittest

import cv2 as cv
import numpy as np

from orb_matcher import LIBRARY, make_matcher
from relocalizer import Keyframe, Pose, Relocalizer, features
from run_relocalization import run


class WorkerOptionsTest(unittest.TestCase):
    def test_invalid_combinations_fail_before_loading_data(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            run(None, None, None, None, matcher_mode="opencv", workers=0)
        with self.assertRaisesRegex(ValueError, "native"):
            run(None, None, None, None, matcher_mode="opencv", workers=2)


@unittest.skipUnless(LIBRARY.is_file(), "build the native matcher first")
class ParallelReplayTest(unittest.TestCase):
    def test_order_cache_and_tracking_match_the_serial_path(self):
        cv.setNumThreads(1)
        detector = cv.ORB_create(nfeatures=260)
        rng = np.random.default_rng(94)
        left = rng.integers(0, 256, (240, 320), dtype=np.uint8)
        right = np.roll(left, -6, axis=1)
        blank = np.zeros_like(left)
        pixels, descriptors = features(detector, left)
        intrinsics = np.array([[240., 0., 160.], [0., 240., 120.], [0., 0., 1.]])
        rays = np.column_stack((pixels, np.ones(len(pixels)))) @ np.linalg.inv(intrinsics).T
        points = rays * rng.uniform(3.8, 4.2, (len(pixels), 1))
        pose = Pose(np.zeros(3), np.eye(3))
        twins = [Keyframe(str(i), pose, descriptors, points, 0) for i in range(4)]
        other = Keyframe("other", pose, np.bitwise_not(descriptors), points, 1)
        mapping = SimpleNamespace(regions={"a": twins, "b": [other]}, appearance={},
                                  intrinsics=intrinsics, image_size=(320, 240), baseline=0.1)
        mapping.global_references = lambda region, histogram: mapping.regions[region]
        matcher = make_matcher("native")
        with ThreadPoolExecutor(max_workers=4) as pool:
            with self.assertRaisesRegex(ValueError, "separate"):
                Relocalizer(mapping, detector, matcher=matcher, pool=pool, right_detector=detector)
            for cache in (True, False):
                serial = Relocalizer(mapping, detector, matcher=matcher, cache_matches=cache)
                parallel = Relocalizer(mapping, detector, matcher=matcher, cache_matches=cache, pool=pool,
                                       right_detector=cv.ORB_create(nfeatures=260))
                for pair in [(blank, blank), (left, blank)] + [(left, right)] * 3:
                    expected = serial.update(*pair, np.eye(3))
                    actual = parallel.update(*pair, np.eye(3))
                    self.assertEqual(actual, expected)
                self.assertEqual(actual[0], "a")
                self.assertEqual(actual[1]["candidates"]["a"]["keyframe"], "0")
                calls = actual[1]["region_search"]["a"]["descriptor_match_calls"]
                self.assertEqual(calls, 1 if cache else 4)
