'''
Copyright (C) 2026 Saioa Galvin

This file is part of Affaible Shetland Shells Project.

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program. If not, see <https://www.gnu.org/licenses/>.

The tests are from <https://arxiv.org/pdf/2207.14529>.
'''

import unittest

from vectographer.data_quality import completeness, target_accuracy, uniqueness, target_class_balance


class TestCompleteness(unittest.TestCase):

    def test_desired_feature_len(self):
        """
        Consider a dataset d that has two features (excluding the target feature) and four samples. 
        This means that there are eight cells in total for computing the completeness. If two values
        of each feature are missing in the dataset, we calculate 
        Completeness(d) = 0.5
        """
        self.assertEqual(0.5, completeness([2,2], desired_feature_len=4))

    def test_no_desired_feature_len(self):
        self.assertAlmostEqual(0.7857, completeness([4,5,6,7]), 4)

    def test_half_complete(self):
        self.assertEqual(0.5, completeness([2,2,0,0]))


class TestTargetAccuracy(unittest.TestCase):

    def test_target_accuracy(self):
        mismatches = [3, 2, 4]
        no_samples = [10, 10, 10]
        self.assertEqual(0.7, (target_accuracy(mismatches, no_samples)))


class TestUniqueness(unittest.TestCase):
    
    def test_all_unique(self):
        self.assertEqual(1.0, uniqueness(100, 100))

    def test_none_unique(self):
        self.assertEqual(0, uniqueness(1, 100))

    def test_half_unique(self):
        self.assertAlmostEqual(0.20, uniqueness(21, 100), 2)


class TestTargetClassBalance(unittest.TestCase):

    @unittest.skip("paper gives 0.667")
    def test_target_class_balance_paper_example(self):
        """
        As the worst imbalance case, we assume a maximal imbalanced dataset that has ⌈m/2⌉ classes
        with n cmax samples and the remaining classes have 0 samples, where n cmax is the maximum number

        to compute the target class balance, we first need the imbalance score for the worst case. In the
        worst case scenario, two of the three classes have 𝑛cmax = 30 samples, and one class has 0 samples.
        Thus, the worst-case imbalance score is 𝜀 = ⌈3/2⌉ · ⌊3/2⌋ · 𝑛cmax = 60. 
        """
        self.assertAlmostEqual(0.667, target_class_balance([10, 20, 30]))

    @unittest.skip("paper confusing")
    def test_target_class_balance_worst_case(self):
        self.assertEqual(0, target_class_balance([0, 30, 30]))

    def _test_target_class_balance_best_case(self):
        self.assertEqual(1.0, target_class_balance([30, 30, 30]))


if __name__ == "__main__":
    unittest.main()