"""Unit tests cho src/stats_v2.py: phân phối, hoán vị dấu theo cụm, CR1, tỷ lệ, seed, bootstrap."""

from __future__ import annotations

import itertools
import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import stats_v2  # noqa: E402


# 1. Phân phối


class TestDistributions(unittest.TestCase):
    def test_betainc_closed_forms(self):
        for x in (0.05, 0.3, 0.5, 0.77, 0.99):
            self.assertAlmostEqual(stats_v2.betainc(1, 1, x), x, places=14)
            self.assertAlmostEqual(
                stats_v2.betainc(2, 3, x), 6 * x**2 - 8 * x**3 + 3 * x**4, places=13
            )
            self.assertAlmostEqual(stats_v2.betainc(1, 7, x), 1 - (1 - x) ** 7, places=13)
        self.assertAlmostEqual(stats_v2.betainc(4.5, 4.5, 0.5), 0.5, places=14)
        self.assertEqual(stats_v2.betainc(2, 3, 0.0), 0.0)
        self.assertEqual(stats_v2.betainc(2, 3, 1.0), 1.0)
        with self.assertRaises(ValueError):
            stats_v2.betainc(0, 1, 0.5)

    def test_beta_ppf_closed_forms(self):
        for q in (1e-6, 0.025, 0.5, 0.95, 0.999):
            self.assertAlmostEqual(
                stats_v2.beta_ppf(q, 1, 444), 1 - (1 - q) ** (1 / 444), places=13
            )
            self.assertAlmostEqual(stats_v2.beta_ppf(q, 3, 1), q ** (1 / 3), places=13)
            self.assertAlmostEqual(
                stats_v2.beta_ppf(q, 0.5, 0.5), math.sin(math.pi * q / 2) ** 2, places=12
            )
        self.assertEqual(stats_v2.beta_ppf(0.0, 2, 3), 0.0)
        self.assertEqual(stats_v2.beta_ppf(1.0, 2, 3), 1.0)

    def test_t_cdf_closed_forms(self):
        for t in (-30.0, -2.0, -0.3, 0.0, 0.7, 4.0):
            self.assertAlmostEqual(stats_v2.t_cdf(t, 1), 0.5 + math.atan(t) / math.pi, places=13)
            self.assertAlmostEqual(
                stats_v2.t_cdf(t, 2), 0.5 + t / (2 * math.sqrt(2 + t * t)), places=13
            )

    def test_t_ppf_known_values(self):
        self.assertAlmostEqual(stats_v2.t_ppf(0.975, 9), 2.262157, places=6)
        self.assertAlmostEqual(stats_v2.t_ppf(0.975, 4), 2.776445, places=6)
        self.assertAlmostEqual(stats_v2.t_ppf(0.95, 9), 1.833113, places=6)
        self.assertAlmostEqual(stats_v2.t_ppf(0.80, 9), 0.883404, places=6)
        self.assertAlmostEqual(stats_v2.t_ppf(0.995, 30), 2.749996, places=6)
        self.assertAlmostEqual(stats_v2.t_ppf(0.9995, 9), 4.780913, places=6)
        self.assertAlmostEqual(stats_v2.t_ppf(0.975, 1), math.tan(0.475 * math.pi), places=9)
        self.assertAlmostEqual(stats_v2.t_ppf(0.975, 2), 0.95 / math.sqrt(2 * 0.975 * 0.025), 11)

    def test_t_ppf_symmetry_and_limits(self):
        self.assertEqual(stats_v2.t_ppf(0.5, 7), 0.0)
        self.assertAlmostEqual(stats_v2.t_ppf(0.025, 9), -stats_v2.t_ppf(0.975, 9), places=12)
        self.assertAlmostEqual(stats_v2.t_ppf(0.975, math.inf), 1.959964, places=6)
        self.assertAlmostEqual(stats_v2.t_ppf(0.975, 1e7), 1.959964, places=5)
        for q in (0.01, 0.3, 0.9, 0.999):
            self.assertAlmostEqual(stats_v2.t_cdf(stats_v2.t_ppf(q, 5.5), 5.5), q, places=12)
        with self.assertRaises(ValueError):
            stats_v2.t_ppf(1.0, 9)
        with self.assertRaises(ValueError):
            stats_v2.t_ppf(0.5, 0)

    def test_normal_ppf(self):
        self.assertAlmostEqual(stats_v2.normal_ppf(0.975), 1.959964, places=6)
        self.assertAlmostEqual(stats_v2.normal_ppf(0.80), 0.841621, places=6)
        with self.assertRaises(ValueError):
            stats_v2.normal_ppf(0.0)


# 2. Gộp theo cụm


class TestClusterTotals(unittest.TestCase):
    def test_cluster_totals_sorted_ids(self):
        totals = stats_v2.cluster_totals([1, 2, 3], ["b", "a", "b"])
        np.testing.assert_allclose(totals, [2, 4])

    def test_paired_cluster_totals(self):
        delta, lengths = stats_v2.paired_cluster_totals(
            [3, 1, 4, 0], [1, 1, 5, 2], [10, 20, 30, 40], ["d2", "d1", "d2", "d1"]
        )
        np.testing.assert_allclose(delta, [-2, 1])
        np.testing.assert_allclose(lengths, [60, 40])

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            stats_v2.paired_cluster_totals([1, 2], [1, 2], [3, 4], ["a"])
        with self.assertRaises(ValueError):
            stats_v2.cluster_totals([], [])


# 3. Hoán vị dấu theo cụm


class TestSignFlip(unittest.TestCase):
    def test_all_clusters_favour_one_system(self):
        delta = -np.arange(1, 11, dtype=float)
        result = stats_v2.sign_flip_test(delta, np.full(10, 100.0))
        self.assertTrue(result.exact)
        self.assertEqual(result.n_clusters, 10)
        self.assertEqual(result.n_draws, 1024)
        self.assertEqual(result.p_two_sided, 2 / 1024)
        self.assertEqual(result.p_less, 1 / 1024)
        self.assertEqual(result.p_greater, 1.0)
        self.assertEqual(result.min_p, 2 / 1024)
        self.assertAlmostEqual(result.statistic, -55 / 1000)

    def test_equal_magnitudes_still_minimal(self):
        result = stats_v2.sign_flip_test(np.full(10, -1.0), np.full(10, 50.0))
        self.assertEqual(result.p_two_sided, 2 / 1024)

    def test_symmetric_data_gives_p_one(self):
        result = stats_v2.sign_flip_test([1, -1, 2, -2, 3, -3, 1, -1, 5, -5], np.full(10, 10.0))
        self.assertEqual(result.statistic, 0.0)
        self.assertEqual(result.p_two_sided, 1.0)

    def test_matches_brute_force_enumeration(self):
        rng = np.random.default_rng(7)
        delta = rng.normal(-1.0, 3.0, size=8)
        lengths = rng.integers(50, 150, size=8).astype(float)
        observed = delta.sum()
        null = [np.dot(signs, delta) for signs in itertools.product((1, -1), repeat=8)]
        expected_two = np.mean([abs(v) >= abs(observed) - 1e-12 for v in null])
        expected_less = np.mean([v <= observed + 1e-12 for v in null])
        result = stats_v2.sign_flip_test(delta, lengths)
        self.assertAlmostEqual(result.p_two_sided, expected_two)
        self.assertAlmostEqual(result.p_less, expected_less)
        self.assertAlmostEqual(result.statistic, observed / lengths.sum())

    def test_monte_carlo_fallback_is_close_and_reproducible(self):
        rng = np.random.default_rng(3)
        delta = rng.normal(-0.8, 2.0, size=12)
        lengths = np.full(12, 100.0)
        exact = stats_v2.sign_flip_test(delta, lengths)
        mc = stats_v2.sign_flip_test(delta, lengths, max_exact_clusters=5, draws=50_000, seed=1)
        again = stats_v2.sign_flip_test(delta, lengths, max_exact_clusters=5, draws=50_000, seed=1)
        self.assertFalse(mc.exact)
        self.assertEqual(mc.n_draws, 50_000)
        self.assertEqual(mc, again)
        self.assertLess(abs(mc.p_two_sided - exact.p_two_sided), 0.01)

    def test_rejects_non_finite_or_negative_input(self):
        lengths = np.full(3, 10.0)
        with self.assertRaises(ValueError):
            stats_v2.sign_flip_test([math.nan, -1.0, -2.0], lengths)
        with self.assertRaises(ValueError):
            stats_v2.sign_flip_test([1.0, -1.0, -2.0], [10.0, math.inf, 10.0])
        with self.assertRaises(ValueError):
            stats_v2.sign_flip_test([1.0, -1.0, -2.0], [10.0, -30.0, 30.0])
        with self.assertRaises(ValueError):
            stats_v2.cr1_ratio_se([1.0, math.nan], [10.0, 10.0])
        with self.assertRaises(ValueError):
            stats_v2.non_inferiority_test([0.0, math.nan], [10.0, 10.0], 0.001)

    def test_monte_carlo_minimum_p(self):
        result = stats_v2.sign_flip_test(np.full(24, -1.0), np.full(24, 10.0), draws=999)
        self.assertFalse(result.exact)
        self.assertEqual(result.p_two_sided, 1 / 1000)
        self.assertEqual(result.min_p, 1 / 1000)


# 4. CR1 và khoảng tin cậy


class TestCR1(unittest.TestCase):
    def test_hand_example(self):
        # ΔCER = -6/40 = -0.15; r = [-0.5, -1, 1.5]; Σr² = 3.5; SE = √(3/2 · 3.5) / 40.
        estimate, se = stats_v2.cr1_ratio_se([-2, -4, 0], [10, 20, 10])
        self.assertAlmostEqual(estimate, -0.15)
        self.assertAlmostEqual(se, math.sqrt(5.25) / 40)

    def test_zero_estimate_example(self):
        estimate, se = stats_v2.cr1_ratio_se([1, -3, 2], [10, 10, 20])
        self.assertEqual(estimate, 0.0)
        self.assertAlmostEqual(se, math.sqrt(21) / 40)

    def test_interval_uses_t_with_g_minus_one(self):
        interval = stats_v2.cr1_interval([-2, -4, 0], [10, 20, 10])
        half = 4.302653 * math.sqrt(5.25) / 40
        self.assertEqual(interval.df, 2)
        self.assertAlmostEqual(interval.low, -0.15 - half, places=6)
        self.assertAlmostEqual(interval.high, -0.15 + half, places=6)

    def test_needs_two_clusters(self):
        with self.assertRaises(ValueError):
            stats_v2.cr1_ratio_se([1.0], [10.0])


# 5. Không kém hơn và vượt trội


class TestMarginTests(unittest.TestCase):
    LENGTHS = np.full(10, 1000.0)

    def test_non_inferiority_rejected_when_clearly_below_margin(self):
        delta = np.array([0.2, -0.1, 0.0, 0.1, -0.2, 0.1, 0.0, -0.1, 0.2, 0.0])
        result = stats_v2.non_inferiority_test(delta, self.LENGTHS, 0.001)
        self.assertAlmostEqual(result.estimate, 0.2 / 10_000)
        self.assertLess(result.bound, 0.001)
        self.assertTrue(result.reject_cr1)
        self.assertTrue(result.reject_sign_flip)
        self.assertEqual(result.p_value, 1 / 1024)

    def test_non_inferiority_not_rejected_near_margin(self):
        delta = np.array([3.0, -1.0, 2.0, 0.5, 1.5, -0.5, 2.5, 0.0, 1.0, 1.0])
        result = stats_v2.non_inferiority_test(delta, self.LENGTHS, 0.001)
        self.assertGreater(result.bound, 0.001)
        self.assertFalse(result.reject_cr1)
        self.assertFalse(result.reject_sign_flip)

    def test_non_inferiority_bound_is_one_sided(self):
        delta = np.array([0.2, -0.1, 0.0, 0.1, -0.2, 0.1, 0.0, -0.1, 0.2, 0.0])
        result = stats_v2.non_inferiority_test(delta, self.LENGTHS, 0.001, alpha=0.05)
        self.assertAlmostEqual(result.bound, result.estimate + 1.833113 * result.se, places=9)

    def test_superiority(self):
        better = stats_v2.superiority_test(-np.arange(1, 11, dtype=float), self.LENGTHS)
        self.assertTrue(better.reject_cr1)
        self.assertTrue(better.reject_sign_flip)
        self.assertEqual(better.p_value, 2 / 1024)
        worse = stats_v2.superiority_test(np.arange(1, 11, dtype=float), self.LENGTHS)
        self.assertEqual(worse.p_value, 2 / 1024)
        self.assertFalse(worse.reject_cr1)
        self.assertFalse(worse.reject_sign_flip)
        noisy = stats_v2.superiority_test([-3, 2, -1, 1, -2, 0, 1, -1, 2, -1], self.LENGTHS)
        self.assertLess(noisy.estimate, 0)
        self.assertGreater(noisy.p_value, 0.05)
        self.assertGreater(noisy.bound, 0)
        self.assertFalse(noisy.reject_cr1)
        self.assertFalse(noisy.reject_sign_flip)


# 6. Nhiều so sánh


class TestMultipleComparisons(unittest.TestCase):
    def test_holm_hand_example(self):
        # Thứ tự tăng: 0.005·4 = 0.02, 0.01·3 = 0.03, 0.03·2 = 0.06, max(0.04·1, 0.06) = 0.06.
        adjusted = stats_v2.holm_adjust([0.01, 0.04, 0.03, 0.005])
        for got, want in zip(adjusted, [0.03, 0.06, 0.06, 0.02]):
            self.assertAlmostEqual(got, want)

    def test_holm_single_small_p_uses_full_family(self):
        adjusted = stats_v2.holm_adjust([0.0176] + [0.5] * 13)
        self.assertAlmostEqual(adjusted[0], 14 * 0.0176)

    def test_holm_v1_family(self):
        # Hiệu chỉnh Holm: 18/1024 ở hạng 10 nhân 5; 2/1024 ở hạng đầu nhân 14.
        p = [k / 1024 for k in (2, 2, 176, 2, 2, 4, 352, 2, 2, 2, 798, 2, 18, 32)]
        adjusted = stats_v2.holm_adjust(p)
        self.assertAlmostEqual(adjusted[12], 90 / 1024)
        self.assertAlmostEqual(adjusted[0], 28 / 1024)
        self.assertAlmostEqual(adjusted[5], 28 / 1024)
        self.assertAlmostEqual(adjusted[13], 128 / 1024)
        self.assertAlmostEqual(adjusted[10], 798 / 1024)

    def test_holm_caps_at_one_and_keeps_ties(self):
        self.assertEqual(stats_v2.holm_adjust([0.4, 0.4, 0.9]), [1.0, 1.0, 1.0])
        self.assertEqual(stats_v2.holm_adjust([]), [])

    def test_bonferroni(self):
        self.assertEqual(stats_v2.bonferroni_adjust([0.01, 0.3]), [0.02, 0.6])

    def test_invalid_p_values(self):
        with self.assertRaises(ValueError):
            stats_v2.holm_adjust([0.1, 1.2])
        with self.assertRaises(ValueError):
            stats_v2.bonferroni_adjust([math.nan])


# 7. Tỷ lệ


class TestProportions(unittest.TestCase):
    def test_wilson_known_values(self):
        low, high = stats_v2.wilson_interval(30, 1000)
        self.assertAlmostEqual(low, 0.021094, places=6)
        self.assertAlmostEqual(high, 0.042503, places=6)
        low, high = stats_v2.wilson_interval(0, 10)
        self.assertEqual(low, 0.0)
        self.assertAlmostEqual(high, 0.277533, places=6)
        self.assertEqual(stats_v2.wilson_interval(10, 10)[1], 1.0)

    def test_clopper_pearson_known_values(self):
        for (k, n), (want_low, want_high) in {
            (5, 10): (0.187086, 0.812914),
            (1, 10): (0.002529, 0.445016),
            (0, 10): (0.0, 0.308497),
            (10, 10): (0.691503, 1.0),
        }.items():
            low, high = stats_v2.clopper_pearson_interval(k, n)
            self.assertAlmostEqual(low, want_low, places=6)
            self.assertAlmostEqual(high, want_high, places=6)

    def test_zero_of_444(self):
        upper = stats_v2.clopper_pearson_upper(0, 444)
        self.assertAlmostEqual(upper, 1 - 0.05 ** (1 / 444), places=12)
        self.assertAlmostEqual(upper, 0.0067, places=4)
        self.assertEqual(stats_v2.rule_of_three(444), 3 / 444)
        self.assertLess(upper, stats_v2.rule_of_three(444))

    def test_empty_and_invalid_counts(self):
        self.assertTrue(all(math.isnan(v) for v in stats_v2.wilson_interval(0, 0)))
        self.assertTrue(math.isnan(stats_v2.clopper_pearson_upper(0, 0)))
        with self.assertRaises(ValueError):
            stats_v2.clopper_pearson_interval(5, 3)
        with self.assertRaises(ValueError):
            stats_v2.rule_of_three(0)

    def test_binomial_p_less(self):
        want = sum(math.comb(20, k) * 0.1**k * 0.9 ** (20 - k) for k in range(4))
        self.assertAlmostEqual(stats_v2.binomial_p_less(3, 20, 0.1), want, places=12)
        self.assertEqual(stats_v2.binomial_p_less(20, 20, 0.1), 1.0)
        self.assertAlmostEqual(stats_v2.binomial_p_less(0, 30, 0.1), 0.9**30, places=14)

    def test_binomial_matches_clopper_pearson_duality(self):
        # 100 câu đúng, 4 câu nhận gợi ý: p ≤ 0.05 đúng khi cận trên CP 95% < 10%.
        for k in range(0, 12):
            rejected = stats_v2.binomial_p_less(k, 100, 0.10) <= 0.05
            self.assertEqual(rejected, stats_v2.clopper_pearson_upper(k, 100) < 0.10)


# 8. Nhiều seed


class TestSeeds(unittest.TestCase):
    def test_seed_mean_errors(self):
        np.testing.assert_allclose(stats_v2.seed_mean_errors([[1, 2, 3], [3, 2, 1]]), [2, 2, 2])
        np.testing.assert_allclose(stats_v2.seed_mean_errors([4, 5]), [4, 5])

    def test_consistent_seeds(self):
        result = stats_v2.seed_consistency(
            [[1, 2, 0], [0, 2, 1], [1, 1, 1]], [2, 2, 2], [10, 10, 20]
        )
        np.testing.assert_allclose(result.per_seed, [-3 / 40, -3 / 40, -3 / 40])
        self.assertAlmostEqual(result.mean, -3 / 40)
        self.assertAlmostEqual(result.sd, 0.0)
        self.assertTrue(result.consistent)

    def test_one_seed_on_the_other_side(self):
        result = stats_v2.seed_consistency([[0, 0], [1, 1], [3, 3]], [2, 2], [10, 10])
        self.assertEqual(result.per_seed, (-0.2, -0.1, 0.1))
        self.assertLess(result.mean, 0)
        self.assertFalse(result.consistent)

    def test_paired_comparator_and_zero_seed(self):
        result = stats_v2.seed_consistency([[1, 1], [2, 2]], [[2, 2], [2, 2]], [5, 5])
        self.assertEqual(result.per_seed, (-0.2, 0.0))
        self.assertFalse(result.consistent)
        with self.assertRaises(ValueError):
            stats_v2.seed_consistency([[1, 1], [2, 2]], [[2, 2]] * 3, [5, 5])


# 9. Bootstrap và hoán vị


class TestBootstrap(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        self.n = 120
        self.errors_a = rng.poisson(1.0, size=self.n).astype(float)
        self.errors_b = rng.poisson(2.0, size=self.n).astype(float)
        self.lengths = rng.integers(20, 60, size=self.n).astype(float)
        self.clusters = [f"doc{i % 6}" for i in range(self.n)]

    def delta_cer(self, idx: np.ndarray) -> float:
        return float((self.errors_a[idx] - self.errors_b[idx]).sum() / self.lengths[idx].sum())

    def test_paired_bootstrap_reproducible(self):
        first = stats_v2.paired_bootstrap(self.delta_cer, self.n, draws=500, seed=4)
        second = stats_v2.paired_bootstrap(self.delta_cer, self.n, draws=500, seed=4)
        self.assertEqual(first, second)
        self.assertAlmostEqual(first.estimate, self.delta_cer(np.arange(self.n)))
        self.assertLess(first.low, first.estimate)
        self.assertGreater(first.high, first.estimate)
        self.assertEqual(first.draws, 500)

    def test_cluster_bootstrap_draws_whole_clusters(self):
        seen: list[np.ndarray] = []

        def metric(idx: np.ndarray) -> float:
            seen.append(idx)
            return self.delta_cer(idx)

        result = stats_v2.cluster_bootstrap(metric, self.clusters, draws=50, seed=2)
        self.assertAlmostEqual(result.estimate, self.delta_cer(np.arange(self.n)))
        for idx in seen[:-1]:
            self.assertEqual(len(idx), self.n)
            labels = [self.clusters[i] for i in idx]
            for label in set(labels):
                self.assertEqual(labels.count(label) % 20, 0)

    def test_constant_metric_gives_degenerate_interval(self):
        result = stats_v2.paired_bootstrap(lambda idx: 0.25, 10, draws=20)
        self.assertEqual((result.low, result.high), (0.25, 0.25))

    def test_two_level_identical_systems(self):
        errors = np.vstack([self.errors_a, self.errors_a + 1, self.errors_a * 2])
        result = stats_v2.two_level_bootstrap(errors, errors, self.lengths, draws=100)
        self.assertEqual((result.estimate, result.low, result.high), (0.0, 0.0, 0.0))

    def test_two_level_estimate_and_options(self):
        a = np.vstack([self.errors_a, self.errors_a + 0.5])
        b = np.vstack([self.errors_b, self.errors_b - 0.5, self.errors_b])
        want = (a.mean(axis=0) - b.mean(axis=0)).sum() / self.lengths.sum()
        result = stats_v2.two_level_bootstrap(
            a, b, self.lengths, clusters=self.clusters, paired_seeds=False, draws=300, seed=5
        )
        self.assertAlmostEqual(result.estimate, want)
        self.assertLess(result.low, result.high)
        with self.assertRaises(ValueError):
            stats_v2.two_level_bootstrap(a, b, self.lengths)
        source = stats_v2.two_level_bootstrap(a, self.errors_b, self.lengths, draws=50)
        self.assertLess(source.estimate, 0)

    def test_two_level_zero_total_length_raises(self):
        with self.assertRaises(ValueError):
            stats_v2.two_level_bootstrap([0.0, 0.0], [1.0, 1.0], [0.0, 0.0], draws=5)


class TestRandomization(unittest.TestCase):
    @staticmethod
    def f05(total: np.ndarray) -> float:
        tp, fp, fn = total
        precision = tp / (tp + fp) if tp + fp else 1.0
        recall = tp / (tp + fn) if tp + fn else 1.0
        if precision + recall == 0:
            return 0.0
        return 1.25 * precision * recall / (0.25 * precision + recall)

    def test_identical_systems_give_p_one(self):
        stats = np.array([[1, 0, 1], [2, 1, 0], [0, 0, 3]], dtype=float)
        result = stats_v2.paired_randomization_test(stats, stats, self.f05, draws=200)
        self.assertEqual(result.statistic, 0.0)
        self.assertEqual(result.p_value, 1.0)

    def test_clear_difference_is_significant(self):
        good = np.tile([3.0, 0.0, 0.0], (40, 1))
        bad = np.tile([0.0, 3.0, 3.0], (40, 1))
        result = stats_v2.paired_randomization_test(good, bad, self.f05, draws=999, seed=1)
        self.assertEqual(result.statistic, 1.0)
        self.assertEqual(result.p_value, 1 / 1000)

    def test_line_level_sign_flip_equivalent(self):
        a = np.array([1.0, 0.0, 2.0, 1.0])
        b = np.array([2.0, 1.0, 2.0, 3.0])
        result = stats_v2.paired_randomization_test(
            a, b, lambda s: float(s[0]), draws=4000, alternative="two-sided"
        )
        # Dấu của 3 hiệu khác 0 (-1, -1, -2): chỉ 2/8 tổ hợp đạt |tổng| ≥ 4.
        self.assertAlmostEqual(result.p_value, 0.25, delta=0.03)

    def test_registered_default_is_one_sided_1e5(self):
        # Kiểm định một phía (A cao hơn B), 10^5 lần rút theo giao thức.
        a = np.array([1.0, 0.0, 2.0, 1.0])
        b = np.array([2.0, 1.0, 2.0, 3.0])
        default = stats_v2.paired_randomization_test(b, a, lambda s: float(s[0]))
        self.assertEqual(default.draws, 100_000)
        # Hiệu quan sát +4: chỉ 1/8 tổ hợp đạt hiệu ≥ 4.
        self.assertAlmostEqual(default.p_value, 0.125, delta=0.01)
        worse = stats_v2.paired_randomization_test(a, b, lambda s: float(s[0]), draws=4000)
        self.assertAlmostEqual(worse.p_value, 1.0, delta=0.01)
        with self.assertRaises(ValueError):
            stats_v2.paired_randomization_test(a, b, lambda s: float(s[0]), alternative="x")


# 10. MDE và hệ số thiết kế


class TestPowerHelpers(unittest.TestCase):
    def test_minimum_detectable_effect(self):
        self.assertAlmostEqual(
            stats_v2.minimum_detectable_effect(1.0, 9), 2.262157 + 0.883404, places=5
        )
        self.assertAlmostEqual(stats_v2.minimum_detectable_effect(0.5), 0.5 * 2.801585, places=5)

    def test_design_effect(self):
        self.assertEqual(stats_v2.design_effect(2.0, 1.0), 4.0)
        self.assertTrue(math.isnan(stats_v2.design_effect(1.0, 0.0)))

    def test_line_level_cr1_is_iid_se(self):
        delta = np.array([1.0, -2.0, 0.0, 3.0])
        lengths = np.array([10.0, 10.0, 10.0, 10.0])
        _, se = stats_v2.cr1_ratio_se(delta, lengths)
        residuals = delta - delta.sum() / lengths.sum() * lengths
        self.assertAlmostEqual(se, math.sqrt(4 / 3 * (residuals**2).sum()) / 40)


# 11. Ước lượng không trọng số theo cụm (giao thức v2 mục 7)


class TestUnweightedClusterEffect(unittest.TestCase):
    def test_cluster_rates(self):
        keys, rates, den = stats_v2.cluster_rates(
            [1, 2, 3, 0], [10, 10, 20, 0], ["b", "a", "b", "c"]
        )
        self.assertEqual(keys, ("a", "b", "c"))
        np.testing.assert_allclose(rates[:2], [0.2, 4 / 30])
        self.assertTrue(math.isnan(rates[2]))
        np.testing.assert_allclose(den, [10, 30, 0])

    def test_differences_are_per_cluster_rates_and_drop_empty(self):
        result = stats_v2.cluster_rate_differences(
            [3, 1, 4, 0], [1, 1, 1, 0], [10, 10, 10, 0], ["x", "x", "y", "z"]
        )
        self.assertEqual(result.keys, ("x", "y"))
        np.testing.assert_allclose(result.differences, [2 / 20, 3 / 10])
        np.testing.assert_allclose(result.denominators, [20, 10])

    def test_unweighted_differs_from_pooled_ratio(self):
        # Tài liệu lớn kéo ΔCER gộp; ước lượng quyết định cho mỗi tài liệu trọng số 1.
        diffs = stats_v2.cluster_rate_differences([0, 90], [10, 100], [100, 1000], ["s", "l"])
        self.assertAlmostEqual(stats_v2.unweighted_effect(diffs.differences), (-0.1 - 0.01) / 2)
        self.assertAlmostEqual((90 - 110) / 1100, -20 / 1100)

    def test_pooled_parts_sum_languages_before_dividing(self):
        vi = ([2, 0], [0, 0], [4, 1], ["FPT", "VCB"])
        en = ([0, 1], [2, 1], [4, 1], ["FPT", "VCB"])
        result = stats_v2.pooled_cluster_rate_differences([vi, en])
        self.assertEqual(result.keys, ("FPT", "VCB"))
        np.testing.assert_allclose(result.differences, [0.0, 0.0])
        np.testing.assert_allclose(result.denominators, [8, 2])
        only_en = stats_v2.pooled_cluster_rate_differences([([1], [0], [2], ["VCI"]), vi])
        self.assertEqual(only_en.keys, ("FPT", "VCB", "VCI"))
        with self.assertRaises(ValueError):
            stats_v2.pooled_cluster_rate_differences([])

    def test_sign_flip_statistic_is_mean(self):
        d = np.array([-0.3, -0.1, -0.2, 0.05, -0.4])
        result = stats_v2.unweighted_sign_flip_test(d)
        self.assertAlmostEqual(result.statistic, d.mean())
        expected = sum(
            float(np.dot(signs, d)) <= d.sum() + 1e-12
            for signs in itertools.product((-1, 1), repeat=d.size)
        ) / 2**d.size
        self.assertAlmostEqual(result.p_less, expected)

    def test_min_p_matches_plan_table(self):
        result = stats_v2.unweighted_sign_flip_test(-np.ones(18))
        self.assertAlmostEqual(result.p_less, 2.0**-18)
        self.assertAlmostEqual(result.p_less, 3.8e-6, delta=0.05e-6)
        self.assertAlmostEqual(result.p_two_sided, 7.6e-6, delta=0.05e-6)
        en = stats_v2.unweighted_sign_flip_test(-np.ones(15))
        self.assertAlmostEqual(en.p_less, 3.1e-5, delta=0.05e-5)

    def test_company_clusters_are_enumerated_exactly(self):
        for g in (22, 23):
            result = stats_v2.unweighted_sign_flip_test(np.ones(g), max_exact_clusters=23)
            self.assertTrue(result.exact)
            self.assertEqual(result.p_greater, 2.0**-g)
        h9 = stats_v2.unweighted_sign_flip_test(np.ones(23))
        self.assertTrue(h9.exact)
        self.assertAlmostEqual(h9.p_greater, 1.2e-7, delta=0.05e-7)
        c1 = stats_v2.unweighted_non_inferiority_test(np.full(23, -0.01), 0.001)
        self.assertEqual(c1.p_value, 2.0**-23)
        sampled = stats_v2.unweighted_sign_flip_test(np.ones(23), max_exact_clusters=20, draws=99)
        self.assertFalse(sampled.exact)

    def test_non_inferiority_shifts_by_margin(self):
        d = np.array([0.0005, 0.0002, -0.0001, 0.0003, 0.0004, 0.0001, 0.0, 0.0002])
        margin = 0.0013
        result = stats_v2.unweighted_non_inferiority_test(d, margin)
        flip = stats_v2.unweighted_sign_flip_test(d - margin)
        self.assertEqual(result.p_value, flip.p_less)
        self.assertAlmostEqual(result.p_value, 2.0**-8)
        self.assertTrue(result.reject)
        worse = stats_v2.unweighted_non_inferiority_test(d + margin, margin)
        self.assertFalse(worse.reject)

    def test_non_inferiority_margin(self):
        self.assertAlmostEqual(stats_v2.non_inferiority_margin([0.01, 0.02, 0.03]), 0.002)

    def test_opposite_cluster_tolerance_matches_plan(self):
        threshold = stats_v2.H_ALPHA / stats_v2.H_FAMILY_SIZE
        cases = {
            (18, False): 3,
            (18, True): 2,
            (15, False): 2,
            (15, True): 1,
            (14, False): 1,
            (14, True): 1,
            (22, False): 4,
            (23, False): 4,
            (10, False): 0,
        }
        for (g, two_sided), expected in cases.items():
            found = stats_v2.max_opposite_clusters(g, threshold, two_sided=two_sided)
            self.assertEqual(found, expected, (g, two_sided))
        self.assertEqual(stats_v2.max_opposite_clusters(3, 0.01), -1)

    def test_split_disagreement(self):
        self.assertTrue(stats_v2.split_disagreement(-0.01, 0.002))
        self.assertFalse(stats_v2.split_disagreement(-0.01, -0.002))
        self.assertFalse(stats_v2.split_disagreement(-0.01, 0.0))

    def test_h7_syllable_condition(self):
        self.assertTrue(stats_v2.syllable_condition_met([0.05, 0.06, 0.07], 0.07))
        self.assertFalse(stats_v2.syllable_condition_met([0.05, 0.06, 0.08], 0.07))
        self.assertTrue(stats_v2.syllable_condition_met([0.04], 0.07))
        with self.assertRaises(ValueError):
            stats_v2.syllable_condition_met([0.05, math.nan], 0.07)
        with self.assertRaises(ValueError):
            stats_v2.syllable_condition_met([], 0.07)


class TestUnweightedSeeds(unittest.TestCase):
    def test_favourable_direction_required(self):
        d = np.array([[-0.2, -0.1], [-0.3, 0.1], [-0.1, -0.1]])
        result = stats_v2.unweighted_seed_consistency(d, "less")
        np.testing.assert_allclose(result.per_seed, [-0.15, -0.1, -0.1])
        self.assertTrue(result.consistent)
        self.assertFalse(stats_v2.unweighted_seed_consistency(d, "greater").consistent)
        mixed = np.array([[-0.2, -0.1], [0.3, 0.1]])
        self.assertFalse(stats_v2.unweighted_seed_consistency(mixed, "less").consistent)
        with self.assertRaises(ValueError):
            stats_v2.unweighted_seed_consistency(d, "up")

    def test_cross_seed_pairs_for_two_sided_hypotheses(self):
        a = np.array([[0.10, 0.20], [0.12, 0.22], [0.11, 0.18]])
        b = np.array([[0.15, 0.25], [0.14, 0.24], [0.16, 0.21]])
        pairs = stats_v2.cross_seed_differences(a, b)
        self.assertEqual(pairs.shape, (9, 2))
        np.testing.assert_allclose(pairs[1], a[0] - b[1])
        np.testing.assert_allclose(pairs[5], a[1] - b[2])
        self.assertTrue(stats_v2.unweighted_seed_consistency(pairs).consistent)
        b[2] = [0.0, 0.0]
        self.assertFalse(
            stats_v2.unweighted_seed_consistency(stats_v2.cross_seed_differences(a, b)).consistent
        )


# 12. Tỷ lệ với cỡ mẫu hiệu dụng


class TestEffectiveProportions(unittest.TestCase):
    def test_design_effect_is_one_without_clustering(self):
        k = [5, 5, 5, 5]
        n = [100, 100, 100, 100]
        self.assertEqual(stats_v2.proportion_design_effect(k, n, ["a", "b", "c", "d"]), 1.0)

    def test_design_effect_grows_with_between_cluster_spread(self):
        k = [0, 0, 20, 0]
        n = [100, 100, 100, 100]
        rate = 0.05
        _, se_cluster = stats_v2.cr1_ratio_se(np.array(k, float), np.array(n, float))
        expected = (se_cluster / math.sqrt(rate * (1 - rate) / 400)) ** 2
        deff = stats_v2.proportion_design_effect(k, n, ["a", "b", "c", "d"])
        self.assertAlmostEqual(deff, expected)
        self.assertGreater(deff, 5)

    def test_design_effect_degenerate_cases(self):
        self.assertEqual(stats_v2.proportion_design_effect([0, 0], [5, 5], ["a", "b"]), 1.0)
        self.assertEqual(stats_v2.proportion_design_effect([1, 2], [5, 5], ["a", "a"]), 1.0)
        with self.assertRaises(ValueError):
            stats_v2.proportion_design_effect([3], [2], ["a"])

    def test_wilson_upper_one_sided(self):
        upper = stats_v2.wilson_upper(3, 200)
        self.assertAlmostEqual(upper, stats_v2.wilson_interval(3, 200, level=0.90)[1])
        z = 1.6448536269514722
        p, n = 3 / 200, 200
        center = (p + z * z / (2 * n)) / (1 + z * z / n)
        half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        self.assertAlmostEqual(upper, center + half, places=12)

    def test_wilson_upper_with_deff_uses_effective_n(self):
        upper = stats_v2.wilson_upper(6, 400, deff=2.0)
        self.assertAlmostEqual(upper, stats_v2.wilson_interval(3, 200, level=0.90)[1])
        self.assertGreater(upper, stats_v2.wilson_upper(6, 400))
        self.assertTrue(math.isnan(stats_v2.wilson_upper(0, 0)))
        with self.assertRaises(ValueError):
            stats_v2.wilson_upper(1, 10, deff=0.5)

    def test_clopper_pearson_lower(self):
        lower = stats_v2.clopper_pearson_lower(190, 200)
        self.assertAlmostEqual(stats_v2.binomial_p_less(189, 200, lower), 0.95, places=6)
        self.assertEqual(stats_v2.clopper_pearson_lower(0, 50), 0.0)
        self.assertAlmostEqual(
            stats_v2.clopper_pearson_lower(200, 200), 0.05 ** (1 / 200), places=10
        )
        self.assertLess(stats_v2.clopper_pearson_lower(190, 200, deff=2.0), lower)




class TestBinomialG3(unittest.TestCase):
    def test_rejection_counts_match_protocol(self):
        counts = [
            stats_v2.binomial_rejection_count(200, stats_v2.G3_NULL_RATE, alpha)
            for alpha in (stats_v2.G_ALPHA / 3, stats_v2.G_ALPHA / 2, stats_v2.G_ALPHA)
        ]
        self.assertEqual(counts, [16, 17, 18])
        self.assertEqual(stats_v2.binomial_rejection_count(5, 0.15, 0.01), -1)

    def test_power_matches_protocol(self):
        expected = {
            0.0033: (0.976, 0.762, 0.207),
            0.005: (0.988, 0.835, 0.285),
            0.01: (0.994, 0.891, 0.372),
        }
        for alpha, values in expected.items():
            for p_true, value in zip((0.05, 0.07, 0.10), values):
                self.assertAlmostEqual(
                    stats_v2.binomial_power(200, 0.15, p_true, alpha), value, delta=0.0006
                )
        self.assertEqual(stats_v2.binomial_power(5, 0.15, 0.01, 0.01), 0.0)

    def test_dev_rule_passes_ten_percent_rarely(self):
        self.assertAlmostEqual(stats_v2.binomial_p_less(5, 100, 0.10), 0.0576, places=4)


# 14. D1: seed là yếu tố ngẫu nhiên


class TestD1(unittest.TestCase):
    def test_document_rates_by_seed(self):
        errors = np.array([[1, 3, 2], [0, 1, 4]])
        keys, rates = stats_v2.document_rates_by_seed(errors, [10, 10, 20], ["d2", "d2", "d1"])
        self.assertEqual(keys, ("d1", "d2"))
        np.testing.assert_allclose(rates, [[0.1, 0.2], [0.2, 0.05]])
        with self.assertRaises(ValueError):
            stats_v2.document_rates_by_seed(errors, [10, 10, 0], ["d2", "d2", "d1"])

    def test_seed_differences_are_unweighted_document_means(self):
        a = np.array([[0.10, 0.30], [0.12, 0.20]])
        b = np.array([[0.20, 0.30], [0.12, 0.40]])
        np.testing.assert_allclose(stats_v2.seed_differences(a, b), [-0.05, -0.1])

    def test_paired_t_test(self):
        d = np.array([-0.4, -0.1, -0.3, 0.1, -0.2, -0.3])
        result = stats_v2.paired_t_test(d)
        mean, sd = d.mean(), d.std(ddof=1)
        self.assertAlmostEqual(result.t, mean / (sd / math.sqrt(6)))
        self.assertEqual(result.df, 5)
        self.assertAlmostEqual(result.p_value, stats_v2.t_cdf(result.t, 5))
        # scipy.stats.ttest_1samp(d, 0, alternative="less").pvalue
        self.assertAlmostEqual(result.p_value, 0.0204297019296, places=10)
        greater = stats_v2.paired_t_test(d, alternative="greater")
        self.assertAlmostEqual(result.p_value + greater.p_value, 1.0)
        both = stats_v2.paired_t_test(d, alternative="two-sided")
        self.assertAlmostEqual(both.p_value, 2 * result.p_value)
        with self.assertRaises(ValueError):
            stats_v2.paired_t_test([0.1])
        with self.assertRaises(ValueError):
            stats_v2.paired_t_test([0.1, 0.1])

    def test_seed_document_bootstrap(self):
        rng = np.random.default_rng(1)
        b = rng.uniform(0.05, 0.15, size=(6, 18))
        a = b - 0.01 + rng.normal(0, 0.002, size=b.shape)
        interval = stats_v2.seed_document_bootstrap(a, b, draws=2000, seed=3)
        self.assertAlmostEqual(interval.estimate, float((a - b).mean()))
        self.assertLess(interval.high, 0.0)
        self.assertLess(interval.low, interval.estimate)
        again = stats_v2.seed_document_bootstrap(a, b, draws=2000, seed=3)
        self.assertEqual(interval, again)
        noisy = stats_v2.seed_document_bootstrap(b, b[::-1], draws=500, seed=0)
        self.assertLess(noisy.low, 0.0)
        self.assertGreater(noisy.high, 0.0)

    def test_noncentral_t_cdf(self):
        for t, df in ((1.3, 1), (-0.7, 4), (2.0, 12)):
            self.assertAlmostEqual(
                stats_v2.noncentral_t_cdf(t, df, 0.0), stats_v2.t_cdf(t, df), places=7
            )
        # Giá trị đối chiếu từ scipy.stats.nct.cdf.
        self.assertAlmostEqual(stats_v2.noncentral_t_cdf(1.2, 1, 0.5), 0.6344608715145, places=8)
        self.assertAlmostEqual(stats_v2.noncentral_t_cdf(2.13, 4, 2.0), 0.4950998835644, places=8)

    def test_mde_matches_protocol(self):
        for n, expected in stats_v2.D1_MDE_SD.items():
            self.assertAlmostEqual(stats_v2.paired_t_mde(n), expected, delta=0.005)
        self.assertAlmostEqual(stats_v2.paired_t_mde(6), 1.1858, places=3)
        self.assertEqual(sorted(stats_v2.D1_MDE_SD), list(stats_v2.D1_PAIR_COUNTS))

    def test_extra_pairs_rule(self):
        d = np.array([-0.2, -0.1, 0.0, -0.3, -0.15, -0.05])
        mde = 1.19 * d.std(ddof=1)
        self.assertTrue(stats_v2.d1_needs_extra_pairs(d, 10 * mde - 0.01))
        self.assertFalse(stats_v2.d1_needs_extra_pairs(d, 10 * mde + 0.01))
        with self.assertRaises(ValueError):
            stats_v2.d1_needs_extra_pairs(d[:5], 1.0)

    def test_transfer_rule(self):
        self.assertEqual([stats_v2.transfer_threshold(n) for n in (5, 6, 8)], [5, 5, 7])
        a1 = np.array([2.0, 2.1, 2.2, 2.0, 2.3, 2.1])
        self.assertTrue(stats_v2.transfer_rule_met(a1 - [0.1, 0.1, 0.1, 0.1, 0.1, -0.1], a1))
        self.assertFalse(stats_v2.transfer_rule_met(a1 - [0.1, 0.1, 0.1, 0.1, 0.0, -0.1], a1))
        self.assertFalse(stats_v2.transfer_rule_met(a1[:5] - [0.1, 0.1, 0.1, 0.1, -0.1], a1[:5]))


if __name__ == "__main__":
    unittest.main()
