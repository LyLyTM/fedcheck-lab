import unittest

import numpy as np

from fedcheck_lab.core import (
    Client, World, a_scores, apply_attack, b_scores, corr_profile, defend,
    feasibility_reason, joint_reason, joint_statistics, mad_weights,
    make_federation, psd_reason, run, solve_ridge, stats_from_rows,
    weighted_stats,
)


def honest_client(seed=0, counts=(15, 15, 15, 15)):
    rng = np.random.default_rng(seed)
    world = World(rng)
    Z, y = world.sample(rng, np.array(counts))
    return world, Client(Z, y, world.C), rng


class TestFeasibility(unittest.TestCase):
    def test_honest_passes_all_hard_checks(self):
        _, cl, _ = honest_client()
        self.assertIsNone(feasibility_reason(cl.A, cl.B, cl.n))
        self.assertIsNone(psd_reason(cl.A))
        self.assertIsNone(joint_reason(cl.A, cl.B, cl.counts))

    def test_scale_breaks_diagonal_range(self):
        _, cl, rng = honest_client()
        apply_attack(cl, "scale", rng, factor=20.0)
        self.assertEqual(feasibility_reason(cl.A, cl.B, cl.n), "diagonal_range")

    def test_small_scale_caught_by_row_sum_not_diagonal(self):
        # diag(A_jj) ~ n E[z^2] with E[z^2] well below 1, so a modest
        # scale factor hides under the diagonal bound; but s^2 <= n d_j
        # scales quadratically on the left, so the row-sum bound catches
        # any scale above n d_j / s_j^2.
        _, cl, rng = honest_client()
        apply_attack(cl, "scale", rng, factor=1.5)
        self.assertEqual(feasibility_reason(cl.A, cl.B, cl.n), "row_sum")

    def test_gaussian_breaks_feasibility(self):
        _, cl, rng = honest_client()
        apply_attack(cl, "gaussian", rng)
        self.assertIsNotNone(feasibility_reason(cl.A, cl.B, cl.n))

    def test_indefinite_passes_feasibility_fails_psd(self):
        _, cl, rng = honest_client()
        apply_attack(cl, "indefinite", rng)
        self.assertIsNone(feasibility_reason(cl.A, cl.B, cl.n))
        self.assertEqual(psd_reason(cl.A), "psd")

    def test_rank_one_and_diagonal_pass_hard_checks(self):
        for atk in ("rank_one", "diagonal"):
            _, cl, rng = honest_client()
            apply_attack(cl, atk, rng)
            self.assertIsNone(feasibility_reason(cl.A, cl.B, cl.n), atk)
            self.assertIsNone(psd_reason(cl.A), atk)

    def test_label_flip_passes_feasibility_and_psd(self):
        _, cl, rng = honest_client()
        apply_attack(cl, "flip", rng)
        self.assertIsNone(feasibility_reason(cl.A, cl.B, cl.n))
        self.assertIsNone(psd_reason(cl.A))

    def test_asymmetry_detected(self):
        _, cl, _ = honest_client()
        A = cl.A.copy()
        A[0, 1] += 5.0
        self.assertEqual(feasibility_reason(A, cl.B, cl.n), "asymmetry")


class TestJointLayer(unittest.TestCase):
    def test_honest_rho_sigma_inside_tolerances(self):
        for seed in range(10):
            _, cl, _ = honest_client(seed)
            rho, sigma = joint_statistics(cl.A, cl.B, cl.counts)
            self.assertLessEqual(rho, 10.0)
            self.assertGreaterEqual(sigma, -0.02)

    def test_flip_with_equal_counts_is_joint_invisible(self):
        # Permuting B's columns with equal class counts leaves D and the
        # Schur slack spectrum unchanged: the joint layer cannot see it.
        _, cl, rng = honest_client(counts=(20, 20, 20, 20))
        rho0, sigma0 = joint_statistics(cl.A, cl.B, cl.counts)
        apply_attack(cl, "flip", rng)
        rho1, sigma1 = joint_statistics(cl.A, cl.B, cl.counts)
        self.assertAlmostEqual(sigma0, sigma1, places=8)
        self.assertAlmostEqual(rho0, rho1, places=8)
        self.assertIsNone(joint_reason(cl.A, cl.B, cl.counts))

    def test_flip_with_unequal_counts_breaks_count_bound_or_slack(self):
        _, cl, rng = honest_client(counts=(40, 5, 5, 5))
        apply_attack(cl, "flip", rng)
        self.assertIsNotNone(joint_reason(cl.A, cl.B, cl.counts))

    def test_synthetic_flip_is_joint_feasible(self):
        world, cl, rng = honest_client()
        apply_attack(cl, "synthetic_flip", rng, honest_stats=[world])
        self.assertIsNone(feasibility_reason(cl.A, cl.B, cl.n))
        self.assertIsNone(psd_reason(cl.A))
        self.assertIsNone(joint_reason(cl.A, cl.B, cl.counts))

    def test_diagonal_gram_breaks_joint_fit(self):
        # B was built from the real Gram geometry; a diagonal A cannot
        # reproduce it, so range/Schur should fire.
        _, cl, rng = honest_client()
        apply_attack(cl, "diagonal", rng)
        self.assertIsNotNone(joint_reason(cl.A, cl.B, cl.counts))


class TestStatisticalChecks(unittest.TestCase):
    def test_mad_weights_rule(self):
        scores = {i: 1.0 + 0.01 * i for i in range(9)}
        scores[9] = 1.30  # far outlier
        w = mad_weights(scores)
        self.assertEqual(w[9], 0.0)
        self.assertTrue(all(w[i] == 1.0 for i in range(5)))

    def test_mad_zero_flags_nobody(self):
        scores = {i: 1.0 for i in range(10)}
        self.assertTrue(all(w == 1.0 for w in mad_weights(scores).values()))

    def test_mad_needs_five_scores(self):
        scores = {0: 0.0, 1: 100.0}
        self.assertEqual(mad_weights(scores), {0: 1.0, 1: 1.0})

    def test_corr_profile_rank_one_is_all_ones(self):
        _, cl, rng = honest_client()
        apply_attack(cl, "rank_one", rng)
        self.assertTrue(np.allclose(corr_profile(cl.A), 1.0))

    def test_corr_profile_diagonal_is_zero(self):
        _, cl, rng = honest_client()
        apply_attack(cl, "diagonal", rng)
        self.assertTrue(np.allclose(corr_profile(cl.A), 0.0))

    def test_copy_corr_profile_matches_honest_pool(self):
        rng = np.random.default_rng(3)
        world = World(rng)
        clients, faulty, _ = make_federation(rng, world, attack="copy_corr",
                                             alpha=0.0)
        alive = list(range(len(clients)))
        scores = a_scores(clients, alive)
        honest_scores = [scores[i] for i in alive if i not in faulty]
        for i in faulty:
            self.assertLess(scores[i], np.median(honest_scores) + 0.05)

    def test_b_score_flip_exceeds_honest(self):
        rng = np.random.default_rng(4)
        world = World(rng)
        clients, faulty, _ = make_federation(rng, world, attack="flip")
        scores = b_scores(clients, list(range(len(clients))))
        honest = [scores[i] for i in scores if i not in faulty]
        for i in faulty:
            if i in scores:
                self.assertGreater(scores[i], max(honest))


class TestAggregation(unittest.TestCase):
    def test_exact_sum_equals_centralised_ridge(self):
        rng = np.random.default_rng(5)
        world = World(rng)
        clients, _, _ = make_federation(rng, world)
        A, B = weighted_stats(clients, np.ones(len(clients)))
        Z = np.vstack([cl.Z for cl in clients])
        y = np.concatenate([cl.y for cl in clients])
        A2, B2 = stats_from_rows(Z, y, world.C)
        self.assertTrue(np.allclose(A, A2))
        self.assertTrue(np.allclose(B, B2))
        self.assertTrue(np.allclose(solve_ridge(A, B), solve_ridge(A2, B2)))

    def test_defend_weights_in_unit_interval_with_reasons(self):
        r = run(11, attack="gaussian")
        w = r["weights"]["joint"]
        self.assertTrue(np.all((w >= 0) & (w <= 1)))
        for i in r["faulty_idx"]:
            self.assertEqual(w[i], 0.0)
            self.assertNotEqual(r["reasons"]["joint"][i], "")

    def test_oracle_removes_exactly_faulty(self):
        r = run(12, attack="flip")
        w = r["weights"]["oracle"]
        for i in range(len(w)):
            self.assertEqual(w[i], 0.0 if i in r["faulty_idx"] else 1.0)

    def test_count_inflate_is_unidentifiable(self):
        # Matrices and counts scaled together: every hard check still
        # passes, because the submission is exactly a larger honest client.
        _, cl, rng = honest_client()
        apply_attack(cl, "count_inflate", rng, factor=5.0)
        self.assertIsNone(feasibility_reason(cl.A, cl.B, cl.n))
        self.assertIsNone(psd_reason(cl.A))
        self.assertIsNone(joint_reason(cl.A, cl.B, cl.counts))

    def test_large_federation_small_pool_terminates(self):
        # Regression: the minimum-client-size repair must not loop forever
        # when the total pool cannot cover 8 samples per client.
        rng = np.random.default_rng(6)
        world = World(rng)
        clients, _, _ = make_federation(rng, world, N=50,
                                        total_per_class=60, beta=0.5)
        self.assertEqual(len(clients), 50)
        self.assertTrue(all(cl.n >= 1 for cl in clients))

    def test_defence_beats_exact_under_gaussian(self):
        acc_exact, acc_joint = [], []
        for s in range(6):
            r = run(100 + s, attack="gaussian")
            acc_exact.append(r["acc"]["exact"])
            acc_joint.append(r["acc"]["joint"])
        self.assertGreater(np.mean(acc_joint), np.mean(acc_exact) + 0.2)


if __name__ == "__main__":
    unittest.main()
