# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Core correctness tests; no model download or accelerator is required."""

import random
import unittest

from watermark import ChainedSlidingWatermark, Distribution, WatermarkConfig


class ConditionalDistribution:
    """A small deterministic next-token distribution for unit tests."""

    def distribution(self, prefix):
        shift = sum(prefix) % 128
        tokens = [(index + shift) % 128 for index in range(96)]
        return Distribution(tokens, [1 / (index + 1) ** 1.1 for index in range(96)], 128)


class WatermarkTests(unittest.TestCase):
    prompt = [1, 5, 9]
    key = b"test-key"

    def generate(self, policy="hard", length=96, seed=7, config=None):
        watermark = ChainedSlidingWatermark(self.key, config=config, policy=policy)
        tokens, metadata = watermark.generate(
            ConditionalDistribution(), self.prompt, length, random.Random(seed)
        )
        return watermark, tokens, metadata

    def test_paper_reference_vectors(self):
        # These fixed vectors come from the paper implementation with the
        # distribution above, context binding enabled, and decoding seed 7.
        expected = {
            "hard": [16, 31, 73, 7, 19, 35, 68, 13, 21, 45, 87, 46, 105, 100, 41, 96,
                     59, 48, 36, 67, 85, 89, 88, 11, 21, 42, 85, 92, 5, 17, 37, 66,
                     8, 11, 22, 43, 99, 59, 117, 112, 92, 54, 4, 125, 120, 107, 84, 77],
            "soft": [16, 31, 73, 7, 20, 36, 70, 17, 29, 61, 119, 110, 93, 80, 9, 18,
                     45, 20, 108, 83, 116, 24, 87, 8, 15, 30, 61, 23, 16, 40, 82, 28,
                     60, 114, 100, 72, 28, 57, 102, 83, 33, 64, 23, 35, 58, 123, 115, 11],
        }
        for policy, reference in expected.items():
            with self.subTest(policy=policy):
                watermark, tokens, _ = self.generate(policy, length=48)
                self.assertEqual(tokens, reference)
                result = watermark.verify(tokens, self.prompt)
                self.assertTrue(result.accepted)
                self.assertEqual((result.score, result.violations, result.constraints), (1.0, 0, 37))

    def test_clean_generation_both_policies(self):
        for policy in ("hard", "soft"):
            for seed in (1, 7, 42):
                with self.subTest(policy=policy, seed=seed):
                    watermark, tokens, metadata = self.generate(policy, seed=seed)
                    result = watermark.verify(tokens, self.prompt)
                    self.assertTrue(result.accepted)
                    self.assertEqual(result.constraints, 96 - 4 - 8 + 1)
                    self.assertEqual(metadata["tokens"], 96)
                    self.assertEqual(metadata["fallbacks"], 0)

    def test_internal_edit_and_context_mismatch(self):
        for policy in ("hard", "soft"):
            watermark, tokens, _ = self.generate(policy)
            edited = tokens.copy()
            edited[24] = (edited[24] + 1) % 128
            with self.subTest(policy=policy):
                self.assertFalse(watermark.verify(edited, self.prompt).accepted)
                self.assertFalse(watermark.verify(tokens, [1, 5, 10]).accepted)
                other_key = ChainedSlidingWatermark(b"different-test-key")
                self.assertFalse(other_key.verify(tokens, self.prompt).accepted)

    def test_complete_prefixes_are_verifiable(self):
        for policy in ("hard", "soft"):
            watermark, tokens, _ = self.generate(policy)
            for length in (12, 20, 48, 95):
                with self.subTest(policy=policy, length=length):
                    result = watermark.verify(tokens[:length], self.prompt)
                    self.assertTrue(result.accepted)
                    self.assertEqual(result.constraints, length - 11)

    def test_short_candidates_have_no_complete_obligations(self):
        watermark, tokens, _ = self.generate()
        for length in (0, 4, 11):
            result = watermark.verify(tokens[:length], self.prompt)
            self.assertFalse(result.accepted)
            self.assertEqual((result.score, result.constraints), (0.0, 0))

    def test_empty_feasible_support_uses_base_distribution(self):
        class SingleTokenModel:
            def distribution(self, prefix):
                return Distribution([7], [1.0], 8)

        # This gamma rounds the 64-bit green-list cutoff to zero, making the
        # intersection empty at every deadline. Generation still uses token 7.
        cfg = WatermarkConfig(n=1, m=2, gamma=1e-30)
        for policy in ("hard", "soft"):
            watermark = ChainedSlidingWatermark(self.key, cfg, policy)
            tokens, metadata = watermark.generate(SingleTokenModel(), [1], 10, random.Random(0))
            self.assertEqual(tokens, [7] * 10)
            self.assertEqual(metadata["fallbacks"], 8)
            result = watermark.verify(tokens, [1])
            self.assertFalse(result.accepted)
            self.assertEqual((result.violations, result.constraints), (8, 8))

    def test_hard_policy_preserves_sampling_before_first_deadline(self):
        _, tokens, _ = self.generate("hard")
        model, rng, expected = ConditionalDistribution(), random.Random(7), []
        for _ in range(11):
            expected.append(model.distribution(self.prompt + expected).sample(rng))
        self.assertEqual(tokens[:11], expected)

    def test_zero_soft_bias_matches_hard_policy(self):
        _, hard, _ = self.generate("hard")
        _, soft, metadata = self.generate("soft", config=WatermarkConfig(soft_lambda=0))
        self.assertEqual(hard, soft)
        self.assertGreater(metadata["soft_steps"], 0)

    def test_progress_and_zero_length(self):
        progress = []
        watermark = ChainedSlidingWatermark(self.key)
        tokens, _ = watermark.generate(
            ConditionalDistribution(), self.prompt, 12, random.Random(0),
            progress=lambda done, total: progress.append((done, total)),
        )
        self.assertEqual(len(tokens), 12)
        self.assertEqual(progress, [(done, 12) for done in range(1, 13)])
        tokens, metadata = watermark.generate(ConditionalDistribution(), self.prompt, 0, random.Random(0))
        self.assertEqual(tokens, [])
        self.assertEqual(metadata["hard_interventions"], 0)

    def test_distribution_respects_base_support_and_masks(self):
        distribution = Distribution([1, 2, 3], [0, 2, 3], 4)
        self.assertEqual(distribution.token_ids, [2, 3])
        for seed in range(8):
            self.assertEqual(distribution.sample(random.Random(seed), lambda token: token == 3), 3)
            fallback = distribution.sample(random.Random(seed), lambda token: False)
            self.assertIn(fallback, (2, 3))
            self.assertEqual(
                distribution.sample_weighted(random.Random(seed), lambda token: 0),
                distribution.sample(random.Random(seed)),
            )

    def test_invalid_inputs(self):
        for kwargs in ({"n": 0}, {"m": 0}, {"k": 9}, {"gamma": 1},
                       {"gamma": float("nan")}, {"tau": 0}, {"soft_lambda": -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                WatermarkConfig(**kwargs)
        with self.assertRaises(ValueError):
            ChainedSlidingWatermark(b"")
        with self.assertRaises(ValueError):
            ChainedSlidingWatermark(self.key, policy="unknown")
        for tokens, probs in (([1], [0]), ([1, 1], [1, 1]), ([1], [-1]), ([1], [float("nan")])):
            with self.assertRaises(ValueError):
                Distribution(tokens, probs, 4)
        watermark = ChainedSlidingWatermark(self.key)
        with self.assertRaises(ValueError):
            watermark.verify([1, -1], self.prompt)
        with self.assertRaises(ValueError):
            watermark.verify([1, 2], [True])


if __name__ == "__main__":
    unittest.main()
