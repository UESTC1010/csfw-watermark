# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Exercise the HF adapter with a local, randomly initialized causal model."""

import random
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

from hf_model import HFNextTokenModel
from watermark import ChainedSlidingWatermark, WatermarkConfig


def local_components():
    """Create an offline tokenizer/model pair without writing files."""
    if not HAS_TRANSFORMERS:
        raise RuntimeError("Install requirements.txt to create the local fixture")
    torch.manual_seed(7)
    raw = Tokenizer(models.BPE(unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=300,
        show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["[UNK]", "[EOS]"],
    )
    raw.train_from_iterator(
        ["The river flows through the valley. Watermarks verify generated text.",
         "A token can satisfy several overlapping obligations."],
        trainer,
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw, unk_token="[UNK]", eos_token="[EOS]"
    )
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=len(tokenizer), n_positions=256, n_ctx=256,
            n_embd=32, n_layer=2, n_head=2,
            bos_token_id=None, eos_token_id=tokenizer.eos_token_id,
        )
    )
    return tokenizer, model


def save_local_fixture(directory):
    """Save the test-only model for an offline CLI integration test."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tokenizer, model = local_components()
    model.save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    return directory


@unittest.skipUnless(HAS_TRANSFORMERS, "Install requirements.txt to test the HF adapter")
class HFBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        tokenizer, model = local_components()
        with patch("huggingface_hub.snapshot_download", return_value="/cache/snapshots/" + "a" * 40), \
             patch.object(AutoTokenizer, "from_pretrained", return_value=tokenizer), \
             patch.object(AutoModelForCausalLM, "from_pretrained", return_value=model):
            self.backend = HFNextTokenModel("local-test-model", top_k=32, device="cpu")
        self.prompt = self.backend.encode_prompt("The river")
        self.backend.start(self.prompt)

    def test_hub_revision_is_shared_by_model_and_tokenizer(self):
        tokenizer, model = local_components()
        revision = "b" * 40
        with patch("huggingface_hub.snapshot_download", return_value=f"/cache/snapshots/{revision}"), \
             patch.object(AutoTokenizer, "from_pretrained", return_value=tokenizer) as load_tokenizer, \
             patch.object(AutoModelForCausalLM, "from_pretrained", return_value=model) as load_model:
            backend = HFNextTokenModel("local-test-model", device="cpu", local_files_only=True)
        self.assertEqual(backend.revision, revision)
        for loader in (load_tokenizer, load_model):
            self.assertEqual(loader.call_args.kwargs["revision"], revision)
            self.assertTrue(loader.call_args.kwargs["local_files_only"])

    def test_cached_logits_match_full_prefix_and_rewind(self):
        backend = self.backend
        prefix = list(self.prompt)
        with patch.object(backend.model, "forward", wraps=backend.model.forward) as forward:
            for step in range(5):
                distribution = backend.distribution(prefix)
                last_input = forward.call_args.kwargs["input_ids"]
                self.assertEqual(last_input.shape[1], len(prefix) if step == 0 else 1)
                calls = forward.call_count
                backend.distribution(prefix)
                self.assertEqual(forward.call_count, calls)
                with torch.inference_mode():
                    expected = backend.model(
                        input_ids=torch.tensor([prefix]), use_cache=False
                    ).logits[0, -1].float()
                torch.testing.assert_close(backend._last_logits, expected, atol=1e-5, rtol=1e-5)
                prefix.append(distribution.token_ids[0])

            # A different continuation must not inherit the previous branch's KV state.
            backend.distribution(self.prompt)
            self.assertEqual(forward.call_args.kwargs["input_ids"].shape[1], len(self.prompt))
            self.assertIsNone(forward.call_args.kwargs[backend._cache_argument])

    def test_candidate_filter_excludes_special_and_broken_byte_tokens(self):
        backend = self.backend
        broken = next(
            token for token in range(backend.vocab_size)
            if token not in backend._special_ids and not backend._roundtrips([token])
        )
        scores = torch.zeros(backend.vocab_size)
        scores[broken] = 100
        scores[backend.tokenizer.eos_token_id] = 101
        with patch.object(backend, "_logits", return_value=scores):
            distribution = backend.distribution(self.prompt)
        self.assertNotIn(broken, distribution.token_ids)
        self.assertTrue(backend._special_ids.isdisjoint(distribution.token_ids))
        self.assertTrue(all(backend._roundtrips([token]) for token in distribution.token_ids))
        self.assertAlmostEqual(sum(distribution.probs), 1.0, places=6)

    def test_hard_and_soft_generate_verifiable_plain_text(self):
        for policy in ("hard", "soft"):
            with self.subTest(policy=policy):
                self.backend.start(self.prompt)
                watermark = ChainedSlidingWatermark(
                    b"test-only-key", WatermarkConfig(n=2, m=4, gamma=0.5), policy=policy
                )
                token_ids, _ = watermark.generate(
                    self.backend, self.prompt, 32, random.Random(11)
                )
                text = self.backend.decode(token_ids)
                delivered_ids = self.backend.tokenizer.encode(text, add_special_tokens=False)
                self.assertEqual(delivered_ids, token_ids)
                self.assertTrue(watermark.verify(delivered_ids, self.prompt).accepted)


if __name__ == "__main__":
    unittest.main()
