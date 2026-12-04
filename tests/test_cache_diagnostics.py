import contextlib
import io
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from wrong_turn.cache_diagnostics import (
    difference,
    inspect_variant,
    native_entropy,
    switch_attention,
    native_greedy,
    generation_checks,
)


class CacheDiagnosticTests(unittest.TestCase):
    def test_backend_switch_checks_loaded_attention_instead_of_stale_config(self):
        stale = SimpleNamespace(_attn_implementation="sdpa")
        live = SimpleNamespace(_attn_implementation="sdpa")
        model = SimpleNamespace(
            named_modules=lambda: [("decoder", SimpleNamespace(config=live))],
            set_attn_implementation=lambda value: setattr(live, "_attn_implementation", value),
        )
        engine = SimpleNamespace(
            cfg=stale,
            model=model,
            layers=[SimpleNamespace(self_attn=SimpleNamespace(config=live))],
        )
        record = {}
        switch_attention(engine, "eager", record)
        self.assertEqual(stale._attn_implementation, "sdpa")
        self.assertEqual(record["text_attention_backends"], {1: "eager"})
        self.assertEqual(record["backend_before_switch"], {"decoder": "sdpa"})
        self.assertEqual(record["backend_after_switch"], {"decoder": "eager"})

    def test_partial_backend_switch_is_rejected_with_live_evidence(self):
        configs = [SimpleNamespace(_attn_implementation="sdpa") for _ in range(2)]
        engine = SimpleNamespace(
            model=SimpleNamespace(
                named_modules=lambda: [
                    (str(i), SimpleNamespace(config=c)) for i, c in enumerate(configs)
                ],
                set_attn_implementation=lambda value: setattr(
                    configs[0], "_attn_implementation", value
                ),
            ),
            layers=[SimpleNamespace(self_attn=SimpleNamespace(config=c)) for c in configs],
        )
        record = {}
        with self.assertRaisesRegex(ValueError, "did not all switch"):
            switch_attention(engine, "eager", record)
        self.assertEqual(record["text_attention_backends"], {1: "eager", 2: "sdpa"})

    def test_native_greedy_extends_mask_reuses_cache_and_stops_at_eos(self):
        calls = []
        cache = SimpleNamespace(marker="native")

        def model(**kwargs):
            calls.append(kwargs)
            logits = torch.zeros(1, 1, 10)
            logits[0, 0, (1, 2, 9)[len(calls) - 1]] = 1
            return SimpleNamespace(logits=logits, past_key_values=cache)

        engine = SimpleNamespace(
            model=model,
            device="cpu",
            prompt=lambda question: [7, 8],
            eos={9},
            tok=SimpleNamespace(decode=lambda ids: str(ids[0])),
        )
        self.assertEqual(native_greedy(engine, "fixture", 5), ["1", "2", "9", "", ""])
        self.assertEqual([x["input_ids"].tolist() for x in calls], [[[7, 8]], [[1]], [[2]]])
        self.assertEqual([x["attention_mask"].shape[1] for x in calls], [2, 3, 4])
        self.assertTrue(all(x["past_key_values"] is cache for x in calls[1:]))

    def test_generation_failure_retains_other_decode_results(self):
        decoder = SimpleNamespace(decode=lambda question, correct: {"tokens": ["3"]})

        def fail(*args):
            raise RuntimeError("Injected full-prefix failure")

        report = {}
        engine = SimpleNamespace(layers=[None])
        spec = SimpleNamespace(answer_length=1)
        with patch("wrong_turn.cache_diagnostics.HeadDecoder", return_value=decoder), patch(
            "wrong_turn.cache_diagnostics.native_greedy", return_value=["3"]
        ), patch.dict(
            sys.modules, {"wrong_turn.baselines.evaluate": SimpleNamespace(decode=fail)}
        ), contextlib.redirect_stdout(
            io.StringIO()
        ):
            complete = generation_checks(engine, spec, "fixture", report)
        checks = report["generation_checks"]
        self.assertFalse(complete)
        self.assertTrue(checks["adapter_matches_native_greedy"])
        self.assertEqual(checks["adapter_corrected"]["status"], "recorded")
        self.assertEqual(checks["full_prefix_greedy"]["status"], "failed")

    def test_native_final_entropy_uses_logits_without_a_second_normalization(self):
        seen = []

        def project(state):
            seen.append(state.clone())
            return torch.tensor([[0.0, 0.0]])

        engine = SimpleNamespace(layers=[None, None], project=project)
        output = SimpleNamespace(
            hidden_states=(torch.zeros(1, 1, 2), torch.ones(1, 1, 2), torch.full((1, 1, 2), 99.0)),
            logits=torch.tensor([[[0.0, 8.0]]]),
        )
        entropy = native_entropy(engine, output, (1, 2))
        self.assertAlmostEqual(entropy[0], 0.69314718, places=6)
        self.assertLess(entropy[1], 0.01)
        self.assertEqual(len(seen), 1)
        self.assertTrue(torch.equal(seen[0], torch.ones(1, 2)))
        output.hidden_states = output.hidden_states[:2]
        with self.assertRaisesRegex(ValueError, "tuple"):
            native_entropy(engine, output, (1, 2))

    def test_nonfinite_values_cannot_be_reported_as_diagnostics(self):
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            difference([float("nan")], [0.0])

    def run_fixture(self, broken_digit=None):
        calls = []
        logits = torch.tensor([[[10.0] + [0.0] * 9]])
        lp = logits.log_softmax(-1)
        entropy = float(-(lp.exp() * lp).sum())

        def cache():
            return SimpleNamespace(
                layers=[SimpleNamespace(keys=torch.zeros(1), values=torch.zeros(1))]
            )

        class NativeModel:
            def named_modules(self):
                return []

            def __call__(self, **kwargs):
                current = kwargs.get("past_key_values", cache())
                if "past_key_values" in kwargs:
                    current.layers[0].keys += 1
                return SimpleNamespace(
                    past_key_values=current,
                    logits=logits if kwargs["use_cache"] else torch.zeros_like(logits),
                    hidden_states=(torch.zeros(1, 1, 2), torch.ones(1, 1, 2)),
                )

        def step(current, mask, token, capture):
            calls.append(token)
            if token == broken_digit:
                raise RuntimeError("Injected candidate failure")
            current.layers[0].keys += 1
            return {
                "cache": current,
                "logits": logits[:, -1],
                "entropy": [entropy],
                "scores": {1: [float(token), float(10 - token)]},
            }

        engine = SimpleNamespace(
            model=NativeModel(),
            device="cpu",
            ids=list(range(10)),
            keep_kw={},
            layers=[None],
            entropies=lambda sequences, layers: [[float(torch.tensor(10.0).log())]],
        )
        spec = SimpleNamespace(entropy_layers=(1,), lower_head=(1, 0), higher_head=(1, 1))
        decoder = SimpleNamespace(step=step, sites=[])
        record = {}
        with patch("wrong_turn.cache_diagnostics.HeadDecoder", return_value=decoder), patch.dict(
            sys.modules,
            {
                "wrong_turn.portable": SimpleNamespace(
                    capture_all_attention_logits=lambda *args: {0: torch.tensor([[1.0, 2.0]])}
                )
            },
        ), contextlib.redirect_stdout(io.StringIO()):
            inspect_variant(engine, spec, [8, 9], 4, record)
        self.assertEqual(calls, [4, 3, 5])
        return record

    def test_failed_full_prefix_gate_keeps_all_candidates_and_decisions(self):
        record = self.run_fixture()
        self.assertTrue(record["complete"])
        self.assertIn("decisions", record)
        for item in record["candidate_checks"]:
            self.assertTrue(item["independent_cache_identity"])
            self.assertTrue(item["adapter_native_logits"]["exact"])
            self.assertTrue(item["adapter_native_entropy"]["passed"])
            self.assertFalse(item["original_entropy_gate"]["passed"])

    def test_one_exception_does_not_skip_later_candidates(self):
        record = self.run_fixture(broken_digit=3)
        self.assertFalse(record["complete"])
        self.assertEqual(
            [x["status"] for x in record["candidate_checks"]], ["recorded", "failed", "recorded"]
        )
        self.assertNotIn("decisions", record)


if __name__ == "__main__":
    unittest.main()
