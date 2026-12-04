import unittest
from types import SimpleNamespace
import torch
from wrong_turn.recurrent import check_native_update, InnovationCapture
from wrong_turn.routing import HeadDecoder


class AdapterTests(unittest.TestCase):
    def test_chosen_head_branch_supplies_cache_and_next_logits(self):
        def logits(token):
            value = torch.zeros(1, 12)
            value[0, token] = 1
            return value

        cache = {"history": []}
        engine = SimpleNamespace(
            device="cpu",
            ids=list(range(10)),
            inverse={i: i for i in range(10)},
            eos={10},
            tok=SimpleNamespace(decode=lambda ids: str(ids[0])),
            prompt=lambda q: [99],
            model=lambda **kwargs: SimpleNamespace(
                logits=logits(1).unsqueeze(1), past_key_values=cache
            ),
        )
        decoder = HeadDecoder.__new__(HeadDecoder)
        decoder.engine = engine
        decoder.spec = SimpleNamespace(answer_length=4, lower_head=(1, 0), higher_head=(1, 1))
        calls = []

        def step(branch, mask, token, capture):
            calls.append((token, capture, tuple(branch["history"])))
            branch["history"].append(token)
            if capture:
                low = {5: 3, 4: 1, 6: 2}[token]
                high = {5: 1, 4: 3, 6: 2}[token]
                entropy = {5: 2, 4: 3, 6: 1}[token]
                return dict(
                    cache=branch,
                    mask=mask,
                    logits=logits(11 if token == 6 else 0),
                    scores={1: [low, high]},
                    entropy=[entropy],
                )
            return dict(cache=branch, mask=mask, logits=logits(5 if token == 1 else 2))

        decoder.step = step
        result = decoder.decode("synthetic")
        self.assertEqual(result["tokens"], ["1", "6", "11", "2"])
        self.assertEqual([history for _, capture, history in calls if capture], [(1,), (1,), (1,)])
        self.assertIn((11, False, (1, 6)), calls)
        self.assertEqual(cache["history"], [1])

    def test_native_recurrent_update_exposes_wrong_write(self):
        key = torch.tensor([[[0.6, 0.8]]])
        value = torch.tensor([[[2.0, 3.0]]])
        gain = torch.tensor([[[0.5]]])
        previous = torch.tensor([[[[0.2, 0.4], [0.1, 0.3]]]])
        prediction = torch.tensor([[[0.2, 0.48]]])
        innovation = value - prediction
        state = previous + key.unsqueeze(-1) * (gain * innovation).unsqueeze(-2)
        result = check_native_update(key, value, gain, previous, state, True)
        self.assertTrue(result["state_matches"])
        self.assertTrue(result["energy_matches"])
        self.assertAlmostEqual(
            result["energy_from_formula"], float(innovation.square().sum()), places=5
        )
        wrong = check_native_update(key, value, gain, previous, previous, True)
        self.assertFalse(wrong["state_matches"])
        self.assertFalse(wrong["energy_matches"])

    def test_beta_clamp_and_hook_restoration(self):
        key = torch.tensor([[[[1.0, 0.0]]]])
        value = torch.tensor([[[[2.0, 3.0]]]])
        state = torch.zeros(1, 1, 2, 2)
        g = torch.zeros(1, 1, 1)
        beta = torch.tensor([[[1e-10]]])

        def native(query, key, value, **kwargs):
            return value, state

        layer = SimpleNamespace(linear_attn=SimpleNamespace(recurrent_gated_delta_rule=native))
        layers = [layer] * 32
        with InnovationCapture(layers, (29,)) as capture:
            result = layer.linear_attn.recurrent_gated_delta_rule(
                key, key, value, g, beta, state, True, True
            )
            self.assertIs(result[1], state)
            self.assertAlmostEqual(capture.energy[29], 13e-4, places=7)
        self.assertIs(layer.linear_attn.recurrent_gated_delta_rule, native)


if __name__ == "__main__":
    unittest.main()
