from contextlib import AbstractContextManager
import torch
from ..recurrent import clone_cache
from .configuration import recurrent_conditions


class RecurrentCapture(AbstractContextManager):

    def __init__(self, engine, layers, donor=None, kind=None):
        self.engine = engine
        self.layers = layers
        self.donor = donor
        self.kind = kind
        self.values = {}
        self.originals = []

    def __enter__(self):
        for number in self.layers:
            module = self.engine.layers[number - 1].linear_attn
            native = module.recurrent_gated_delta_rule
            convolution = module.causal_conv1d_update
            self.originals.append((module, native, convolution))
            box = self.values.setdefault(number, {})
            donor = self.donor[number] if self.donor is not None else None

            def conv(x, state, *args, box=box, donor=donor, native=convolution, **kwargs):
                box["conv"] = state.detach().cpu().clone()
                if self.kind == "conv":
                    state.copy_(donor["conv"].to(state))
                return native(x, state, *args, **kwargs)

            def kernel(query, key, value, g, beta, initial_state, output_final_state,
                       use_qk_l2norm_in_kernel=False, *, box=box, donor=donor, native=native):
                if key.shape[1] != 1 or initial_state is None or not use_qk_l2norm_in_kernel:
                    raise RuntimeError("Recurrent interventions require a single read-back token and a prefix cache")
                q, k = query[:, 0], key[:, 0]
                q = (q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)).float()
                k = (k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)).float()
                pre = initial_state.float().clone()
                if self.kind == "pre_state":
                    pre = donor["pre_state"].to(pre)
                decay = pre * g[:, 0].float().exp()[:, :, None, None]
                if self.kind == "decay":
                    decay = donor["decay"].to(decay)
                innovation = value[:, 0].float() - (decay * k.unsqueeze(-1)).sum(-2)
                delta = innovation * beta[:, 0].float().unsqueeze(-1)
                if self.kind == "delta":
                    delta = donor["delta"].to(delta)
                write = k.unsqueeze(-1) * delta.unsqueeze(-2)
                if self.kind == "write":
                    write = donor["write"].to(write)
                if self.kind in (None, "conv", "pre_state"):
                    output, post = native(
                        query, key, value, g=g, beta=beta,
                        initial_state=pre.to(initial_state), output_final_state=True,
                        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                    )
                else:
                    post = donor["post_state"].to(decay) if self.kind == "post_state" else decay + write
                    output = (post * (q / q.shape[-1] ** 0.5).unsqueeze(-1)).sum(-2)
                    output = output[:, None].to(query.dtype)
                box.update({name: tensor.detach().cpu().clone() for name, tensor in
                            (("pre_state", pre), ("decay", decay), ("write", write),
                             ("delta", delta), ("post_state", post))})
                return output, post if output_final_state else None

            module.causal_conv1d_update = conv
            module.recurrent_gated_delta_rule = kernel
        return self

    def __exit__(self, *unused):
        for module, native, convolution in self.originals:
            module.recurrent_gated_delta_rule = native
            module.causal_conv1d_update = convolution


@torch.inference_mode()
def measure_recurrent(engine, triplet, config):
    layers = config["claim2"]["innovation_layers"]
    contexts, captured, baselines = {}, {}, {}

    def read(context):
        cache, ids, mask = context
        return engine.model(input_ids=ids[:, -1:], attention_mask=mask,
                            past_key_values=clone_cache(cache), use_cache=True,
                            **engine.keep_kw).logits[:, -1]

    for cell in triplet:
        case = cell["case"]
        inputs = engine.inputs([engine.prompt(cell["question"], cell["prefix"])])
        prefix = {"input_ids": inputs.input_ids[:, :-1],
                  "attention_mask": inputs.attention_mask[:, :-1]}
        output = engine.model(**prefix, use_cache=True, **engine.keep_kw)
        contexts[case] = output.past_key_values, inputs.input_ids, inputs.attention_mask
        with RecurrentCapture(engine, layers) as capture:
            baselines[case] = read(contexts[case])
        captured[case] = capture.values
        if any("post_state" not in captured[case].get(layer, {}) for layer in layers):
            raise RuntimeError("The model did not use its single-token recurrent kernel")
    result = []
    for name, recipient, donor, kind, group in recurrent_conditions(config):
        with RecurrentCapture(engine, group, captured[donor], kind):
            logits = read(contexts[recipient])
        result.append((name, recipient, donor, kind, group, logits, baselines[recipient]))
    return result
