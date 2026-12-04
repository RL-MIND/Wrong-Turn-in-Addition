import copy
import torch
from .protocol import candidates, head_correction


def previous_keys(cache, layer):
    if getattr(cache, "is_compileable", False):
        raise ValueError("This adapter requires a dynamic KV cache")
    if hasattr(cache, "layers"):
        keys = cache.layers[layer].keys
    elif hasattr(cache, "key_cache"):
        keys = cache.key_cache[layer]
    else:
        raise ValueError("Unsupported KV cache implementation")
    if keys is None or keys.ndim != 4 or keys.shape[-2] < 1:
        raise ValueError("Missing previous-position cached key")
    return keys[:, :, -1:, :].clone()


class HeadDecoder:
    def __init__(self, engine, spec):
        from .portable import attention_sites

        self.engine = engine
        self.spec = spec
        wanted = {spec.lower_head[0], spec.higher_head[0]}
        self.sites = [
            s for s in attention_sites(engine.model)[1] if s.layer_zero_based + 1 in wanted
        ]
        if {s.layer_zero_based + 1 for s in self.sites} != wanted:
            raise ValueError("Configured routing layers are unavailable")

    @torch.inference_mode()
    def step(self, cache, mask, token, capture):
        from .portable import (
            _slice_sequence,
            _unpack_query_projection,
            _apply_norm,
            _rope_function,
            _apply_rotary_position_embeddings,
        )

        engine = self.engine
        boxes, hidden, handles = {}, {}, []
        old_keys = (
            {s.layer_zero_based: previous_keys(cache, s.layer_zero_based) for s in self.sites}
            if capture
            else {}
        )
        if capture:
            for site in self.sites:
                box = boxes.setdefault(site.layer_zero_based, {})
                for name in ("q", "k"):

                    def projection(module, args, output, box=box, name=name):
                        box[name] = output[:, -1:].detach()

                    handles.append(
                        getattr(site.attention, name + "_proj").register_forward_hook(projection)
                    )

                def attention(module, args, kwargs, box=box):
                    rope = kwargs.get("position_embeddings")
                    if not isinstance(rope, (tuple, list)) or len(rope) < 2:
                        raise ValueError("Attention adapter requires exposed rotary embeddings")
                    box["rope"] = tuple(_slice_sequence(x, 1) for x in rope[:2])

                handles.append(
                    site.attention.register_forward_pre_hook(attention, with_kwargs=True)
                )
            for layer in self.spec.entropy_layers:

                def block(module, args, output, layer=layer):
                    hidden[layer] = (output[0] if isinstance(output, tuple) else output)[:, -1]

                handles.append(engine.layers[layer - 1].register_forward_hook(block))
        new_mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
        try:
            output = engine.model(
                input_ids=torch.tensor([[token]], device=engine.device),
                attention_mask=new_mask,
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
            )
            logits = output.logits[:, -1].float()
            if not torch.isfinite(logits).all():
                raise ValueError("Nonfinite logits")
            entropies, scores = [], {}
            if capture:
                for layer in self.spec.entropy_layers:
                    z = logits if layer == len(engine.layers) else engine.project(hidden[layer])
                    lp = z.log_softmax(-1)
                    entropies.append(float(-(lp.exp() * lp).sum()))
                for site in self.sites:
                    box = boxes[site.layer_zero_based]
                    q = _unpack_query_projection(box["q"], site)
                    k = box["k"].reshape(1, 1, site.num_kv_heads, site.head_dim)
                    q = _apply_norm(getattr(site.attention, "q_norm", None), q).transpose(1, 2)
                    k = _apply_norm(getattr(site.attention, "k_norm", None), k).transpose(1, 2)
                    q, _ = _apply_rotary_position_embeddings(
                        _rope_function(site.attention), q, k, *box["rope"]
                    )
                    previous = old_keys[site.layer_zero_based].to(q.device)
                    if q.shape[1] % previous.shape[1]:
                        raise ValueError("Invalid grouped-query geometry")
                    previous = previous.repeat_interleave(q.shape[1] // previous.shape[1], dim=1)
                    scale = float(getattr(site.attention, "scaling", site.head_dim**-0.5))
                    values = (q[:, :, -1] * previous[:, :, -1]).sum(-1) * scale
                    scores[site.layer_zero_based + 1] = values[0].float().cpu().tolist()
            return {
                "cache": output.past_key_values,
                "mask": new_mask,
                "logits": logits,
                "entropy": entropies,
                "scores": scores,
            }
        finally:
            for handle in handles:
                handle.remove()

    @torch.inference_mode()
    def decode(self, question, correct=True):
        engine = self.engine
        ids = torch.tensor([engine.prompt(question)], device=engine.device)
        mask = torch.ones_like(ids)
        output = engine.model(input_ids=ids, attention_mask=mask, use_cache=True, return_dict=True)
        cache, logits = output.past_key_values, output.logits[:, -1].float()
        tokens, events = [], []
        previous = None
        for position in range(self.spec.answer_length):
            proposal = int(logits.argmax(-1))
            chosen = proposal
            route = "ineligible"
            if (
                correct
                and 1 <= position < self.spec.answer_length - 1
                and proposal in engine.inverse
                and previous in engine.inverse
            ):
                digit = engine.inverse[proposal]
                branches = {
                    d: self.step(copy.deepcopy(cache), mask, engine.ids[d], True)
                    for d in candidates(digit)
                }
                lower_layer, lower_head = self.spec.lower_head
                higher_layer, higher_head = self.spec.higher_head
                low = {d: b["scores"][lower_layer][lower_head] for d, b in branches.items()}
                high = {d: b["scores"][higher_layer][higher_head] for d, b in branches.items()}
                entropies = {d: b["entropy"] for d, b in branches.items()}
                picked, route = head_correction(digit, low, high, entropies)
                chosen = engine.ids[picked]
                selected = branches[picked]
                cache, mask, logits = selected["cache"], selected["mask"], selected["logits"]
                del branches, selected
            elif chosen not in engine.eos and position < self.spec.answer_length - 1:
                selected = self.step(cache, mask, chosen, False)
                cache, mask, logits = selected["cache"], selected["mask"], selected["logits"]
            tokens.append(engine.tok.decode([chosen]))
            events.append(
                {"position": position, "proposal_id": proposal, "chosen_id": chosen, "route": route}
            )
            previous = chosen
            if chosen in engine.eos:
                tokens.extend([""] * (self.spec.answer_length - len(tokens)))
                break
        return {"tokens": tokens, "events": events}
