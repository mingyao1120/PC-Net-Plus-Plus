import json
from pathlib import Path

import torch
import torch.nn.functional as F

from qv_windows import replace_repeats

INVENTORY_SIZE = 8
SETTINGS = json.loads((Path(__file__).resolve().parents[1] / 'configs/transfer.json').read_text())


def clone_tensors(value):
    if torch.is_tensor(value):
        return value.clone()
    if isinstance(value, dict):
        return {key: clone_tensors(item) for key, item in value.items()}
    return value


def interval_iou(first, second):
    intersection = (torch.minimum(first[..., 1], second[..., 1]) -
                    torch.maximum(first[..., 0], second[..., 0])).clamp_min(0)
    union = (torch.maximum(first[..., 1], second[..., 1]) -
             torch.minimum(first[..., 0], second[..., 0])).clamp_min(1e-8)
    return intersection / union


def gather_windows(center, width):
    return torch.stack(((center - width / 2).clamp(0, 1),
                        (center + width / 2).clamp(0, 1)), dim=-1)


def anchor_grid(top1):
    width = (top1[:, 1] - top1[:, 0]).clamp_min(1e-4)
    center = top1.mean(dim=1)
    specs = ((0., 1.), (-.15, 1.), (.15, 1.), (-.30, 1.),
             (.30, 1.), (0., .8), (0., 1.2), (0., 1.5))
    values = []
    for shift, scale in specs:
        new_width = (width * scale).clamp_max(1)
        new_center = (center + shift * width).maximum(new_width / 2)
        new_center = new_center.minimum(1 - new_width / 2)
        values.append(torch.stack((new_center - new_width / 2,
                                   new_center + new_width / 2), dim=-1))
    return torch.stack(values, dim=1)


def pad_inventory(inventory):
    if inventory.size(1) == INVENTORY_SIZE:
        return inventory
    if inventory.size(1) > INVENTORY_SIZE:
        return inventory[:, :INVENTORY_SIZE]
    repeats = [i % inventory.size(1) for i in range(INVENTORY_SIZE)]
    return inventory[:, repeats]


class ReconstructionCapture:
    def __init__(self, module):
        self.module = module
        self.original = module.forward
        self.calls = []

    def __enter__(self):
        def wrapped(*args, **kwargs):
            if kwargs.get("decoding") == 2 and kwargs.get("gauss_weight") is not None:
                self.calls.append((args, dict(kwargs)))
            return self.original(*args, **kwargs)
        self.module.forward = wrapped
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.module.forward = self.original


def matching_call(calls, target_weight):
    target = target_weight / target_weight.max(
        dim=-1, keepdim=True).values.clamp_min(1e-6)
    for args, kwargs in calls:
        weight = kwargs["gauss_weight"]
        if weight.shape != target.shape:
            continue
        normalized = weight / weight.max(
            dim=-1, keepdim=True).values.clamp_min(1e-6)
        if torch.allclose(normalized, target, atol=1e-6, rtol=1e-5):
            return args, kwargs, weight
    raise RuntimeError("native positive reconstruction call was not captured")


def reconstruction_losses(evidence, cal_nll):
    batch_size, count = evidence["center"].shape
    ids = evidence["words_id"].unsqueeze(1).expand(-1, count, -1)
    mask = evidence["words_mask"].unsqueeze(1).expand(-1, count, -1)
    factual, _ = cal_nll(
        evidence["words_logit"], ids.reshape(batch_size * count, -1),
        mask.reshape(batch_size * count, -1))
    deleted, _ = cal_nll(
        evidence["counterfactual_deletion_words_logit"],
        ids.reshape(batch_size * count, -1),
        mask.reshape(batch_size * count, -1))
    return factual.view(batch_size, count), deleted.view(batch_size, count)


def normalize(w):
    return w / w.amax(-1, keepdim=True).clamp_min(1e-6)


def cnm_inputs(model, batch):
    features = model.frame_fc(batch['frames_feat'])
    words = batch['words_feat'].clone()
    words[:, 0] = model.start_vec
    pos = model.word_pos_encoder(words)
    text, _ = model._mask_words(model.word_fc(words), batch['words_len'], weights=batch['weights'])
    def mask(x, lengths):
        return (torch.arange(x.size(1), device=x.device)[None] < lengths[:, None]).byte()
    idx = torch.linspace(0, features.size(1)-1, steps=features.size(1)//4).long()
    args = (features[:, idx], mask(features, batch['frames_len'])[:, idx],
            (text + pos)[:, :-1], mask(words, batch['words_len'] + 1)[:, :-1])
    return [v.repeat_interleave(8, 0) for v in args]


def _single_windows(windows, factual, deleted, cfg):
    score = factual - cfg['lambda'] * deleted
    raw = gather_windows(windows.mean(-1), windows[..., 1] - windows[..., 0])
    order = score.argsort(dim=-1)
    ranked_score = score.gather(1, order)
    windows = raw.gather(1, order.unsqueeze(-1).expand(-1, -1, 2))
    top = windows[:, :2]
    anchor = top[:, :1]
    intersection = (torch.minimum(anchor[..., 1], top[..., 1]) -
                    torch.maximum(anchor[..., 0], top[..., 0])).clamp_min(0)
    union = (torch.maximum(anchor[..., 1], top[..., 1]) -
             torch.minimum(anchor[..., 0], top[..., 0])).clamp_min(1e-6)
    valid = intersection / union >= 0.1
    weight = F.softmax(
        -(ranked_score[:, :2] - ranked_score[:, :1]) / 0.5, dim=-1)
    weight = weight * valid.to(weight.dtype)
    weight = weight / weight.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    target = (top * weight.unsqueeze(-1)).sum(dim=1)
    alpha = cfg["boundary_alpha"]
    windows[:, 0] = ((1 - alpha) * windows[:, 0] + alpha * target).clamp(0, 1)
    return windows


def _qv_outputs(cfg, windows, weights, inside, deleted, delete):
    gain = deleted - inside
    centered = gain - gain.sort(1).values[:, 3:4]
    scale = (1.4826 * centered.abs().sort(1).values[:, 3:4]).clamp_min(1e-4)
    importance = torch.softmax(centered / scale / cfg['saliency_temperature'], dim=1)
    curve = torch.einsum('bp,bpt->bt', importance, weights)
    highlights = F.interpolate(curve[:, None], size=75, mode='linear', align_corners=True)[:, 0].sigmoid()
    row = torch.arange(len(windows), device=inside.device)
    selected = torch.zeros_like(inside, dtype=torch.bool)
    last = inside.argmin(1)
    order = [last]
    union = weights[row, last]
    for step in range(7):
        selected[row, last] = True
        extended = torch.maximum(union[:, None], weights)
        scores = delete(extended, cfg['deletion_power']) if step < 6 else inside
        last = scores.masked_fill(selected, -torch.inf).argmax(1)
        order.append(last)
        union = extended[row, last]
    order = torch.stack(order, dim=1)
    return windows.gather(1, order[..., None].expand(-1, -1, 2)), highlights


def _groups(method, model, out, size):
    """Map native proposals to (intervals, response, factual logits) groups."""
    if method == 'pps':
        for key in model.pos_mask_list:
            windows = torch.stack((out['prop_lefts'][key], out['prop_rights'][key]), -1)
            yield windows.reshape(size, -1, 2), out['prop_weights'][key], out['words_logits'][key]
    else:
        windows = gather_windows(out['center'].reshape(size, -1), out['width'].reshape(size, -1))
        yield windows, out['gauss_weight'], out.get('words_logit')


@torch.no_grad()
def transfer(dataset, method, model, nll, batch, shared=None):
    """Return ranked CPR windows and optional QVHighlights saliency."""
    cfg = SETTINGS[dataset][method]
    qv = dataset == 'qvhighlights'
    if model.training or (shared is not None) != (cfg['scorer'] == 'shared'):
        raise ValueError('Check eval mode and the configured scorer')
    size = batch['words_id'].size(0)
    pps = method == 'pps'
    trans = model.trans_reconstructor if pps else model.trans
    with ReconstructionCapture(trans) as capture:
        out = model(epoch=0, **clone_tensors(batch))

    grid = cfg['source'] == 'grid'
    if grid:
        original = gather_windows(out['center'].view(size), out['width'].view(size))
        raw = anchor_grid(original)
        if shared is not None:
            inside, deleted = shared(raw, cfg['deletion_power'])
            return _single_windows(raw, inside, deleted, cfg), None
        args = cnm_inputs(model, batch)
        ids, mask = batch['words_id'], args[3][::8]
        calls = [(args, dict(decoding=2, need_weight=True), None)]
        groups = [(raw, None, None)]
    else:
        ids, mask = out['words_id'], out['words_mask']
        groups = list(_groups(method, model, out, size))
        raw = torch.cat([g[0] for g in groups], dim=1)
        calls = [matching_call(capture.calls, weight) for _, weight, _ in groups]

    # Keep each native decoder call aligned with its own candidates.
    if qv:
        windows, changed = replace_repeats(raw.clamp(0, 1))
        gaussian = model.generate_gauss_mask if pps else model.generate_gauss_weight
    else:
        windows = pad_inventory(raw)
    head = model.fc_rec if grid else model.fc_comp
    counts = [g[0].size(1) for g in groups]
    responses, valid = [], []
    offset = 0
    for (args, _, captured), (_, response, _), count in zip(calls, groups, counts):
        length = args[0].size(1)
        if qv:
            part = windows[:, offset:offset+count]
            new = gaussian(length, part.mean(-1).flatten(),
                           (part[..., 1] - part[..., 0]).flatten())
            use = changed[:, offset:offset+count].reshape(-1, 1)
            response = new if grid else torch.where(use, new, response)
        else:
            response = captured
            valid.append(args[1].reshape(size, count, length))
        responses.append(response.reshape(size, count, length))
        offset += count
    responses = torch.cat(responses, dim=1)
    weights = normalize(responses)
    frame_mask = None if qv else torch.cat(valid, dim=1)

    def losses(views=None):
        parts = []
        for i, count in enumerate(counts):
            if views is None:
                logits = groups[i][2]
            else:
                args, kwargs, _ = calls[i]
                w = views[i].reshape(size * count, -1)
                h = trans(*args, **dict(kwargs, gauss_weight=w))[1]
                logits = head(h)
                if pps:
                    logits = logits[:, :-2]
            targets = [t.repeat_interleave(count, 0) for t in (ids, mask)]
            if not qv:
                logits = logits.contiguous()
            parts.append(nll(logits, *targets)[0].reshape(size, count))
        return torch.cat(parts, dim=1)

    def delete(union, power):
        view = (1 - union).clamp_min(0).pow(power)
        if frame_mask is not None:
            view = view * frame_mask.to(view.dtype)
        return losses(normalize(view).split(counts, dim=1))

    inside = losses(responses.split(counts, dim=1) if qv else None)
    deleted = delete(weights, cfg['hd_deletion_power'] if qv else cfg['deletion_power'])
    if qv:
        return _qv_outputs(cfg, windows, weights, inside, deleted, delete)
    ranked = _single_windows(windows, pad_inventory(inside), pad_inventory(deleted), cfg)
    return ranked, None
