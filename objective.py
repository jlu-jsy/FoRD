"""FoRD objective. Each step has its own (possibly different) action space."""
import torch
import torch.nn.functional as F


def symmetric_kl(x, y, temperature=1., stop_target=False):
    lp, lq = (F.log_softmax(z / temperature, dim=-1) for z in (x, y))
    p, q = lp.exp(), lq.exp()
    if stop_target:
        # Compatibility with the supplied training snapshot.
        kl = F.kl_div(lp, q.detach(), reduction="sum") + F.kl_div(lq, p.detach(), reduction="sum")
    else:
        kl = ((p - q) * (lp - lq)).sum()
    return 0.5 * temperature**2 * kl


def focused_terms(x, y, gold, k, tau, margin, legacy=False):
    """Return KL, gold NLL, margin loss and the signed gold log-probability gap."""
    k = min(k, x.numel())
    indices = torch.unique(torch.cat((x.topk(k).indices, y.topk(k).indices, gold.view(1))))
    kl = symmetric_kl(x[indices], y[indices], tau, legacy)
    px, py = (F.log_softmax(z, dim=-1)[gold] for z in (x, y))
    scores = (x + y) / (2 * tau)
    wrong = scores.scatter(0, gold.view(1), -torch.inf).max()
    hinge = F.relu(wrong - scores[gold] + margin)
    return kl, -(px + py) / 2, hinge, px - py


def training_loss(view1, view2, labels, mask, cfg):
    """Reduce over valid steps of each trajectory, including termination."""
    legacy = cfg['objective'] == 'legacy'
    mode = cfg['rdrop_mode']
    ce, local, paths = [], [], []
    lengths = mask.sum(0).tolist()
    if not lengths or min(lengths) < 1:
        raise ValueError("Each trajectory must have at least one valid step.")
    for i, length in enumerate(lengths):
        gaps = []
        for t in range(length):
            x = view1[t][i]
            gold = labels[t][i].argmax().to(x.device)
            loss = F.cross_entropy(x, gold, label_smoothing=cfg['label_smoothing'])
            ce.append(loss if legacy else loss / length)
            if view2 is None:
                continue
            y = view2[t][i]
            if mode == 'standard':
                local.append(symmetric_kl(x, y))
                continue
            k = x.numel() if mode == 'full' else cfg['focused_topk']
            kl, nll, hinge, gap = focused_terms(
                x, y, gold, k, cfg['focused_temperature'], cfg['focused_margin'], legacy)
            weight = 1 + cfg['focused_first_step_boost'] if t == 0 else 1
            step = (cfg['focused_topk_weight'] * kl + cfg['focused_gold_weight'] * nll
                    + cfg['focused_margin_weight'] * hinge)
            local.append(weight * step if legacy else weight * step / length)
            gaps.append(gap)
        if gaps:
            denom = length ** cfg['focused_path_length_penalty']
            paths.append((torch.stack(gaps).sum() / denom).square())
    batch = len(lengths)
    supervised = torch.stack(ce).sum() / (mask.numel() if legacy else batch)
    if not local:
        return supervised
    reg = torch.stack(local).sum() / (len(local) if legacy or mode == 'standard' else batch)
    if paths:
        reg = reg + cfg['focused_path_weight'] * torch.stack(paths).mean()
    return supervised + cfg['rdrop_alpha'] * reg
