"""Memory-efficient token losses over a 152k vocab: logits are produced chunk-by-chunk from hidden
states and recomputed in backward (checkpoint), so peak memory is O(chunk * V), not O(T * V)."""
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _chunk_loss(h, W, targets, mask, t_h, t_W, kind, temp):
    logits = (h @ W.T).float() / temp
    logp = F.log_softmax(logits, -1)
    out = {}
    if kind in ("ce", "ce+fkl"):
        nll = -logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        out["loss"] = (nll * mask).sum()
    if t_h is not None:
        with torch.no_grad():
            t_logp = F.log_softmax((t_h @ t_W.T).float() / temp, -1)
        p = logp.exp()
        if kind in ("fkl", "ce+fkl"):  # KL(teacher || student): mode-covering, off-policy KD
            kl = (t_logp.exp() * (t_logp - logp)).sum(-1)
        elif kind == "rkl":            # KL(student || teacher): mode-seeking, on-policy distillation
            kl = (p * (logp - t_logp)).sum(-1)
        else:
            kl = None
        if kl is not None:
            out["loss"] = out.get("loss", 0) + (kl * mask).sum()
            out["kl"] = (kl.detach() * mask).sum()
        out["ent"] = (-(p * logp).sum(-1).detach() * mask).sum()
    return out


def chunked_token_loss(h, W, targets, mask, t_h=None, t_W=None, kind="ce", temp=1.0, chunk=4096):
    """h: [N, d] student hidden (flattened valid positions), W: [V, d]. targets/mask: [N].
    Returns dict of *summed* quantities (divide by mask.sum() outside)."""
    tot = {}
    for s in range(0, h.shape[0], chunk):
        e = s + chunk
        args = (h[s:e], W, targets[s:e], mask[s:e],
                None if t_h is None else t_h[s:e], t_W, kind, temp)
        o = checkpoint(_chunk_loss_tuple, *args, use_reentrant=False)
        for k, v in zip(("loss", "kl", "ent"), o):
            tot[k] = tot.get(k, 0) + v
    return tot


def _chunk_loss_tuple(h, W, targets, mask, t_h, t_W, kind, temp):
    o = _chunk_loss(h, W, targets, mask, t_h, t_W, kind, temp)
    z = h.new_zeros((), dtype=torch.float32)
    return o.get("loss", z), o.get("kl", z), o.get("ent", z)
