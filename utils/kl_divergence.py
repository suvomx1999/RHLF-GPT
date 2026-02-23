import torch


def kl_divergence_with_logits(
    logits_p,
    logits_q,
    mask=None,
):
    log_probs_p = torch.log_softmax(logits_p, dim=-1)
    log_probs_q = torch.log_softmax(logits_q, dim=-1)
    probs_p = log_probs_p.exp()
    kl = (probs_p * (log_probs_p - log_probs_q)).sum(dim=-1)
    if mask is not None:
        kl = kl * mask
        denom = mask.sum()
        denom = torch.clamp(denom, min=1.0)
        return kl.sum() / denom
    return kl.mean()
