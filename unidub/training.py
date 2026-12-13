"""Scorer fitting and checkpoint selection. Each split already resides on the target device."""
import torch
from .model import build, objective

KEYS = ("unit_feat", "unit_score", "unit_valid", "unit_geom", "text_feat")


@torch.no_grad()
def scores(net, data):
    net.eval()
    return torch.cat(
        [
            net(**{k: data[k][i : i + 512] for k in KEYS})
            for i in range(0, len(data["unit_score"]), 512)
        ]
    )


def fit(kind, data, idx, seed, width, val=None, epochs=15):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    dim = data["unit_feat"].shape[-1]
    net = build(kind, dim, width).to(data["unit_score"].device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    rng = torch.Generator().manual_seed(seed)
    history = []
    best = None
    for epoch in range(1, epochs + 1):
        net.train()
        for batch in idx[torch.randperm(len(idx), generator=rng)].split(256):
            batch = batch.to(data["unit_score"].device)
            args = {k: data[k][batch] for k in KEYS}
            score, aux = net(**args, training_outputs=True)
            loss = objective(score, aux, data["iou"][batch], args["unit_valid"])
            if not torch.isfinite(loss):
                raise FloatingPointError((kind, seed, epoch))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if val is not None:
            b = scores(net, val).argmax(1)
            quality = val["iou"].gather(1, b[:, None])
            key = (int((quality >= 0.5).sum()), float(quality.mean()))
            history.append(key)
            if best is None or key > best:
                best = key
                state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    if val is not None:
        net.load_state_dict(state)
    return net, history
