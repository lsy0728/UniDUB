"""Frozen, pre-ranked candidate caches. Labels never enter the scorer."""
from pathlib import Path
import numpy as np
import torch
from .geometry import aligned_iou_cxcywh

HOSTS = ("gdino", "gagent", "propvg", "piza", "mdetr", "pccf")
WIDTHS = {256: 320, 64: 620, 27: 835}


def load(path, host, device, depth=10, labeled=True, groups=False):
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        d = {}
        for name in ("unit_score", "unit_geom", "unit_feat", "unit_valid"):
            dtype = torch.bool if name == "unit_valid" else torch.float32
            d[name] = torch.as_tensor(z[name][:, :depth].copy(), dtype=dtype, device=device)
        n, k = d["unit_score"].shape
        if not n or not 1 <= depth == k or not d["unit_valid"].any(1).all():
            raise ValueError("Empty data, insufficient depth or a row with no valid candidate")
        tok = z["text_feat"]
        if tok.ndim == 3:
            valid = z["text_mask"].astype(bool)
            if host == "gdino":
                valid = ~valid
            if valid.shape != tok.shape[:2] or not valid.any(1).all():
                raise ValueError("Invalid text mask. Check the host and its mask polarity")
            if host in ("pccf", "gdino"):
                chunks = []
                for j in range(0, n, 256):
                    t, v = tok[j : j + 256], valid[j : j + 256]
                    chunks.append((t * v[:, :, None]).sum(1) / v.sum(1, keepdims=True))
                tok = np.concatenate(chunks)
            else:
                tok = torch.as_tensor(tok, device=device, dtype=torch.float32)
                v = torch.as_tensor(valid, device=device)
                tok = (tok * v[..., None]).sum(1) / v.sum(1, keepdim=True)
        d["text_feat"] = torch.as_tensor(tok, device=device, dtype=torch.float32)
        if (
            d["unit_geom"].shape != (n, k, 4)
            or d["unit_valid"].shape != (n, k)
            or d["unit_feat"].shape != (n, k, d["unit_feat"].shape[-1])
            or d["text_feat"].shape != (n, d["unit_feat"].shape[-1])
        ):
            raise ValueError("Incompatible feature, mask or box shapes")
        if labeled:
            gt = torch.as_tensor(z["gt_geom"], device=device, dtype=torch.float32)
            if gt.shape != (n, 4):
                raise ValueError("Expected gt_geom [N,4]")
            d["iou"] = aligned_iou_cxcywh(d["unit_geom"], gt)
        if any(not torch.isfinite(x).all() for x in d.values()):
            raise ValueError("Expected finite values, including padding")
        images = None
        sidecar = path.with_suffix(".images.txt")
        if sidecar.is_file():
            images = np.asarray(sidecar.read_text(encoding="utf-8-sig").splitlines())
        elif "image_ids" in z:
            images = z["image_ids"].astype(str)
        elif "filename" in z:
            images = np.array([Path(x).stem for x in z["filename"].astype(str)])
        if groups and images is None:
            raise ValueError(f"Provide image_ids or {sidecar} for image-grouped cross-fitting")
        if images is not None and (images.shape != (n,) or not np.all(np.char.strip(images) != "")):
            raise ValueError("Need one nonempty image ID per row")
    return d, images
