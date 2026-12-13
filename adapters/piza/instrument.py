"""Insert only the UniDUB feature taps into a compatible PIZA detector copy."""
import argparse
from pathlib import Path
from textwrap import indent

TAP_0 = r"""
# ---- UniDUB-V5 forward feature cache BEGIN ----
try:
    import torch as _v5_torch
    self._v5_last_head_inputs_dict = head_inputs_dict
    _v5_text_feat = None
    if isinstance(head_inputs_dict, dict):
        for _v5_k in ['memory_text', 'text_feats', 'text_feat', 'text_token_feats', 'text_embed', 'text_embeds', 'language_feats']:
            _v5_v = head_inputs_dict.get(_v5_k, None)
            if isinstance(_v5_v, _v5_torch.Tensor):
                if _v5_v.ndim == 3:
                    _v5_text_feat = _v5_v[0].mean(dim=0).detach().cpu().float().tolist()
                    break
                if _v5_v.ndim == 2:
                    _v5_text_feat = _v5_v[0].detach().cpu().float().tolist()
                    break
    self._v5_last_text_feat = _v5_text_feat
except Exception as _v5_e:
    self._v5_last_text_feat = None
    print('[UniDUB-V5][text feature cache failed]', repr(_v5_e))
# ---- UniDUB-V5 forward feature cache END ----
"""

TAP_1 = r"""
# ---- UniDUB-V5 forward feature cache BEGIN ----
try:
    import torch as _v5_torch
    self._v5_last_head_inputs_dict = head_inputs_dict
    _v5_text_feat = None
    if isinstance(head_inputs_dict, dict):
        for _v5_k in ['memory_text', 'text_feats', 'text_feat', 'text_token_feats', 'text_embed', 'text_embeds', 'language_feats']:
            _v5_v = head_inputs_dict.get(_v5_k, None)
            if isinstance(_v5_v, _v5_torch.Tensor):
                if _v5_v.ndim == 3:
                    _v5_text_feat = _v5_v[0].mean(dim=0).detach().cpu().float().tolist()
                    break
                if _v5_v.ndim == 2:
                    _v5_text_feat = _v5_v[0].detach().cpu().float().tolist()
                    break
    self._v5_last_text_feat = _v5_text_feat
except Exception as _v5_e:
    self._v5_last_text_feat = None
    print('[UniDUB-V5][text feature cache failed]', repr(_v5_e))
# ---- UniDUB-V5 forward feature cache END ----
"""

TAP_2 = r"""
# ---- UniDUB-V5 forward feature cache BEGIN ----
try:
    import torch as _v5_torch
    self._v5_last_img_feats = visual_feats
    _v5_obj = visual_feats
    _v5_feat_map = None
    if isinstance(_v5_obj, (list, tuple)):
        for _v5_t in _v5_obj:
            if isinstance(_v5_t, _v5_torch.Tensor) and _v5_t.ndim == 4:
                _v5_feat_map = _v5_t
                break
    elif isinstance(_v5_obj, _v5_torch.Tensor) and _v5_obj.ndim == 4:
        _v5_feat_map = _v5_obj
    self._v5_last_feat_map = _v5_feat_map
except Exception as _v5_e:
    self._v5_last_feat_map = None
    print('[UniDUB-V5][forward feature cache failed]', repr(_v5_e))
# ---- UniDUB-V5 forward feature cache END ----
"""

TAP_3 = r"""
# ---- UniDUB-V5 PIZA topM host-native feature collector BEGIN ----
try:
    import os as _v5_os
    import json as _v5_json
    import torch as _v5_torch
    import torch.nn.functional as _v5_F

    def _v5_to_py(x):
        if x is None:
            return None
        if isinstance(x, _v5_torch.Tensor):
            return x.detach().cpu().tolist()
        if isinstance(x, (int, float, str, bool)):
            return x
        if isinstance(x, (list, tuple)):
            return [_v5_to_py(v) for v in x]
        if isinstance(x, dict):
            return {str(k): _v5_to_py(v) for k, v in x.items()}
        return str(x)

    def _v5_pick_feature_map():
        # Prefer local img_feats from the PIZA/GDINO forward process.
        _obj = locals().get("img_feats", None)
        if _obj is None:
            _obj = locals().get("visual_feats", None)
        if _obj is None:
            _obj = locals().get("mlvl_feats", None)

        if isinstance(_obj, (list, tuple)):
            for _t in _obj:
                if isinstance(_t, _v5_torch.Tensor) and _t.ndim == 4:
                    return _t
        if isinstance(_obj, _v5_torch.Tensor) and _obj.ndim == 4:
            return _obj
        return None

    def _v5_pick_text_feat():
        # Try to hook pooled text feature from GroundingDINO/PIZA transformer inputs.
        _hd = locals().get("head_inputs_dict", None)
        if not isinstance(_hd, dict):
            return None

        _candidate_keys = [
            "memory_text",
            "text_feats",
            "text_feat",
            "text_token_feats",
            "text_embed",
            "text_embeds",
            "language_feats",
        ]

        for _k in _candidate_keys:
            _v = _hd.get(_k, None)
            if not isinstance(_v, _v5_torch.Tensor):
                continue

            # [B, L, C]
            if _v.ndim == 3:
                _mask = None
                for _mk in ["text_token_mask", "text_mask", "token_mask"]:
                    if _mk in _hd and isinstance(_hd[_mk], _v5_torch.Tensor):
                        _mask = _hd[_mk]
                        break

                _x = _v[0]
                if _mask is not None:
                    _m = _mask[0].bool()
                    # Some code uses True as padding. If all invalid, fallback.
                    if _m.ndim == 1 and _m.numel() == _x.shape[0]:
                        if _m.float().mean() > 0.8:
                            _m = ~_m
                        if _m.any():
                            return _x[_m].mean(dim=0).detach().cpu().float().tolist()

                return _x.mean(dim=0).detach().cpu().float().tolist()

            # [B, C]
            if _v.ndim == 2:
                return _v[0].detach().cpu().float().tolist()

        return None

    def _v5_current_crop_box_py(_bbox_history_py, _img_w, _img_h):
        # bbox_history usually looks like [[[0,0,W,H], [x,y,w,h], ...]]
        try:
            _h = _bbox_history_py
            if isinstance(_h, list) and len(_h) > 0 and isinstance(_h[0], list):
                # batched history
                if len(_h[0]) > 0 and isinstance(_h[0][0], list):
                    _h = _h[0]
            if isinstance(_h, list) and len(_h) > 0:
                _last = _h[-1]
                if isinstance(_last, list) and len(_last) >= 4:
                    return [float(_last[0]), float(_last[1]), float(_last[2]), float(_last[3])]
        except Exception:
            pass
        return [0.0, 0.0, float(_img_w), float(_img_h)]

    def _v5_roi_pool_from_feature(_feat, _bbox_orig_xyxy, _crop_xywh, _input_w, _input_h):
        # _feat: [1, C, Hf, Wf], bbox is mapped-back original-image xyxy.
        # Convert original coords -> current crop input coords -> feature map coords.
        if _feat is None or not isinstance(_feat, _v5_torch.Tensor) or _feat.ndim != 4:
            return None

        _feat0 = _feat[0]  # [C,Hf,Wf]
        _C, _Hf, _Wf = int(_feat0.shape[0]), int(_feat0.shape[1]), int(_feat0.shape[2])

        _cx, _cy, _cw, _ch = [float(v) for v in _crop_xywh]
        _cw = max(_cw, 1.0)
        _ch = max(_ch, 1.0)

        _x1, _y1, _x2, _y2 = [float(v) for v in _bbox_orig_xyxy]

        # original -> current resized input
        _lx1 = (_x1 - _cx) / _cw * float(_input_w)
        _ly1 = (_y1 - _cy) / _ch * float(_input_h)
        _lx2 = (_x2 - _cx) / _cw * float(_input_w)
        _ly2 = (_y2 - _cy) / _ch * float(_input_h)

        # input -> feature map
        _fx1 = int(max(0, min(_Wf - 1, round(_lx1 / max(float(_input_w), 1.0) * _Wf))))
        _fy1 = int(max(0, min(_Hf - 1, round(_ly1 / max(float(_input_h), 1.0) * _Hf))))
        _fx2 = int(max(0, min(_Wf, round(_lx2 / max(float(_input_w), 1.0) * _Wf))))
        _fy2 = int(max(0, min(_Hf, round(_ly2 / max(float(_input_h), 1.0) * _Hf))))

        if _fx2 <= _fx1:
            _fx2 = min(_Wf, _fx1 + 1)
        if _fy2 <= _fy1:
            _fy2 = min(_Hf, _fy1 + 1)

        _roi = _feat0[:, _fy1:_fy2, _fx1:_fx2]
        if _roi.numel() == 0:
            _vec = _feat0.mean(dim=(1, 2))
        else:
            _vec = _roi.mean(dim=(1, 2))

        return _vec.detach().cpu().float().tolist()

    _v5_ds = batch_data_samples[0] if batch_data_samples is not None and len(batch_data_samples) > 0 else None
    _v5_meta = getattr(_v5_ds, "metainfo", {}) if _v5_ds is not None else {}

    _v5_input_h = int(batch_inputs.shape[-2])
    _v5_input_w = int(batch_inputs.shape[-1])

    _v5_img_h = int(_v5_meta.get("ori_shape", [_v5_input_h, _v5_input_w])[0]) if _v5_meta else _v5_input_h
    _v5_img_w = int(_v5_meta.get("ori_shape", [_v5_input_h, _v5_input_w])[1]) if _v5_meta else _v5_input_w

    _v5_gt_xyxy = None
    try:
        if hasattr(_v5_ds, "gt_instances") and hasattr(_v5_ds.gt_instances, "bboxes"):
            if len(_v5_ds.gt_instances.bboxes) > 0:
                _v5_gt_xyxy = _v5_ds.gt_instances.bboxes[0].detach().cpu().float().tolist()
    except Exception:
        _v5_gt_xyxy = None

    _v5_topm = int(_v5_os.environ.get("V5_PIZA_TOPM", "50"))
    _v5_boxes = _results_list[0].bboxes
    _v5_scores = getattr(_results_list[0], "scores", None)
    _v5_num = min(int(len(_v5_boxes)), _v5_topm)

    try:
        _v5_eos = _v5_to_py(eos)
    except Exception:
        _v5_eos = None

    _v5_bbox_history_py = _v5_to_py(bbox_history)
    _v5_crop_xywh = _v5_current_crop_box_py(_v5_bbox_history_py, _v5_img_w, _v5_img_h)
    _v5_feat_map = _v5_pick_feature_map()
    if _v5_feat_map is None:
        try:
            _v5_feat_map = getattr(self, "_v5_last_feat_map", None)
        except Exception:
            _v5_feat_map = None

    _v5_text_feat = _v5_pick_text_feat()
    if _v5_text_feat is None:
        try:
            _v5_text_feat = getattr(self, "_v5_last_text_feat", None)
            if isinstance(_v5_text_feat, _v5_torch.Tensor):
                _v5_text_feat = _v5_text_feat.detach().cpu().float().tolist()
        except Exception:
            _v5_text_feat = None


    _v5_sample_uid = (
        _v5_meta.get("img_path", None)
        or _v5_meta.get("ori_filename", None)
        or _v5_meta.get("filename", None)
        or _v5_meta.get("img_id", None)
        or f"sample_{id(_v5_ds)}"
    )

    if "zoom_records" not in locals():
        zoom_records = []

    _v5_out = _v5_os.environ.get("V5_PIZA_ZOOM_JSONL", "")
    if _v5_out:
        _v5_os.makedirs(_v5_os.path.dirname(_v5_out), exist_ok=True)

    for _v5_rank in range(_v5_num):
        _v5_bbox_xyxy = _v5_boxes[_v5_rank].detach().cpu().float().tolist()

        _v5_score = 0.0
        try:
            if _v5_scores is not None and len(_v5_scores) > _v5_rank:
                _v5_score = float(_v5_scores[_v5_rank].detach().cpu())
        except Exception:
            _v5_score = 0.0

        _v5_unit_feat = _v5_roi_pool_from_feature(
            _v5_feat_map,
            _v5_bbox_xyxy,
            _v5_crop_xywh,
            _v5_input_w,
            _v5_input_h,
        )

        _v5_record = {
            "sample_uid": str(_v5_sample_uid) + "|pyid=" + str(id(_v5_ds)),
            "step": int(pred_step),
            "rank": int(_v5_rank),
            "is_path_top1": bool(_v5_rank == 0),
            "unit_kind": "piza_step_topm_hostfeat_box",
            "bbox_xyxy": _v5_bbox_xyxy,
            "score": _v5_score,
            "unit_feat": _v5_unit_feat,
            "text_feat": _v5_text_feat,
            "eos": _v5_eos,
            "bbox_history_before": _v5_bbox_history_py,
            "current_crop_xywh": _v5_crop_xywh,
            "img_w": _v5_img_w,
            "img_h": _v5_img_h,
            "input_w": _v5_input_w,
            "input_h": _v5_input_h,
            "gt_xyxy": _v5_gt_xyxy,
            "metainfo": _v5_to_py({
                "img_path": _v5_meta.get("img_path", None),
                "ori_shape": _v5_meta.get("ori_shape", None),
                "img_shape": _v5_meta.get("img_shape", None),
                "scale_factor": _v5_meta.get("scale_factor", None),
                "batch_input_shape": _v5_meta.get("batch_input_shape", None),
                "unit_feat_source": "piza_forward_img_feats_roi_mean",
                "text_feat_source": "piza_head_inputs_dict_text_pool",
            }),
        }

        zoom_records.append(_v5_record)
        if _v5_out:
            with open(_v5_out, "a", encoding="utf-8") as _f:
                _f.write(_v5_json.dumps(_v5_record, ensure_ascii=False) + "\n")

    try:
        _results_list[0].v5_zoom_records = zoom_records
    except Exception:
        pass

except Exception as _v5_e:
    print("[UniDUB-V5][PIZA hostfeat collector failed]", repr(_v5_e))
# ---- UniDUB-V5 PIZA topM host-native feature collector END ----
"""

ANCHORS = [
    "return head_inputs_dict, eos",
    "return head_inputs_dict",
    "visual_feats = self.extract_feat(batch_inputs)",
    "crop_box = _results_list[0].bboxes[0]",
]


def instrument(source):
    if "# ---- UniDUB-V5" in source:
        raise ValueError("Already instrumented")
    lines = source.splitlines(keepends=True)
    for i, (anchor, tap) in enumerate(zip(ANCHORS, (TAP_0, TAP_1, TAP_2, TAP_3))):
        matches = [j for j, line in enumerate(lines) if line.strip() == anchor]
        if len(matches) != 1:
            raise ValueError(f"Expected one exact anchor in the host implementation: {anchor}")
        j = matches[0]
        prefix = lines[j][: len(lines[j]) - len(lines[j].lstrip())]
        lines.insert(j + (i >= 2), indent(tap.lstrip("\n"), prefix))
    result = "".join(lines)
    compile(result, "instrumented", "exec")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("destination", type=Path)
    a = ap.parse_args()
    result = instrument(a.source.read_text(encoding="utf8"))
    with a.destination.open("x", encoding="utf8") as f:
        f.write(result)
