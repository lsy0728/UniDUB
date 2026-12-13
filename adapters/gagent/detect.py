import argparse
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Set


ALIASES = {
    "airplane": "airplane",
    "airport": "airport",
    "baseball field": "baseballfield",
    "baseballfield": "baseballfield",
    "basketball court": "basketballcourt",
    "basketballcourt": "basketballcourt",
    "bridge": "bridge",
    "chimney": "chimney",
    "dam": "dam",
    "expressway service area": "expressway-service-area",
    "expressway-service-area": "expressway-service-area",
    "service area": "expressway-service-area",
    "expressway toll station": "expressway-toll-station",
    "expressway-toll-station": "expressway-toll-station",
    "toll station": "expressway-toll-station",
    "golf field": "golffield",
    "golffield": "golffield",
    "ground track field": "groundtrackfield",
    "groundtrackfield": "groundtrackfield",
    "track field": "groundtrackfield",
    "harbor": "harbor",
    "overpass": "overpass",
    "ship": "ship",
    "stadium": "stadium",
    "storage tank": "storagetank",
    "storagetank": "storagetank",
    "tennis court": "tenniscourt",
    "tenniscourt": "tenniscourt",
    "train station": "trainstation",
    "trainstation": "trainstation",
    "vehicle": "vehicle",
    "car": "vehicle",
    "truck": "vehicle",
    "windmill": "windmill",
}


def canon(s: str) -> str:
    s = (s or "").lower().replace("_", " ").replace("-", " ")
    s = " ".join(s.split())
    if s in ALIASES:
        return ALIASES[s]
    compact = s.replace(" ", "")
    if compact in ALIASES:
        return ALIASES[compact]
    return compact


def target_names_from_text(text: str) -> Set[str]:
    t = (text or "").lower().replace("-", " ")
    hits = set()
    for phrase, name in sorted(ALIASES.items(), key=lambda x: -len(x[0])):
        p = phrase.lower().replace("-", " ")
        if re.search(r"(?<![a-z])" + re.escape(p) + r"(?![a-z])", t):
            hits.add(name)
    return hits


def resolve_existing(base: Path, image_id: str, suffixes: List[str]) -> Optional[Path]:
    stems = []
    for s in [image_id, image_id.zfill(5)]:
        if s not in stems:
            stems.append(s)
    for stem in stems:
        for suf in suffixes:
            p = base / f"{stem}{suf}"
            if p.exists():
                return p
    return None


def read_split_ids(split_file: Path) -> List[str]:
    return [x.strip().split()[0] for x in split_file.read_text().splitlines() if x.strip()]


def parse_xml(xml_path: Path):
    r = ET.parse(xml_path).getroot()

    filename = None
    fn = r.find("filename")
    if fn is not None and fn.text:
        filename = fn.text.strip()

    size = r.find("size")
    width = int(float(size.find("width").text))
    height = int(float(size.find("height").text))

    samples = []
    for obj_idx, obj in enumerate(r.findall(".//object")):
        name_node = obj.find("name")
        class_name = canon(name_node.text if name_node is not None and name_node.text else "")

        b = obj.find("bndbox")
        if b is None:
            continue

        xmin = float(b.find("xmin").text)
        ymin = float(b.find("ymin").text)
        xmax = float(b.find("xmax").text)
        ymax = float(b.find("ymax").text)

        d = obj.find("description")
        text = d.text.strip() if d is not None and d.text and d.text.strip() else ""

        if not text:
            raise ValueError(f"Missing referring expression in {xml_path}")
        samples.append(
            {
                "object_index": obj_idx,
                "class_name": class_name,
                "text": text,
                "gt_box_xyxy": [xmin, ymin, xmax, ymax],
            }
        )

    return filename, width, height, samples


def iou_xyxy(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def nms_class_agnostic(cands: List[Dict[str, Any]], thr: float) -> List[Dict[str, Any]]:
    cands = sorted(cands, key=lambda x: x["score"], reverse=True)
    kept = []
    for c in cands:
        if all(iou_xyxy(c["box_xyxy"], k["box_xyxy"]) < thr for k in kept):
            kept.append(c)
    return kept


def load_model(weights: str):
    try:
        from ultralytics import YOLO

        return YOLO(weights)
    except Exception:
        from ultralytics import YOLOWorld

        return YOLOWorld(weights)


def model_name_to_id_map(model):
    names = model.names
    if isinstance(names, dict):
        return {canon(v): int(k) for k, v in names.items()}
    return {canon(v): i for i, v in enumerate(names)}


def predict_image(
    model, image_path: Path, conf: float, iou: float, imgsz: int, max_det: int, device: str
):
    result = model.predict(
        source=str(image_path),
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        max_det=max_det,
        device=device,
        verbose=False,
    )[0]

    names = model.names
    out = []

    if result.boxes is None or len(result.boxes) == 0:
        return out

    xyxy = result.boxes.xyxy.detach().cpu().numpy()
    scores = result.boxes.conf.detach().cpu().numpy()
    clss = result.boxes.cls.detach().cpu().numpy().astype(int)

    for rank, (box, score, cls_id) in enumerate(zip(xyxy, scores, clss)):
        if isinstance(names, dict):
            cname = names.get(int(cls_id), str(cls_id))
        else:
            cname = names[int(cls_id)] if int(cls_id) < len(names) else str(cls_id)

        out.append(
            {
                "box_xyxy": [float(box[0]), float(box[1]), float(box[2]), float(box[3])],
                "score": float(score),
                "source": "dior_adapted_yolo_candidate",
                "rank": rank,
                "caption": "",
                "reasoning": "",
                "extra": {"name": cname, "class": int(cls_id),},
            }
        )

    out.sort(key=lambda x: x["score"], reverse=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dior-root", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split", required=True, choices=["train", "val", "test"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.9)
    ap.add_argument("--post-nms-iou", type=float, default=0.95)
    ap.add_argument("--imgsz", type=int, default=800)
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--device", default="0")
    ap.add_argument("--filter-by-text-class", action="store_true")
    ap.add_argument("--fallback-all-if-empty", action="store_true")
    ap.add_argument("--limit-images", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.dior_root)
    ann_dir = root / "Annotations"
    img_dir = root / "JPEGImages"
    split_file = Path(__file__).resolve().parents[2] / "splits" / f"{args.split}.txt"

    ids = read_split_ids(split_file)
    if args.limit_images and args.limit_images > 0:
        ids = ids[: args.limit_images]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("[INFO] loading model:", args.weights, flush=True)
    model = load_model(args.weights)
    name_to_id = model_name_to_id_map(model)
    print("[INFO] model names:", model.names, flush=True)
    print("[INFO] split:", args.split, "images:", len(ids), flush=True)

    n_images = 0
    n_samples = 0
    n_no_det = 0

    with out_path.open("w", encoding="utf-8") as fw:
        for idx, image_id in enumerate(ids):
            xml_path = resolve_existing(ann_dir, image_id, [".xml"])
            if xml_path is None:
                continue

            filename, width, height, samples = parse_xml(xml_path)
            if not samples:
                continue

            image_path = None
            if filename:
                p = img_dir / filename
                if p.exists():
                    image_path = p

            if image_path is None:
                image_path = resolve_existing(
                    img_dir, image_id, [".jpg", ".jpeg", ".png", ".tif", ".tiff"],
                )

            if image_path is None:
                continue

            image_cands = predict_image(
                model=model,
                image_path=image_path,
                conf=args.conf,
                iou=args.iou,
                imgsz=args.imgsz,
                max_det=args.max_det,
                device=args.device,
            )
            image_cands = nms_class_agnostic(image_cands, args.post_nms_iou)

            for s in samples:
                cands = image_cands
                filter_info = {
                    "mode": "all",
                    "target_names": [],
                    "target_class_ids": [],
                    "fallback_used": False,
                }

                if args.filter_by_text_class:
                    target_names = target_names_from_text(s["text"])
                    target_ids = sorted({name_to_id[n] for n in target_names if n in name_to_id})
                    filter_info = {
                        "mode": "text_class",
                        "target_names": sorted(target_names),
                        "target_class_ids": target_ids,
                        "fallback_used": False,
                    }

                    if target_ids:
                        target_set = set(target_ids)
                        filtered = [
                            c for c in image_cands if int(c["extra"]["class"]) in target_set
                        ]
                        if filtered:
                            cands = filtered
                        elif args.fallback_all_if_empty:
                            cands = image_cands
                            filter_info["fallback_used"] = True
                        else:
                            cands = []

                cands = sorted(cands, key=lambda x: x["score"], reverse=True)[: args.topk]
                for r, c in enumerate(cands):
                    c["rank"] = r

                if not cands:
                    n_no_det += 1

                row = {
                    "sample_id": f"{args.split}:{image_id}:{s['object_index']}",
                    "image_id": image_id,
                    "object_index": s["object_index"],
                    "image_path": str(image_path),
                    "text": s["text"],
                    "class_name": s["class_name"],
                    "gt_box_xyxy": s["gt_box_xyxy"],
                    "image_size": [width, height],
                    "candidates": cands,
                    "selected_index": 0 if cands else None,
                    "selected_box_xyxy": cands[0]["box_xyxy"] if cands else None,
                    "meta": {
                        "method": "DIOR-adapted YOLO candidate generator",
                        "weights": args.weights,
                        "topk": args.topk,
                        "conf": args.conf,
                        "iou": args.iou,
                        "post_nms_iou": args.post_nms_iou,
                        "filter": filter_info,
                    },
                }
                fw.write(json.dumps(row, ensure_ascii=False) + "\n")
                n_samples += 1

            n_images += 1
            if (idx + 1) % 200 == 0:
                print(f"[PROGRESS] {idx + 1}/{len(ids)} images, samples={n_samples}", flush=True)

    summary = {
        "split": args.split,
        "images_attempted": len(ids),
        "images_processed": n_images,
        "samples_written": n_samples,
        "sample_no_candidates": n_no_det,
        "out": str(out_path),
    }
    print("[SUMMARY]")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
