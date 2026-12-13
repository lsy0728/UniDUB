"""Build local manifests from the released image ID lists and licensed DIOR-RSVG files."""
import argparse, json, sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "adapters/gagent"))
from detect import parse_xml, resolve_existing


def prepare(root, split, output):
    output.mkdir(parents=True, exist_ok=True)
    images = []
    annotations = []
    ids = (BASE / "splits" / f"{split}.txt").read_text().splitlines()
    with (output / f"{split}.jsonl").open("x", encoding="utf8") as f:
        for key in ids:
            xml = resolve_existing(root / "Annotations", key, [".xml"])
            if not xml:
                raise FileNotFoundError(key)
            filename, w, h, rows = parse_xml(xml)
            image = root / "JPEGImages" / Path(filename or (key + ".jpg")).name
            if not image.is_file():
                image = resolve_existing(root / "JPEGImages", key, [".jpg", ".png", ".JPG", ".tif"])
            if not image:
                raise FileNotFoundError(key)
            for item in rows:
                text = item["text"]
                sample_id = f"{split}:{key}:{item['object_index']}"
                f.write(
                    json.dumps(
                        dict(
                            sample_id=sample_id,
                            image_id=key,
                            image_file=image.name,
                            width=w,
                            height=h,
                            gt_xyxy=item["gt_box_xyxy"],
                            sent=text,
                        )
                    )
                    + "\n"
                )
                x, y, x2, y2 = item["gt_box_xyxy"]
                i = len(images)
                images.append(dict(id=i, file_name=image.name, caption=text, width=w, height=h))
                annotations.append(
                    dict(id=i, image_id=i, bbox=[x, y, x2 - x, y2 - y], category_id=1)
                )
    with (output / f"{split}.json").open("x", encoding="utf8") as f:
        json.dump(dict(images=images, annotations=annotations), f)
    print(split, len(ids), "images", len(images), "expressions")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    for split in ("train", "val", "test"):
        prepare(a.root, split, a.out)
