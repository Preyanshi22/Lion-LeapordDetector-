"""Build c:/WildLife/dataset_clean/ from verified non-empty labels + visually verified negatives."""

import json
import shutil
from pathlib import Path

SRC = Path(r"c:\WildLife\dataset")
DST = Path(r"c:\WildLife\dataset_clean")

VERIFIED_TRAIN_NEGATIVES = {
    "v09_f000000", "v09_f000008", "v09_f000016", "v09_f000028",
    "v09_f000036", "v09_f000048", "v09_f000056",
    "v09_f000388", "v09_f000396", "v09_f000408", "v09_f000416",
}
VERIFIED_VAL_NEGATIVES = {
    "v03_f000016", "v03_f000112", "v03_f000296", "v03_f000384", "v03_f000560",
}


def main() -> None:
    if DST.exists():
        shutil.rmtree(DST)
    for split in ("train", "val", "test"):
        (DST / "images" / split).mkdir(parents=True, exist_ok=True)
        (DST / "labels" / split).mkdir(parents=True, exist_ok=True)

    summary = {}
    total_imgs = 0

    for split in ("train", "val", "test"):
        kept = 0
        neg_kept = 0
        lion_boxes = 0
        leopard_boxes = 0
        both_imgs = 0
        neg_set = VERIFIED_TRAIN_NEGATIVES if split == "train" else (VERIFIED_VAL_NEGATIVES if split == "val" else set())

        for img_path in sorted((SRC / "images" / split).glob("*.jpg")):
            stem = img_path.stem
            lbl_path = SRC / "labels" / split / f"{stem}.txt"
            if not lbl_path.exists():
                continue
            lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

            if lines:
                # Fix single verified typo in val/v03_f000000 (Leopard video misclicked as Lion=0)
                if split == "val" and stem == "v03_f000000":
                    lines = ["1 " + ln.split(" ", 1)[1] if ln.startswith("0 ") else ln for ln in lines]

                shutil.copy2(img_path, DST / "images" / split / img_path.name)
                (DST / "labels" / split / lbl_path.name).write_text("\n".join(lines) + "\n", encoding="utf-8")
                kept += 1
                clss = set()
                for ln in lines:
                    c = int(ln.split()[0])
                    clss.add(c)
                    if c == 0:
                        lion_boxes += 1
                    elif c == 1:
                        leopard_boxes += 1
                if clss == {0, 1}:
                    both_imgs += 1
            elif stem in neg_set:
                shutil.copy2(img_path, DST / "images" / split / img_path.name)
                (DST / "labels" / split / lbl_path.name).write_text("", encoding="utf-8")
                neg_kept += 1

        split_total = kept + neg_kept
        total_imgs += split_total
        summary[split] = {
            "total": split_total,
            "labeled_positive": kept,
            "verified_negative": neg_kept,
            "lion_boxes": lion_boxes,
            "leopard_boxes": leopard_boxes,
            "both_species_imgs": both_imgs,
        }

    (DST / "classes.txt").write_text("Lion\nLeopard\n", encoding="utf-8")
    (DST / "data.yaml").write_text(
        f"path: {DST.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        "nc: 2\n"
        "names:\n"
        "  0: Lion\n"
        "  1: Leopard\n",
        encoding="utf-8",
    )

    out = {"total_images": total_imgs, "under_1000_limit": total_imgs < 1000, "splits": summary}
    Path(r"c:\WildLife\reports\clean_dataset_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    assert total_imgs < 1000


if __name__ == "__main__":
    main()
