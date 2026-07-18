"""Build golden.tsv for kp_cow train images from YOLO pose labels."""

import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KP_COW_ROOT = Path(r"D:\cow_ds\kp_cow\train")
IMAGES_SRC = KP_COW_ROOT / "images"
LABELS_SRC = KP_COW_ROOT / "labels"
IMAGES_DST = ROOT / "kp_cow" / "train" / "images"
OUT_TSV = ROOT / "learn_tasks" / "kp_cow_golden.tsv"
GITHUB_BASE = "https://raw.githubusercontent.com/ma9gly993/imagggg/refs/heads/kp-cow-golden-tsv/"

IMAGE_NAMES = [
    "camera_0_2024-08-12-13-59-32_jpg.rf.646254445a799b2dbf804bb51ebf31a8.jpg",
    "camera_0_2024-08-12-14-01-33_jpg.rf.5a6a91eb0c000fa35a47de77ce7914ef.jpg",
    "camera_0_2024-08-12-14-03-39_jpg.rf.e510643a15c408a685f581b54151a229.jpg",
    "camera_0_2024-08-12-14-05-00_jpg.rf.117e50571b7583e1a4e4c5f932ce343d.jpg",
    "frame_000032_t38-42s_jpg.rf.9e64811e2eb28f1570ff47c1ad4f74c5.jpg",
    "frame_000040_t48-03s_jpg.rf.b1a0d6221e8bb5f78e34eb7f08aa4619.jpg",
    "frame_000046_jpg.rf.e14ccafe6aa7dcd406726fbf51d4a681.jpg",
    "frame_000046_t55-23s_jpg.rf.b43dd9295e63ce7c28244b99fa8b21f6.jpg",
    "frame_000065_t78-12s_jpg.rf.ea934654651613025bd9a920a14c98f3.jpg",
    "frame_000078_jpg.rf.5c49a64e584df798b310d82123e1a1e4.jpg",
    "frame_000103_t123-79s_jpg.rf.c6cdc22108d4fba9d173d52519dcdd0c.jpg",
    "frame_000131_t157-44s_jpg.rf.e029a5ae2b3c65d958d5e0ab676b7220.jpg",
    "frame_000148_t177-88s_jpg.rf.062e4a8a2c5a806b17499669cf80d1e4.jpg",
    "frame_000182_jpg.rf.27da5718f28380ab8bcaa2f9a1c803ff.jpg",
    "frame_000198_jpg.rf.86833e579007bef01044fbfbe87627f3.jpg",
    "frame_000245_jpg.rf.49ce89dd867498e0676817b41b314597.jpg",
    "frame_000319_jpg.rf.be318b077cc08aefeddf07a06adaf9a0.jpg",
    "frame_000452_jpg.rf.a15a2d4cd7faf47184b60b647a094b94.jpg",
    "frame_000455_jpg.rf.49c50abe55c797f5071c462720f1e0a3.jpg",
    "frame_000541_jpg.rf.cdc36ef13a0ef1877f7f07a54a729853.jpg",
    "frame_000572_jpg.rf.3bce0b82606e036dbb306878b192403e.jpg",
    "frame_000692_jpg.rf.082ae7b5eb69d226a8859653e7793ec2.jpg",
    "frame_000824_jpg.rf.1f713547a4caa4713c13818148dc6a38.jpg",
    "frame_000998_jpg.rf.a8efe832377cb209fa8ec3650f618856.jpg",
    "frame_001002_jpg.rf.a396e8337c1c93d6a6e484818422eac8.jpg",
    "frame_001151_jpg.rf.207185ebf90caa21d22af6b7f91671e1.jpg",
    "frame_001211_jpg.rf.372c952b9c1116ba47d5530f2ed9d6a0.jpg",
    "frame_001394_jpg.rf.e4842677da0a973beedeb58d84776a32.jpg",
    "frame_001505_jpg.rf.3c618aab44528f7eb8aad128012a86fb.jpg",
    "frame_001558_jpg.rf.8430cff520bc00131fb588d94734be25.jpg",
    "frame_20241119_151008_jpg.rf.06fba6aa38c120a41797573c09965f1f.jpg",
]

FIELDNAMES = [
    "INPUT:image",
    "GOLDEN:answer",
    "TASK:id",
    "TASK:overlap",
    "TASK:assignments_count",
    "TASK:correct_answers_percent",
]


def task_id_for(name: str) -> str:
    digest = hashlib.md5(name.encode("utf-8")).hexdigest()[:24]
    return f"000060c165--{digest}"


def parse_keypoint(values: list[float], idx: int) -> dict | None:
    x = values[idx]
    y = values[idx + 1]
    vis = int(values[idx + 2])
    if vis == 0:
        return None
    return {"x": x, "y": y}


def yolo_line_to_object(parts: list[str]) -> dict:
    values = [float(p) for p in parts[1:]]
    cx, cy, w, h = values[0], values[1], values[2], values[3]
    return {
        "x": cx - w / 2,
        "y": cy - h / 2,
        "w": w,
        "h": h,
        "cx": cx,
        "cy": cy,
        "head": parse_keypoint(values, 4),
        "back": parse_keypoint(values, 7),
        "tail": parse_keypoint(values, 10),
    }


def load_objects(label_path: Path) -> list[dict]:
    objects: list[dict] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 14:
            raise ValueError(f"Unexpected label format in {label_path}: {line}")
        objects.append(yolo_line_to_object(parts))
    return objects


def serialize_answer(data: dict) -> str:
    inner = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return '"""' + inner.replace('"', '\\"') + '"""'


def main() -> None:
    IMAGES_DST.mkdir(parents=True, exist_ok=True)
    OUT_TSV.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for name in IMAGE_NAMES:
        src_img = IMAGES_SRC / name
        label_path = LABELS_SRC / f"{Path(name).stem}.txt"
        if not src_img.exists():
            raise SystemExit(f"Missing image: {src_img}")
        if not label_path.exists():
            raise SystemExit(f"Missing label: {label_path}")

        dst_img = IMAGES_DST / name
        if not dst_img.exists():
            shutil.copy2(src_img, dst_img)

        rel_path = f"kp_cow/train/images/{name}"
        objects = load_objects(label_path)
        rows.append(
            {
                "INPUT:image": GITHUB_BASE + rel_path,
                "GOLDEN:answer": serialize_answer({"objects": objects}),
                "TASK:id": task_id_for(name),
                "TASK:overlap": "infinite",
                "TASK:assignments_count": "0",
                "TASK:correct_answers_percent": "",
            }
        )
        print(f"{name}: {len(objects)} objects")

    with OUT_TSV.open("w", encoding="utf-8", newline="") as f:
        f.write("\t".join(FIELDNAMES) + "\n")
        for row in rows:
            f.write("\t".join(row[name] for name in FIELDNAMES) + "\n")

    print(f"Wrote {len(rows)} rows -> {OUT_TSV}")
    print(f"Images -> {IMAGES_DST}")


if __name__ == "__main__":
    main()
