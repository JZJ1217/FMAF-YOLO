from pathlib import Path
from sklearn.model_selection import train_test_split
import yaml

ROOT = Path(r"E:/fwq/YOLOv11-RGBT-master/data/M3FD82")
OUT = ROOT / "splits_811"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [0, 42, 3407]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

NAMES = ['People', 'Car', 'Bus', 'Lamp', 'Motorcycle', 'Truck']
NC = 6


def collect_visible_images():
    img_dirs = [
        ROOT / "images" / "visible" / "train",
        ROOT / "images" / "visible" / "val",
    ]
    images = []
    for d in img_dirs:
        if not d.exists():
            print(f"[WARN] not found: {d}")
            continue
        for p in d.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                images.append(p)
    return sorted(images)


def has_valid_pair_and_label(vis_path: Path):
    # 相对 visible 根目录的路径，比如 train/xxx.png
    rel = vis_path.relative_to(ROOT / "images" / "visible")

    # 标签：labels/visible/train/xxx.txt
    label_path = ROOT / "labels" / "visible" / rel.with_suffix(".txt")

    # 红外图像：images/infrared/train/xxx.*
    ir_dir = ROOT / "images" / "infrared" / rel.parent
    ir_candidates = list(ir_dir.glob(vis_path.stem + ".*"))

    return label_path.exists() and len(ir_candidates) >= 1


def write_list(file_path: Path, items):
    with open(file_path, "w", encoding="utf-8") as f:
        for x in items:
            f.write(x.as_posix() + "\n")


def make_yaml(yaml_path: Path, train_txt: Path, val_txt: Path, test_txt: Path):
    data = {
        "train": train_txt.as_posix(),
        "val": val_txt.as_posix(),
        "test": test_txt.as_posix(),
        "nc": NC,
        "names": NAMES,
    }
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def main():
    all_visible = collect_visible_images()
    print(f"[INFO] collected visible images: {len(all_visible)}")

    valid_samples = [p for p in all_visible if has_valid_pair_and_label(p)]
    print(f"[INFO] valid paired samples (visible + infrared + label): {len(valid_samples)}")

    if len(valid_samples) == 0:
        raise RuntimeError("No valid samples found. Please check paths.")

    for seed in SEEDS:
        # 先切 80 / 20
        train_set, temp_set = train_test_split(
            valid_samples,
            test_size=0.2,
            random_state=seed,
            shuffle=True
        )

        # 再把 20 切成 10 / 10
        val_set, test_set = train_test_split(
            temp_set,
            test_size=0.5,
            random_state=seed,
            shuffle=True
        )

        split_dir = OUT / f"seed_{seed}"
        split_dir.mkdir(parents=True, exist_ok=True)

        train_txt = split_dir / "train.txt"
        val_txt = split_dir / "val.txt"
        test_txt = split_dir / "test.txt"
        yaml_path = split_dir / f"M3FD82_seed_{seed}.yaml"

        write_list(train_txt, train_set)
        write_list(val_txt, val_set)
        write_list(test_txt, test_set)
        make_yaml(yaml_path, train_txt, val_txt, test_txt)

        print(f"\n[SEED {seed}]")
        print(f"train: {len(train_set)}")
        print(f"val:   {len(val_set)}")
        print(f"test:  {len(test_set)}")
        print(f"yaml:  {yaml_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()