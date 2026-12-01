
from pathlib import Path
from collections import Counter
import shutil

# Dataset root
ROOT = Path(__file__).resolve().parent

SPLITS = ["train", "valid", "test"]

# Original class IDs found in your dataset
VALID_CLASS_IDS = {0, 1, 2, 3, 4, 5}

# Backup directory
BACKUP = ROOT / "labels_backup_original"

# Stop if a backup already exists
if BACKUP.exists():
    raise FileExistsError(
        "Backup already exists! "
        "Do not overwrite it. Check your previous backup first."
    )

print("Starting dataset cleanup...")

# Step 1: Backup all label folders
for split in SPLITS:

    label_dir = ROOT / split / "labels"

    if not label_dir.exists():
        raise FileNotFoundError(
            f"Missing labels folder: {label_dir}"
        )

    backup_dir = BACKUP / split

    backup_dir.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    shutil.copytree(label_dir, backup_dir)

print("\nOriginal annotations backed up successfully!")

# Step 2: Merge all classes into garbage (class 0)
for split in SPLITS:

    label_dir = ROOT / split / "labels"

    original_counts = Counter()
    cleaned_objects = 0

    for label_file in label_dir.glob("*.txt"):

        new_lines = []

        for line_number, line in enumerate(
            label_file.read_text().splitlines(),
            start=1
        ):

            if not line.strip():
                continue

            parts = line.split()

            if len(parts) != 5:
                raise ValueError(
                    f"Invalid format: {label_file}, "
                    f"line {line_number}"
                )

            class_id = int(parts[0])

            if class_id not in VALID_CLASS_IDS:
                raise ValueError(
                    f"Unexpected class ID {class_id} "
                    f"in {label_file}"
                )

            original_counts[class_id] += 1

            # Preserve coordinates; change only class ID
            new_line = "0 " + " ".join(parts[1:])

            new_lines.append(new_line)
            cleaned_objects += 1

        label_file.write_text(
            "\n".join(new_lines) + (
                "\n" if new_lines else ""
            )
        )

    print(f"\n{split.upper()} CLEANED")
    print("Original class counts:", dict(original_counts))
    print("Total garbage objects:", cleaned_objects)

# Step 3: Remove stale YOLO label caches
for split in SPLITS:

    cache_file = ROOT / split / "labels.cache"

    if cache_file.exists():
        cache_file.unlink()
        print("Removed:", cache_file)

print("\n================================")
print("DATASET CLEANING COMPLETED!")
print("All garbage classes are now ID 0.")
print("Original labels are safely backed up.")
print("================================")
