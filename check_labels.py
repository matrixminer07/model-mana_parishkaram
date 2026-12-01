
from pathlib import Path
from collections import Counter

DATASET = Path(".")

splits = ["train", "valid", "test"]

for split in splits:

    label_folder = DATASET / split / "labels"

    class_counts = Counter()
    invalid_lines = []

    if not label_folder.exists():
        print(f"\n{split}: Labels folder not found!")
        continue

    for file in label_folder.glob("*.txt"):

        for line_number, line in enumerate(
            file.read_text().splitlines(), start=1
        ):

            if not line.strip():
                continue

            parts = line.split()

            try:
                class_id = int(parts[0])
                coordinates = [float(x) for x in parts[1:]]

                if len(coordinates) != 4:
                    raise ValueError("Expected 4 coordinates")

                class_counts[class_id] += 1

            except ValueError:
                invalid_lines.append(
                    (file.name, line_number, line)
                )

    print(f"\n--- {split.upper()} ---")
    print("Class ID counts:", dict(class_counts))
    print("Invalid annotations:", len(invalid_lines))

    for item in invalid_lines[:5]:
        print("Invalid:", item)
