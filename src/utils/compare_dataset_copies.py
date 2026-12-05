from pathlib import Path

OUTER_ROOT = Path(
    r"C:\Users\adity\projects\Final year Project\Dataset\OCT2017"
)

INNER_ROOT = OUTER_ROOT / "OCT2017"

SPLITS = ["train", "val", "test"]
CLASSES = ["CNV", "DME", "DRUSEN", "NORMAL"]

all_match = True

for split in SPLITS:
    print(f"\n{'=' * 55}")
    print(f"COMPARING: {split.upper()}")
    print("=" * 55)

    for class_name in CLASSES:
        outer_folder = OUTER_ROOT / split / class_name
        inner_folder = INNER_ROOT / split / class_name

        outer_files = {
            file.name: file.stat().st_size
            for file in outer_folder.glob("*.jpeg")
        }

        inner_files = {
            file.name: file.stat().st_size
            for file in inner_folder.glob("*.jpeg")
        }

        same = outer_files == inner_files

        if not same:
            all_match = False

        print(f"\n{class_name}")
        print(f"Outer files: {len(outer_files)}")
        print(f"Inner files: {len(inner_files)}")
        print(f"Matching: {same}")

        if not same:
            print(
                "Only in outer:",
                list(set(outer_files) - set(inner_files))[:5]
            )
            print(
                "Only in inner:",
                list(set(inner_files) - set(outer_files))[:5]
            )

            print(
                "Different sizes:",
                [
                    name
                    for name in outer_files.keys() & inner_files.keys()
                    if outer_files[name] != inner_files[name]
                ][:5]
            )

print("\n" + "=" * 55)

if all_match:
    print("RESULT: ALL DATASET FILE LISTS AND SIZES MATCH")
else:
    print("RESULT: DIFFERENCES FOUND")

print("=" * 55)