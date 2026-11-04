import os
import shutil
from pathlib import Path

# Define the source and destination directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = PROJECT_ROOT.parent / "archive" / "dataset5"
TARGET_DIR = PROJECT_ROOT / "data" / "raw"

# Defining split map per person
SPLIT_STRATEGY = {
    "train": ["A", "B", "C"],
    "val": ["D"],
    "test": ["E"]
}

def create_directory_structure():
    """ Create the directory structure for the dataset split."""
    for split_name in SPLIT_STRATEGY.keys():
        split_dir = TARGET_DIR / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        print(f"Created directory: {split_dir}")

def copy_data():
    """Copies files according to defined split"""
    if not SOURCE_DIR.exists():
        raise FileNotFoundError(f"Source directory {SOURCE_DIR} does not exist.")

    create_directory_structure()
    print("\n Data copying begin -- might take a while...")

    files_copied = 0

    for split_name, persons in SPLIT_STRATEGY.items():
        dest_split_dir = TARGET_DIR / split_name

        for person in persons:
            source_person_dir = SOURCE_DIR / person

            if not source_person_dir.exists():
                print(f"Skipping that bitch -- Folder {source_person_dir} not found")
                continue

            # In person forder (A for examp) we get gesture folders (a,b,d...)
            for gesture_dir in source_person_dir.iterdir():
                if not gesture_dir.is_dir():
                    continue
                gesture_name = gesture_dir.name

                # Making target folder per gesture in Splittttt
                dest_gesture_dir = dest_split_dir / gesture_name
                dest_gesture_dir.mkdir(exist_ok=True)

                # Copiping all the photos. Even those of ur mama
                for img_file in gesture_dir.iterdir():
                    if img_file.is_file():
                        # !Muy IMPORTANTE! To be precsize we are adding person ID to filename 
                        # so we wont get overwriting like that:
                        # a/color_0_0001.png -> a/A_color_0_0001.png
                        new_filename = f"{person}_{img_file.name}"
                        dest_path = dest_gesture_dir / new_filename

                        if not dest_path.exists():
                            shutil.copy2(img_file, dest_path)
                            files_copied += 1

    print(f"\nFinished copying ALLL the important files. Exactly {files_copied} of them. \n")

def verify_setup():
    if not SOURCE_DIR.exists():
        raise FileNotFoundError(f"Source directory {SOURCE_DIR} does not exist.")

    print(f"Source directory: {SOURCE_DIR}")
    print(f"Target directory: {TARGET_DIR}")
    print(f"Split strategy: {SPLIT_STRATEGY}")

if __name__ == "__main__":
    verify_setup()
    copy_data()