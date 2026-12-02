"""Organize an official NH-HAZE ZIP for paired training and evaluation."""

import argparse
import re
import shutil
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile


IMAGE_NAME = re.compile(r"(\d{1,2})_(hazy|gt)\.(png|jpe?g|tiff?)", re.IGNORECASE)
SPLITS = {
    "train": range(1, 46),
    "val": range(46, 51),
    "test": range(51, 56),
}


def prepare(archive_path, dataset_dir):
    with ZipFile(archive_path) as archive:
        images = {}
        for member in archive.infolist():
            name = PurePosixPath(member.filename)
            if member.is_dir() or "__MACOSX" in name.parts:
                continue
            match = IMAGE_NAME.fullmatch(name.name)
            if match:
                key = int(match[1]), match[2].lower()
                if key in images:
                    raise ValueError(f"Duplicate image for scene {key[0]} ({key[1]})")
                images[key] = member

        expected = {(scene, kind) for scene in range(1, 56) for kind in ("hazy", "gt")}
        if images.keys() != expected:
            missing = sorted(expected - images.keys())
            extra = sorted(images.keys() - expected)
            raise ValueError(f"Expected 55 hazy/GT pairs. Missing: {missing}. Extra: {extra}.")
        if dataset_dir.exists():
            raise FileExistsError(f"Output already exists: {dataset_dir}")

        dataset_dir.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dataset_dir.parent) as temporary:
            staging = Path(temporary) / dataset_dir.name
            manifest = ["split,scene,input,gt"]
            for split, scenes in SPLITS.items():
                for folder in ("input", "gt"):
                    (staging / split / folder).mkdir(parents=True)
                for scene in scenes:
                    hazy, gt = images[scene, "hazy"], images[scene, "gt"]
                    extension = PurePosixPath(hazy.filename).suffix.lower()
                    for folder, member in (("input", hazy), ("gt", gt)):
                        # PIL detects image format from file contents. Keep the original bytes.
                        output = staging / split / folder / f"{scene:02d}{extension}"
                        with archive.open(member) as source, output.open("wb") as target:
                            shutil.copyfileobj(source, target)
                    manifest.append(f"{split},{scene:02d},{hazy.filename},{gt.filename}")
            (staging / "splits.csv").write_text("\n".join(manifest) + "\n", encoding="utf-8")
            staging.rename(dataset_dir)

    print(f"Prepared {dataset_dir}: 45 training, 5 validation, 5 test pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path, help="Output dataset directory, e.g. datasets/NH-HAZE")
    args = parser.parse_args()
    prepare(args.archive, args.output)
