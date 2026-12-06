"""Load EuroSAT RGB from TFDS and define the one project-wide split."""

import csv
import hashlib
import io
from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds


DATASET = "eurosat/rgb:2.0.0"
SEED = 42
IMAGE_SHAPE = (64, 64, 3)
SPLIT_NAMES = ("train", "validation", "test")
SPLIT_PATH = Path("splits/eurosat_rgb_v2_seed42.csv")

# Byte-for-byte copy of the archive listed in TFDS 4.9.9's eurosat.txt.
ARCHIVE_URL = (
    "https://huggingface.co/datasets/yuean/EuroSAT-2750/resolve/"
    "1d678cef513d5faa674745726cf4aba09ec71bac/EuroSAT.zip"
)
ARCHIVE_SHA256 = "8ebea626349354c5328b142b96d0430e647051f26efc2dc974c843f25ecf70bd"


def load_eurosat(cache_dir):
    """Return decoded uint8 images, labels, filenames and TFDS class names."""
    cache_dir = Path(cache_dir).resolve()
    if not (cache_dir / "eurosat" / "rgb" / "2.0.0" / "dataset_info.json").is_file():
        cache_dir.mkdir(parents=True, exist_ok=True)
        # TFDS finds its expected archive by name in the manual download cache.
        tf.keras.utils.get_file(
            fname="EuroSAT.zip",
            origin=ARCHIVE_URL,
            file_hash=ARCHIVE_SHA256,
            hash_algorithm="sha256",
            cache_dir=str(cache_dir),
            cache_subdir="manual",
        )

    raw, info = tfds.load(
        DATASET,
        split="train",
        data_dir=str(cache_dir),
        shuffle_files=False,
        with_info=True,
        read_config=tfds.ReadConfig(try_autocache=False),
        download_and_prepare_kwargs={
            "download_config": tfds.download.DownloadConfig(
                manual_dir=str(cache_dir / "manual"), try_download_gcs=False
            )
        },
    )
    count = info.splits["train"].num_examples
    class_names = tuple(info.features["label"].names)
    if count != 27_000 or len(class_names) != 10:
        raise ValueError(f"Unexpected EuroSAT metadata: {count} images, {len(class_names)} classes")

    images = np.empty((count, *IMAGE_SHAPE), dtype=np.uint8)
    labels = np.empty(count, dtype=np.int64)
    filenames = []
    for batch in tfds.as_numpy(raw.batch(512)):
        start = len(filenames)
        end = start + len(batch["label"])
        if batch["image"].shape[1:] != IMAGE_SHAPE or batch["image"].dtype != np.uint8:
            raise ValueError("EuroSAT RGB images must be uint8 arrays of shape (64, 64, 3).")
        images[start:end] = batch["image"]
        labels[start:end] = batch["label"]
        filenames.extend(name.decode("utf-8") for name in batch["filename"])
    if len(filenames) != count:
        raise ValueError("The number of loaded images differs from the TFDS metadata.")
    return images, labels, filenames, class_names


def shared_splits(images, labels, filenames, class_names, manifest_path):
    """Return split index arrays and the SHA-256 of their canonical CSV."""
    if len(set(filenames)) != len(filenames):
        raise ValueError("EuroSAT example filenames must be unique.")

    split_indices = {name: [] for name in SPLIT_NAMES}
    for class_id in range(len(class_names)):
        # A hash of seed and filename is a stable pseudorandom sort key.
        members = sorted(
            np.flatnonzero(labels == class_id),
            key=lambda index: hashlib.sha256(f"{SEED}:{filenames[index]}".encode()).digest(),
        )
        count = len(members)
        train_end = count * 70 // 100
        val_end = train_end + count * 15 // 100
        split_indices["train"].extend(members[:train_end])
        split_indices["validation"].extend(members[train_end:val_end])
        split_indices["test"].extend(members[val_end:])

    split_indices = {
        name: np.asarray(sorted(indices, key=filenames.__getitem__), dtype=np.int64)
        for name, indices in split_indices.items()
    }
    all_indices = np.concatenate(list(split_indices.values()))
    if len(all_indices) != len(labels) or len(np.unique(all_indices)) != len(labels):
        raise ValueError("The three splits must be exhaustive and mutually exclusive.")
    if tuple(map(len, split_indices.values())) != (18_900, 4_050, 4_050):
        raise ValueError("The stratified split has unexpected sizes.")

    csv_text = io.StringIO(newline="")
    writer = csv.writer(csv_text, lineterminator="\n")
    writer.writerow(["filename", "class_id", "class_name", "split"])
    image_owners = {}
    for name, indices in split_indices.items():
        for index in indices:
            # Detect byte-identical decoded images even if filenames differ.
            digest = hashlib.sha256(images[index].tobytes()).digest()
            first_split = image_owners.setdefault(digest, name)
            if first_split != name:
                raise ValueError(f"Identical image in {first_split} and {name}: {filenames[index]}")
            writer.writerow([filenames[index], labels[index], class_names[labels[index]], name])

    payload = csv_text.getvalue().encode("utf-8")
    manifest_path = Path(manifest_path)
    if manifest_path.exists():
        existing = manifest_path.read_bytes().replace(b"\r\n", b"\n")
        if existing != payload:
            raise ValueError(f"Split membership differs from the project manifest at {manifest_path}.")
    else:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_bytes(payload)
    return split_indices, hashlib.sha256(payload).hexdigest()
