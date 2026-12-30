import numpy as np
from PIL import Image

from data.build_tiny_genimage_manifest import assign_splits, remove_duplicates
from detectors.image.preprocessing import crop_at, ensure_min_side, to_rgb


def make_records() -> list[dict]:
    counts = {"Real": 700, "ADM": 250, "SD15": 250, "BigGAN": 100, "Midjourney": 100}
    return [
        {"path": f"{g}/{i}", "generator": g, "label": int(g != "Real")}
        for g, n in counts.items()
        for i in range(n)
    ]


def test_held_out_generators_only_appear_in_the_unseen_test():
    records = make_records()
    assign_splits(records)
    unseen = {r["generator"] for r in records if r["split"] == "test_unseen"}
    seen = {r["generator"] for r in records if r["split"] != "test_unseen"}
    assert unseen == {"Real", "BigGAN", "Midjourney"}
    assert seen == {"Real", "ADM", "SD15"}


def test_every_split_is_balanced():
    records = make_records()
    assign_splits(records)
    for split in {r["split"] for r in records}:
        labels = [r["label"] for r in records if r["split"] == split]
        assert abs(np.mean(labels) - 0.5) < 0.02


def test_splits_do_not_depend_on_input_order():
    first, second = make_records(), make_records()[::-1]
    assign_splits(first)
    assign_splits(second)
    assert {r["path"]: r["split"] for r in first} == {r["path"]: r["split"] for r in second}


def test_near_duplicates_are_reduced_to_one():
    records = [
        {"path": p, "sha256": p * 20, "phash": h} for p, h in [("a", 0), ("b", 1), ("c", 255)]
    ]
    assert [r["path"] for r in remove_duplicates(records)] == ["a", "c"]


def test_preprocessing_handles_small_and_transparent_images():
    image = ensure_min_side(to_rgb(Image.new("RGBA", (128, 200))))
    assert image.mode == "RGB"
    assert min(image.size) == 224
    assert crop_at(image, 1.0, 1.0).size == (224, 224)


def test_large_images_are_not_resized():
    assert ensure_min_side(Image.new("RGB", (1024, 768))).size == (1024, 768)
