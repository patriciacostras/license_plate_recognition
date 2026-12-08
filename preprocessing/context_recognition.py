from math import ceil, floor
from random import Random

from PIL import Image

from preprocessing.image_processing import iter_yolo_boxes
from preprocessing.recognition_dataset import prepare_plate


def contextual_plates(dataset, data_dir, seed):
    """Expand verified boxes into the original photo without dropping characters."""
    random = Random(seed)
    images = {
        path.stem: path for path in (data_dir / "raw" / "images" / "train").iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}
    }
    labels = data_dir / "processed" / "labels" / "labels" / "train"
    examples = []
    for crop, text, target in dataset.samples:
        stem, line = crop.stem.rsplit("_", 1)
        with Image.open(images[stem]) as source:
            image = source.convert("RGB")
            boxes = dict(iter_yolo_boxes(labels / f"{stem}.txt", *image.size,
                                        on_error=lambda message: None))
            left, top, right, bottom = boxes[int(line)]
            width, height = right - left, bottom - top
            for scale in (0.25, 0.65):
                bounds = (
                    max(0, floor(left - width * random.uniform(0, 0.5 * scale))),
                    max(0, floor(top - height * random.uniform(0, scale))),
                    min(image.width, ceil(right + width * random.uniform(0, 0.5 * scale))),
                    min(image.height, ceil(bottom + height * random.uniform(0, scale))),
                )
                plate = prepare_plate(image.crop(bounds), dataset.resize_mode)
                examples.append((plate, text, target))
    return examples
