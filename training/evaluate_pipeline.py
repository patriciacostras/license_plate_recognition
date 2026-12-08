import argparse
from pathlib import Path

from PIL import Image

from config import DATA_DIR
from inference.pipeline import PlateReader
from preprocessing.recognition_dataset import RecognitionDataset
from training.train_recognition import edit_distance


def main():
    parser = argparse.ArgumentParser(description="Evaluează citirea numerelor din fotografiile originale.")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--detector", required=True, type=Path)
    parser.add_argument("--ocr", required=True, type=Path)
    parser.add_argument("--min-score", type=float, default=0.5)
    parser.add_argument("--margin", type=float, default=0.30)
    parser.add_argument("--beam-width", type=int)
    parser.add_argument("--ocr-inset", type=float, default=0,
                        help="Margine interioară pentru intrarea OCR, ca fracție din fiecare latură")
    parser.add_argument("--standard-plate", action="store_true",
                        help="Limitează decodarea la plăcuțe standard cu litere, cifre și trei litere finale")
    parser.add_argument("--refine-crop", action="store_true", help="Compară mai multe decupaje pentru OCR")
    args = parser.parse_args()
    if args.standard_plate and args.beam_width is None:
        parser.error("--standard-plate necesită --beam-width")
    if not 0 <= args.ocr_inset < 0.5:
        parser.error("--ocr-inset trebuie să fie în intervalul [0, 0.5)")
    if not 0 <= args.min_score <= 1 or not 0 <= args.margin <= 1:
        parser.error("--min-score și --margin trebuie să fie între 0 și 1")
    if args.beam_width is not None and args.beam_width < 1:
        parser.error("--beam-width trebuie să fie pozitiv")

    root = DATA_DIR / "processed" / "recognition"
    dataset = RecognitionDataset(root / f"{args.split}.csv")
    seen = {text for _, text, _ in RecognitionDataset(root / "train.csv").samples}
    if args.split == "test":
        seen.update(text for _, text, _ in RecognitionDataset(root / "val.csv").samples)
    images = {
        file.stem: file for file in (DATA_DIR / "raw" / "images" / args.split).iterdir()
        if file.is_file() and file.suffix.lower() in {".jpg", ".jpeg"}
    }
    reader = PlateReader(args.detector, args.ocr, args.min_score, args.margin, args.beam_width, args.ocr_inset, args.standard_plate, args.refine_crop)
    total = excluded = detected = characters = 0
    oracle_hits = pipeline_hits = oracle_errors = pipeline_errors = 0
    for crop, target, _ in dataset.samples:
        if target in seen:
            excluded += 1
            continue
        source_name, _ = crop.stem.rsplit("_", 1)
        if source_name not in images:
            parser.error(f"Imaginea originală lipsește pentru {crop.name}")
        with Image.open(crop) as plate:
            oracle = reader.recognize(plate)
        with Image.open(images[source_name]) as source:
            result = reader.read_image(source)
        predicted = result[1] if result is not None else ""
        detected += result is not None
        oracle_hits += oracle == target
        pipeline_hits += predicted == target
        oracle_errors += edit_distance(oracle, target)
        pipeline_errors += edit_distance(predicted, target)
        characters += len(target)
        total += 1

    if not total:
        parser.error(f"Nu există transcrieri eligibile în {args.split}.csv")
    print(f"{args.split}: {total} plăcuțe etichetate; {excluded} excluse prin suprapunere.")
    print(f"OCR pe decupajul adnotat: {oracle_hits}/{total} exacte | CER {oracle_errors / characters:.1%}")
    print(f"Fotografie → număr: {pipeline_hits}/{total} exacte | CER {pipeline_errors / characters:.1%}")
    print(f"Predicții de detecție peste prag: {detected}/{total}")


if __name__ == "__main__":
    main()
