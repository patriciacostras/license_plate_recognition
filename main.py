import argparse
from pathlib import Path

import torch
import cv2
import numpy as np


def check_environment():
    print("=" * 45)
    print("LICENSE PLATE RECOGNITION PROJECT")
    print("=" * 45)

    print(f"PyTorch version: {torch.__version__}")
    print(f"OpenCV version: {cv2.__version__}")
    print(f"NumPy version: {np.__version__}")

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"\nSelected device: {device}")

    # Test PyTorch tensor operations
    x = torch.rand(3, 3, device=device)
    y = torch.rand(3, 3, device=device)

    result = torch.matmul(x, y)

    print("\nTensor operation test:")
    print(result)

    print("\nEnvironment is ready!")


def main():
    parser = argparse.ArgumentParser(description="Recunoașterea plăcuțelor dintr-un fișier video.")
    parser.add_argument("--video", type=Path, help="Fișierul video de intrare")
    parser.add_argument("--output", type=Path, help="Fișierul MP4 sau WebM adnotat")
    checkpoints = Path(__file__).resolve().parent / "models" / "checkpoints"
    parser.add_argument("--detector", type=Path, default=checkpoints / "detector-context.pt")
    parser.add_argument("--ocr", type=Path, default=checkpoints / "ocr-context.pt")
    parser.add_argument("--min-score", type=float, default=0.5, help="Pragul detectorului, între 0 și 1")
    parser.add_argument("--margin", type=float, default=0.15, help="Marja pe fiecare latură, între 0 și 1")
    parser.add_argument("--beam-width", type=int, help="Număr de secvențe candidate pentru OCR")
    parser.add_argument("--ocr-inset", type=float, default=0,
                        help="Margine interioară pentru intrarea OCR, ca fracție din fiecare latură")
    parser.add_argument("--standard-plate", action="store_true",
                        help="Limitează decodarea la plăcuțe standard cu litere, cifre și trei litere finale")
    parser.add_argument("--refine-crop", action="store_true", help="Compară mai multe decupaje pentru OCR")
    parser.add_argument("--stabilize", action="store_true", help="Afișează citirile repetate pe aceeași zonă video")
    parser.add_argument("--roi", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"),
                        help="Limitează căutarea la o regiune normalizată a cadrului")
    parser.add_argument("--tight-plate", action="store_true", help="Rulează OCR pe contururile dreptunghiulare din detecție")
    args = parser.parse_args()
    if args.roi and not (0 <= args.roi[0] < args.roi[2] <= 1 and 0 <= args.roi[1] < args.roi[3] <= 1):
        parser.error("--roi trebuie să fie un dreptunghi în intervalul [0, 1]")
    if args.standard_plate and args.beam_width is None:
        parser.error("--standard-plate necesită --beam-width")
    if not 0 <= args.ocr_inset < 0.5:
        parser.error("--ocr-inset trebuie să fie în intervalul [0, 0.5)")
    if args.video is None and args.output is None:
        check_environment()
        return
    if args.video is None or args.output is None:
        parser.error("--video și --output trebuie folosite împreună")
    if not 0 <= args.min_score <= 1 or not 0 <= args.margin <= 1:
        parser.error("--min-score și --margin trebuie să fie între 0 și 1")

    if args.beam_width is not None and args.beam_width < 1:
        parser.error("--beam-width trebuie să fie pozitiv")

    from inference.pipeline import PlateReader, process_video

    try:
        reader = PlateReader(args.detector, args.ocr, args.min_score, args.margin, args.beam_width, args.ocr_inset, args.standard_plate, args.refine_crop, args.tight_plate)
        frames, readings = process_video(args.video, args.output, reader, stabilize=args.stabilize, roi=args.roi)
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"{error}\n")
    print(f"Cadre procesate: {frames} | Cadre cu predicție OCR: {readings}")
    print(f"Video salvat: {args.output}")


if __name__ == "__main__":
    main()
