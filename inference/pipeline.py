from math import ceil, floor, isfinite
from os import link
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import torch
from torch.nn import functional as F
from PIL import Image

from config import DEVICE
from models.detection_cnn import DetectionCNN, best_boxes
from models.recognition_cnn import ALPHABET, RecognitionCNN, decode_beam, decode_greedy
from preprocessing.detection_dataset import prepare_detector_image
from preprocessing.recognition_dataset import IMAGE_SIZE, inset_plate, prepare_plate


class PlateReader:
    def __init__(self, detector_path, ocr_path, min_score, margin, beam_width=None, ocr_inset=0, standard_plate=False, refine_crop=False):
        torch.set_num_threads(min(4, torch.get_num_threads()))
        detector = torch.load(detector_path, map_location="cpu", weights_only=True)
        ocr = torch.load(ocr_path, map_location="cpu", weights_only=True)
        if tuple(ocr["image_size"]) != IMAGE_SIZE or ocr["alphabet"] != ALPHABET:
            raise ValueError("Checkpointul OCR nu corespunde dimensiunii sau alfabetului modelului.")
        self.detector = DetectionCNN(context=detector.get("context", False)).to(DEVICE)
        self.detector.load_state_dict(detector["model_state_dict"])
        self.detector.eval()
        self.detector_size = tuple(detector["image_size"])
        self.ocr = RecognitionCNN(local=ocr.get("local", False))
        self.ocr.load_state_dict(ocr["model_state_dict"])
        self.ocr.eval()
        self.ocr_resize_mode = ocr.get("resize_mode", "contain")
        self.min_score = min_score
        self.margin = margin
        self.beam_width = beam_width
        self.ocr_inset = ocr_inset
        self.standard_plate = standard_plate
        self.refine_crop = refine_crop

    @torch.inference_mode()
    def read(self, frame):
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        return self.read_image(image)

    @torch.inference_mode()
    def read_image(self, image):
        pixels = prepare_detector_image(image, self.detector_size)
        logits = self.detector(pixels.unsqueeze(0).to(DEVICE))
        score = logits[0, 0].max().sigmoid().item()
        if score < self.min_score:
            return None
        x, y, width, height = best_boxes(logits)[0].tolist()
        variants = [(1.0, 1.0)]
        if self.refine_crop:
            variants.extend(((0.85, 0.8), (1.0, 0.8), (1.0, 1.2), (1.15, 1.2), (1.15, 1.45)))
        bounds = []
        for width_scale, height_scale in variants:
            half_width = width * (0.5 + self.margin) * width_scale
            half_height = height * (0.5 + self.margin) * height_scale
            left = max(0, floor((x - half_width) * image.width))
            top = max(0, floor((y - half_height) * image.height))
            right = min(image.width, ceil((x + half_width) * image.width))
            bottom = min(image.height, ceil((y + half_height) * image.height))
            candidate = (left, top, right, bottom)
            if right > left and bottom > top and candidate not in bounds:
                bounds.append(candidate)
        if not bounds:
            return None
        if not self.refine_crop:
            return bounds[0], self.recognize(image.crop(bounds[0]))

        logits = self.ocr(torch.stack([self.prepare_crop(image.crop(box)) for box in bounds]))
        texts = self.decode(logits)
        ranked = []
        for index, text in enumerate(texts):
            if not text:
                continue
            targets = torch.tensor([ALPHABET.index(character) + 1 for character in text])
            log_probs = logits[index].log_softmax(dim=-1).unsqueeze(1)
            loss = F.ctc_loss(log_probs, targets, [len(log_probs)], [len(text)], reduction="sum")
            ranked.append((loss.item() / len(text), index))
        _, best = min(ranked, default=(float("inf"), 0))
        return bounds[best], texts[best]

    def prepare_crop(self, crop):
        return inset_plate(prepare_plate(crop, self.ocr_resize_mode), self.ocr_inset)

    def decode(self, logits):
        if self.beam_width is None:
            return decode_greedy(logits)
        return decode_beam(logits, self.beam_width, standard_plate=self.standard_plate)

    @torch.inference_mode()
    def recognize(self, crop):
        return self.decode(self.ocr(self.prepare_crop(crop).unsqueeze(0)))[0]


def process_video(source, output, reader):
    if not source.is_file():
        raise ValueError(f"Fișierul video nu există: {source}")
    codecs = {".mp4": "mp4v", ".webm": "VP80"}
    suffix = output.suffix.lower()
    if suffix not in codecs or output.exists():
        raise ValueError("Alege o cale nouă cu extensia .mp4 sau .webm pentru ieșire.")
    if not output.parent.is_dir():
        raise ValueError(f"Directorul de ieșire nu există: {output.parent}")

    capture = cv2.VideoCapture(str(source))
    frames = readings = 0
    try:
        if not capture.isOpened():
            raise ValueError(f"OpenCV nu poate deschide clipul: {source}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        ok, frame = capture.read()
        if not ok or not isfinite(fps) or fps <= 0:
            raise ValueError("Clipul trebuie să conțină cadre și o rată FPS validă.")
        height, width = frame.shape[:2]
        padded_width, padded_height = width + width % 2, height + height % 2
        with TemporaryDirectory(dir=output.parent) as directory:
            temporary = Path(directory) / f"video{suffix}"
            writer = cv2.VideoWriter(
                str(temporary), cv2.VideoWriter_fourcc(*codecs[suffix]), fps, (padded_width, padded_height)
            )
            try:
                if not writer.isOpened():
                    raise ValueError("OpenCV nu poate crea fișierul video.")
                while ok:
                    result = reader.read(frame)
                    if result is not None:
                        (left, top, right, bottom), text = result
                        color = (50, 235, 80)
                        cv2.rectangle(frame, (left, top), (right - 1, bottom - 1), color, 2)
                        caption = f"OCR: {text}" if text else "OCR: text necitit"
                        position = (left, max(18, top - 6))
                    else:
                        caption, position, color = "Placuta nedetectata", (12, 24), (230, 230, 230)
                        text = ""
                    text_width = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)[0][0]
                    position = (max(0, min(position[0], width - text_width - 4)), position[1])
                    cv2.putText(frame, caption, position, cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
                    cv2.putText(frame, caption, position, cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
                    if width != padded_width or height != padded_height:
                        frame = cv2.copyMakeBorder(frame, 0, padded_height - height,
                                                   0, padded_width - width, cv2.BORDER_CONSTANT)
                    writer.write(frame)
                    frames += 1
                    readings += bool(text)
                    ok, frame = capture.read()
            finally:
                writer.release()
            link(temporary, output)
    finally:
        capture.release()
    return frames, readings
