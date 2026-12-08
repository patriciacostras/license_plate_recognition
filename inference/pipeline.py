from math import ceil, floor, isfinite
from os import link
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import torch
from torch.nn import functional as F
from PIL import Image

from config import DEVICE
from inference.plate_regions import text_plate_regions, tight_plate_regions
from inference.video_stability import StablePlate, overlap
from models.detection_cnn import DetectionCNN, best_boxes
from models.recognition_cnn import ALPHABET, RecognitionCNN, decode_beam, decode_greedy
from preprocessing.detection_dataset import prepare_detector_image
from preprocessing.recognition_dataset import IMAGE_SIZE, inset_plate, prepare_plate


class PlateReader:
    def __init__(self, detector_path, ocr_path, min_score, margin, beam_width=None, ocr_inset=0, standard_plate=False, refine_crop=False, tight_plate=False):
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
        self.tight_plate = tight_plate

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
        if self.tight_plate:
            left, top, right, bottom = bounds[0]
            pad_x, pad_y = (right - left) // 3, (bottom - top)
            search = (max(0, left - pad_x), max(0, top - pad_y),
                      min(image.width, right + pad_x), min(image.height, bottom + pad_y))
            bounds = tight_plate_regions(image, search)
            bounds.extend(text_plate_regions(image, search))
            if not bounds:
                fallback = (0, image.height // 3, image.width, image.height * 3 // 4)
                bounds = text_plate_regions(image, fallback)
            if not bounds:
                return None
        if not self.refine_crop and not self.tight_plate:
            return bounds[0], self.recognize(image.crop(bounds[0]))

        return self.read_candidates(image, bounds)

    @torch.inference_mode()
    def read_near(self, frame, previous, expected):
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        left, top, right, bottom = previous
        width, height = right - left, bottom - top
        search = (max(0, left - width // 2), max(0, top - height),
                  min(image.width, right + width // 2), min(image.height, bottom + height))
        candidates = [previous]
        candidates.extend(tight_plate_regions(image, search))
        candidates.extend(text_plate_regions(image, search))
        candidates = list(dict.fromkeys(box for box in candidates if overlap(previous, box) >= 0.25))
        return self.read_candidates(image, candidates, expected=expected)

    def read_candidates(self, image, bounds, *, expected=None):
        if not bounds:
            return None
        logits = self.ocr(torch.stack([self.prepare_crop(image.crop(box)) for box in bounds]))
        texts = self.decode(logits)
        ranked = []
        for index, text in enumerate(texts):
            if not text or (expected is not None and text != expected):
                continue
            targets = torch.tensor([ALPHABET.index(character) + 1 for character in text])
            log_probs = logits[index].log_softmax(dim=-1).unsqueeze(1)
            loss = F.ctc_loss(log_probs, targets, [len(log_probs)], [len(text)], reduction="sum")
            ranked.append((loss.item() / len(text), index))
        if expected is not None and not ranked:
            return None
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


def process_video(source, output, reader, *, stabilize=False, roi=None):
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
        tracker = StablePlate(fps) if stabilize else None
        if roi is None:
            x1, y1, x2, y2 = 0, 0, width, height
        else:
            x1, y1 = floor(roi[0] * width), floor(roi[1] * height)
            x2, y2 = ceil(roi[2] * width), ceil(roi[3] * height)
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
                    viewport = frame[y1:y2, x1:x2]
                    result = reader.read(viewport)
                    if tracker is not None and reader.tight_plate:
                        prior = tracker.confirmed(frames)
                        if prior is not None:
                            (left, top, right, bottom), text = prior
                            local_bounds = (left - x1, top - y1, right - x1, bottom - y1)
                            if (result is None or result[1] != text
                                    or overlap(local_bounds, result[0]) < 0.25):
                                recovered = reader.read_near(viewport, local_bounds, text)
                                if recovered is not None:
                                    result = recovered
                    if result is not None:
                        (left, top, right, bottom), text = result
                        result = (left + x1, top + y1, right + x1, bottom + y1), text
                    if tracker is not None:
                        result = tracker.update(result, frames)
                    if result is not None:
                        (left, top, right, bottom), text = result
                        color = (50, 235, 80)
                        cv2.rectangle(frame, (left, top), (right - 1, bottom - 1), color, 2)
                        caption = f"OCR: {text}" if text else "OCR: text necitit"
                        position = (left, max(18, top - 6))
                    else:
                        caption, position, color = "Placuta neconfirmata" if stabilize else "Placuta nedetectata", (12, 24), (230, 230, 230)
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
