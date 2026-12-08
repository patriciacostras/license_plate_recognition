from collections import defaultdict
from functools import lru_cache
from math import exp, inf, log1p
import re

from torch import nn


ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
BLANK = 0


class RecognitionCNN(nn.Module):
    def __init__(self, *, local=False):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d((2, 1)),
        )
        self.sequence = None if local else nn.GRU(64 * 4, 64, batch_first=True, bidirectional=True)
        if local:
            self.classifier = nn.Sequential(nn.Linear(64 * 4, 128), nn.ReLU(),
                                            nn.Linear(128, len(ALPHABET) + 1))
        else:
            self.classifier = nn.Linear(128, len(ALPHABET) + 1)

    def forward(self, images):
        features = self.features(images)
        columns = features.permute(0, 3, 1, 2).flatten(2)
        if self.sequence is not None:
            columns, _ = self.sequence(columns)
        return self.classifier(columns)


def decode_greedy(logits):
    texts = []
    for sequence in logits.argmax(dim=-1).tolist():
        text = []
        previous = BLANK
        for token in sequence:
            if token != BLANK and token != previous:
                text.append(ALPHABET[token - 1])
            previous = token
        texts.append("".join(text))
    return texts


def log_add(left, right):
    larger, smaller = max(left, right), min(left, right)
    if larger == -inf:
        return larger
    return larger + log1p(exp(smaller - larger))


STANDARD_PREFIX = re.compile(r"(?:[A-Z]{0,2}|[A-Z]{1,2}[0-9]{1,3}|[A-Z]{1,2}[0-9]{2,3}[A-Z]{1,3})")
STANDARD_PLATE = re.compile(r"[A-Z]{1,2}[0-9]{2,3}[A-Z]{3}")


def prefix_text(prefix):
    return "".join(ALPHABET[token - 1] for token in prefix)


@lru_cache(maxsize=8192)
def can_form_standard_plate(prefix):
    return STANDARD_PREFIX.fullmatch(prefix_text(prefix)) is not None


def decode_beam(logits, beam_width=10, *, standard_plate=False):
    """Rank CTC prefixes by summed probability across their alignments."""
    if beam_width < 1:
        raise ValueError("beam_width must be positive")
    texts = []
    for sequence in logits.log_softmax(dim=-1).tolist():
        beam = [((), (0.0, -inf))]
        for frame in sequence:
            candidates = defaultdict(lambda: [-inf, -inf])
            for prefix, (blank, nonblank) in beam:
                total = log_add(blank, nonblank)
                same = candidates[prefix]
                same[0] = log_add(same[0], total + frame[BLANK])
                for token, score in enumerate(frame[1:], start=1):
                    extension = prefix + (token,)
                    repeated = bool(prefix and token == prefix[-1])
                    if repeated:
                        same[1] = log_add(same[1], nonblank + score)
                    if standard_plate and not can_form_standard_plate(extension):
                        continue
                    extended = candidates[extension]
                    if repeated:
                        # A repeated token extends the text only after a blank.
                        extended[1] = log_add(extended[1], blank + score)
                    else:
                        extended[1] = log_add(extended[1], total + score)
            beam = sorted(candidates.items(), key=lambda entry: log_add(*entry[1]), reverse=True)[:beam_width]
        best = next(
            (prefix_text(prefix) for prefix, scores in beam
             if max(scores) > -inf and (not standard_plate or STANDARD_PLATE.fullmatch(prefix_text(prefix)))),
            "",
        )
        texts.append(best)
    return texts
