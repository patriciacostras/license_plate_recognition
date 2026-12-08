from collections import Counter, deque

from models.recognition_cnn import STANDARD_PLATE


def overlap(first, second):
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    return intersection / (first_area + second_area - intersection)


class StablePlate:
    """Keep votes and smoothing local to one spatially consistent detection."""

    def __init__(self, fps):
        self.bounds = None
        self.votes = deque(maxlen=max(5, round(fps * 0.6)))
        self.last_seen = -1
        self.max_gap = max(2, round(fps * 0.25))

    def update(self, result, frame_index):
        if result is None:
            self.votes.append("")
            return None

        bounds, text = result
        width, height = bounds[2] - bounds[0], bounds[3] - bounds[1]
        if width < 24 or not 1.8 <= width / height <= 7.5:
            self.votes.append("")
            return None

        if (self.bounds is None or frame_index - self.last_seen > self.max_gap
                or overlap(self.bounds, bounds) < 0.25):
            self.bounds = bounds
            self.votes.clear()
        else:
            self.bounds = tuple(0.35 * old + 0.65 * new for old, new in zip(self.bounds, bounds))
        self.last_seen = frame_index
        self.votes.append(text if STANDARD_PLATE.fullmatch(text) else "")

        return self.confirmed(frame_index)

    def confirmed(self, frame_index):
        if self.bounds is None or frame_index - self.last_seen > self.max_gap:
            return None
        counts = Counter(vote for vote in self.votes if vote).most_common(2)
        if not counts or counts[0][1] < 2 or (len(counts) == 2 and counts[0][1] == counts[1][1]):
            return None
        return tuple(round(value) for value in self.bounds), counts[0][0]
