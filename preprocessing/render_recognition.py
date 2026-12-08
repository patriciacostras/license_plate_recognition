import re
from random import Random

import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from preprocessing.recognition_dataset import CHARACTER_IDS, IMAGE_SIZE, prepare_plate


def rendered_training_plates(texts, font_paths, seed):
    """Render variants of existing training transcriptions."""
    random = Random(seed)
    fonts = [ImageFont.truetype(str(path), 38) for path in font_paths]
    images = []
    alignments = []
    width, height = IMAGE_SIZE
    for _ in range(8):
        for text in texts:
            font = random.choice(fonts)
            display = re.sub(r"^([A-Z]+)([0-9]+)([A-Z]+)$", r"\1 \2 \3", text)
            left, top, right, bottom = font.getbbox(display)
            glyphs = Image.new("L", (right - left, bottom - top), 0)
            ImageDraw.Draw(glyphs).text((-left, -top), display, font=font, fill=255)
            original_width = glyphs.width
            glyphs = glyphs.resize((random.randint(112, 145), random.randint(17, 26)),
                                   Image.Resampling.BICUBIC)
            background, foreground = random.randint(165, 249), random.randint(5, 85)
            image = Image.new("L", IMAGE_SIZE, background)
            draw = ImageDraw.Draw(image)
            if random.random() < 0.7:
                draw.rectangle((0, 0, random.randint(6, 14), height), fill=random.randint(55, 135))
            if random.random() < 0.5:
                draw.rectangle((0, 0, width - 1, height - 1), outline=random.randint(50, 150))
            x = max(0, min(width - glyphs.width, (width - glyphs.width) // 2 + random.randint(0, 6)))
            y = (height - glyphs.height) // 2 + random.randint(-2, 2)
            image.paste(foreground, (x, y, x + glyphs.width, y + glyphs.height), glyphs)
            image = image.rotate(random.uniform(-5, 5), resample=Image.Resampling.BILINEAR,
                                 fillcolor=background)
            image = image.filter(ImageFilter.GaussianBlur(random.uniform(0, 0.8)))
            images.append(prepare_plate(image, "stretch"))
            alignment = torch.zeros(width // 4, dtype=torch.long)
            for index, character in enumerate(display):
                if character == " ":
                    continue
                start = font.getlength(display[:index])
                end = font.getlength(display[:index + 1])
                center = x + ((start + end) / 2 - left) * glyphs.width / original_width
                column = min(len(alignment) - 1, max(0, int(center // 4)))
                alignment[column] = CHARACTER_IDS[character]
            alignments.append(alignment)
    return images, alignments
