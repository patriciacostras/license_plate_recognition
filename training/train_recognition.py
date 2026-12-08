import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from config import DATA_DIR, DEVICE, LEARNING_RATE, RANDOM_SEED
from models.recognition_cnn import ALPHABET, BLANK, RecognitionCNN, decode_greedy
from preprocessing.recognition_dataset import IMAGE_SIZE, RESIZE_MODES, RecognitionDataset


@torch.inference_mode()
def count_matches(model, images, texts):
    model.eval()
    return sum(predicted == target for predicted, target in zip(decode_greedy(model(images)), texts))


def edit_distance(predicted, target):
    previous = list(range(len(target) + 1))
    for index, character in enumerate(predicted, 1):
        current = [index]
        for column, expected in enumerate(target, 1):
            current.append(min(current[-1] + 1, previous[column] + 1,
                               previous[column - 1] + (character != expected)))
        previous = current
    return previous[-1]


@torch.inference_mode()
def validate(model, dataset, training_texts, device):
    model.eval()
    seen = set(training_texts)
    matches = errors = characters = evaluated = excluded = 0
    for index, (_, target, _) in enumerate(dataset.samples):
        if target in seen:
            excluded += 1
            continue
        image, _, _ = dataset[index]
        predicted, = decode_greedy(model(image.unsqueeze(0).to(device)))
        matches += predicted == target
        errors += edit_distance(predicted, target)
        characters += len(target)
        evaluated += 1
    if not evaluated:
        raise ValueError("val.csv nu conține transcrieri distincte de train.csv")
    print(f"Val | numere corecte integral: {matches}/{evaluated} ({matches / evaluated:.1%}) | "
          f"CER: {errors / characters:.1%} | excluse pentru suprapunere cu train: {excluded}")


def augment_plates(images, strength=1.0):
    count, _, height, width = images.shape
    random = torch.rand(count, 5, device=images.device)
    transform = images.new_zeros(count, 2, 3)
    transform[:, 0, 0] = transform[:, 1, 1] = 1 + strength * (0.04 + 0.04 * random[:, 0])
    transform[:, 0, 2] = (2 * random[:, 1] - 1) * (3 * strength / width)
    transform[:, 1, 2] = (2 * random[:, 2] - 1) * (strength / height)
    grid = F.affine_grid(transform, images.shape, align_corners=False)
    shifted = F.grid_sample(images, grid, align_corners=False)
    contrast = (1 + strength * (0.4 * random[:, 3] - 0.2)).view(-1, 1, 1, 1)
    brightness = (strength * (0.16 * random[:, 4] - 0.08)).view(-1, 1, 1, 1)
    return ((shifted - 0.5) * contrast + 0.5 + brightness).clamp(0, 1)


def train_on_rendered(model, optimizer, images, alignments, targets, steps, batch_size, device):
    criterion = nn.CTCLoss(blank=BLANK)
    character_weights = torch.ones(len(ALPHABET) + 1, device=device)
    character_weights[BLANK] = 0.3
    for step in range(1, steps + 1):
        indices = torch.randint(len(images), (batch_size,)).tolist()
        samples = torch.stack([images[index] for index in indices]).to(device)
        optimizer.zero_grad()
        if alignments is not None:
            labels = torch.stack([alignments[index] for index in indices]).to(device)
            logits = model(samples)
            loss = F.cross_entropy(logits.transpose(1, 2), labels, weight=character_weights)
        else:
            labels = [targets[index % len(targets)] for index in indices]
            lengths = torch.tensor([len(label) for label in labels])
            logits = model(augment_plates(samples)).log_softmax(dim=-1).transpose(0, 1)
            frames = torch.full((batch_size,), logits.shape[0], dtype=torch.long)
            loss = criterion(logits, torch.cat(labels).to(device), frames, lengths)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 250 == 0 or step == steps:
            print(f"Randări, pasul {step}/{steps} | loss {loss.item():.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Probă OCR cu transcrierile completate din train.csv.")
    parser.add_argument("--steps", type=int, default=650)
    parser.add_argument("--validate", action="store_true", help="Evaluează la final pe etichetele din val.csv")
    parser.add_argument("--balance-tm", action="store_true",
                        help="Acordă ponderi totale egale exemplelor cu și fără prefixul TM")
    parser.add_argument("--batch-size", type=int, help="Număr de imagini pe pas")
    parser.add_argument("--augment", action="store_true", help="Aplică variații ușoare decupajelor de train")
    parser.add_argument("--augment-strength", type=float, default=1.0,
                        help="Intensitatea augmentării, între 0 și 1")
    parser.add_argument("--resize-mode", choices=RESIZE_MODES, default="contain")
    parser.add_argument("--render-steps", type=int, default=0,
                        help="Pași inițiali pe imagini randate din transcrierile existente")
    parser.add_argument("--render-aligned", action="store_true",
                        help="Folosește poziția cunoscută a caracterelor în faza pe randări")
    parser.add_argument("--render-font", type=Path, action="append", default=[],
                        help="Cale către un font TTF pentru randare; se poate repeta")
    parser.add_argument("--local", action="store_true", help="Clasifică local coloanele CNN")
    parser.add_argument("--crop-context", action="store_true",
                        help="Include decupaje extinse în fotografiile originale din train")
    parser.add_argument("--init-checkpoint", type=Path, help="Pornește de la greutățile unei rulări OCR locale")
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 1 or (args.batch_size is not None and args.batch_size < 1):
        parser.error("--steps și --batch-size trebuie să fie pozitive")
    if not 0 < args.augment_strength <= 1:
        parser.error("--augment-strength trebuie să fie în intervalul (0, 1]")
    if args.augment_strength != 1 and not args.augment:
        parser.error("--augment-strength se folosește împreună cu --augment")
    if args.render_steps < 0 or (args.render_steps and not args.render_font):
        parser.error("--render-steps necesită cel puțin un --render-font")
    if args.render_aligned and not args.render_steps:
        parser.error("--render-aligned necesită --render-steps")
    if args.render_steps and args.resize_mode != "stretch":
        parser.error("randările se folosesc cu --resize-mode stretch")
    if not 0 < args.learning_rate < float("inf"):
        parser.error("--learning-rate trebuie să fie pozitiv și finit")
    if args.init_checkpoint and args.render_steps:
        parser.error("alege fie --init-checkpoint, fie --render-steps")
    if args.output.exists() or args.output.resolve().is_relative_to(DATA_DIR.resolve()):
        parser.error("alege un checkpoint nou, în afara folderului data")

    torch.manual_seed(RANDOM_SEED)
    # Keep this first experiment on CPU, including CTC and its backward pass.
    device = torch.device("cpu") if DEVICE.type == "mps" else DEVICE
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    print(f"Dispozitiv pentru OCR: {device}", flush=True)
    manifest = DATA_DIR / "processed" / "recognition" / "train.csv"
    dataset = RecognitionDataset(manifest, args.resize_mode)
    if not dataset:
        parser.error("train.csv nu conține transcrieri")
    examples = [dataset[index] for index in range(len(dataset))]
    if args.crop_context:
        from preprocessing.context_recognition import contextual_plates

        examples.extend(contextual_plates(dataset, DATA_DIR, RANDOM_SEED))
    images, texts, targets = zip(*examples)
    images = torch.stack(images).to(device)
    batch_size = min(args.batch_size or len(texts), len(texts))
    strength = args.augment_strength if args.augment else 0.0
    print(f"Imagini pe pas: {batch_size}/{len(texts)} | Intensitate augmentare: {strength:g}", flush=True)
    target_lengths = torch.tensor([len(target) for target in targets])
    frame_count = IMAGE_SIZE[0] // 4
    for text in texts:
        repeats = sum(left == right for left, right in zip(text, text[1:]))
        if len(text) + repeats > frame_count:
            parser.error("o transcriere este prea lungă pentru ieșirea CTC")
    combined_targets = torch.cat(targets).to(device)
    input_lengths = torch.full((len(texts),), frame_count, dtype=torch.long)

    model = RecognitionCNN(local=args.local).to(device)
    if args.init_checkpoint:
        initial = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        if (initial.get("local", False) != args.local or initial.get("resize_mode", "contain") != args.resize_mode
                or tuple(initial["image_size"]) != IMAGE_SIZE or initial["alphabet"] != ALPHABET):
            parser.error("checkpointul inițial nu corespunde arhitecturii sau preprocesării")
        model.load_state_dict(initial["model_state_dict"])
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.CTCLoss(blank=BLANK, reduction="none" if args.balance_tm else "mean")
    if args.balance_tm:
        tm = torch.tensor([text.startswith("TM") for text in texts], device=device)
        tm_count = int(tm.sum().item())
        other_count = len(texts) - tm_count
        if not tm_count or not other_count:
            parser.error("--balance-tm necesită exemple cu și fără prefixul TM")
        sample_weights = torch.where(tm, 0.5 / tm_count, 0.5 / other_count)
        lengths_on_device = target_lengths.to(device)
        print(f"Ponderare CTC: {tm_count} cu TM, {other_count} cu alte prefixe", flush=True)
    print(f"Potriviri exacte înainte de antrenare: {count_matches(model, images, texts)}/{len(texts)}",
          flush=True)
    if args.render_steps:
        from preprocessing.render_recognition import rendered_training_plates

        unique = dict(zip(texts, targets))
        try:
            rendered, alignments = rendered_training_plates(unique, args.render_font, RANDOM_SEED)
        except OSError as error:
            parser.error(f"Nu pot deschide fontul pentru randare: {error}")
        print(f"Imagini de antrenare randate: {len(rendered)}", flush=True)
        train_on_rendered(model, optimizer, rendered, alignments if args.render_aligned else None,
                          list(unique.values()), args.render_steps, batch_size, device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    for step in range(1, args.steps + 1):
        model.train()
        optimizer.zero_grad()
        if batch_size < len(texts):
            indices = torch.randperm(len(texts))[:batch_size]
            batch_images = images[indices.to(device)]
            batch_targets = torch.cat([targets[index] for index in indices.tolist()]).to(device)
            batch_target_lengths = target_lengths[indices]
        else:
            batch_images, batch_targets, batch_target_lengths = images, combined_targets, target_lengths
        if args.augment:
            batch_images = augment_plates(batch_images, strength)
        log_probabilities = model(batch_images).log_softmax(dim=-1).transpose(0, 1)
        loss = criterion(log_probabilities, batch_targets, input_lengths[:batch_size], batch_target_lengths)
        if args.balance_tm:
            if batch_size < len(texts):
                selected_weights = sample_weights[indices.to(device)] * (len(texts) / batch_size)
                loss = ((loss / batch_target_lengths.to(device)) * selected_weights).sum()
            else:
                loss = ((loss / lengths_on_device) * sample_weights).sum()
        loss.backward()
        optimizer.step()
        if step == 1 or step % 50 == 0 or step == args.steps:
            matches = count_matches(model, images, texts)
            print(f"Pasul {step}/{args.steps} | loss {loss.item():.4f} | lot train {matches}/{len(texts)}",
                  flush=True)

    if args.validate:
        validate(model, RecognitionDataset(manifest.with_name("val.csv"), args.resize_mode), texts, device)

    with args.output.open("xb") as output:
        torch.save({
            "model_state_dict": {key: value.cpu() for key, value in model.state_dict().items()},
            "image_size": IMAGE_SIZE,
            "resize_mode": args.resize_mode,
            "alphabet": ALPHABET,
            "local": args.local,
            "balance_tm": args.balance_tm,
            "batch_size": batch_size,
            "augment": args.augment,
            "augment_strength": strength,
            "render_steps": args.render_steps,
            "render_aligned": args.render_aligned,
            "crop_context": args.crop_context,
        }, output)
    print(f"Checkpoint salvat: {args.output}")


if __name__ == "__main__":
    main()
