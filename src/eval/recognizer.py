"""Character recognizer: the judge of what a writer (the model, the glyph bank) wrote.

MNIST-style: a character's strokes are drawn into a 40x40 image and a small CNN names it.
The image frame is fixed to the writer's baseline and cap height (digit height) rather than
stretched to the ink, so size and height count: o and O, 2 ² ₂, . and · stay apart.

Trained on every writer of the train split: their real samples (UJI, Pendigits) and the
characters the glyph bank builds from their strokes (src/glyphbank/symbols.py), several
jittered copies each. Checked on the val-split writers, whom it never sees.

    python -m src.eval.recognizer --device mps   # build data, train, save results/checkpoints/recognizer.pt

Two designs. The judge (JudgeNet, recognizer.pt) grades checkpoints. Data a model learns from is
filtered by another network (FilterNet: another design, another seed), since a network a model
is filtered or trained against is one it can learn to fool, and what fools one is less likely to
fool the other: so the judge stays an independent grader. The broad reader's filter twin
(src/v2/reader.py --role filter) is that design, on more data.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn

from src.paths import CHECKPOINT_DIR

JUDGE_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "recognizer.pt")
# A second reader that knows more than one way to write each symbol (src/v2/reader.py); the
# legibility harness adds its score where it exists.
BROAD_READER_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "reader-broad.pt")

IMAGE_SIZE = 40
FRAME_TOP, FRAME_BOTTOM = -1.35, 0.55    # in cap heights (y down, baseline 0)
FRAME_SPAN = FRAME_BOTTOM - FRAME_TOP    # the frame is FRAME_SPAN cap heights wide as well
INFERENCE_BATCH = 1024

# Characters that are the same shape by design or by nature: "lenient" accuracy counts a
# confusion inside one of these as right. (Greek capitals that look Latin are written with
# the writer's Latin letter, so no judge could tell them apart.)
LOOKALIKES = ["0OoΟο○", "1lI|∣Ι", "cC", "sS", "uU∪", "vVν∨", "wW", "xX×Χχ", "zZΖ", "pPΡρ",
              "kKΚκ", "-−–‒⁃", "—―", "'’′ʼ", ",‚", ".·⋅∙", "\"”″", "AΑ", "BΒ", "EΕ", "HΗ",
              "MΜ", "NΝ", "TΤ", "YΥ", "εϵ", "φϕ", "ΔΔ∆", "ΣΣ∑", "ΠΠ∏", "∩∧", "µμ", "βß", "θΘ",
              "/∕", "\\∖", "‖∥", "~∼", "°˚"]


def get_lookalike_group(char: str) -> str:
    """The LOOKALIKES group the character is in, or the character itself."""
    for group in LOOKALIKES:
        if char in group:
            return group
    return char


def is_read_as_same(read: str, label: str) -> bool:
    """Is the reading right, counting look-alikes as the same character?"""
    return get_lookalike_group(read) == get_lookalike_group(label)


def sum_by_lookalike_group(probabilities: np.ndarray, classes: list[str]) -> tuple[np.ndarray, dict[str, int]]:
    """Per sample, the probability of each look-alike group: ((n, groups) array, column of each
    group; columns in sorted group order)."""
    groups = sorted({get_lookalike_group(char) for char in classes})
    column_of = {group: column for column, group in enumerate(groups)}
    membership = np.zeros((len(classes), len(groups)), np.float32)
    for row, char in enumerate(classes):
        membership[row, column_of[get_lookalike_group(char)]] = 1
    return probabilities @ membership, column_of


def get_label_group_probabilities(group_probabilities: np.ndarray, column_of: dict[str, int], labels) -> np.ndarray:
    """Per sample, the probability its reader gave the label's look-alike group."""
    return np.array([group_probabilities[row, column_of[get_lookalike_group(label)]] for row, label in enumerate(labels)])


# ---- images -----------------------------------------------------------------------------------------
def draw_image(strokes, cap_height: float) -> np.ndarray:
    """Strokes ((n, 2) arrays in font units, baseline y=0, y down) -> (40, 40) uint8 image.

    Round joins and ends (a disc at every point): the image depends on the pen path only, not on
    how densely it is sampled. With plain wide lines, sparse points leave notches at the corners,
    and the first judge learned that texture as a cue (real samples were sparse, built symbols
    dense): it read built symbols at 65% once they were resampled at the writers' spacing."""
    points = np.concatenate([np.asarray(stroke, float)[:, :2] for stroke in strokes])
    double_size = 2 * IMAGE_SIZE                                # drawn at 2x, then reduced
    frame_scale = double_size / (FRAME_SPAN * cap_height)       # px per font unit
    baseline_row = -FRAME_TOP * cap_height * frame_scale
    left, right = points[:, 0].min(), points[:, 0].max()
    # too wide for the frame: shrink about the baseline
    scale = min(frame_scale, (double_size - 6) / max(right - left, 1e-6))
    center_x = (left + right) / 2
    image = Image.new("L", (double_size, double_size), 0)
    pen = ImageDraw.Draw(image)
    for stroke in strokes:
        pixels = [((x - center_x) * scale + IMAGE_SIZE, baseline_row + y * scale)
                  for x, y in np.asarray(stroke, float)[:, :2]]
        if len(pixels) > 1:
            pen.line(pixels, fill=255, width=3)
        for column, row in pixels:
            pen.ellipse([column - 1.5, row - 1.5, column + 1.5, row + 1.5], fill=255)
    reduced = np.asarray(image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BOX), dtype=np.float32) / 255.0
    return (reduced * 255).astype(np.uint8)     # through float32, as the trained readers saw them


def draw_images(items) -> np.ndarray:
    """items: [(strokes, cap height)] -> (n, 40, 40) uint8 images."""
    return np.stack([draw_image(strokes, cap_height) for strokes, cap_height in items])


def to_tensor(images: np.ndarray, device: str) -> torch.Tensor:
    """uint8 images -> (n, 1, 40, 40) floats in [0, 1] on the device."""
    return torch.from_numpy(images).float().div(255).unsqueeze(1).to(device)


# ---- networks -----------------------------------------------------------------------------------------
# The attribute `f` is the stored parameter-name prefix of every released reader file, so it stays.
class JudgeNet(nn.Module):
    def __init__(self, class_count: int):
        super().__init__()

        def conv_block(channels_in, channels_out):
            return [nn.Conv2d(channels_in, channels_out, 3, padding=1), nn.BatchNorm2d(channels_out), nn.ReLU()]
        self.f = nn.Sequential(*conv_block(1, 24), *conv_block(24, 24), nn.MaxPool2d(2),
                               *conv_block(24, 48), *conv_block(48, 48), nn.MaxPool2d(2),
                               *conv_block(48, 96), nn.MaxPool2d(2), nn.Flatten(), nn.Dropout(0.3),
                               nn.Linear(96 * 5 * 5, 256), nn.ReLU(), nn.Dropout(0.3),
                               nn.Linear(256, class_count))

    def forward(self, images):
        return self.f(images)


class FilterNet(nn.Module):
    """The filters' design: unlike the judge's, 5x5 first layer, group norm (the same in
    training and use), GELU, average pooling."""

    def __init__(self, class_count: int):
        super().__init__()

        def conv_block(channels_in, channels_out, kernel=3):
            return [nn.Conv2d(channels_in, channels_out, kernel, padding=kernel // 2),
                    nn.GroupNorm(8, channels_out), nn.GELU()]
        self.f = nn.Sequential(*conv_block(1, 32, 5), *conv_block(32, 32), nn.AvgPool2d(2),
                               *conv_block(32, 64), *conv_block(64, 64), nn.AvgPool2d(2),
                               *conv_block(64, 128), nn.AvgPool2d(2), nn.Flatten(), nn.Dropout(0.3),
                               nn.Linear(128 * 5 * 5, 384), nn.GELU(), nn.Dropout(0.3),
                               nn.Linear(384, class_count))

    def forward(self, images):
        return self.f(images)


# checkpoint "variant" -> network class (the variant names are stored in the checkpoint files)
NETWORKS = {"judge": JudgeNet, "loss": FilterNet}


@torch.no_grad()
def compute_logits(net, images: np.ndarray, device: str = "cpu") -> torch.Tensor:
    """The network's raw class scores for uint8 images, in batches, on the CPU."""
    net.eval()
    return torch.cat([net(to_tensor(images[start: start + INFERENCE_BATCH], device)).cpu()
                      for start in range(0, len(images), INFERENCE_BATCH)])


def predict_classes(net, images: np.ndarray, device: str = "cpu") -> np.ndarray:
    return compute_logits(net, images, device).argmax(1).numpy()


def predict_probabilities(net, images: np.ndarray, device: str = "cpu") -> np.ndarray:
    return torch.softmax(compute_logits(net, images, device), 1).numpy()


# ---- training data ------------------------------------------------------------------------------------
@dataclass(frozen=True)
class WriterImageJob:
    """Images to draw for one writer: each character in `chars`, `copies` jittered copies (and
    every one of the writer's own repetitions at least once)."""
    writer: str
    chars: list[str]
    copies: int


_WORKER_BANK = None


def load_worker_bank(is_filtered: bool = True):
    """Pool initializer: each worker process loads the glyph bank once (is_filtered: see GlyphBank)."""
    global _WORKER_BANK
    from src.glyphbank.bank import GlyphBank
    _WORKER_BANK = GlyphBank(is_filtered=is_filtered)


def get_worker_bank():
    return _WORKER_BANK


def draw_writer_images(job: WriterImageJob):
    """(writer, uint8 images, their characters) for one job; runs in a worker of a pool made
    with load_worker_bank."""
    from src.glyphbank import symbols
    from src.glyphbank.compositor import LineCompositor
    bank = get_worker_bank()
    compositor = LineCompositor(bank)
    cap_height = bank.measure_style(job.writer).cap_height
    images, labels = [], []
    for char in job.chars:
        copies = max(job.copies, len(bank.get_sample_indices(job.writer, char)))
        for copy in range(copies):
            neatness = float(0.3 + 0.6 * ((copy * 0.37) % 1))
            request = symbols.GlyphRequest(job.writer, copy, 1000 + 7 * copy, neatness)
            try:
                written = compositor.draw_char(request, char)
            except KeyError:
                continue
            strokes = [written.points[written.stroke_ids == stroke] for stroke in range(int(written.stroke_ids.max()) + 1)
                       if (written.stroke_ids == stroke).any()]
            images.append(draw_image(strokes, cap_height))
            labels.append(char)
    return job.writer, np.array(images), labels


def build_image_sets(classes: list[str], copies: int = 4, worker_count: int = 6) -> dict:
    """{"train" | "val" | "test": (uint8 images, class indices)}: every writer's characters of
    `classes` they can write, `copies` jittered copies for train writers and one for the rest."""
    from src import charset as cs
    from src.glyphbank.bank import GlyphBank
    bank = GlyphBank()
    split_of = {sample["writer"]: sample["split"] for sample in bank.samples}
    class_set = set(classes)
    jobs = []
    for writer in bank.writers:
        writable = cs.get_writable_chars_by_group(bank, writer)
        chars = [char for group in writable.values() for char in group if char in class_set]
        jobs.append(WriterImageJob(writer, chars, copies if split_of[writer] == "train" else 1))
    images_by_split = {"train": ([], []), "val": ([], []), "test": ([], [])}
    with mp.get_context("spawn").Pool(worker_count, initializer=load_worker_bank) as pool:
        for writer, images, labels in pool.imap_unordered(draw_writer_images, jobs):
            if len(images):
                images_by_split[split_of[writer]][0].append(images)
                images_by_split[split_of[writer]][1].extend(labels)
    class_index = {char: index for index, char in enumerate(classes)}
    return {split: (np.concatenate(images), np.array([class_index[char] for char in labels]))
            for split, (images, labels) in images_by_split.items() if images}


# ---- training -----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TrainingSettings:
    epochs: int = 8
    device: str = "cpu"
    batch_size: int = 256
    variant: str = "judge"      # a NETWORKS key
    seed: int = 0


def train_recognizer(classes: list[str], image_sets: dict, settings: TrainingSettings = TrainingSettings()):
    """A network of settings.variant trained on image_sets["train"], checked on ["val"] each epoch."""
    torch.manual_seed(settings.seed)
    train_images, _ = image_sets["train"]
    net = NETWORKS[settings.variant](len(classes)).to(settings.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=2e-3, total_steps=settings.epochs * (len(train_images) // settings.batch_size + 1))
    rng = np.random.default_rng(settings.seed)
    for epoch in range(settings.epochs):
        started = time.time()
        mean_loss = _train_one_epoch(net, image_sets["train"], (optimizer, scheduler), settings, rng)
        accuracy = measure_accuracy(net, image_sets["val"], settings.device)
        print(f"epoch {epoch + 1}: loss {mean_loss:.3f}, held-out writers {accuracy:.1%} "
              f"({time.time() - started:.0f}s)", flush=True)
    return net


def _train_one_epoch(net, image_set, optimizers, settings: TrainingSettings, rng) -> float:
    """One pass over the images in random order; returns the mean loss."""
    images, labels = image_set
    optimizer, scheduler = optimizers
    net.train()
    order = rng.permutation(len(images))
    loss_sum = 0.0
    for start in range(0, len(order), settings.batch_size):
        batch = order[start: start + settings.batch_size]
        inputs = jitter_inputs(to_tensor(images[batch], settings.device), settings.variant, rng)
        targets = torch.from_numpy(labels[batch]).to(settings.device)
        loss = nn.functional.cross_entropy(net(inputs), targets, label_smoothing=0.05)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        loss_sum += float(loss) * len(batch)
    return loss_sum / len(images)


def jitter_inputs(inputs: torch.Tensor, variant: str, rng) -> torch.Tensor:
    """A training batch shifted a pixel or two (where in the frame a character lands varies a
    little); for the filter design, half the time also drawn a little softer or bolder (made for
    a soft renderer that drew close to draw_image, not exactly like it; kept so the filter twin
    rebuilds as it was)."""
    shift_x, shift_y = rng.integers(-2, 3, 2)
    inputs = torch.roll(inputs, shifts=(int(shift_y), int(shift_x)), dims=(2, 3))
    if variant == "loss" and rng.random() < 0.5:
        inputs = (nn.functional.avg_pool2d(inputs, 3, 1, 1) * float(rng.uniform(1.0, 1.6))).clamp(0, 1)
    return inputs


def measure_accuracy(net, image_set, device: str = "cpu") -> float:
    images, labels = image_set
    return float((predict_classes(net, images, device) == labels).mean())


class Recognizer:
    """A trained reader loaded from its checkpoint: recognize([(strokes, cap height)]) -> characters."""

    def __init__(self, path: str = JUDGE_CHECKPOINT, device: str = "cpu"):
        from src import weights
        checkpoint = weights.load_checkpoint(path, device)
        self.classes = checkpoint["classes"]
        self.net = NETWORKS[checkpoint.get("variant", "judge")](len(self.classes)).to(device)
        self.net.load_state_dict(checkpoint["model"])
        self.net.eval()
        self.device = device

    def recognize(self, items) -> list[str]:
        return self.recognize_images(draw_images(items))

    def recognize_images(self, images: np.ndarray) -> list[str]:
        return [self.classes[index] for index in predict_classes(self.net, images, self.device)]

    def read_probabilities(self, images: np.ndarray) -> np.ndarray:
        """(n, classes) probabilities for uint8 images."""
        return predict_probabilities(self.net, images, self.device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--copies", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    from src import charset as cs
    classes = cs.list_all_chars()
    started = time.time()
    image_sets = build_image_sets(classes, copies=args.copies)
    print({split: len(images) for split, (images, _) in image_sets.items()}, f"images in {time.time() - started:.0f}s", flush=True)
    net = train_recognizer(classes, image_sets, TrainingSettings(epochs=args.epochs, device=args.device))
    test_images, test_labels = image_sets["test"]
    predicted = predict_classes(net, test_images, args.device)
    strict = float((predicted == test_labels).mean())
    lenient = float(np.mean([is_read_as_same(classes[read], classes[label]) for read, label in zip(predicted, test_labels)]))
    print(f"test writers: strict {strict:.1%}, lenient {lenient:.1%} ({len(test_labels)} images)")
    os.makedirs(os.path.dirname(JUDGE_CHECKPOINT), exist_ok=True)
    torch.save({"model": net.state_dict(), "classes": classes, "img": IMAGE_SIZE, "frame": [FRAME_TOP, FRAME_BOTTOM],
                "variant": "judge", "test_strict": strict, "test_lenient": lenient}, JUDGE_CHECKPOINT)
    print(f"saved {JUDGE_CHECKPOINT}")


if __name__ == "__main__":
    main()
