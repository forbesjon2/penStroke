"""Train the 2.x character model (src/v2/model.py) on src/v2/data.py's characters.

    python -m src.v2.data                                   # once: build the data
    python -m src.v2.train --steps 30000 --out results/checkpoints/hws-v2.0
    python -m src.v2.train --steps 30000 --out results/checkpoints/hws-v2.0 --resume

Train-split writers only; the val-split writers' loss is logged as it goes. Writes
<out>-last.pt every --ckpt-every steps (model, optimizer, schedule, random state: --resume
continues from it and refuses one made with other settings or data), <out>-final.pt, and
<out>-history.json. The config records the code's git commit and a hash of the uncommitted
changes, since the tree may be dirty.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from src.paths import CHECKPOINT_DIR, PROJECT_ROOT, json_path_for
from src.strokes import transform_strokes
from src.v2.char_data import CharData, SamplingShares, TrainingSampler
from src.v2.data import OUT_NPZ
from src.v2.encoding import (
    MAX_POINTS,
    STYLE_POINTS,
    STYLE_SAMPLE_COUNT,
    build_style_rows,
    encode_strokes,
    make_augment_matrix,
)
from src.v2.model import (
    FONT_UNITS_PER_CAP,
    INPUT_WIDTH,
    MOVE_KIND_COUNT,
    PEN_ENDS,
    CharWriter,
    ModelConfig,
    StyleSamples,
    compute_mixture_loss,
)

STYLE_SAMPLES_MIN = 3
JITTER = 0.5             # font units of noise on training points
GROUP_SIZE = 8           # characters per writer in a batch (they share one style computation)
LENGTH_STEP = 32         # batch lengths are rounded up to this: few distinct shapes (MPS rebuilds kernels per shape)


# ---- batches ----------------------------------------------------------------------------------
def measure_move_stats(sampler: TrainingSampler, group_count: int = 500, seed: int = 0) -> dict:
    """Mean and std of moves of each kind (train writers), to scale them to unit size."""
    rng = np.random.default_rng(seed)
    split_index = sampler.build_split_index("train")
    moves_by_kind = [[] for _ in range(MOVE_KIND_COUNT)]
    for _ in range(group_count):
        samples, _ = sampler.pick_group(rng, split_index, GROUP_SIZE)
        for index in samples:
            encoded = encode_strokes(sampler.char_data.get_strokes(index))
            for kind in range(MOVE_KIND_COUNT):
                moves_by_kind[kind].append(encoded.moves[encoded.kinds == kind])
    moves = [np.concatenate(kind_moves) for kind_moves in moves_by_kind]
    return {"mean": [kind_moves.mean(0).tolist() for kind_moves in moves],
            "std": [np.maximum(kind_moves.std(0), 1.0).tolist() for kind_moves in moves]}


class BatchMaker:
    """Turns groups of one writer's samples (and their style samples) into model input arrays."""

    def __init__(self, char_data: CharData, move_stats: dict, char_index: dict):
        self.char_data, self.char_index = char_data, char_index
        self.move_means, self.move_deviations = np.array(move_stats["mean"]), np.array(move_stats["std"])

    def make_batch(self, groups: list[tuple[list[int], list[int]]], rng: np.random.Generator,
                   is_augmented: bool = True) -> dict:
        """Arrays for a batch of writer groups: (samples by one writer, style samples of theirs). A
        group's samples and style samples get the same random slant, size and turn."""
        encoded, group_of_row, style_samples = [], [], []
        for group, (samples, style_indices) in enumerate(groups):
            matrix = make_augment_matrix(rng) if is_augmented else np.eye(2)
            for index in samples:
                strokes = transform_strokes(self.char_data.get_strokes(index), matrix)
                if is_augmented:     # off the tablet's grid (see model.LOG_SIGMA_MIN)
                    strokes = [stroke + rng.normal(0.0, JITTER, stroke.shape) for stroke in strokes]
                encoded.append((encode_strokes(strokes), self.char_index[self.char_data.get_char(index)]))
                group_of_row.append(group)
            style_samples.append([(build_style_rows(transform_strokes(self.char_data.get_strokes(style_index), matrix)),
                                   self.char_index.get(self.char_data.get_char(style_index), 0))
                                  for style_index in style_indices])
        return {**self._make_target_arrays(encoded), "groups": np.array(group_of_row, np.int64),
                **self._make_style_arrays(style_samples)}

    def _make_target_arrays(self, encoded) -> dict:
        batch_size = len(encoded)
        length = min(round_up_length(max(len(char.points) for char, _ in encoded) + 1), MAX_POINTS + 1) - 1
        rows = np.zeros((batch_size, length + 1, INPUT_WIDTH), np.float32)
        targets = np.zeros((batch_size, length + 1, 2), np.float32)
        kinds = np.zeros((batch_size, length + 1), np.int64)
        is_move_counted = np.zeros((batch_size, length + 1), bool)
        pen_states = np.full((batch_size, length + 1), PEN_ENDS, np.int64)
        is_pen_counted = np.zeros((batch_size, length + 1), bool)
        chars = np.zeros(batch_size, np.int64)
        rows[:, 0, INPUT_WIDTH - 1] = 1.0                                   # the start row
        for row, (char, char_id) in enumerate(encoded):
            count = len(char.points)
            scaled_moves = (char.moves - self.move_means[char.kinds]) / self.move_deviations[char.kinds]
            rows[row, 1:count + 1, 0:2] = scaled_moves
            rows[row, 1:count + 1, 2:5] = np.eye(MOVE_KIND_COUNT)[char.kinds]
            rows[row, 1:count + 1, 5:7] = char.points / FONT_UNITS_PER_CAP
            targets[row, :count] = scaled_moves         # position j predicts point j + 1 ...
            kinds[row, :count] = char.kinds
            is_move_counted[row, :count] = True
            pen_states[row, 1:count + 1] = char.states   # ... and, from j = 1, what follows point j
            is_pen_counted[row, 1:count + 1] = True
            chars[row] = char_id
        return {"rows": rows, "targets": targets, "kinds": kinds, "is_move_counted": is_move_counted,
                "pen_states": pen_states, "is_pen_counted": is_pen_counted, "chars": chars}

    @staticmethod
    def _make_style_arrays(style_samples) -> dict:
        group_count = len(style_samples)
        style_rows = np.zeros((group_count, STYLE_SAMPLE_COUNT, STYLE_POINTS, 3), np.float32)
        style_lengths = np.ones((group_count, STYLE_SAMPLE_COUNT), np.int64)
        style_chars = np.zeros((group_count, STYLE_SAMPLE_COUNT), np.int64)
        style_is_valid = np.zeros((group_count, STYLE_SAMPLE_COUNT), bool)
        for group, samples in enumerate(style_samples):
            for position, (rows, char_id) in enumerate(samples):
                style_rows[group, position, :len(rows)] = rows
                style_lengths[group, position] = len(rows)
                style_chars[group, position] = char_id
                style_is_valid[group, position] = True
        return {"style_rows": style_rows, "style_lengths": style_lengths, "style_chars": style_chars,
                "style_is_valid": style_is_valid}

    def make_validation_batches(self, sampler: TrainingSampler, group_count: int = 192, batch_size: int = 128) -> list[dict]:
        """A fixed set of val-split characters (writers never trained on), 8 style samples a writer."""
        rng = np.random.default_rng(1)
        split_index = sampler.build_split_index("val")
        groups = [sampler.pick_group(rng, split_index, GROUP_SIZE) for _ in range(group_count)]
        groups = [([index for index in samples if self.char_data.get_char(index) in self.char_index], style_indices)
                  for samples, style_indices in groups]
        groups_per_batch = batch_size // GROUP_SIZE
        return [self.make_batch(groups[start:start + groups_per_batch], rng, is_augmented=False)
                for start in range(0, len(groups), groups_per_batch)]


@dataclass(frozen=True)
class BatchSettings:
    """What the training batch stream is made from: batch_size characters a batch, the model's
    move scaling and vocabulary, the data (and generated) files and how characters are picked;
    seed and start_step seed the workers."""
    batch_size: int
    move_stats: dict
    char_index: dict
    seed: int
    start_step: int
    data_path: str = OUT_NPZ
    generated_path: str | None = None
    shares: SamplingShares = SamplingShares()


class TrainingBatches(torch.utils.data.IterableDataset):
    """Endless training batches, made in DataLoader worker processes."""

    def __init__(self, settings: BatchSettings):
        self.settings = settings

    def __iter__(self):
        settings = self.settings
        worker = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([settings.seed, worker.id if worker else 0, settings.start_step])
        char_data = CharData(settings.data_path, settings.generated_path, only_chars=set(settings.char_index))
        sampler = TrainingSampler(char_data, settings.shares)
        maker = BatchMaker(char_data, settings.move_stats, settings.char_index)
        split_index = sampler.build_split_index("train")
        while True:
            groups = [sampler.pick_group(rng, split_index, GROUP_SIZE, int(rng.integers(STYLE_SAMPLES_MIN, STYLE_SAMPLE_COUNT + 1)))
                      for _ in range(settings.batch_size // GROUP_SIZE)]
            yield maker.make_batch(groups, rng)


def round_up_length(length: int) -> int:
    return int(math.ceil(length / LENGTH_STEP) * LENGTH_STEP)


def move_batch_to(batch: dict, device) -> dict:
    return {key: torch.as_tensor(values).to(device) for key, values in batch.items()}


def compute_loss(model: CharWriter, batch: dict) -> tuple[torch.Tensor, dict]:
    """(move loss + pen loss, {"offset_nll", "pen_ce"}) for a batch on the model's device."""
    style_samples = StyleSamples(batch["style_rows"], batch["style_lengths"], batch["style_chars"], batch["style_is_valid"])
    style = model.encode_style(style_samples)[batch["groups"]]
    hidden = model(batch["rows"], model.make_condition(batch["chars"], style))           # (B, T+1, d)
    move_losses = compute_mixture_loss(model.predict_mixture(hidden, batch["kinds"]), batch["targets"])
    move_loss = (move_losses * batch["is_move_counted"]).sum() / batch["is_move_counted"].sum()
    pen_losses = F.cross_entropy(model.pen(hidden).transpose(1, 2), batch["pen_states"], reduction="none")
    pen_loss = (pen_losses * batch["is_pen_counted"]).sum() / batch["is_pen_counted"].sum()
    return move_loss + pen_loss, {"offset_nll": float(move_loss), "pen_ce": float(pen_loss)}


def measure_validation_loss(model: CharWriter, batches: list[dict]) -> dict:
    """{"val_loss", "val_offset_nll", "val_pen_ce"}: means over batches on the model's device."""
    total, parts = 0.0, {"offset_nll": 0.0, "pen_ce": 0.0}
    with torch.no_grad():
        for batch in batches:
            loss, batch_parts = compute_loss(model, batch)
            total += float(loss)
            for key in parts:
                parts[key] += batch_parts[key]
    return {"val_loss": total / len(batches), **{"val_" + key: value / len(batches) for key, value in parts.items()}}


# ---- provenance -----------------------------------------------------------------------------------
def get_code_version() -> dict:
    """The git commit, and a hash of uncommitted changes (the tree is often dirty)."""
    def run_git(*arguments):
        try:
            return subprocess.run(["git", *arguments], capture_output=True, cwd=PROJECT_ROOT, timeout=20, check=False).stdout
        except (OSError, subprocess.SubprocessError):
            return b""
    head = run_git("rev-parse", "HEAD").decode().strip() or "none"
    diff = run_git("diff", "HEAD")
    untracked = run_git("ls-files", "--others", "--exclude-standard", "src").decode().split()
    digest = hashlib.sha256(diff)
    for path in sorted(untracked):
        try:
            with open(os.path.join(PROJECT_ROOT, path), "rb") as file:
                digest.update(path.encode() + file.read())
        except OSError:
            pass
    return {"git": head, "dirty": bool(diff.strip() or untracked), "diff_sha256": digest.hexdigest()[:16]}


def get_rng_state(device) -> dict:
    state = {"torch": torch.get_rng_state()}
    if device.type == "mps":
        state["mps"] = torch.mps.get_rng_state()
    return state


def set_rng_state(state: dict, device) -> None:
    torch.set_rng_state(state["torch"].cpu())
    if device.type == "mps" and "mps" in state:
        torch.mps.set_rng_state(state["mps"].cpu())


@dataclass(frozen=True)
class LearningSchedule:
    """Linear warm-up to base_rate over warmup_steps, then cosine down to 5% at total_steps."""
    base_rate: float
    warmup_steps: int
    total_steps: int


def get_learning_rate(step: int, schedule: LearningSchedule) -> float:
    if step < schedule.warmup_steps:
        return schedule.base_rate * (step + 1) / schedule.warmup_steps
    progress = min(1.0, (step - schedule.warmup_steps) / max(1, schedule.total_steps - schedule.warmup_steps))
    return schedule.base_rate * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress)))


def read_focus_chars(argument: str) -> set[str]:
    """--focus: characters, or @file: a JSON list of them, or a CSV with "char" and "focus"
    columns (src/v2/needs.py), its rows with focus = 1."""
    if not argument.startswith("@"):
        return set(argument)
    path = argument[1:]
    if path.endswith(".csv"):
        import csv
        with open(path, newline="") as file:
            return {row["char"] for row in csv.DictReader(file) if row.get("focus") == "1"}
    with open(path) as file:
        return set(json.load(file))


# ---- the run ----------------------------------------------------------------------------------------
def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--d", type=int, default=256)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--ref-layers", type=int, default=3)
    parser.add_argument("--ff", type=int, default=None, help="feed-forward width (default 4 * d)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--val-every", type=int, default=1000)
    parser.add_argument("--ckpt-every", type=int, default=2000)
    parser.add_argument("--out", default=os.path.join(CHECKPOINT_DIR, "hws-v2.0"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--gen", default=None, help="the model's own filtered characters (src/v2/selftrain.py)")
    parser.add_argument("--gen-share", type=float, default=0.3, help="share of picked characters taken from --gen")
    parser.add_argument("--data", default=OUT_NPZ, help="the training data (src/v2/data.py --out), .json alongside")
    parser.add_argument("--init", default=None, help="start from this checkpoint's weights, vocabulary and move scaling "
                                                     "(fresh optimizer and schedule): fine-tuning")
    parser.add_argument("--focus", default="", help="characters to train far more often (or @file: a JSON list, or "
                                                   "src/v2/needs.py's CSV, whose 'focus' column marks them)")
    parser.add_argument("--focus-share", type=float, default=0.0, help="share of picked characters taken from --focus")
    return parser.parse_args()


class TrainingRun:
    """One training run: the model, its data and optimizer, checkpoints and history."""

    def __init__(self, args):
        self.args = args
        self.focus_chars = read_focus_chars(args.focus)
        auto_device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = torch.device(auto_device if args.device == "auto" else args.device)
        torch.manual_seed(args.seed)
        self.char_data = CharData(args.data)
        self.initial = None
        self._build_model()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
        self.settings = self._describe_settings()
        train_writers = self.char_data.list_writers_in("train")
        self.config = {**self.settings, "code": get_code_version(), "device": str(self.device),
                       "train_writers": len(train_writers), "val_writers": len(self.char_data.list_writers_in("val")),
                       "vocab": len(self.chars), "data_manifest": self.char_data.info["manifest"]}
        print(f"device={self.device} params={self.model.count_parameters() / 1e6:.2f}M vocab={len(self.chars)} "
              f"train writers={len(train_writers)} code={self.config['code']}", flush=True)
        self.start_step, self.history = 0, []

    def _build_model(self):
        args = self.args
        if args.init:
            # its vocabulary, move scaling and size; the data's other characters are left out
            from src import weights
            self.initial = weights.load_checkpoint(args.init)          # a training checkpoint or a released file
            self.chars, self.move_stats = self.initial["chars"], self.initial["stats"]
            self.char_data = CharData(args.data, only_chars=set(self.chars))
            self.model = CharWriter.from_checkpoint(self.initial, self.device)
        else:
            # the vocabulary: characters some train writer can write
            train_writers = set(self.char_data.list_writers_in("train"))
            self.chars = sorted({self.char_data.chars[char_id] for writer_id, char_id in self.char_data.list_writer_char_pairs()
                                 if writer_id in train_writers})
            self.move_stats = measure_move_stats(TrainingSampler(self.char_data))
            config = ModelConfig(len(self.chars), width=args.d, layer_count=args.layers,
                                 style_layer_count=args.ref_layers, feed_forward_width=args.ff or 4 * args.d)
            self.model = CharWriter(config).to(self.device)
        self.char_index = {char: index for index, char in enumerate(self.chars)}

    def _describe_settings(self) -> dict:
        """The settings --resume must find unchanged (stored in every checkpoint)."""
        args = self.args
        generated = None
        if args.gen:
            with open(json_path_for(args.gen)) as file:
                generated_info = json.load(file)
            generated = {"file": os.path.basename(args.gen), "sha256": generated_info["npz_sha256"][:16],
                         "share": args.gen_share, "model": generated_info["model"], "kept": generated_info["kept"]}
        initial = None if self.initial is None else {"file": os.path.basename(args.init), "step": self.initial["step"],
                                                     "data": self.initial["settings"]["data"]}
        focus = ({"chars": "".join(sorted(self.focus_chars)), "share": args.focus_share}
                 if self.focus_chars and args.focus_share else None)
        return {"steps": args.steps, "batch": args.batch, "lr": args.lr, "warmup": args.warmup,
                "seed": args.seed, "group": GROUP_SIZE, "jitter": JITTER, "refs": [STYLE_SAMPLES_MIN, STYLE_SAMPLE_COUNT],
                "gen": generated, "model": self.model.config.to_stored(), "data": self.char_data.get_fingerprint(),
                "init": initial, "focus": focus}

    @property
    def last_path(self) -> str:
        return f"{self.args.out}-last.pt"

    def resume(self):
        """Continue from <out>-last.pt; refuses one made with other settings."""
        checkpoint = torch.load(self.last_path, map_location=self.device, weights_only=False)
        # a setting the checkpoint predates counts as its default (None)
        differences = {key: (checkpoint["settings"].get(key), value) for key, value in self.settings.items()
                       if checkpoint["settings"].get(key) != value}
        if differences:
            raise SystemExit(f"--resume: {self.last_path} was made with other settings: {differences}")
        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["opt"])
        set_rng_state(checkpoint["rng"], self.device)
        self.start_step, self.history, self.move_stats = checkpoint["step"], checkpoint["history"], checkpoint["stats"]
        print(f"resumed from {self.last_path} at step {self.start_step}", flush=True)

    def save(self, path: str, step: int):
        torch.save({"model": self.model.state_dict(), "cfg": self.model.config.to_stored(), "chars": self.chars,
                    "stats": self.move_stats, "caps": self.char_data.caps, "char_median": self.char_data.info["char_median"],
                    "opt": self.optimizer.state_dict(), "rng": get_rng_state(self.device), "step": step,
                    "settings": self.settings, "config": self.config, "history": self.history}, path + ".tmp")
        os.replace(path + ".tmp", path)
        with open(f"{self.args.out}-history.json", "w") as file:
            json.dump({"config": self.config, "history": self.history}, file, ensure_ascii=False)

    def validate(self, batches: list[dict]) -> dict:
        self.model.eval()
        losses = measure_validation_loss(self.model, batches)
        self.model.train()
        return losses

    def make_loader(self):
        args = self.args
        shares = SamplingShares(args.gen_share, "".join(self.focus_chars), args.focus_share)
        settings = BatchSettings(args.batch, self.move_stats, self.char_index, args.seed, self.start_step,
                                 args.data, args.gen, shares)
        return torch.utils.data.DataLoader(TrainingBatches(settings), batch_size=None, num_workers=args.workers,
                                           persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers else None)

    def train(self):
        args = self.args
        maker = BatchMaker(self.char_data, self.move_stats, self.char_index)
        validation = [move_batch_to(batch, self.device) for batch in maker.make_validation_batches(TrainingSampler(self.char_data))]
        schedule = LearningSchedule(args.lr, args.warmup, args.steps)
        self.model.train()
        started, recent = time.time(), []
        batches = iter(self.make_loader())
        for step in range(self.start_step, args.steps):
            for group in self.optimizer.param_groups:
                group["lr"] = get_learning_rate(step, schedule)
            recent.append(self._take_step(move_batch_to(next(batches), self.device)))
            done = step + 1
            if done % 100 == 0:
                self._log(done, np.mean(recent, 0), validation, started)
                recent = []
            if done % args.ckpt_every == 0:
                self.save(self.last_path, done)
        self.save(self.last_path, args.steps)
        self.save(f"{args.out}-final.pt", args.steps)
        print(f"done: {args.out}-final.pt [{time.time() - started:.0f}s]", flush=True)

    def _take_step(self, batch: dict) -> tuple[float, float, float, float]:
        loss, parts = compute_loss(self.model, batch)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        return float(loss), parts["offset_nll"], parts["pen_ce"], float(gradient_norm)

    def _log(self, step: int, means, validation: list[dict], started: float):
        record = {"step": step, "loss": means[0], "offset_nll": means[1], "pen_ce": means[2], "grad_norm": means[3],
                  "lr": self.optimizer.param_groups[0]["lr"], "sec": time.time() - started}
        if step % self.args.val_every == 0 or step == self.args.steps:
            record.update(self.validate(validation))
        self.history.append(record)
        print(f"step {step}: loss {means[0]:.3f} (moves {means[1]:.3f}, pen {means[2]:.3f}) |g| {means[3]:.2f}"
              + (f"  val {record['val_loss']:.3f} (moves {record['val_offset_nll']:.3f}, pen {record['val_pen_ce']:.3f})"
                 if "val_loss" in record else "") + f"  [{time.time() - started:.0f}s]", flush=True)


def main() -> None:
    run = TrainingRun(parse_arguments())
    if run.args.resume:
        run.resume()
    run.train()


if __name__ == "__main__":
    main()
