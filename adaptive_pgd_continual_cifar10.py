"""
Continual adaptive PGD training for a CLIP-based adversarial detector on CIFAR-10.

Model: CLIP ViT-B/16
Dataset: CIFAR-10
Attack: PGD only
Detector: MLP trained on differentiable CLIP features

The script does the following:

1. Loads CIFAR-10.
2. Loads CLIP ViT-B/16.
3. Builds CIFAR-10 text prompts.
4. Generates standard PGD adversarial examples.
5. Trains a detector to separate clean images from PGD adversarial images.
6. Repeatedly generates adaptive PGD adversarial examples against the current detector.
7. Continually retrains the detector using clean, standard PGD, and adaptive PGD samples.
8. Saves metrics, detector probabilities, CLIP predictions, and labels for plotting.

Expected detector labels:
    0 = clean
    1 = adversarial

Example:
    python adaptive_pgd_continual_cifar10.py \
        --data_root ./data \
        --output_dir ./adaptive_pgd_results \
        --device cuda \
        --train_subset 10000 \
        --test_subset 2000 \
        --init_detector_epochs 5 \
        --continual_rounds 5 \
        --detector_epochs_per_round 3

Dependencies:
    pip install torch torchvision open_clip_torch scikit-learn pandas tqdm
"""

import argparse
import json
import os
from dataclasses import dataclass, asdict
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms

try:
    import open_clip
except ImportError as exc:
    raise ImportError(
        "This script requires open_clip_torch. Install it with: pip install open_clip_torch"
    ) from exc


CIFAR10_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


@dataclass
class AttackConfig:
    eps: float = 8.0 / 255.0
    alpha: float = 2.0 / 255.0
    steps: int = 10
    random_start: bool = True
    targeted: bool = False
    detector_weight: float = 1.0


@dataclass
class TrainConfig:
    batch_size: int = 64
    detector_lr: float = 1e-3
    detector_weight_decay: float = 1e-4
    init_detector_epochs: int = 5
    detector_epochs_per_round: int = 3
    continual_rounds: int = 5
    train_subset: int = 10000
    test_subset: int = 2000
    seed: int = 0


class CLIPClassifier(nn.Module):
    """
    Wrapper around CLIP ViT-B/16 for CIFAR-10 classification.

    Images are expected in pixel space [0, 1] with shape [B, 3, 32, 32].
    They are resized and normalized inside this wrapper so PGD can be constrained
    naturally in pixel space.
    """

    def __init__(self, model_name: str, pretrained: str, class_names: List[str], device: torch.device):
        super().__init__()
        self.device = device
        self.model, _, _ = open_clip.create_model_and_transforms(
            model_name,
            pretrained=pretrained,
            device=device,
        )
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.class_names = class_names

        self.register_buffer(
            "clip_mean",
            torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "clip_std",
            torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1),
        )

        self.text_features = self._build_text_features(class_names).to(device)

    @torch.no_grad()
    def _build_text_features(self, class_names: List[str]) -> torch.Tensor:
        prompts = [f"a photo of a {c}" for c in class_names]
        tokens = self.tokenizer(prompts).to(self.device)
        text_features = self.model.encode_text(tokens)
        text_features = F.normalize(text_features.float(), dim=-1)
        return text_features

    def preprocess_images(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False)
        x = (x - self.clip_mean) / self.clip_std
        return x

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        x_clip = self.preprocess_images(x)
        image_features = self.model.encode_image(x_clip)
        image_features = F.normalize(image_features.float(), dim=-1)
        return image_features

    def logits_from_features(self, image_features: torch.Tensor) -> torch.Tensor:
        logits = image_features @ self.text_features.T
        if hasattr(self.model, "logit_scale"):
            logits = logits * self.model.logit_scale.exp().float()
        return logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        image_features = self.encode_image(x)
        logits = self.logits_from_features(image_features)
        return logits

    def detector_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Differentiable detector features.

        The detector sees:
            1. normalized CLIP image embedding
            2. CIFAR-10 prompt logits
            3. CIFAR-10 prompt probabilities

        These features are differentiable with respect to x, which allows adaptive PGD.
        """
        image_features = self.encode_image(x)
        logits = self.logits_from_features(image_features)
        probs = F.softmax(logits, dim=-1)
        return torch.cat([image_features, logits, probs], dim=-1)


class MLPDetector(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PGDAttack:
    def __init__(
        self,
        clip_model: CLIPClassifier,
        cfg: AttackConfig,
        detector: Optional[nn.Module] = None,
        device: torch.device = torch.device("cuda"),
    ):
        self.clip_model = clip_model
        self.detector = detector
        self.cfg = cfg
        self.device = device

    def generate(self, images: torch.Tensor, labels: torch.Tensor, adaptive: bool = False) -> torch.Tensor:
        cfg = self.cfg
        x_orig = images.to(self.device)
        y = labels.to(self.device)

        if cfg.random_start:
            x_adv = x_orig + torch.empty_like(x_orig).uniform_(-cfg.eps, cfg.eps)
            x_adv = torch.clamp(x_adv, 0.0, 1.0)
        else:
            x_adv = x_orig.clone()

        x_adv = x_adv.detach()

        for _ in range(cfg.steps):
            x_adv.requires_grad_(True)

            logits = self.clip_model(x_adv)
            ce_loss = F.cross_entropy(logits, y)

            if cfg.targeted:
                objective = -ce_loss
            else:
                objective = ce_loss

            if adaptive:
                if self.detector is None:
                    raise ValueError("adaptive=True requires a detector.")

                detector_features = self.clip_model.detector_features(x_adv)
                detector_logits = self.detector(detector_features)

                clean_targets = torch.zeros(x_adv.size(0), dtype=torch.long, device=self.device)
                detector_clean_loss = F.cross_entropy(detector_logits, clean_targets)

                # PGD performs gradient ascent. Subtracting this term encourages
                # detector classification as clean while preserving CLIP attack success.
                objective = objective - cfg.detector_weight * detector_clean_loss

            grad = torch.autograd.grad(objective, x_adv)[0]

            with torch.no_grad():
                x_adv = x_adv + cfg.alpha * grad.sign()
                delta = torch.clamp(x_adv - x_orig, min=-cfg.eps, max=cfg.eps)
                x_adv = torch.clamp(x_orig + delta, min=0.0, max=1.0)

            x_adv = x_adv.detach()

        return x_adv


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def make_loaders(data_root: str, train_subset: int, test_subset: int, batch_size: int, seed: int):
    tfm = transforms.Compose([transforms.ToTensor()])

    train_set = datasets.CIFAR10(root=data_root, train=True, download=True, transform=tfm)
    test_set = datasets.CIFAR10(root=data_root, train=False, download=True, transform=tfm)

    rng = np.random.default_rng(seed)

    if train_subset > 0 and train_subset < len(train_set):
        train_idx = rng.choice(len(train_set), size=train_subset, replace=False)
        train_set = Subset(train_set, train_idx)

    if test_subset > 0 and test_subset < len(test_set):
        test_idx = rng.choice(len(test_set), size=test_subset, replace=False)
        test_set = Subset(test_set, test_idx)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    return train_loader, test_loader


@torch.no_grad()
def clip_accuracy(clip_model: CLIPClassifier, loader: DataLoader, device: torch.device) -> float:
    clip_model.eval()
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="CLIP clean accuracy", leave=False):
        images = images.to(device)
        labels = labels.to(device)
        logits = clip_model(images)
        preds = logits.argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.numel()

    return correct / max(total, 1)


@torch.no_grad()
def infer_detector_input_dim(clip_model: CLIPClassifier, device: torch.device) -> int:
    dummy = torch.zeros(2, 3, 32, 32, device=device)
    features = clip_model.detector_features(dummy)
    return features.shape[-1]


def collect_detector_dataset(
    clip_model: CLIPClassifier,
    detector: Optional[nn.Module],
    clean_loader: DataLoader,
    attack_cfg: AttackConfig,
    device: torch.device,
    include_clean: bool = True,
    include_standard_pgd: bool = True,
    include_adaptive_pgd: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Builds a detector training set in feature space.

    Returns:
        X: detector features
        y: detector labels, 0 for clean and 1 for adversarial
    """
    clip_model.eval()
    if detector is not None:
        detector.eval()

    standard_attack = PGDAttack(clip_model, attack_cfg, detector=None, device=device)
    adaptive_attack = PGDAttack(clip_model, attack_cfg, detector=detector, device=device)

    all_features = []
    all_labels = []

    for images, labels in tqdm(clean_loader, desc="Collect detector data", leave=False):
        images = images.to(device)
        labels = labels.to(device)

        if include_clean:
            with torch.no_grad():
                clean_features = clip_model.detector_features(images).detach().cpu()
            clean_labels = torch.zeros(clean_features.size(0), dtype=torch.long)
            all_features.append(clean_features)
            all_labels.append(clean_labels)

        if include_standard_pgd:
            x_adv = standard_attack.generate(images, labels, adaptive=False)
            with torch.no_grad():
                adv_features = clip_model.detector_features(x_adv).detach().cpu()
            adv_labels = torch.ones(adv_features.size(0), dtype=torch.long)
            all_features.append(adv_features)
            all_labels.append(adv_labels)

        if include_adaptive_pgd:
            if detector is None:
                raise ValueError("Adaptive PGD data collection requires a detector.")
            x_adapt = adaptive_attack.generate(images, labels, adaptive=True)
            with torch.no_grad():
                adapt_features = clip_model.detector_features(x_adapt).detach().cpu()
            adapt_labels = torch.ones(adapt_features.size(0), dtype=torch.long)
            all_features.append(adapt_features)
            all_labels.append(adapt_labels)

    X = torch.cat(all_features, dim=0)
    y = torch.cat(all_labels, dim=0)
    return X, y


def train_detector_on_features(
    detector: nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    batch_size: int,
) -> List[Dict[str, float]]:
    detector.train()

    dataset = TensorDataset(X, y)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    opt = torch.optim.AdamW(detector.parameters(), lr=lr, weight_decay=weight_decay)

    history = []

    for epoch in range(epochs):
        losses = []
        correct = 0
        total = 0

        for xb, yb in tqdm(loader, desc=f"Train detector epoch {epoch + 1}/{epochs}", leave=False):
            xb = xb.to(device)
            yb = yb.to(device)

            logits = detector(xb)
            loss = F.cross_entropy(logits, yb)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            losses.append(loss.item())
            preds = logits.argmax(dim=-1)
            correct += (preds == yb).sum().item()
            total += yb.numel()

        history.append(
            {
                "detector_train_loss": float(np.mean(losses)),
                "detector_train_acc": correct / max(total, 1),
            }
        )

    return history


@torch.no_grad()
def compute_basic_detector_metrics(detector_labels, detector_scores, threshold: float = 0.5):
    detector_preds = (detector_scores >= threshold).astype(np.int64)

    acc = accuracy_score(detector_labels, detector_preds)

    try:
        auc = roc_auc_score(detector_labels, detector_scores)
    except ValueError:
        auc = float("nan")

    cm = confusion_matrix(detector_labels, detector_preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    fpr = fp / max(fp + tn, 1)
    tpr = tp / max(tp + fn, 1)

    return {
        "detector_acc": acc,
        "detector_auc": auc,
        "detector_fpr_at_0_5": fpr,
        "detector_tpr_at_0_5": tpr,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def evaluate_attack_and_detector(
    clip_model: CLIPClassifier,
    detector: nn.Module,
    loader: DataLoader,
    attack_cfg: AttackConfig,
    device: torch.device,
    adaptive: bool,
    save_prefix: str,
) -> Dict[str, float]:
    clip_model.eval()
    detector.eval()

    attack = PGDAttack(clip_model, attack_cfg, detector=detector if adaptive else None, device=device)

    all_detector_labels = []
    all_detector_scores = []
    all_clip_labels = []
    all_clip_preds_clean = []
    all_clip_preds_adv = []
    all_clip_conf_clean = []
    all_clip_conf_adv = []

    clean_correct = 0
    adv_correct = 0
    total = 0

    for images, labels in tqdm(loader, desc=f"Evaluate {'adaptive' if adaptive else 'standard'} PGD", leave=False):
        images = images.to(device)
        labels = labels.to(device)

        with torch.no_grad():
            clean_logits = clip_model(images)
            clean_probs = F.softmax(clean_logits, dim=-1)
            clean_preds = clean_logits.argmax(dim=-1)
            clean_conf = clean_probs.max(dim=-1).values

        x_adv = attack.generate(images, labels, adaptive=adaptive)

        with torch.no_grad():
            adv_logits = clip_model(x_adv)
            adv_probs = F.softmax(adv_logits, dim=-1)
            adv_preds = adv_logits.argmax(dim=-1)
            adv_conf = adv_probs.max(dim=-1).values

            clean_detector_features = clip_model.detector_features(images)
            adv_detector_features = clip_model.detector_features(x_adv)

            clean_detector_logits = detector(clean_detector_features)
            adv_detector_logits = detector(adv_detector_features)

            clean_detector_scores = F.softmax(clean_detector_logits, dim=-1)[:, 1]
            adv_detector_scores = F.softmax(adv_detector_logits, dim=-1)[:, 1]

        clean_correct += (clean_preds == labels).sum().item()
        adv_correct += (adv_preds == labels).sum().item()
        total += labels.numel()

        all_detector_labels.append(torch.zeros(labels.size(0), dtype=torch.long).cpu())
        all_detector_labels.append(torch.ones(labels.size(0), dtype=torch.long).cpu())
        all_detector_scores.append(clean_detector_scores.detach().cpu())
        all_detector_scores.append(adv_detector_scores.detach().cpu())

        all_clip_labels.append(labels.detach().cpu())
        all_clip_preds_clean.append(clean_preds.detach().cpu())
        all_clip_preds_adv.append(adv_preds.detach().cpu())
        all_clip_conf_clean.append(clean_conf.detach().cpu())
        all_clip_conf_adv.append(adv_conf.detach().cpu())

    detector_labels = torch.cat(all_detector_labels).numpy()
    detector_scores = torch.cat(all_detector_scores).numpy()

    clip_labels = torch.cat(all_clip_labels).numpy()
    clip_preds_clean = torch.cat(all_clip_preds_clean).numpy()
    clip_preds_adv = torch.cat(all_clip_preds_adv).numpy()
    clip_conf_clean = torch.cat(all_clip_conf_clean).numpy()
    clip_conf_adv = torch.cat(all_clip_conf_adv).numpy()

    np.savez(
        save_prefix + "_raw_outputs.npz",
        detector_labels=detector_labels,
        detector_scores=detector_scores,
        clip_labels=clip_labels,
        clip_preds_clean=clip_preds_clean,
        clip_preds_adv=clip_preds_adv,
        clip_conf_clean=clip_conf_clean,
        clip_conf_adv=clip_conf_adv,
    )

    metrics = compute_basic_detector_metrics(detector_labels, detector_scores)
    metrics.update(
        {
            "clip_clean_acc": clean_correct / max(total, 1),
            "clip_adv_acc": adv_correct / max(total, 1),
            "clip_attack_success_rate": 1.0 - adv_correct / max(total, 1),
        }
    )

    return metrics


def save_metrics_csv(rows: List[Dict[str, float]], path: str):
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./adaptive_pgd_results")
    parser.add_argument("--device", type=str, default="cuda")

    parser.add_argument("--model_name", type=str, default="ViT-B-16")
    parser.add_argument("--pretrained", type=str, default="openai")

    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--train_subset", type=int, default=10000)
    parser.add_argument("--test_subset", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--eps", type=float, default=8.0 / 255.0)
    parser.add_argument("--alpha", type=float, default=2.0 / 255.0)
    parser.add_argument("--pgd_steps", type=int, default=10)
    parser.add_argument("--detector_weight", type=float, default=1.0)

    parser.add_argument("--detector_lr", type=float, default=1e-3)
    parser.add_argument("--detector_weight_decay", type=float, default=1e-4)
    parser.add_argument("--init_detector_epochs", type=int, default=5)
    parser.add_argument("--detector_epochs_per_round", type=int, default=3)
    parser.add_argument("--continual_rounds", type=int, default=5)

    parser.add_argument("--detector_hidden_dim", type=int, default=256)
    parser.add_argument("--detector_dropout", type=float, default=0.2)

    # In Jupyter/IPython, the kernel injects extra arguments such as --f=...kernel.json.
    # parse_known_args() keeps the script runnable both as a .py file and inside notebooks.
    args, unknown_args = parser.parse_known_args()
    if unknown_args:
        print(f"Ignoring unknown arguments injected by the environment: {unknown_args}")

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    attack_cfg = AttackConfig(
        eps=args.eps,
        alpha=args.alpha,
        steps=args.pgd_steps,
        random_start=True,
        targeted=False,
        detector_weight=args.detector_weight,
    )

    train_cfg = TrainConfig(
        batch_size=args.batch_size,
        detector_lr=args.detector_lr,
        detector_weight_decay=args.detector_weight_decay,
        init_detector_epochs=args.init_detector_epochs,
        detector_epochs_per_round=args.detector_epochs_per_round,
        continual_rounds=args.continual_rounds,
        train_subset=args.train_subset,
        test_subset=args.test_subset,
        seed=args.seed,
    )

    config = {
        "args": vars(args),
        "attack_cfg": asdict(attack_cfg),
        "train_cfg": asdict(train_cfg),
        "class_names": CIFAR10_CLASSES,
    }

    with open(os.path.join(args.output_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print("Loading CIFAR-10...")
    train_loader, test_loader = make_loaders(
        data_root=args.data_root,
        train_subset=args.train_subset,
        test_subset=args.test_subset,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    print("Loading CLIP ViT-B/16...")
    clip_model = CLIPClassifier(
        model_name=args.model_name,
        pretrained=args.pretrained,
        class_names=CIFAR10_CLASSES,
        device=device,
    ).to(device)

    input_dim = infer_detector_input_dim(clip_model, device)
    detector = MLPDetector(
        input_dim=input_dim,
        hidden_dim=args.detector_hidden_dim,
        dropout=args.detector_dropout,
    ).to(device)

    print(f"Detector input dimension: {input_dim}")

    all_metric_rows = []
    all_train_rows = []

    print("Collecting initial detector training data: clean + standard PGD...")
    X_train, y_train = collect_detector_dataset(
        clip_model=clip_model,
        detector=None,
        clean_loader=train_loader,
        attack_cfg=attack_cfg,
        device=device,
        include_clean=True,
        include_standard_pgd=True,
        include_adaptive_pgd=False,
    )

    torch.save({"X": X_train, "y": y_train}, os.path.join(args.output_dir, "detector_train_round_0.pt"))

    print("Training initial detector...")
    history = train_detector_on_features(
        detector=detector,
        X=X_train,
        y=y_train,
        device=device,
        epochs=args.init_detector_epochs,
        lr=args.detector_lr,
        weight_decay=args.detector_weight_decay,
        batch_size=args.batch_size,
    )

    for epoch_idx, h in enumerate(history):
        row = {"round": 0, "epoch": epoch_idx + 1, **h}
        all_train_rows.append(row)

    torch.save(detector.state_dict(), os.path.join(args.output_dir, "detector_round_0.pt"))
    save_metrics_csv(all_train_rows, os.path.join(args.output_dir, "detector_training_history.csv"))

    print("Evaluating initial detector on standard and adaptive PGD...")
    for adaptive in [False, True]:
        tag = "adaptive" if adaptive else "standard"
        metrics = evaluate_attack_and_detector(
            clip_model=clip_model,
            detector=detector,
            loader=test_loader,
            attack_cfg=attack_cfg,
            device=device,
            adaptive=adaptive,
            save_prefix=os.path.join(args.output_dir, f"round_0_{tag}"),
        )
        metrics.update({"round": 0, "attack_type": tag})
        all_metric_rows.append(metrics)

    save_metrics_csv(all_metric_rows, os.path.join(args.output_dir, "metrics_by_round.csv"))

    # Continual adaptive training loop.
    # Each round adds newly generated adaptive PGD examples to the detector training set.
    for round_idx in range(1, args.continual_rounds + 1):
        print(f"\nContinual round {round_idx}/{args.continual_rounds}")

        print("Generating new adaptive PGD data against the current detector...")
        X_new, y_new = collect_detector_dataset(
            clip_model=clip_model,
            detector=detector,
            clean_loader=train_loader,
            attack_cfg=attack_cfg,
            device=device,
            include_clean=False,
            include_standard_pgd=False,
            include_adaptive_pgd=True,
        )

        X_train = torch.cat([X_train, X_new], dim=0)
        y_train = torch.cat([y_train, y_new], dim=0)

        torch.save(
            {"X": X_train, "y": y_train},
            os.path.join(args.output_dir, f"detector_train_round_{round_idx}.pt"),
        )

        print("Retraining detector on accumulated detector data...")
        history = train_detector_on_features(
            detector=detector,
            X=X_train,
            y=y_train,
            device=device,
            epochs=args.detector_epochs_per_round,
            lr=args.detector_lr,
            weight_decay=args.detector_weight_decay,
            batch_size=args.batch_size,
        )

        for epoch_idx, h in enumerate(history):
            row = {"round": round_idx, "epoch": epoch_idx + 1, **h}
            all_train_rows.append(row)

        torch.save(detector.state_dict(), os.path.join(args.output_dir, f"detector_round_{round_idx}.pt"))
        save_metrics_csv(all_train_rows, os.path.join(args.output_dir, "detector_training_history.csv"))

        print("Evaluating detector after continual update...")
        for adaptive in [False, True]:
            tag = "adaptive" if adaptive else "standard"
            metrics = evaluate_attack_and_detector(
                clip_model=clip_model,
                detector=detector,
                loader=test_loader,
                attack_cfg=attack_cfg,
                device=device,
                adaptive=adaptive,
                save_prefix=os.path.join(args.output_dir, f"round_{round_idx}_{tag}"),
            )
            metrics.update({"round": round_idx, "attack_type": tag})
            all_metric_rows.append(metrics)

        save_metrics_csv(all_metric_rows, os.path.join(args.output_dir, "metrics_by_round.csv"))

    print("\nDone.")
    print(f"Results saved to: {args.output_dir}")
    print("Useful files:")
    print("  config.json")
    print("  metrics_by_round.csv")
    print("  detector_training_history.csv")
    print("  round_*_standard_raw_outputs.npz")
    print("  round_*_adaptive_raw_outputs.npz")
    print("  detector_round_*.pt")
    print("  detector_train_round_*.pt")


if __name__ == "__main__":
    main()
