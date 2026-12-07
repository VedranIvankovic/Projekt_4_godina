
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from camus_dataset import CamusDataset
from unet import UNet

DATA_PATH = r"C:\Users\Ivanković\Desktop\Zavrsni Rad\CAMUS_public\database_nifti"

MODELS: list[tuple[str, str]] = [
    (r"C:\Users\Ivanković\Desktop\Zavrsni Rad\modeli\modelobicni.pth", "baseline"),
    (r"C:\Users\Ivanković\Desktop\Zavrsni Rad\modeli\modelfiltriraneslikesalosimkontrastom.pth", "Filtrirane slike lošeg kontrasta")
]

SAMPLE_INDEX = 455
CAMUS_VIEW = "4CH"
NUM_CLASSES = 4
DROPOUT_P = 0.1
ACTIVATION = "silu"  
IMAGE_SIZE = 320  # mora odgovarati treningu (256, 320, 384 …)
SAVE_FIG_PATH = ""  

FIND_MAX_DIFF = False
TOP_K = 5
MAX_SCAN_SAMPLES: int | None = None  
DISAGREEMENT_FOREGROUND_ONLY = True  

CLASS_COLORS = np.array(
    [
        [0.0, 0.0, 0.0],      
        [1.0, 0.2, 0.2],       
        [0.2, 0.9, 0.3],      
        [0.2, 0.5, 1.0],       
    ],
    dtype=np.float32,
)


def mask_to_rgb(mask: np.ndarray, num_classes: int = 4) -> np.ndarray:
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    for c in range(num_classes):
        rgb[mask == c] = CLASS_COLORS[c]
    return rgb


def overlay_mask_on_image(
    image: np.ndarray,
    mask: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    img = image.astype(np.float32)
    lo, hi = float(img.min()), float(img.max())
    if hi > lo:
        img = (img - lo) / (hi - lo)
    else:
        img = np.zeros_like(img)
    base = np.stack([img, img, img], axis=-1)
    colored = mask_to_rgb(mask)
    fg = mask > 0
    out = base.copy()
    out[fg] = (1.0 - alpha) * base[fg] + alpha * colored[fg]
    return np.clip(out, 0.0, 1.0)


@torch.no_grad()
def predict_mask(model: UNet, image: torch.Tensor, device: str) -> np.ndarray:
    logits = model(image.unsqueeze(0).to(device))
    return torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()


def disagreement_score(
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    foreground_only: bool = True,
) -> float:
    disagree = pred_a != pred_b
    if foreground_only:
        fg = (pred_a > 0) | (pred_b > 0)
        if not fg.any():
            return 0.0
        return float(disagree[fg].mean())
    return float(disagree.mean())


@dataclass
class DisagreementResult:
    index: int
    score: float
    patient: str
    filename: str


def sample_info_from_dataset(dataset: CamusDataset, index: int) -> str:
    img_path, _ = dataset.samples[index]
    return (
        f"index={index} | {os.path.basename(os.path.dirname(img_path))} | "
        f"{os.path.basename(img_path)}"
    )


def load_model(model_path: str, device: str) -> UNet:
    model = UNet(
        in_channels=1,
        num_classes=NUM_CLASSES,
        dropout_p=DROPOUT_P,
        activation=ACTIVATION,
    )
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def plot_comparison(
    image: torch.Tensor,
    gt_mask: torch.Tensor,
    predictions: list[tuple[str, np.ndarray]],
    sample_info: str,
    save_path: str = "",
) -> None:
    image_np = image.squeeze(0).cpu().numpy()
    gt_np = gt_mask.cpu().numpy()

    n_cols = 2 + len(predictions)
    fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 4))
    if n_cols == 1:
        axes = [axes]

    axes[0].imshow(image_np, cmap="gray")
    axes[0].set_title("Echo")
    axes[0].axis("off")

    axes[1].imshow(overlay_mask_on_image(image_np, gt_np))
    axes[1].set_title("GT maska")
    axes[1].axis("off")

    for ax, (name, pred) in zip(axes[2:], predictions):
        ax.imshow(overlay_mask_on_image(image_np, pred))
        ax.set_title(name)
        ax.axis("off")

    fig.suptitle(sample_info, fontsize=10)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Spremljeno: {save_path}")
    plt.show()


def overlay_disagreement_on_image(image: np.ndarray, diff: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    img = image.astype(np.float32)
    lo, hi = float(img.min()), float(img.max())
    if hi > lo:
        img = (img - lo) / (hi - lo)
    else:
        img = np.zeros_like(img)
    base = np.stack([img, img, img], axis=-1)
    out = base.copy()
    highlight = np.array([1.0, 0.15, 0.15], dtype=np.float32)
    out[diff] = (1.0 - alpha) * base[diff] + alpha * highlight
    return np.clip(out, 0.0, 1.0)


def plot_disagreement_map(
    image: torch.Tensor,
    gt_mask: torch.Tensor,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    label_a: str,
    label_b: str,
    sample_info: str,
    score: float,
    save_path: str = "",
) -> None:
    image_np = image.squeeze(0).cpu().numpy()
    gt_np = gt_mask.cpu().numpy()
    diff = pred_a != pred_b

    fig, axes = plt.subplots(1, 6, figsize=(24, 4))
    axes[0].imshow(image_np, cmap="gray")
    axes[0].set_title("Echo")
    axes[1].imshow(overlay_mask_on_image(image_np, gt_np))
    axes[1].set_title("GT")
    axes[2].imshow(overlay_mask_on_image(image_np, pred_a))
    axes[2].set_title(label_a)
    axes[3].imshow(overlay_mask_on_image(image_np, pred_b))
    axes[3].set_title(label_b)
    axes[4].imshow(diff.astype(float), cmap="hot", vmin=0, vmax=1)
    axes[4].set_title("Razlika (mapa)")
    axes[5].imshow(overlay_disagreement_on_image(image_np, diff))
    axes[5].set_title("Razlika (overlay)")
    for ax in axes:
        ax.axis("off")

    fig.suptitle(f"{sample_info}\n disagreement={score:.4f}", fontsize=10)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Spremljeno: {save_path}")
    plt.show()


@torch.no_grad()
def scan_model_disagreements(
    dataset: CamusDataset,
    model_a: UNet,
    model_b: UNet,
    device: str,
    foreground_only: bool = True,
    max_samples: int | None = None,
) -> list[DisagreementResult]:
    n = len(dataset) if max_samples is None else min(len(dataset), max_samples)
    results: list[DisagreementResult] = []

    for idx in tqdm(range(n), desc="Skeniranje razlika"):
        image, _ = dataset[idx]
        pred_a = predict_mask(model_a, image, device)
        pred_b = predict_mask(model_b, image, device)
        score = disagreement_score(pred_a, pred_b, foreground_only=foreground_only)
        img_path, _ = dataset.samples[idx]
        results.append(
            DisagreementResult(
                index=idx,
                score=score,
                patient=os.path.basename(os.path.dirname(img_path)),
                filename=os.path.basename(img_path),
            )
        )

    results.sort(key=lambda r: r.score, reverse=True)
    return results


def find_and_show_disagreements(
    data_path: str,
    model_entries: list[tuple[str, str]],
    view: str,
    top_k: int,
    max_samples: int | None,
    foreground_only: bool,
    save_dir: str,
    plot: bool,
) -> list[DisagreementResult]:
    if len(model_entries) < 2:
        raise ValueError("--find-diff zahtijeva točno 2 modela.")

    (path_a, label_a), (path_b, label_b) = model_entries[0], model_entries[1]
    for p in (path_a, path_b):
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Model ne postoji: {p}")

    dataset = CamusDataset(data_path, view=view, augment=False, image_size=IMAGE_SIZE)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Učitavam: {label_a} <- {path_a}")
    model_a = load_model(path_a, device)
    print(f"Učitavam: {label_b} <- {path_b}")
    model_b = load_model(path_b, device)

    ranked = scan_model_disagreements(
        dataset=dataset,
        model_a=model_a,
        model_b=model_b,
        device=device,
        foreground_only=foreground_only,
        max_samples=max_samples,
    )

    print(f"\nTop {top_k} uzoraka s najvećom razlikom ({label_a} vs {label_b}):")
    print(f"{'rank':>4}  {'idx':>5}  {'score':>7}  patient / file")
    print("-" * 60)
    for rank, r in enumerate(ranked[:top_k], start=1):
        print(f"{rank:4d}  {r.index:5d}  {r.score:7.4f}  {r.patient} / {r.filename}")

    if not plot:
        return ranked

    for rank, r in enumerate(ranked[:top_k], start=1):
        image, gt_mask = dataset[r.index]
        pred_a = predict_mask(model_a, image, device)
        pred_b = predict_mask(model_b, image, device)
        save_path = ""
        if save_dir:
            save_path = os.path.join(save_dir, f"diff_rank{rank:02d}_idx{r.index}.png")
        plot_disagreement_map(
            image=image,
            gt_mask=gt_mask,
            pred_a=pred_a,
            pred_b=pred_b,
            label_a=label_a,
            label_b=label_b,
            sample_info=sample_info_from_dataset(dataset, r.index),
            score=r.score,
            save_path=save_path,
        )

    return ranked


def parse_models_arg(models_args: list[str]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for i, path in enumerate(models_args):
        label = os.path.splitext(os.path.basename(path))[0]
        out.append((path, label))
    return out


def main(
    data_path: str,
    sample_index: int,
    model_entries: list[tuple[str, str]],
    view: str,
    save_fig_path: str,
) -> None:
    if not model_entries:
        raise ValueError("Navedi barem jedan model u MODELS ili --models.")

    dataset = CamusDataset(data_path, view=view, augment=False, image_size=IMAGE_SIZE)
    if sample_index < 0 or sample_index >= len(dataset):
        raise IndexError(
            f"sample_index={sample_index} izvan raspona [0, {len(dataset) - 1}]"
        )

    image, gt_mask = dataset[sample_index]
    img_path, mask_path = dataset.samples[sample_index]
    sample_info = (
        f"index={sample_index} | {os.path.basename(os.path.dirname(img_path))} | "
        f"{os.path.basename(img_path)}"
    )
    print(sample_info)
    print(f"  mask: {mask_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictions: list[tuple[str, np.ndarray]] = []

    for model_path, label in model_entries:
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"Model ne postoji: {model_path}")
        print(f"Učitavam: {label} <- {model_path}")
        model = load_model(model_path, device)
        pred = predict_mask(model, image, device)
        predictions.append((label, pred))

    plot_comparison(
        image=image,
        gt_mask=gt_mask,
        predictions=predictions,
        sample_info=sample_info,
        save_path=save_fig_path,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Usporedi GT i predikcije U-Net modela.")
    parser.add_argument("--data", default=None, help="Put do CAMUS database_nifti mape")
    parser.add_argument("--index", type=int, default=None, help="Indeks uzorka u datasetu")
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Putanje do .pth modela (može više)",
    )
    parser.add_argument("--view", default=None, help="4CH ili 2CH")
    parser.add_argument("--save", default=None, help="Put za spremanje slike")
    parser.add_argument(
        "--list",
        action="store_true",
        help="Ispiši indekse i putanje uzoraka, zatim izađi",
    )
    parser.add_argument(
        "--find-diff",
        action="store_true",
        help="Pronađi uzorke gdje se prva dva modela najviše razlikuju",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=None,
        help="Koliko najvećih razlika prikazati (zadano: TOP_K)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Ograniči skeniranje na prvih N uzoraka",
    )
    parser.add_argument(
        "--save-dir",
        default=None,
        help="Mapa za spremanje slika top razlika (npr. compare_diff/)",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Uz --find-diff samo ispiši rang, bez grafova",
    )
    parser.add_argument(
        "--all-pixels",
        action="store_true",
        help="Razlika na svim pikselima (ne samo foreground)",
    )
    args = parser.parse_args()

    data_path = args.data or DATA_PATH
    view = args.view or CAMUS_VIEW
    save_fig = args.save if args.save is not None else SAVE_FIG_PATH

    model_entries = parse_models_arg(args.models) if args.models else list(MODELS)

    if args.list:
        ds = CamusDataset(data_path, view=view, augment=False, image_size=IMAGE_SIZE)
        for i, (img_p, _) in enumerate(ds.samples):
            patient = os.path.basename(os.path.dirname(img_p))
            print(f"{i:4d}  {patient}  {os.path.basename(img_p)}")
    elif args.find_diff or FIND_MAX_DIFF:
        find_and_show_disagreements(
            data_path=data_path,
            model_entries=model_entries,
            view=view,
            top_k=args.top if args.top is not None else TOP_K,
            max_samples=args.max_samples if args.max_samples is not None else MAX_SCAN_SAMPLES,
            foreground_only=not args.all_pixels and DISAGREEMENT_FOREGROUND_ONLY,
            save_dir=args.save_dir or "",
            plot=not args.no_plot,
        )
    else:
        sample_index = args.index if args.index is not None else SAMPLE_INDEX
        main(
            data_path=data_path,
            sample_index=sample_index,
            model_entries=model_entries,
            view=view,
            save_fig_path=save_fig,
        )
