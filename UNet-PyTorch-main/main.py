import os
import torch
import matplotlib.pyplot as plt
from torch import optim, nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from torch.utils.data import Subset

from unet import UNet
from losses import DiceCrossEntropyLoss
from camus_dataset import (
    CamusDataset,
    camus_training_slice_mean_intensity,
    patient_id_from_image_path,
    patient_level_train_val_indices,
    scalar_iqr_keep_bounds,
    scalar_outside_iqr_bounds,
)



def segmentation_metrics(
    pred_logits: torch.Tensor,
    mask: torch.Tensor,
    num_classes: int = 4,
    eps: float = 1e-6,
) -> tuple[float, float, list[float]]:
    pred = torch.argmax(pred_logits, dim=1)

    pred_1h = torch.nn.functional.one_hot(pred, num_classes=num_classes).permute(0, 3, 1, 2).float()
    mask_1h = torch.nn.functional.one_hot(mask, num_classes=num_classes).permute(0, 3, 1, 2).float()

    pred_flat = pred_1h.view(pred_1h.size(0), num_classes, -1)
    mask_flat = mask_1h.view(mask_1h.size(0), num_classes, -1)

    intersection = (pred_flat * mask_flat).sum(dim=2)
    pred_sum = pred_flat.sum(dim=2)
    mask_sum = mask_flat.sum(dim=2)

    dice = (2.0 * intersection + eps) / (pred_sum + mask_sum + eps)
    union = pred_sum + mask_sum - intersection
    iou = (intersection + eps) / (union + eps)

    dice_per_class = dice.mean(dim=0).tolist()
    return dice.mean().item(), iou.mean().item(), dice_per_class


def dice_iou(pred_logits, mask, num_classes: int = 4, eps: float = 1e-6):
    dice, iou, _ = segmentation_metrics(pred_logits, mask, num_classes, eps)
    return dice, iou


def format_dice_per_class(dice_per_class: list[float], class_names: list[str]) -> str:
    return " | ".join(f"{name}={score:.4f}" for name, score in zip(class_names, dice_per_class))


def evaluate_loader(model, dataloader, criterion, device, num_classes: int = 4):
    
    model.eval()
    running_loss = 0.0
    running_dice = 0.0
    running_iou = 0.0
    dice_class_sum = torch.zeros(num_classes, dtype=torch.float64)
    n_batches = 0

    with torch.no_grad():
        for img_mask in dataloader:
            img = img_mask[0].float().to(device)
            mask = img_mask[1].long().to(device)
            y_pred = model(img)
            running_loss += criterion(y_pred, mask).item()
            dice, iou, dice_pc = segmentation_metrics(y_pred, mask, num_classes=num_classes)
            running_dice += dice
            running_iou += iou
            dice_class_sum += torch.tensor(dice_pc, dtype=torch.float64)
            n_batches += 1

    if n_batches == 0:
        nan = float("nan")
        return nan, nan, nan, [nan] * num_classes

    dice_per_class = (dice_class_sum / n_batches).tolist()
    return (
        running_loss / n_batches,
        running_dice / n_batches,
        running_iou / n_batches,
        dice_per_class,
    )


def save_training_plots(
    train_losses,
    val_losses,
    val_dices,
    val_ious,
    out_dir: str = "training_plots",
):
    os.makedirs(out_dir, exist_ok=True)
    epochs = list(range(1, len(train_losses) + 1))

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, marker="o", label="Train Loss")
    plt.plot(epochs, val_losses, marker="o", label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "loss_curve.png"), dpi=150)
    plt.close()

  
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, val_dices, marker="o", label="Val Dice")
    plt.plot(epochs, val_ious, marker="o", label="Val IoU")
    plt.xlabel("Epoch")
    plt.ylabel("Score")
    plt.title("Validation Dice and IoU")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "val_metrics_curve.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    LEARNING_RATE = 3e-4
    LR_SCHEDULER_MIN = 1e-6  
    WEIGHT_DECAY = 1e-4
    DROPOUT_P = 0.1
    ACTIVATION = "silu" 
    IMAGE_SIZE = 256  
    BATCH_SIZE = 4 
    EPOCHS = 50
    EARLY_STOPPING_PATIENCE = 15  # zaustavi ako val Dice ne raste toliko epoha
    NUM_CLASSES = 4
    CLASS_NAMES = ["pozadina", "LV", "miokard", "LA"]  
    DATA_PATH = r"C:\Users\Ivanković\Desktop\Zavrsni Rad\CAMUS_public\database_nifti"
    TEST_DATA_PATH = r"C:\Users\Ivanković\Desktop\Zavrsni Rad\testing_data"
    MODEL_SAVE_PATH = r"C:\models\unet_4class.pth"

    DATA_PATH = "/content/drive/MyDrive/Zavrsni Rad/CAMUS_public/database_nifti"
    TEST_DATA_PATH = "/content/drive/MyDrive/Zavrsni Rad/testing_data"
    MODEL_SAVE_PATH = "/content/drive/MyDrive/Zavrsni Rad/models/unet_4class.pth"

   
    FILTER_TRAIN_INTENSITY_EXTREMES = False
    if FILTER_TRAIN_INTENSITY_EXTREMES:
        _root, _ext = os.path.splitext(MODEL_SAVE_PATH)
        MODEL_SAVE_PATH = f"{_root}_train_intensity_iqr{_ext}"
    PLOTS_OUT_DIR = (
        "training_plots_train_intensity_iqr" if FILTER_TRAIN_INTENSITY_EXTREMES else "training_plots_all_intensity"
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    CAMUS_VIEW = "4CH"
    split_base = CamusDataset(
        DATA_PATH, view=CAMUS_VIEW, augment=False, filter_poor_quality=False, image_size=IMAGE_SIZE
    )
    train_indices, val_indices = patient_level_train_val_indices(
        split_base.samples, train_frac=0.8, seed=42
    )
    train_patients = {patient_id_from_image_path(split_base.samples[i][0]) for i in train_indices}
    val_patients = {patient_id_from_image_path(split_base.samples[i][0]) for i in val_indices}
    print(
        f"Patient-level split: {len(train_patients)} train / {len(val_patients)} val pacijenata, "
        f"{len(train_indices)} train / {len(val_indices)} val uzoraka"
    )
    if FILTER_TRAIN_INTENSITY_EXTREMES:
        train_means = [
            camus_training_slice_mean_intensity(split_base.samples[i][0], split_base.samples[i][1])
            for i in train_indices
        ]
        int_bounds = scalar_iqr_keep_bounds([m for m in train_means if m is not None])
        train_indices_ok = [
            i
            for i, m in zip(train_indices, train_means)
            if not scalar_outside_iqr_bounds(m, int_bounds)
        ]
        print(
            f"Trening uzoraka: {len(train_indices)} → {len(train_indices_ok)} "
            f"(IQR intenzitet, bounds={int_bounds})"
        )
    else:
        train_indices_ok = train_indices
    train_samples = [split_base.samples[i] for i in train_indices_ok]
    train_dataset = CamusDataset(
        DATA_PATH, view=CAMUS_VIEW, augment=True, samples=train_samples, image_size=IMAGE_SIZE
    )
    val_dataset = Subset(split_base, val_indices)

    train_dataloader = DataLoader(dataset=train_dataset,
                                batch_size=BATCH_SIZE,
                                shuffle=True)
    val_dataloader = DataLoader(dataset=val_dataset,
                                batch_size=BATCH_SIZE,
                                shuffle=False)

    test_dataset = CamusDataset(TEST_DATA_PATH, view=CAMUS_VIEW, augment=False, image_size=IMAGE_SIZE)
    test_dataloader = DataLoader(dataset=test_dataset,
                                 batch_size=BATCH_SIZE,
                                 shuffle=False)

    model = UNet(
        in_channels=1,
        num_classes=4,
        dropout_p=DROPOUT_P,
        activation=ACTIVATION,
    ).to(device)
    print(
        f"Aktivacija: {ACTIVATION} | image_size: {IMAGE_SIZE} | "
        f"max_epoha={EPOCHS} | early_stopping={EARLY_STOPPING_PATIENCE}"
    )
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS, eta_min=LR_SCHEDULER_MIN
    )
    criterion = DiceCrossEntropyLoss(
        num_classes=NUM_CLASSES, ce_weight=0.3, dice_weight=0.7, include_background=False
    )

    train_losses = []
    val_losses = []
    val_dices = []
    val_ious = []
    best_val_dice = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH) or ".", exist_ok=True)

    for epoch in tqdm(range(EPOCHS)):
        model.train()
        train_running_loss = 0
        for idx, img_mask in enumerate(tqdm(train_dataloader)):
            img = img_mask[0].float().to(device)
            mask = img_mask[1].long().to(device)

            y_pred = model(img)
            optimizer.zero_grad()

            loss = criterion(y_pred, mask)
            train_running_loss += loss.item()
            
            loss.backward()
            optimizer.step()

        train_loss = train_running_loss / (idx + 1)

        val_loss, val_dice, val_iou, val_dice_per_class = evaluate_loader(
            model, val_dataloader, criterion, device, num_classes=NUM_CLASSES
        )

        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        print("-" * 30)
        print(f"Train Loss EPOCH {epoch+1}: {train_loss:.4f}")
        print(f"Valid Loss EPOCH {epoch+1}: {val_loss:.4f}")
        print(f"Valid Dice EPOCH {epoch+1}: {val_dice:.4f}")
        print(f"Valid IoU EPOCH {epoch+1}: {val_iou:.4f}")
        print(f"Val Dice/klasa: {format_dice_per_class(val_dice_per_class, CLASS_NAMES)}")
        print(f"LR EPOCH {epoch+1}: {current_lr:.2e}")

        if val_dice > best_val_dice:
            best_val_dice = val_dice
            best_epoch = epoch + 1
            epochs_without_improvement = 0
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f">> Spremljen najbolji model (epoha {best_epoch}, val Dice={best_val_dice:.4f})")
        else:
            epochs_without_improvement += 1
            print(
                f">> Nema poboljšanja ({epochs_without_improvement}/{EARLY_STOPPING_PATIENCE}), "
                f"najbolji val Dice={best_val_dice:.4f} (epoha {best_epoch})"
            )

        print("-" * 30)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_dices.append(val_dice)
        val_ious.append(val_iou)

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print(
                f"Early stopping nakon epoche {epoch+1} "
                f"(val Dice bez poboljšanja {EARLY_STOPPING_PATIENCE} epoha)."
            )
            break

    print(
        f"\nTrening završen. Najbolja epoha: {best_epoch}, "
        f"najbolji val Dice: {best_val_dice:.4f}"
    )
    if best_epoch > 0 and os.path.isfile(MODEL_SAVE_PATH):
        model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device))
        print(f"Učitan najbolji model za test: {MODEL_SAVE_PATH}")
    else:
        print("Upozorenje: nije spremljen najbolji model — test koristi zadnju epohu.")

    save_training_plots(
        train_losses=train_losses,
        val_losses=val_losses,
        val_dices=val_dices,
        val_ious=val_ious,
        out_dir=PLOTS_OUT_DIR,
    )
    print(f"Saved plots in '{PLOTS_OUT_DIR}/'")

    print("\n--- Test skup (najbolji model) ---")
    test_loss, test_dice, test_iou, test_dice_per_class = evaluate_loader(
        model, test_dataloader, criterion, device, num_classes=NUM_CLASSES
    )
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Dice: {test_dice:.4f}")
    print(f"Test IoU: {test_iou:.4f}")
    print(f"Test Dice/klasa: {format_dice_per_class(test_dice_per_class, CLASS_NAMES)}")
