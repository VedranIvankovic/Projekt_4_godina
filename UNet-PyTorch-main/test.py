import os
import torch
from torch.utils.data import DataLoader

from unet import UNet
from camus_dataset import CamusDataset

if __name__ == "__main__":
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    TEST_DATA_PATH = r"C:\Users\Ivanković\Desktop\Zavrsni Rad\testing_data"
    MODEL_PATH = r"C:\models\unet.pth"
    DROPOUT_P = 0.1  # mora odgovarati treningu u main.py

    dataset = CamusDataset(TEST_DATA_PATH, augment=False)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

    model = UNet(in_channels=1, num_classes=1, dropout_p=DROPOUT_P).to(DEVICE)
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.eval()

    os.makedirs("predictions", exist_ok=True)

    with torch.no_grad():
        for i, (img, mask) in enumerate(dataloader):
            img = img.to(DEVICE)
            mask = mask.to(DEVICE)

            logits = model(img)
            probs = torch.sigmoid(logits)
            pred = (probs > 0.5).float()

            torch.save(
                {
                    "image": img.cpu(),
                    "mask_gt": mask.cpu(),
                    "mask_pred": pred.cpu(),
                },
                f"predictions/sample_{i}.pt",
            )

            if i >= 4:
                break

    print("Saved predictions to 'predictions/' folder.")
