import torch
import matplotlib.pyplot as plt
data = torch.load("predictions/sample_2.pt")
img = data["image"].squeeze().numpy()
gt = data["mask_gt"].squeeze().numpy()
pred = data["mask_pred"].squeeze().numpy()
fig, axs = plt.subplots(1, 3, figsize=(12, 4))
axs[0].imshow(img, cmap="gray"); axs[0].set_title("Image")
axs[1].imshow(gt, cmap="gray"); axs[1].set_title("GT Mask")
axs[2].imshow(pred, cmap="gray"); axs[2].set_title("Pred Mask")
for a in axs: a.axis("off")
plt.show()