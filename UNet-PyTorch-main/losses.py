import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftDiceLoss(nn.Module):

    def __init__(
        self,
        num_classes: int,
        include_background: bool = False,
        smooth: float = 1e-6,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.include_background = include_background
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=1)
        target_1h = (
            F.one_hot(target, num_classes=self.num_classes)
            .permute(0, 3, 1, 2)
            .float()
        )

        dims = (0, 2, 3)
        intersection = (probs * target_1h).sum(dim=dims)
        cardinality = probs.sum(dim=dims) + target_1h.sum(dim=dims)
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)

        if not self.include_background and self.num_classes > 1:
            dice = dice[1:]

        return 1.0 - dice.mean()


class DiceCrossEntropyLoss(nn.Module):

    def __init__(
        self,
        num_classes: int,
        ce_weight: float = 0.5,
        dice_weight: float = 0.5,
        include_background: bool = False,
        class_weights: torch.Tensor | None = None,
    ):
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ce = nn.CrossEntropyLoss(weight=class_weights)
        self.dice = SoftDiceLoss(
            num_classes=num_classes,
            include_background=include_background,
        )

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce_loss = self.ce(logits, target)
        dice_loss = self.dice(logits, target)
        return self.ce_weight * ce_loss + self.dice_weight * dice_loss
