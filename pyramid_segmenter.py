"""
PyramidSegmenter: Multi-scale semantic segmentation module for FeaturePyramidNet.

This module provides segmentation heads that work with hierarchical features from
FeaturePyramidNet, converting cluster codes to semantic segmentation outputs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, List


# ============================================================================
# Helper Functions
# ============================================================================

def interpolate_to_size(
    tensor: torch.Tensor,
    size: Tuple[int, int],
    mode: str = 'bilinear',
    align_corners: bool = False
) -> torch.Tensor:
    """
    Resize tensor to target size if different.

    Args:
        tensor: Input tensor [B, C, H, W]
        size: Target size (H, W)
        mode: Interpolation mode
        align_corners: Whether to align corners

    Returns:
        Resized tensor [B, C, H_target, W_target]
    """
    if tensor.shape[2:] != size:
        return F.interpolate(
            tensor,
            size=size,
            mode=mode,
            align_corners=align_corners
        )
    return tensor


def initialize_conv_weights(module: nn.Module) -> None:
    """Initialize convolutional layers with Kaiming normal initialization."""
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)


# ============================================================================
# Loss Functions
# ============================================================================

def focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
    ignore_index: int = -1
) -> torch.Tensor:
    """
    Focal Loss for handling class imbalance.

    Focuses training on hard examples by down-weighting easy ones.

    Args:
        logits: Model predictions [B, C, H, W]
        targets: Ground truth labels [B, H, W]
        alpha: Weighting factor for balanced classes
        gamma: Focusing parameter (higher = more focus on hard examples)
        ignore_index: Index to ignore in loss computation

    Returns:
        Scalar loss value
    """
    ce_loss = F.cross_entropy(
        logits, targets, reduction='none', ignore_index=ignore_index
    )
    pt = torch.exp(-ce_loss)
    focal_loss = alpha * (1 - pt) ** gamma * ce_loss
    return focal_loss.mean()


def dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    smooth: float = 1.0,
    ignore_index: int = -1
) -> torch.Tensor:
    """
    Dice Loss for better overlap optimization.

    Optimizes for IoU-like metrics directly.

    Args:
        logits: Model predictions [B, C, H, W]
        targets: Ground truth labels [B, H, W]
        num_classes: Number of classes
        smooth: Smoothing factor to avoid division by zero
        ignore_index: Index to ignore in loss computation

    Returns:
        Scalar loss value
    """
    probs = F.softmax(logits, dim=1)
    targets_one_hot = F.one_hot(targets, num_classes).permute(0, 3, 1, 2).float()

    # Create mask for valid pixels
    valid_mask = (targets != ignore_index).unsqueeze(1).float()
    probs = probs * valid_mask
    targets_one_hot = targets_one_hot * valid_mask

    # Compute Dice coefficient
    intersection = (probs * targets_one_hot).sum(dim=(2, 3))
    union = probs.sum(dim=(2, 3)) + targets_one_hot.sum(dim=(2, 3))
    dice = (2.0 * intersection + smooth) / (union + smooth)

    return 1.0 - dice.mean()


# ============================================================================
# Main Segmentation Module
# ============================================================================

class PyramidSegmenter(nn.Module):
    """
    Semantic segmentation head for FeaturePyramidNet.

    Converts multi-scale cluster features from FeaturePyramidNet into semantic
    segmentation predictions. Includes refinement layers for better boundaries.

    Architecture:
        Input [B, 3, H, W]
        → FeaturePyramidNet → Clusters [B, dim, 56, 56]
        → Conv1x1 → Logits [B, num_classes, 56, 56]
        → Refinement → Refined logits
        → Upsample → Final output [B, num_classes, H_out, W_out]
    """

    def __init__(
        self,
        feature_pyramid: nn.Module,
        num_classes: int,
        output_size: Tuple[int, int] = (224, 224),
        use_crf: bool = False,
        temperature: float = 1.0
    ):
        """
        Initialize PyramidSegmenter.

        Args:
            feature_pyramid: FeaturePyramidNet for multi-scale feature extraction
            num_classes: Number of semantic segmentation classes
            output_size: Target output resolution (H, W)
            use_crf: Whether to apply CRF post-processing (future feature)
            temperature: Softmax temperature (lower = more confident predictions)
        """
        super().__init__()

        # Core configuration
        self.feature_pyramid = feature_pyramid
        self.num_classes = num_classes
        self.output_size = output_size
        self.use_crf = use_crf
        self.temperature = temperature
        self.feature_dim = feature_pyramid.dim

        # Build segmentation head
        self._build_head()
        self._initialize_weights()

    def _build_head(self) -> None:
        """Construct the segmentation head layers."""
        # Cluster-to-class projection
        self.final_conv = nn.Conv2d(
            in_channels=self.feature_dim,
            out_channels=self.num_classes,
            kernel_size=1,
            bias=True
        )

        # Boundary refinement module
        self.refinement = nn.Sequential(
            nn.Conv2d(self.num_classes, self.num_classes, 3, padding=1),
            nn.BatchNorm2d(self.num_classes),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.num_classes, self.num_classes, 3, padding=1)
        )

    def _initialize_weights(self) -> None:
        """Initialize network weights."""
        initialize_conv_weights(self.final_conv)
        initialize_conv_weights(self.refinement)

    def _process_pyramid_output(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extract and process features from pyramid network.

        Args:
            x: Input image [B, 3, H, W]

        Returns:
            low_res_feats: Deep features [B, 2048, 7, 7]
            clusters: Cluster codes [B, dim, 56, 56]
        """
        low_res_feats, clusters = self.feature_pyramid(x)
        # Remove extra dimension: [B, dim, 56, 56, 1] -> [B, dim, 56, 56]
        clusters = clusters.squeeze(-1)
        return low_res_feats, clusters

    def _generate_logits(self, clusters: torch.Tensor) -> torch.Tensor:
        """
        Convert cluster features to class logits with refinement.

        Args:
            clusters: Cluster codes [B, dim, 56, 56]

        Returns:
            Refined logits [B, num_classes, 56, 56]
        """
        # Project to class space
        logits = self.final_conv(clusters)

        # Refine with residual connection
        logits = logits + self.refinement(logits)

        # Apply temperature scaling
        logits = logits / self.temperature

        return logits

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass for segmentation.

        Args:
            x: Input images [B, 3, H, W]
            return_features: Whether to return intermediate cluster features

        Returns:
            segmentation: Probability maps [B, num_classes, H_out, W_out]
            features: Optional cluster features [B, dim, 56, 56] if requested
        """
        # Extract features
        _, clusters = self._process_pyramid_output(x)

        # Generate and refine logits
        logits = self._generate_logits(clusters)

        # Upsample to target size
        logits = interpolate_to_size(logits, self.output_size, mode='bilinear')

        # Convert to probabilities
        segmentation = F.softmax(logits, dim=1)

        return segmentation, (clusters if return_features else None)

    def predict(
        self,
        x: torch.Tensor,
        return_probs: bool = False
    ) -> torch.Tensor:
        """
        Inference with optional probability output.

        Args:
            x: Input images [B, 3, H, W]
            return_probs: If True, return probabilities; else return class indices

        Returns:
            Predictions: [B, C, H, W] if return_probs, else [B, H, W]
        """
        with torch.no_grad():
            segmentation, _ = self.forward(x, return_features=False)

            if return_probs:
                return segmentation
            return torch.argmax(segmentation, dim=1)

    def get_multi_scale_predictions(
        self,
        x: torch.Tensor,
        scales: List[float] = [0.75, 1.0, 1.25]
    ) -> torch.Tensor:
        """
        Multi-scale inference for robust predictions.

        Tests multiple input scales and averages predictions for improved
        accuracy at object boundaries.

        Args:
            x: Input images [B, 3, H, W]
            scales: Scale factors for multi-scale testing

        Returns:
            Averaged predictions [B, num_classes, H_out, W_out]
        """
        original_size = x.shape[2:]
        predictions = []

        with torch.no_grad():
            for scale in scales:
                # Scale input
                if scale != 1.0:
                    scaled_size = (
                        int(original_size[0] * scale),
                        int(original_size[1] * scale)
                    )
                    x_scaled = interpolate_to_size(x, scaled_size, mode='bilinear')
                else:
                    x_scaled = x

                # Forward pass
                pred, _ = self.forward(x_scaled)

                # Ensure consistent output size
                pred = interpolate_to_size(pred, self.output_size, mode='bilinear')
                predictions.append(pred)

            # Average across scales
            return torch.stack(predictions).mean(dim=0)


# ============================================================================
# Training-Oriented Segmentation Module
# ============================================================================

class PyramidSegmenterWithLoss(PyramidSegmenter):
    """
    PyramidSegmenter with integrated loss computation for training.

    Extends the base segmenter with various loss functions suitable for
    semantic segmentation tasks.
    """

    SUPPORTED_LOSSES = {'cross_entropy', 'focal', 'dice'}

    def __init__(
        self,
        feature_pyramid: nn.Module,
        num_classes: int,
        output_size: Tuple[int, int] = (224, 224),
        use_crf: bool = False,
        temperature: float = 1.0,
        loss_type: str = 'cross_entropy',
        ignore_index: int = -1
    ):
        """
        Initialize segmenter with loss computation.

        Args:
            feature_pyramid: FeaturePyramidNet for feature extraction
            num_classes: Number of segmentation classes
            output_size: Target output resolution (H, W)
            use_crf: Whether to apply CRF post-processing
            temperature: Softmax temperature scaling
            loss_type: Loss function - 'cross_entropy', 'focal', or 'dice'
            ignore_index: Label index to ignore in loss computation
        """
        super().__init__(
            feature_pyramid, num_classes, output_size, use_crf, temperature
        )

        if loss_type not in self.SUPPORTED_LOSSES:
            raise ValueError(
                f"Loss type '{loss_type}' not supported. "
                f"Choose from: {self.SUPPORTED_LOSSES}"
            )

        self.loss_type = loss_type
        self.ignore_index = ignore_index

        # Setup loss function
        if loss_type == 'cross_entropy':
            self.criterion = nn.CrossEntropyLoss(ignore_index=ignore_index)

    def _compute_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute loss based on configured loss type.

        Args:
            logits: Model logits [B, C, H, W]
            targets: Ground truth labels [B, H, W]

        Returns:
            Loss value
        """
        if self.loss_type == 'cross_entropy':
            return self.criterion(logits, targets)
        elif self.loss_type == 'focal':
            return focal_loss(logits, targets, ignore_index=self.ignore_index)
        elif self.loss_type == 'dice':
            return dice_loss(
                logits, targets, self.num_classes, ignore_index=self.ignore_index
            )
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

    def compute_loss(
        self,
        x: torch.Tensor,
        targets: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with loss computation.

        Args:
            x: Input images [B, 3, H, W]
            targets: Ground truth labels [B, H, W]

        Returns:
            loss: Computed loss value
            predictions: Probability maps [B, num_classes, H_out, W_out]
        """
        # Extract features and generate logits
        _, clusters = self._process_pyramid_output(x)
        logits = self._generate_logits(clusters)

        # Resize targets to match logit resolution
        targets_resized = targets
        if targets.shape[1:] != logits.shape[2:]:
            targets_resized = F.interpolate(
                targets.unsqueeze(1).float(),
                size=logits.shape[2:],
                mode='nearest'
            ).squeeze(1).long()

        # Compute loss on low-resolution logits
        loss = self._compute_loss(logits, targets_resized)

        # Generate high-resolution predictions for evaluation
        predictions = F.softmax(logits, dim=1)
        predictions = interpolate_to_size(
            predictions, self.output_size, mode='bilinear'
        )

        return loss, predictions


# ============================================================================
# Module Exports
# ============================================================================

__all__ = [
    'PyramidSegmenter',
    'PyramidSegmenterWithLoss',
    'focal_loss',
    'dice_loss',
]
