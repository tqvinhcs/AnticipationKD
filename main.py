import os
import torch

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from distilled_attn_loss import AttentionalDistillationLoss


def save_feature_maps(tensor, title, save_path, batch_idx=0):
    """
    Saves a 5D tensor (B, C, T, H, W) as a C x T grid of 2D heatmaps to an image file.
    """
    # Create the output directory
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    fmap = tensor[batch_idx].detach().cpu().numpy()
    num_channels, num_frames, _, _ = fmap.shape
    vmin, vmax = fmap.min(), fmap.max()

    fig, axes = plt.subplots(
        nrows=num_channels,
        ncols=num_frames,
        figsize=(num_frames * 2.5, num_channels * 2.5),
        constrained_layout=True,
    )

    fig.suptitle(title, fontsize=14, fontweight="bold")

    for c in range(num_channels):
        for t in range(num_frames):
            ax = axes[c, t]
            im = ax.imshow(fmap[c, t], cmap="viridis", vmin=vmin, vmax=vmax)

            if c == 0:
                ax.set_title(f"Time {t}", fontsize=10)
            if t == 0:
                ax.set_ylabel(f"Channel {c}", fontsize=10)

            ax.set_xticks([])
            ax.set_yticks([])

    fig.colorbar(im, ax=axes, orientation="vertical", fraction=0.02, pad=0.02)

    # Save figure to file
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}")


# --- Visualization --- #
def main():
    # Demo for attentional distillation loss
    # 1. Define dimensions: (Batch, Channels, Time, Height, Width)
    B, C, T, H, W = 1, 3, 4, 7, 7

    # Initialize two feature maps with low-level background noise
    torch.manual_seed(42)

    # Randomize two feature maps for observed frames (student) and action frames (teacher)
    student_features = torch.randn(B, C, T, H, W) * 0.1
    teacher_features = torch.randn(B, C, T, H, W) * 0.1

    # Use constant features for 0.0 loss output
    # student_features = torch.ones(B, C, T, H, W)
    # teacher_features = torch.ones(B, C, T, H, W)

    # 2. Create a shared activation pattern (e.g., a 3-channel, 2-frame, 3x3 spatial patch)
    shared_activation = torch.tensor([
        [
            [[0.8, 1.5, 0.8],
            [1.5, 3.0, 1.5],
            [0.8, 1.5, 0.8]],

            [[0.5, 1.0, 0.5],
            [1.0, 2.0, 1.0],
            [0.5, 1.0, 0.5]]]
    ])  # Shape: (1, 2, 3, 3)

    # Repeat across all 3 channels and slightly scale for each channel
    shared_activation = shared_activation.repeat(C, 1, 1, 1) * torch.tensor([1.0, 0.8, 1.2]).view(C, 1, 1, 1)

    # 3. Place the activation at DIFFERENT locations in each feature map
    # Location 1: Early frames (0:2), top-left corner (0:3, 0:3)
    student_features[0, :, 0:2, 0:3, 0:3] = shared_activation

    # Location 2: Later frames (2:4), bottom-right corner (4:7, 4:7)
    teacher_features[0, :, 2:4, 4:7, 4:7] = shared_activation

    # Save the visualized tensors
    save_feature_maps(student_features, "Student Feature Maps (B=0)", "images/student_features.png")
    save_feature_maps(teacher_features, "Teacher Feature Maps (B=0)", "images/teacher_features.png")

    # 4. Verify shapes and inspect slices
    print("Feature Map 1 shape:", student_features.shape)
    print("Feature Map 2 shape:", teacher_features.shape)

    print("\nMap 1 activation (Channel 0, Frame 0, Top-Left):")
    print(student_features[0, 0, 0, 0:3, 0:3].round(decimals=2))

    print("\nMap 2 activation (Channel 0, Frame 2, Bottom-Right):")
    print(teacher_features[0, 0, 2, 4:7, 4:7].round(decimals=2))

    criterion = AttentionalDistillationLoss()
    loss = criterion(student_features, teacher_features)

    print(f"Distillation Loss: {loss.item():.4f}")


if __name__ == "__main__":
    main()
