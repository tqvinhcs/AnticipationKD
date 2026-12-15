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



def save_batch_heatmaps(tensor, save_path, pivot: bool = False, cmap: str = "viridis", shared_scale: bool = True, show_colorbar: bool = True):
    """
    Saves a 5D tensor of shape (B, C, T, 1, 1) as B side-by-side 2D heatmap subplots.
    """
    # Convert PyTorch tensor to NumPy array if needed
    if hasattr(tensor, "detach"):
        tensor = tensor.detach().cpu().numpy()

    # Validate shape: (B, C, T, 1, 1)
    if tensor.ndim != 5 or (tensor.shape[3], tensor.shape[4]) != (1, 1):
        raise ValueError(
            f"Expected shape (B, C, T, 1, 1), but got {tensor.shape}"
        )

    # Squeeze H and W -> (B, C, T)
    heatmaps_3d = tensor.squeeze((3, 4))
    batch_size = heatmaps_3d.shape[0]

    # Compute global min/max so B[0] and B[1] share the exact same color scale
    vmin = heatmaps_3d.min() if shared_scale else None
    vmax = heatmaps_3d.max() if shared_scale else None

    # Create B side-by-side subplots (squeeze=False ensures axes is always 1D)
    fig, axes = plt.subplots(
        batch_size, 1, figsize=(20, 6 * batch_size), squeeze=False
    )
    axes = axes[:, 0]

    for b in range(batch_size):
        data = heatmaps_3d[b]  # (C, T)

        if pivot:
            data = data.T  # (T, C)
            x_label, y_label = "Channels (C)", "Time (T)"
        else:
            x_label, y_label = "Time (T)", "Channels (C)"

        im = axes[b].imshow(
            data, aspect="auto", cmap=cmap, origin="lower", vmin=vmin, vmax=vmax
        )
        axes[b].set_title(f"Batch B[{b}] ({data.shape[0]} x {data.shape[1]})")
        axes[b].set_xlabel(x_label)

        # Only show Y-axis label on the leftmost subplot to keep it clean
        
        axes[b].yaxis.set_major_locator(MaxNLocator(integer=True))
        if b == 0:
            axes[b].set_ylabel(y_label)

    if show_colorbar:
        fig.colorbar(im, ax=axes.ravel().tolist(), label="Activation / Value")

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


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


def main_temporal():
    # Demo for temporal dimension only
    # 1. Define dimensions: (Batch, Channels, Time, Height=1, Width=1)
    B, C, T, H, W = 1, 4, 32, 1, 1

    # Initialize two feature maps with low-level background noise
    torch.manual_seed(42)

    # Randomize two feature maps
    student_features = torch.randn(B, C, T, H, W) * 0.1
    teacher_features = torch.randn(B, C, T, H, W) * 0.1

    # 2. Create a shared activation pattern
    normal_activation = torch.randn(B, 1, T//4, H, W)  
    shared_activation = torch.randn(B, C, T//4, H, W) * normal_activation

    # 3. Place the activation at DIFFERENT locations in each feature map
    student_features[0, :, 0:T//4, :, :] = shared_activation
    teacher_features[0, :, T//2:3*T//4, :, :] = shared_activation

    stacked_features = torch.cat((student_features, teacher_features), dim=0)
    save_batch_heatmaps(stacked_features, "images/1d_distilled_features.png")

    criterion = AttentionalDistillationLoss()
    loss = criterion(student_features, teacher_features)

    print(f"Distillation Loss: {loss.item():.4f}")


if __name__ == "__main__":
    main()
    # main_temporal()
