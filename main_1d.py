import os
import torch

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from distilled_attn_loss import AttentionalDistillationLoss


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
    # Demo for temporal dimension only
    # 1. Define dimensions: (Batch, Channels, Time, Height=1, Width=1)
    B, C, T, H, W = 1, 16, 128, 1, 1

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

    # 4. Generate the visualization of aligned features
    A = student_features.view(B, C, -1)
    R = teacher_features.view(B, C, -1)
    alpha =  (C**-0.5)

    phi_s_target = criterion._attentional_pool(A, R, alpha).view(B, C, T, H, W)
    phi_s_source = criterion._attentional_pool(A, A, alpha).view(B, C, T, H, W)

    stacked_features = torch.cat((phi_s_source, phi_s_target), dim=0)
    save_batch_heatmaps(stacked_features, "images/1d_alignedA_features.png")

    phi_s_target = criterion._attentional_pool(R, A, alpha).view(B, C, T, H, W)
    phi_s_source = criterion._attentional_pool(R, R, alpha).view(B, C, T, H, W)

    stacked_features = torch.cat((phi_s_source, phi_s_target), dim=0)
    save_batch_heatmaps(stacked_features, "images/1d_alignedR_features.png")

if __name__ == "__main__":
    main()