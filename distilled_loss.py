import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionalDistillationLoss(nn.Module):
    """
    Symmetric Bidirectional Attentional Distillation Loss (L_d)
    for feature maps between feat_A and feat_R
    """

    def __init__(self, alpha=None, delta=1.0, reduction="mean"):
        """
        Args:
            alpha (float, optional): Softmax scaling factor. Defaults to 1 / sqrt(d).
            delta (float): Threshold for Huber loss (Section 3.2 uses delta=1.0).
            reduction (str): 'mean' (averages over batch) or 'sum' (sums over batch).
        """
        super().__init__()
        self.alpha = alpha
        self.delta = delta
        self.reduction = reduction

    def _attentional_pool(self, query, key_value, alpha):
        """
        Computes phi(q_i, K) = K @ softmax(alpha * K^T @ q_i) for all i simultaneously.
        query:     (B, d, N)
        key_value: (B, d, N)
        returns:   (B, d, N)
        """
        # Pairwise dot products: (B, N_k, d) @ (B, d, N_q) -> (B, N_k, N_q)
        sim_matrix = torch.bmm(key_value.transpose(1, 2), query)

        # Softmax over the key dimension (dim=1) to get attention weights omega_k
        weights = F.softmax(alpha * sim_matrix, dim=1)

        # Weighted sum of value vectors: (B, d, N_k) @ (B, N_k, N_q) -> (B, d, N_q)
        pooled = torch.bmm(key_value, weights)
        return pooled

    def _directional_loss(self, source, target, alpha):
        """
        Computes L_tilde_d(source, target) = sum_i Loss(phi(s_i, target), phi(s_i, source))
        """
        phi_s_target = self._attentional_pool(source, target, alpha)
        phi_s_source = self._attentional_pool(source, source, alpha)

        # Element-wise Huber loss, summed over channel (d) and spatio-temporal (N) dims
        elem_loss = F.huber_loss(
            phi_s_target, phi_s_source, reduction="none", delta=self.delta
        )
        per_sample_loss = elem_loss.sum(dim=(1, 2))  # Shape: (B,)
        return per_sample_loss

    def forward(self, feat_A, feat_R):
        """
        Args:
            feat_A (Tensor): Student anticipation feature map of shape (B, d, l, h, w)
            feat_R (Tensor): Teacher recognition feature map of shape (B, d, l, h, w)
        """
        # Ensure teacher features do not accumulate gradients
        feat_R = feat_R.detach()

        B, d, l, h, w = feat_A.shape
        N = l * h * w
        alpha = self.alpha if self.alpha is not None else (d**-0.5)

        # Reshape 5D video feature maps to 3D matrices: (B, d, N)
        A = feat_A.view(B, d, N)
        R = feat_R.view(B, d, N)

        # Bidirectional loss: L_tilde_d(A, R) + L_tilde_d(R, A)
        loss_A_to_R = self._directional_loss(A, R, alpha)
        loss_R_to_A = self._directional_loss(R, A, alpha)

        total_loss = loss_A_to_R + loss_R_to_A

        if self.reduction == "mean":
            return total_loss.mean()
        elif self.reduction == "sum":
            return total_loss.sum()
        return total_loss


# --- Example Usage ---
def main():
    # Batch=4, Channels=512, Temporal=4, Height=7, Width=7 (e.g., I3D MaxPool3d_4a_3x3)
    student_features = torch.randn(4, 512, 4, 7, 7, requires_grad=True)
    teacher_features = torch.randn(4, 512, 4, 7, 7)

    criterion = AttentionalDistillationLoss()
    loss = criterion(student_features, teacher_features)
    loss.backward()

    print(f"Distillation Loss: {loss.item():.4f}")


if __name__ == "__main__":
    main()
