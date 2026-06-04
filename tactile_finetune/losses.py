import torch


def compute_alignment_loss(pred_pts1, pred_pts2, gt_pose_4x4, confidence_mask=None):
    B, C, H, W = pred_pts1.shape

    R = gt_pose_4x4[:, :3, :3]
    T = gt_pose_4x4[:, :3, 3].unsqueeze(-1)

    pts1_flat = pred_pts1.view(B, 3, -1)
    pts2_flat = pred_pts2.view(B, 3, -1)

    pts1_transformed = torch.bmm(R, pts1_flat) + T

    diff = pts1_transformed - pts2_flat
    squared_dist = torch.sum(diff ** 2, dim=1)

    if confidence_mask is not None:
        conf_flat = confidence_mask.view(B, -1)
        loss = torch.mean(squared_dist * conf_flat)
    else:
        loss = torch.mean(squared_dist)

    return loss