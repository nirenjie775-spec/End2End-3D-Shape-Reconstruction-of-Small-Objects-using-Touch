import torch
from torch.utils.data import DataLoader
from dataset import TactileGelsightDataset
from losses import compute_alignment_loss
import sys
import os
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

from dust3r.model import AsymmetricCroCo3DStereo


def train_tactile_model():
    device = torch.device(
        'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"[INFO] Starting training on device: {device}")

    jsonl_file = os.path.join(project_root, "data", "tactile_gelsight", "flow_6dof.jsonl")
    images_folder = os.path.join(project_root, "data", "tactile_gelsight", "frames", "recording1")
    masks_folder = os.path.join(project_root, "data", "tactile_gelsight", "masks", "recording1")
    model_path = os.path.join(project_root, "checkpoints", "DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth")

    dataset = TactileGelsightDataset(
        jsonl_path=jsonl_file,
        img_dir=images_folder,
        mask_dir=masks_folder
    )
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)

    print(f"[INFO] Loading checkpoint from: {model_path}")

    model = AsymmetricCroCo3DStereo.from_pretrained(model_path)
    model.to(device)

    for param in model.parameters():
        param.requires_grad = False

    unfrozen_params = 0
    for name, param in model.named_parameters():
        if 'dec' in name or 'head' in name or 'downstream' in name:
            param.requires_grad = True
            unfrozen_params += param.numel()

    print(f"[INFO] Encoder frozen. Unfrozen parameters for fine-tuning: {unfrozen_params:,}")

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)

    model.train()
    epochs = 10

    for epoch in range(epochs):
        total_loss = 0.0
        for batch_idx, batch in enumerate(dataloader):
            img1 = batch['img1'].to(device)
            img2 = batch['img2'].to(device)
            pose_matrix = batch['pose_matrix'].to(device)

            optimizer.zero_grad()

            B = img1.shape[0]
            true_shape = torch.tensor([[512, 512]], device=device).repeat(B, 1)
            instance_ids = [str(i) for i in range(B)]

            view1 = {
                'img': img1,
                'true_shape': true_shape,
                'idx': torch.zeros(B, device=device),
                'instance': instance_ids
            }

            view2 = {
                'img': img2,
                'true_shape': true_shape,
                'idx': torch.ones(B, device=device),
                'instance': instance_ids
            }

            # Pass 1: Extract 3D points for View 1
            preds1 = model(view1, view2)
            pts1_raw = preds1[0]['pts3d']
            pts1 = pts1_raw.permute(0, 3, 1, 2)

            # Pass 2: Extract 3D points for View 2 by swapping inputs
            preds2 = model(view2, view1)
            pts2_raw = preds2[0]['pts3d']
            pts2 = pts2_raw.permute(0, 3, 1, 2)

            loss = compute_alignment_loss(pts1, pts2, pose_matrix)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            if batch_idx % 10 == 0:
                print(f"Epoch [{epoch + 1}/{epochs}], Step [{batch_idx}/{len(dataloader)}], Loss: {loss.item():.4f}")

        avg_loss = total_loss / len(dataloader)
        print(f"========== Epoch {epoch + 1} Completed | Average Loss: {avg_loss:.4f} ==========")

    save_path = os.path.join(current_dir, "tactile_dust3r_finetuned.pth")
    torch.save(model.state_dict(), save_path)
    print(f"[SUCCESS] Training finished. Model saved to {save_path}")


if __name__ == "__main__":
    train_tactile_model()