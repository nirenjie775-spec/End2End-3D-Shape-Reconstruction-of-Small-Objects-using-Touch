import json
import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms


class TactileGelsightDataset(Dataset):
    def __init__(self, jsonl_path, img_dir, mask_dir, img_size=(512, 512)):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.img_size = img_size
        self.data = []

        with open(jsonl_path, 'r') as f:
            for line in f:
                if line.strip():
                    self.data.append(json.loads(line))

        self.transform = transforms.Compose([
            transforms.Resize(self.img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

    def _apply_mask(self, img_path, mask_path):
        img = Image.open(img_path).convert('RGB').resize(self.img_size)
        mask = Image.open(mask_path).convert('L').resize(self.img_size)

        result = Image.new('RGB', self.img_size, (0, 0, 0))
        result.paste(img, mask=mask)
        return result

    def _get_mask_filename(self, img_filename):
        base_name, extension = os.path.splitext(img_filename)
        return f"{base_name}_mask{extension}"

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        img1_name = item['img1']
        img2_name = item['img2']

        img1_path = os.path.join(self.img_dir, img1_name)
        img2_path = os.path.join(self.img_dir, img2_name)

        mask1_name = self._get_mask_filename(img1_name)
        mask2_name = self._get_mask_filename(img2_name)

        mask1_path = os.path.join(self.mask_dir, mask1_name)
        mask2_path = os.path.join(self.mask_dir, mask2_name)

        img1 = self._apply_mask(img1_path, mask1_path)
        img2 = self._apply_mask(img2_path, mask2_path)

        # [修复] 补充丢失的 Tensor 转换代码
        img1_tensor = self.transform(img1)
        img2_tensor = self.transform(img2)

        pose_matrix = torch.tensor(item['6DoF']['matrix_4x4'], dtype=torch.float32)

        return {
            'img1': img1_tensor,
            'img2': img2_tensor,
            'pose_matrix': pose_matrix
        }


if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)

    jsonl_file = os.path.join(project_root, "data", "tactile_gelsight", "flow_6dof.jsonl")
    images_folder = os.path.join(project_root, "data", "tactile_gelsight", "frames", "recording1")
    masks_folder = os.path.join(project_root, "data", "tactile_gelsight", "masks", "recording1")

    try:
        dataset = TactileGelsightDataset(
            jsonl_path=jsonl_file,
            img_dir=images_folder,
            mask_dir=masks_folder
        )
        print(f"[INFO] Dataset loaded successfully. Total pairs: {len(dataset)}")

        sample = dataset[0]
        print(f"[INFO] img1 shape: {sample['img1'].shape}")
        print(f"[INFO] pose_matrix shape: {sample['pose_matrix'].shape}")
    except Exception as e:
        print(f"[ERROR] Failed to load dataset. Details: {e}")