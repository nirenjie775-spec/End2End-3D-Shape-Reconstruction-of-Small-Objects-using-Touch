import os
import glob
import cv2
import numpy as np


def main():
    in_dir = "frames/recording3"
    out_dir = "normals/recording3"
    os.makedirs(out_dir, exist_ok=True)

    files = sorted(glob.glob(os.path.join(in_dir, "*.png")))
    if not files:
        return

    bg_img = cv2.imread(files[0])
    bg_img = cv2.cvtColor(bg_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    # 1. Gamma Decoding (Linearize camera data)
    bg_img = np.power(bg_img, 2.2)

    elevation = np.deg2rad(20)
    L = np.array([
        [np.cos(0) * np.cos(elevation), np.sin(0) * np.cos(elevation), np.sin(elevation)],
        [np.cos(np.deg2rad(120)) * np.cos(elevation), np.sin(np.deg2rad(120)) * np.cos(elevation), np.sin(elevation)],
        [np.cos(np.deg2rad(240)) * np.cos(elevation), np.sin(np.deg2rad(240)) * np.cos(elevation), np.sin(elevation)]
    ])

    L_inv = np.linalg.pinv(L)

    for path in files:
        name = os.path.basename(path).split('.')[0]
        img = cv2.imread(path)
        if img is None:
            continue

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # 1. Gamma Decoding
        img = np.power(img, 2.2)

        # 2. Calculate difference
        diff = img - bg_img

        # 3. Spatial Smoothing (Gaussian Blur to remove high-frequency sensor noise)
        diff = cv2.GaussianBlur(diff, (5, 5), 0)

        diff_flat = diff.reshape(-1, 3)
        N_flat = np.dot(diff_flat, L_inv.T)

        N = N_flat.reshape(diff.shape[0], diff.shape[1], 3)

        N[:, :, 0] = -N[:, :, 0]
        N[:, :, 1] = -N[:, :, 1]
        N[:, :, 2] += 1.0
        N[:, :, 2] = np.maximum(N[:, :, 2], 1e-5)

        norm = np.linalg.norm(N, axis=2, keepdims=True)
        N = N / (norm + 1e-8)

        np.save(os.path.join(out_dir, f"{name}_normal.npy"), N)

        vis = ((N + 1.0) * 127.5).clip(0, 255).astype(np.uint8)

        # Optional: Save a smoothed difference map to verify noise reduction
        diff_vis = ((diff + 0.5) * 255).clip(0, 255).astype(np.uint8)
        cv2.imwrite(os.path.join(out_dir, f"{name}_diff_smooth.png"), cv2.cvtColor(diff_vis, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(out_dir, f"{name}_vis.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))

        print(f"[{name}] enhanced normal generated")


if __name__ == "__main__":
    main()