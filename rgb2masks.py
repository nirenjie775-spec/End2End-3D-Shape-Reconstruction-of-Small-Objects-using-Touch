import os
import glob
import cv2
import numpy as np


def main():
    in_dir = "frames/recording2"
    out_dir_mask = "masks/recording2"
    os.makedirs(out_dir_mask, exist_ok=True)

    files = sorted(glob.glob(os.path.join(in_dir, "*.png")))
    if not files:
        print("No frames found.")
        return

    bg_img = cv2.imread(files[0])
    bg_img = cv2.cvtColor(bg_img, cv2.COLOR_BGR2RGB).astype(np.float32)

    contact_threshold = 4.0

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

    for path in files:
        name = os.path.basename(path).split('.')[0]
        img = cv2.imread(path)
        if img is None:
            continue

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)

        diff = np.abs(img - bg_img)
        diff_magnitude = np.max(diff, axis=2)

        mask = np.zeros_like(diff_magnitude, dtype=np.uint8)
        mask[diff_magnitude > contact_threshold] = 255

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        heatmap_vis = (diff_magnitude * 5.0).clip(0, 255).astype(np.uint8)
        heatmap_color = cv2.applyColorMap(heatmap_vis, cv2.COLORMAP_TURBO)

        cv2.imwrite(os.path.join(out_dir_mask, f"{name}_mask.png"), mask)
        cv2.imwrite(os.path.join(out_dir_mask, f"{name}_heatmap.png"), heatmap_color)

        print(f"[{name}] mask generated")


if __name__ == "__main__":
    main()