import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation



START_INDEX = 61
END_INDEX = 2181

MIN_INLIERS = 500
FLOW_STEP = 1



def load_gray(img_path):
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    return img


def load_depth(depth_path):
    d = np.load(depth_path)
    return d.astype(np.float32)


def backproject(u, v, depth, cx, cy):
    """
    pinhole backprojection (simple version)
    """
    z = depth[v, u]
    x = (u - cx) * z
    y = (v - cy) * z
    return np.array([x, y, z], dtype=np.float32)


def rigid_transform_3d(A, B):
    """
    SVD-based SE(3)
    A -> B
    """
    centroid_A = np.mean(A, axis=0)
    centroid_B = np.mean(B, axis=0)

    AA = A - centroid_A
    BB = B - centroid_B

    H = AA.T @ BB

    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    t = centroid_B - R @ centroid_A

    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t

    return T, R, t


def flow_to_correspondences(flow, mask):
    """
    pixel correspondences from optical flow
    """
    h, w = mask.shape
    coords = []

    for v in range(1, h - 1):
        for u in range(1, w - 1):

            if mask[v, u] == 0:
                continue

            du, dv = flow[v, u]
            u2 = int(u + du)
            v2 = int(v + dv)

            if u2 < 0 or u2 >= w or v2 < 0 or v2 >= h:
                continue

            if mask[v2, u2] == 0:
                continue

            coords.append((u, v, u2, v2))

    return coords



def run_dataset(
    input_base: Path,
    output_file: Path,
    recording_name: str,
):
    depths_dir = input_base / "depths" / recording_name
    masks_dir = input_base / "masks" / recording_name
    frames_dir = input_base / "frames" / recording_name

    depth_files = sorted(depths_dir.glob("*_depth.npy"))

    h, w = cv2.imread(str(sorted(masks_dir.glob("*_mask.png"))[0]), 0).shape
    cx, cy = w / 2.0, h / 2.0

    if output_file.exists():
        os.remove(output_file)

    with open(output_file, "w") as f:

        for i in range(START_INDEX, min(END_INDEX, len(depth_files) - 1)):

            d1_path = depth_files[i]
            d2_path = depth_files[i + 1]

            base1 = d1_path.stem.replace("_depth", "")
            base2 = d2_path.stem.replace("_depth", "")

            img1_path = frames_dir / f"{base1}.png"
            img2_path = frames_dir / f"{base2}.png"

            mask1_path = masks_dir / f"{base1}_mask.png"
            mask2_path = masks_dir / f"{base2}_mask.png"

            if not (mask1_path.exists() and mask2_path.exists()):
                continue

            img1 = load_gray(img1_path)
            img2 = load_gray(img2_path)

            mask1 = load_gray(mask1_path)
            mask2 = load_gray(mask2_path)

            depth1 = load_depth(d1_path)
            depth2 = load_depth(d2_path)


            flow = cv2.calcOpticalFlowFarneback(
                img1, img2,
                None,
                0.5, 3, 15, 3, 5, 1.2, 0
            )

            mask = (mask1 > 0) & (mask2 > 0)


            correspondences = flow_to_correspondences(flow, mask)

            if len(correspondences) < MIN_INLIERS:
                continue

            P1 = []
            P2 = []

            for u1, v1, u2, v2 in correspondences:

                z1 = depth1[v1, u1]
                z2 = depth2[v2, u2]

                if z1 <= 0 or z2 <= 0:
                    continue

                p1 = backproject(u1, v1, depth1, cx, cy)
                p2 = backproject(u2, v2, depth2, cx, cy)

                P1.append(p1)
                P2.append(p2)

            P1 = np.array(P1)
            P2 = np.array(P2)

            if len(P1) < MIN_INLIERS:
                continue


            T, R, t = rigid_transform_3d(P1, P2)

            quat = Rotation.from_matrix(R).as_quat()

            result = {
                "img1": str(img1_path.name),
                "img2": str(img2_path.name),
                "6DoF": {
                    "matrix_4x4": T.tolist(),
                    "translation": t.tolist(),
                    "quaternion": quat.tolist()
                },
                "num_points": int(len(P1))
            }

            f.write(json.dumps(result) + "\n")

            print(f"[{i}] OK pairs={len(P1)}")



if __name__ == "__main__":

    INPUT_BASE = Path("/Users/leonnieh/PycharmProjects/img2_6DoF")
    OUTPUT_FILE = Path("/dataset/6DoF/recording3/flow_6dof.jsonl")

    run_dataset(
        input_base=INPUT_BASE,
        output_file=OUTPUT_FILE,
        recording_name="recording3"
    )