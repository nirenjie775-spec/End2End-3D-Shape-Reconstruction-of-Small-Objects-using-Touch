import os
import glob
import cv2
import numpy as np


def frankot_chellappa(p, q):
    rows, cols = p.shape

    u = np.fft.fftfreq(cols) * 2 * np.pi
    v = np.fft.fftfreq(rows) * 2 * np.pi
    U, V = np.meshgrid(u, v)

    P = np.fft.fft2(p)
    Q = np.fft.fft2(q)

    denom = U ** 2 + V ** 2
    denom[0, 0] = 1e-15

    Z = (-1j * U * P - 1j * V * Q) / denom
    Z[0, 0] = 0.0

    z = np.real(np.fft.ifft2(Z))
    return z


def main():
    in_dir = "normals/recording3"
    out_dir = "depths/recording3"
    os.makedirs(out_dir, exist_ok=True)

    files = sorted(glob.glob(os.path.join(in_dir, "*_normal.npy")))
    if not files:
        print(f"Error: No .npy files found in {in_dir}")
        return

    for path in files:
        name = os.path.basename(path).replace("_normal.npy", "")

        N = np.load(path)

        Nx = N[:, :, 0]
        Ny = N[:, :, 1]
        Nz = np.maximum(N[:, :, 2], 1e-5)

        p = -Nx / Nz
        q = -Ny / Nz

        Z = frankot_chellappa(p, q)

        border_mask = np.ones_like(Z, dtype=bool)
        border_mask[10:-10, 10:-10] = False
        base_z = np.median(Z[border_mask])
        Z = Z - base_z

        Z = np.maximum(Z, 0)

        np.save(os.path.join(out_dir, f"{name}_depth.npy"), Z.astype(np.float32))

        if np.max(Z) > 1e-6:
            Z_vis = Z / np.max(Z)
        else:
            Z_vis = Z

        Z_vis = (Z_vis * 255).astype(np.uint8)
        Z_color = cv2.applyColorMap(Z_vis, cv2.COLORMAP_JET)

        cv2.imwrite(os.path.join(out_dir, f"{name}_depth_vis.png"), Z_color)

        print(f"[{name}] depth generated")


if __name__ == "__main__":
    main()