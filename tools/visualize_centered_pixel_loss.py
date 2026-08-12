"""Save GT, mesh, and centre-pixel normalized loss visualizations."""

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


dataset = Path(sys.argv[1])
output = Path(sys.argv[2])
window = 5
radius = window // 2
output.mkdir(parents=True, exist_ok=True)
cv2.setNumThreads(1)

for index, mesh_path in enumerate(sorted((dataset / "mesh_support").glob("*.rgb.npy"))[:15]):
    stem = mesh_path.name.removesuffix(".rgb.npy")
    gt_path = next((dataset / "images").glob(f"{stem}.*"))
    mesh_u8 = np.load(mesh_path)
    height, width = mesh_u8.shape[:2]
    gt_u8 = np.asarray(Image.open(gt_path).convert("RGB").resize((width, height), Image.Resampling.LANCZOS))

    mesh = mesh_u8.astype(np.float32) / 255.0
    gt = gt_u8.astype(np.float32) / 255.0
    difference = (mesh - cv2.blur(mesh, (window, window))) - (gt - cv2.blur(gt, (window, window)))
    loss = np.sqrt(np.mean(difference * difference, axis=2))
    loss[:radius] = loss[-radius:] = 0
    loss[:, :radius] = loss[:, -radius:] = 0
    loss_u8 = np.clip(loss * 255.0, 0, 255).astype(np.uint8)
    pixel_loss_u8 = np.clip(np.sqrt(np.mean((mesh - gt) ** 2, axis=2)) * 255.0, 0, 255).astype(np.uint8)

    prefix = f"{index:03d}_{stem}"
    Image.fromarray(gt_u8).save(output / f"{prefix}.0_gt.png")
    Image.fromarray(mesh_u8).save(output / f"{prefix}.1_mesh.png")
    Image.fromarray(loss_u8).save(output / f"{prefix}.2_loss_map.png")
    Image.fromarray(pixel_loss_u8).save(output / f"{prefix}.3_pixel_loss_map.png")
    print(f"{index + 1:2d}/15 {stem}", flush=True)
