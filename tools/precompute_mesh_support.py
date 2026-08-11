"""Render textured OBJ into RGB/depth maps for COLMAP text cameras."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pytorch3d.io import load_obj
import nvdiffrast.torch as dr


@dataclass
class Camera:
    name: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    rotation: np.ndarray
    translation: np.ndarray


def quaternion_to_rotation(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    return np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ],
        dtype=np.float32,
    )


def load_colmap_cameras(model_dir: Path, max_resolution: int) -> list[Camera]:
    camera_rows = {}
    for raw in (model_dir / "cameras.txt").read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        camera_id, model = int(fields[0]), fields[1]
        width, height = int(fields[2]), int(fields[3])
        params = list(map(float, fields[4:]))
        if model == "SIMPLE_PINHOLE":
            fx = fy = params[0]
            cx, cy = params[1:3]
        elif model == "PINHOLE":
            fx, fy, cx, cy = params[:4]
        else:
            raise ValueError(f"Unsupported COLMAP camera model: {model}")
        camera_rows[camera_id] = (width, height, fx, fy, cx, cy)

    cameras = []
    lines = (model_dir / "images.txt").read_text().splitlines()
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        index += 1
        if not line or line.startswith("#"):
            continue
        fields = line.split(maxsplit=9)
        image_id = int(fields[0])
        del image_id
        qw, qx, qy, qz = map(float, fields[1:5])
        translation = np.asarray(list(map(float, fields[5:8])), dtype=np.float32)
        camera_id, name = int(fields[8]), fields[9]
        width, height, fx, fy, cx, cy = camera_rows[camera_id]
        scale = min(1.0, max_resolution / max(width, height))
        cameras.append(
            Camera(
                name=Path(name).stem,
                width=max(1, int(width * scale)),
                height=max(1, int(height * scale)),
                fx=fx * scale,
                fy=fy * scale,
                cx=cx * scale,
                cy=cy * scale,
                rotation=quaternion_to_rotation(qw, qx, qy, qz),
                translation=translation,
            )
        )
        if index < len(lines):
            index += 1  # COLMAP POINTS2D line.
    return cameras


class MeshRenderer:
    def __init__(self, obj_path: Path):
        vertices, faces, aux = load_obj(str(obj_path), load_textures=True, device="cuda")
        if aux.verts_uvs is None or faces.textures_idx is None or not aux.texture_images:
            raise ValueError("OBJ must contain UVs and a texture")
        self.vertices = vertices.float()
        self.faces = faces.verts_idx.int().contiguous()
        self.uv = aux.verts_uvs.float().clone()
        self.uv[:, 1] = 1.0 - self.uv[:, 1]
        self.face_uv = faces.textures_idx.int().contiguous()
        self.texture = (
            next(iter(aux.texture_images.values())).cuda().float().clamp(0, 1).contiguous()
        )
        self.context = dr.RasterizeCudaContext()

    def render(self, camera: Camera) -> tuple[np.ndarray, np.ndarray]:
        rotation = torch.from_numpy(camera.rotation).cuda()
        translation = torch.from_numpy(camera.translation).cuda()
        view = self.vertices @ rotation.T + translation
        x, y, z = view.unbind(1)

        near, far = 0.01, 100_000.0
        clip = torch.stack(
            (
                2 * camera.fx / camera.width * x + (2 * camera.cx / camera.width - 1) * z,
                -2 * camera.fy / camera.height * y + (1 - 2 * camera.cy / camera.height) * z,
                (far + near) / (far - near) * z - 2 * far * near / (far - near),
                z,
            ),
            dim=1,
        )

        raster, _ = dr.rasterize(
            self.context,
            clip[None],
            self.faces,
            resolution=(camera.height, camera.width),
        )
        mask = raster[0, :, :, 3] > 0
        depth, _ = dr.interpolate(view[None, :, 2:3].contiguous(), raster, self.faces)
        texcoord, _ = dr.interpolate(self.uv[None], raster, self.face_uv)
        rgb = dr.texture(self.texture[None], texcoord, filter_mode="linear", boundary_mode="wrap")[0]

        depth = depth[0, :, :, 0]
        depth = torch.where(mask, depth, torch.full_like(depth, float("inf")))
        rgb = torch.where(mask[..., None], rgb, torch.zeros_like(rgb))
        rgb_u8 = np.flipud((rgb * 255).round().clamp(0, 255).byte().cpu().numpy()).copy()
        depth_f32 = np.flipud(depth.float().cpu().numpy()).copy()
        return rgb_u8, depth_f32


def save_previews(output_dir: Path, name: str, rgb: np.ndarray, depth: np.ndarray) -> None:
    preview = output_dir / "preview"
    preview.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, "RGB").save(preview / f"{name}.rgb.png")

    valid = np.isfinite(depth)
    gray = np.zeros(depth.shape, dtype=np.uint8)
    if valid.any():
        near, far = np.percentile(depth[valid], [1, 99])
        normalized = np.clip((depth[valid] - near) / max(far - near, 1e-6), 0, 1)
        gray[valid] = ((1 - normalized) * 255).astype(np.uint8)
    Image.fromarray(gray, "L").save(preview / f"{name}.depth.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--mesh", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-resolution", type=int, default=1920)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()

    dataset = args.dataset.resolve()
    mesh = args.mesh or max(dataset.glob("*.obj"), key=lambda path: path.stat().st_size)
    output = args.output or dataset / "mesh_support"
    output.mkdir(parents=True, exist_ok=True)
    cameras = load_colmap_cameras(dataset / "sparse/0", args.max_resolution)
    if args.limit is not None:
        cameras = cameras[: args.limit]

    renderer = MeshRenderer(mesh)
    for camera in cameras:
        print(f"Rendering {camera.name} ({camera.width}x{camera.height})")
        rgb, depth = renderer.render(camera)
        np.save(output / f"{camera.name}.rgb.npy", rgb, allow_pickle=False)
        np.save(output / f"{camera.name}.depth.npy", depth, allow_pickle=False)
        if args.preview:
            save_previews(output, camera.name, rgb, depth)

    (output / "manifest.json").write_text(
        json.dumps(
            {
                "dataset": str(dataset),
                "mesh": str(mesh),
                "frames": len(cameras),
                "max_resolution": args.max_resolution,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
