#!/usr/bin/env python3
"""Render exact Brush hybrid novel views along an inferred COLMAP equator."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image


def data_lines(path: Path):
    return [line.strip() for line in path.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]


def read_camera(path: Path):
    fields = data_lines(path)[0].split()
    model, width, height = fields[1], int(fields[2]), int(fields[3])
    p = np.asarray([float(x) for x in fields[4:]], dtype=np.float64)
    if model == "PINHOLE":
        fx, fy, cx, cy = p[:4]
    elif model in {"SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"}:
        fx, cx, cy = p[:3]
        fy = fx
    elif model in {"OPENCV", "FULL_OPENCV"}:
        fx, fy, cx, cy = p[:4]
    else:
        raise ValueError(f"Unsupported COLMAP camera model: {model}")
    return width, height, fx, fy, cx, cy


def quaternion_to_rotation(q):
    q = np.asarray(q, dtype=np.float64)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*z*w, 2*x*z + 2*y*w],
        [2*x*y + 2*z*w, 1 - 2*x*x - 2*z*z, 2*y*z - 2*x*w],
        [2*x*z - 2*y*w, 2*y*z + 2*x*w, 1 - 2*x*x - 2*y*y],
    ])


def rotation_to_quaternion(r):
    k = np.array([
        [r[0, 0] - r[1, 1] - r[2, 2], r[0, 1] + r[1, 0], r[0, 2] + r[2, 0], r[2, 1] - r[1, 2]],
        [r[0, 1] + r[1, 0], r[1, 1] - r[0, 0] - r[2, 2], r[1, 2] + r[2, 1], r[0, 2] - r[2, 0]],
        [r[0, 2] + r[2, 0], r[1, 2] + r[2, 1], r[2, 2] - r[0, 0] - r[1, 1], r[1, 0] - r[0, 1]],
        [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1], r.trace()],
    ]) / 3.0
    values, vectors = np.linalg.eigh(k)
    x, y, z, w = vectors[:, np.argmax(values)]
    q = np.array([w, x, y, z])
    return -q if q[0] < 0 else q


def read_poses(path: Path):
    lines = data_lines(path)
    poses = []
    for line in lines[::2]:
        fields = line.split()
        if len(fields) < 10:
            continue
        r = quaternion_to_rotation([float(x) for x in fields[1:5]])
        t = np.asarray([float(x) for x in fields[5:8]])
        center = -r.T @ t
        poses.append((center, r.T @ np.array([0.0, 0.0, 1.0]), r.T @ np.array([0.0, -1.0, 0.0])))
    if len(poses) < 3:
        raise ValueError("At least three COLMAP poses are required")
    return poses


def infer_orbit(poses, up_spec):
    centers = np.stack([p[0] for p in poses])
    directions = np.stack([p[1] for p in poses])
    identity = np.eye(3)
    a = sum(identity - np.outer(d, d) for d in directions)
    b = sum((identity - np.outer(d, d)) @ c for c, d, _ in poses)
    target = np.linalg.lstsq(a, b, rcond=None)[0]

    axes = {"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]}
    if up_spec.lstrip("-") in axes:
        up = np.asarray(axes[up_spec.lstrip("-")], dtype=np.float64)
        if up_spec.startswith("-"):
            up = -up
    else:
        covariance = np.cov(centers.T)
        up = np.linalg.eigh(covariance)[1][:, 0]
        mean_camera_up = np.mean(np.stack([p[2] for p in poses]), axis=0)
        if up @ mean_camera_up < 0:
            up = -up
    up /= np.linalg.norm(up)

    offsets = centers - target
    heights = offsets @ up
    planar = offsets - heights[:, None] * up
    radii = np.linalg.norm(planar, axis=1)
    radius, height = float(np.median(radii)), float(np.median(heights))
    first = planar[np.argmax(radii)]
    axis_u = first / np.linalg.norm(first)
    axis_v = np.cross(up, axis_u)
    axis_v /= np.linalg.norm(axis_v)
    return target, up, axis_u, axis_v, radius, height


def write_orbit_dataset(source, work, width, step_deg, up_spec, tilt_deg, tilt_around):
    sparse_in = source / "sparse" / "0"
    if not (sparse_in / "cameras.txt").exists() or not (sparse_in / "images.txt").exists():
        raise FileNotFoundError("This script currently expects COLMAP cameras.txt and images.txt")
    source_w, source_h, fx, fy, cx, cy = read_camera(sparse_in / "cameras.txt")
    poses = read_poses(sparse_in / "images.txt")
    target, up, axis_u, axis_v, radius, height = infer_orbit(poses, up_spec)
    tilt = np.radians(tilt_deg)
    if tilt_around == "u":
        up, axis_v = (np.cos(tilt) * up - np.sin(tilt) * axis_v,
                      np.sin(tilt) * up + np.cos(tilt) * axis_v)
    else:
        up, axis_u = (np.cos(tilt) * up + np.sin(tilt) * axis_u,
                      np.cos(tilt) * axis_u - np.sin(tilt) * up)

    width = width or source_w
    height_px = round(source_h * width / source_w)
    sx, sy = width / source_w, height_px / source_h
    count = max(1, int(np.ceil(360.0 / step_deg)))
    angles = np.arange(count, dtype=np.float64) * (2.0 * np.pi / count)

    images_dir, sparse_out = work / "images", work / "sparse" / "0"
    if images_dir.exists() and any(images_dir.iterdir()):
        raise FileExistsError(f"Work directory is not empty: {work}")
    images_dir.mkdir(parents=True, exist_ok=True)
    sparse_out.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (width, height_px)).save(work / "blank.png")

    image_lines, trajectory = [], []
    for index, angle in enumerate(angles):
        position = target + height * up + radius * (np.cos(angle) * axis_u + np.sin(angle) * axis_v)
        forward = target - position
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, up)
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        c2w = np.column_stack((right, down, forward))
        w2c = c2w.T
        translation = -w2c @ position
        quaternion = rotation_to_quaternion(w2c)
        name = f"frame_{index:06}.png"
        os.symlink("../blank.png", images_dir / name)
        values = [index + 1, *quaternion, *translation, 1, name]
        image_lines.extend((" ".join(map(str, values)), ""))
        trajectory.append({"frame": index, "angle_deg": float(np.degrees(angle)), "position": position.tolist()})

    (sparse_out / "cameras.txt").write_text(
        f"1 PINHOLE {width} {height_px} {fx*sx} {fy*sy} {cx*sx} {cy*sy}\n")
    (sparse_out / "images.txt").write_text("\n".join(image_lines) + "\n")
    (sparse_out / "points3D.txt").write_text("")
    (work / "orbit.json").write_text(json.dumps({
        "target": target.tolist(), "up": up.tolist(), "radius": radius,
        "height": height, "step_deg": 360.0 / count, "frames": trajectory,
    }, indent=2))
    return count, width, height_px


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True, help="Original COLMAP scene")
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--mesh-cache", type=Path, required=True)
    parser.add_argument("--splats", type=Path, required=True, help="Trained PLY")
    parser.add_argument("--output", type=Path, required=True, help="Directory for hybrid PNGs")
    parser.add_argument("--work-dir", type=Path, help="Temporary COLMAP/support directory")
    parser.add_argument("--width", type=int, default=1300)
    parser.add_argument("--step-deg", type=float, default=1.0)
    parser.add_argument("--tilt-deg", type=float, default=0.0,
                        help="Rotate the orbit plane around its first radial axis")
    parser.add_argument("--tilt-around", choices=["u", "v"], default="u")
    parser.add_argument("--up-axis", default="auto", choices=["auto", "x", "-x", "y", "-y", "z", "-z"])
    parser.add_argument("--cameras-only", action="store_true", help="Only create the orbit dataset")
    args = parser.parse_args()
    if args.step_deg <= 0 or args.step_deg > 360:
        parser.error("--step-deg must be in (0, 360]")

    work = args.work_dir or args.output.parent / f"{args.output.name}_work"
    count, width, height = write_orbit_dataset(
        args.source, work, args.width, args.step_deg, args.up_axis,
        args.tilt_deg, args.tilt_around)
    print(f"Orbit: {count} views, {width}x{height}; metadata: {work / 'orbit.json'}")
    if args.cameras_only:
        return

    fastgs = Path("/home/agisoft/PycharmProjects/Fast-DropGaussian")
    environment = os.environ.copy()
    environment.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-brush-equator")
    support = work / "mesh_support"
    subprocess.run([
        str(fastgs / ".venv/bin/python"), str(fastgs / "precompute_mesh_support.py"),
        "-s", str(work), "--mesh", str(args.mesh), "--mesh-binary-cache", str(args.mesh_cache),
        "--backend", "opengl", "-r", "-1", "-o", str(support), "--omit-mask",
    ], check=True, env=environment)

    repo = Path(__file__).resolve().parents[1]
    subprocess.run([
        "cargo", "run", "--release", "-p", "brush-process", "--example", "render_hybrid_dataset", "--",
        "--dataset", str(work), "--support", str(support), "--splats", str(args.splats),
        "--output", str(args.output),
    ], check=True, cwd=repo)


if __name__ == "__main__":
    main()
