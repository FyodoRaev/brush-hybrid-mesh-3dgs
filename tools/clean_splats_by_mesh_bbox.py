#!/usr/bin/env python3
"""Remove trained splats outside an expanded axis-aligned mesh bounding box."""

import argparse
import os
import re
from pathlib import Path

import numpy as np


PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "<i2", "int16": "<i2", "ushort": "<u2", "uint16": "<u2",
    "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4",
    "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
}


def mesh_bounds(cache: Path, translation):
    vertex_count = int((cache / "metadata.txt").read_text().split()[0])
    vertices = np.memmap(cache / "verts.bin", mode="r", dtype=np.float32,
                         shape=(vertex_count, 3))
    translation = np.asarray(translation, dtype=np.float64)
    return vertices.min(axis=0).astype(np.float64) + translation, \
        vertices.max(axis=0).astype(np.float64) + translation


def read_ply_header(file):
    lines = []
    while True:
        line = file.readline()
        if not line:
            raise ValueError("PLY header has no end_header")
        lines.append(line)
        if line.strip() == b"end_header":
            break
    header = b"".join(lines)
    text = header.decode("ascii")
    if "format binary_little_endian 1.0" not in text:
        raise ValueError("Only binary_little_endian PLY is supported")

    count = None
    properties = []
    in_vertices = False
    other_elements = []
    for line in text.splitlines():
        fields = line.split()
        if fields[:2] == ["element", "vertex"]:
            count = int(fields[2])
            in_vertices = True
        elif fields[:1] == ["element"]:
            in_vertices = False
            other_elements.append(line)
        elif in_vertices and fields[:1] == ["property"]:
            if len(fields) != 3 or fields[1] not in PLY_TYPES:
                raise ValueError(f"Unsupported vertex property: {line}")
            properties.append((fields[2], PLY_TYPES[fields[1]]))
    if count is None or not {"x", "y", "z"}.issubset(name for name, _ in properties):
        raise ValueError("PLY has no vertex x/y/z properties")
    if other_elements:
        raise ValueError("PLY contains non-vertex elements and cannot be filtered safely")
    return header, count, np.dtype(properties)


def clean_ply(source: Path, destination: Path, lower, upper, force):
    if destination.exists() and not force:
        raise FileExistsError(f"Output already exists: {destination}; use --force")
    with source.open("rb") as file:
        header, count, dtype = read_ply_header(file)
        vertices = np.fromfile(file, dtype=dtype, count=count)
        if len(vertices) != count:
            raise ValueError(f"Truncated PLY: expected {count}, read {len(vertices)} vertices")

    keep = ((vertices["x"] >= lower[0]) & (vertices["x"] <= upper[0]) &
            (vertices["y"] >= lower[1]) & (vertices["y"] <= upper[1]) &
            (vertices["z"] >= lower[2]) & (vertices["z"] <= upper[2]))
    cleaned = vertices[keep]
    clean_header = re.sub(rb"(?m)^element vertex \d+$",
                          f"element vertex {len(cleaned)}".encode(), header)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("wb") as file:
        file.write(clean_header)
        cleaned.tofile(file)
    os.replace(temporary, destination)
    print(f"{source.name}: kept {len(cleaned)}/{count}, removed {count-len(cleaned)} -> {destination}")


def inputs(path: Path):
    if path.is_file():
        return [path]
    return sorted(p for p in path.glob("gaussians_*.ply") if not p.stem.endswith("_clean"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True, help="PLY file or training output directory")
    parser.add_argument("--mesh-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="Default: next to each input PLY")
    parser.add_argument("--margin", type=float, default=0.02,
                        help="Margin on each side as a fraction of mesh size (default: 0.02)")
    parser.add_argument("--margin-absolute", type=float, default=0.0)
    parser.add_argument("--mesh-translation", type=float, nargs=3, default=(0.0, 0.0, 0.0))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.margin < 0 or args.margin_absolute < 0:
        parser.error("Margins must be non-negative")

    lower, upper = mesh_bounds(args.mesh_cache, args.mesh_translation)
    padding = (upper - lower) * args.margin + args.margin_absolute
    lower, upper = lower - padding, upper + padding
    print(f"Expanded mesh bbox: min={lower.tolist()}, max={upper.tolist()}")

    sources = inputs(args.input)
    if not sources:
        parser.error("No gaussians_*.ply files found")
    for source in sources:
        parent = args.output_dir or source.parent
        destination = parent / f"{source.stem}_clean.ply"
        clean_ply(source, destination, lower, upper, args.force)


if __name__ == "__main__":
    main()
