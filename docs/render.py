# /// script
# requires-python = ">=3.13"
# dependencies = ["numpy==2.3.5", "pillow==13.0.0", "matplotlib==3.11.2", "scipy==1.18.1"]
# ///
"""Render the public s1366 CT and two first-stage Merlin feature channels."""

import argparse
import subprocess
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from PIL import Image
from scipy.ndimage import map_coordinates, zoom


def project(
    grid: np.ndarray, size: tuple[int, int], limits: tuple[float, float], palette: str
) -> np.ndarray:
    """Coronal maximum projection in radiological orientation at the requested display size."""
    maximum = grid[::-1, ::-1].max(axis=2)
    values = np.clip((maximum - limits[0]) / (limits[1] - limits[0]), 0, 1)
    upsampled = zoom(values, (size[1] / len(values), size[0] / values.shape[1]), order=1)
    if palette == "ice":
        # One monotonic scale from black through blue to pale cyan.
        stops = [
            [0, 0, 0],
            [15, 8, 55],
            [27, 58, 170],
            [0, 174, 224],
            [69, 240, 236],
            [235, 255, 253],
        ]
        rgb = np.stack(
            [
                np.interp(upsampled, np.linspace(0, 1, len(stops)), channel)
                for channel in zip(*stops, strict=True)
            ],
            axis=2,
        )
    else:
        rgb = colormaps[palette](upsampled, bytes=True)[:, :, :3].copy()
        rgb[upsampled <= 0] = 0

    # A short cosine taper at the crop boundary blends the projection into black.
    def edge(length: int) -> np.ndarray:
        distance = 1 - np.abs(np.linspace(-1, 1, length))
        return np.sin(np.minimum(1, distance / 0.13) * np.pi / 2) ** 2

    return (rgb * np.outer(edge(size[1]), edge(size[0]))[:, :, None]).astype(np.uint8)


def render_movie(channels: list[np.ndarray], out: Path) -> None:
    """Rotate the feature volumes in three dimensions, holding display limits fixed."""
    frames = 180
    limits = [tuple(np.percentile(channel.max(axis=2), [25, 99.9])) for channel in channels]
    # Each feature cell is 6 mm in all three directions. Oversample the rays
    # so the projected peaks move continuously as the view turns.
    axis = np.linspace(-27.5, 27.5, 112, dtype=np.float32)
    x, y = np.meshgrid(axis, axis, indexing="ij")
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "800x520",
        "-framerate",
        "20",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "15",
        "-movflags",
        "+faststart",
        str(out / "merlin-features.mp4"),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as writer:
        for index in range(frames):
            angle = np.deg2rad(21) * np.sin(2 * np.pi * index / frames)
            u = x * np.cos(angle) + y * np.sin(angle) + 27.5
            v = y * np.cos(angle) - x * np.sin(angle) + 9.5
            frame = np.zeros((520, 800, 3), dtype=np.uint8)
            for offset, data, scale, palette in zip(
                (18, 418), channels, limits, ("magma", "ice"), strict=True
            ):
                rotated = np.stack(
                    [
                        map_coordinates(plane, (u, v), order=1, mode="grid-constant")
                        for plane in data
                    ]
                )
                frame[:, offset : offset + 364] = project(rotated, (364, 520), scale, palette)
            if index == 0:
                Image.fromarray(frame).save(out / "merlin-features-poster.webp", lossless=True)
            writer.stdin.write(frame.tobytes())
    if writer.returncode:
        raise subprocess.CalledProcessError(writer.returncode, command)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path, help="CT from merlin_mlx.prepare")
    parser.add_argument("features", type=Path, help="features.npz from the same CT")
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--movie", action="store_true", help="Also render the site loop with FFmpeg"
    )
    args = parser.parse_args()
    ct = np.load(args.prepared, allow_pickle=False)
    with np.load(args.features, allow_pickle=False) as archive:
        grid = archive["stage.0"]
    if ct.shape != (1, 1, 224, 224, 160) or grid.shape != (1, 80, 56, 56, 256):
        raise ValueError("Expected one standard Merlin CT and its stage.0 features")
    # RAS axes. 80 CT samples and 20 first-stage cells span 120 mm anterior-posterior.
    slab = ct[0, 0, :, 72:152, :].transpose(2, 0, 1)
    channels = [grid[0, :, :, 18:38, i] for i in (89, 47)]
    panels = [project(slab, (504, 720), (0.45, 1.0), "gray")]
    for feature, palette in zip(channels, ("magma", "ice"), strict=True):
        low, high = np.percentile(feature.max(axis=2), [25, 99.9])
        panels.append(project(feature, (504, 720), (low, high), palette))
    out = args.destination
    out.mkdir(parents=True, exist_ok=True)
    if args.movie:
        render_movie(channels, out)
    for name, panel in zip(("ct", "channel89", "channel47"), panels, strict=True):
        Image.fromarray(panel).save(out / f"{name}.png")
    gap = np.zeros((720, 40, 3), dtype=np.uint8)
    showcase = np.hstack([panels[0], gap, panels[1], gap, panels[2]])
    Image.fromarray(showcase).save(out / "showcase.png", optimize=True)


if __name__ == "__main__":
    main()
