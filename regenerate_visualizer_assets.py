from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_settings import COLOR_MAP, FIG_SIZE


BASE = Path(__file__).resolve().parent
ASSET_DIR = BASE / "slide_assets"
ASSET_DIR.mkdir(exist_ok=True)


def load_txt_data(file_path: Path):
    with file_path.open("r", encoding="utf-8") as f:
        first_line = f.readline().split()
        if len(first_line) < 2:
            raise ValueError(f"Invalid header in {file_path.name}")
        rows = int(first_line[0])
        cols = int(first_line[1])
        values = f.read().split()

    numbers = np.array(values, dtype=float)
    points_per_frame = rows * cols
    if points_per_frame <= 0 or len(numbers) % points_per_frame != 0:
        raise ValueError(f"Invalid frame data in {file_path.name}")

    total_frames = len(numbers) // points_per_frame
    water_map = numbers.reshape((total_frames, rows, cols))
    return rows, cols, water_map


def save_frame_image(frame, water_map, label_file, output_path: Path):
    fig = plt.figure(figsize=FIG_SIZE)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.10, 0.24, 0.80, 0.62])

    low_value = np.min(water_map)
    high_value = np.max(water_map)

    image = ax.imshow(
        frame,
        cmap=COLOR_MAP,
        vmin=low_value,
        vmax=high_value,
        origin="lower",
        interpolation="bilinear",
    )

    colorbar = fig.colorbar(
        image,
        ax=ax,
        orientation="horizontal",
        fraction=0.08,
        pad=0.08,
    )
    colorbar.set_label("Water Height", fontsize=10)
    colorbar.ax.tick_params(labelsize=9)

    fig.suptitle("2D Shallow Water Equations", fontsize=15, fontweight="bold", y=0.975)
    fig.text(
        0.5, 0.935,
        f"File: {label_file}",
        ha="center",
        va="center",
        fontsize=8.5,
        color="#444444",
    )
    fig.text(
        0.5, 0.905,
        f"Grid: {water_map.shape[1]} x {water_map.shape[2]}    |    Frames: {water_map.shape[0]}",
        ha="center",
        va="center",
        fontsize=8.5,
        color="#555555",
    )
    ax.set_xlabel("Y")
    ax.set_ylabel("X")
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_linewidth(0.9)
        spine.set_color("#444444")
    ax.tick_params(labelsize=9)

    fig.savefig(output_path, dpi=200, facecolor="white")
    plt.close(fig)


def main():
    files = {
        "serial": BASE / "output_surface_serial.txt",
        "omp": BASE / "output_surface_omp.txt",
        "mpi": BASE / "output_surface_mpi.txt",
    }

    for key, file_path in files.items():
        _, _, water_map = load_txt_data(file_path)
        save_frame_image(water_map[0], water_map, file_path.name, ASSET_DIR / f"{key}_initial.png")
        save_frame_image(water_map[-1], water_map, file_path.name, ASSET_DIR / f"{key}_final.png")

    # Keep slide-compatible aliases
    shutil.copyfile(ASSET_DIR / "serial_initial.png", ASSET_DIR / "initial_state.png")


if __name__ == "__main__":
    main()
