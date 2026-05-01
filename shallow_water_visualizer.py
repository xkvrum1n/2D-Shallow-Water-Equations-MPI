import sys
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button

from plot_settings import COLOR_MAP, DEFAULT_FILE, FIG_SIZE, FRAME_INTERVAL


def choose_file():
    if len(sys.argv) > 1:
        return sys.argv[1]
    return DEFAULT_FILE


def load_txt_data(file_name):
    print("====================================")
    print(f"File: {file_name}")

    try:
        with open(file_name, "r") as f:
            first_line = f.readline().split()
            if not first_line:
                raise ValueError("Empty file")

            if len(first_line) < 2:
                raise ValueError("The first line does not contain enough grid dimensions")

            rows = int(first_line[0])
            cols = int(first_line[1])
            values = f.read().split()
    except FileNotFoundError:
        raise FileNotFoundError(f"Cannot find file {file_name}")

    print("Loading data...")
    numbers = np.array(values, dtype=float)

    points_per_frame = rows * cols
    if points_per_frame <= 0:
        raise ValueError("Invalid grid dimensions")

    if len(numbers) % points_per_frame != 0:
        raise ValueError("The amount of data in the file does not match the grid dimensions")

    total_frames = len(numbers) // points_per_frame
    if total_frames == 0:
        raise ValueError("The file does not contain any frames")

    print(f"Grid dimensions: {rows} x {cols}")
    print(f"Frame count: {total_frames}")
    print("====================================")

    water_map = numbers.reshape((total_frames, rows, cols))
    return rows, cols, water_map


def run_viewer(water_map, file_name):
    fig = plt.figure(figsize=FIG_SIZE)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.10, 0.24, 0.80, 0.62])

    low_value = np.min(water_map)
    high_value = np.max(water_map)

    image = ax.imshow(
        water_map[0],
        cmap=COLOR_MAP,
        vmin=low_value,
        vmax=high_value,
        origin="lower",
        interpolation="bilinear"
    )

    colorbar = fig.colorbar(
        image,
        ax=ax,
        orientation="horizontal",
        fraction=0.08,
        pad=0.08
    )
    colorbar.set_label("Water Height", fontsize=10)
    colorbar.ax.tick_params(labelsize=9)

    fig.suptitle("2D Shallow Water Equations", fontsize=15, fontweight="bold", y=0.975)
    fig.text(
        0.5, 0.935,
        f"File: {file_name}",
        ha="center",
        va="center",
        fontsize=8.5,
        color="#444444"
    )
    fig.text(
        0.5, 0.905,
        f"Grid: {water_map.shape[1]} x {water_map.shape[2]}    |    Frames: {water_map.shape[0]}",
        ha="center",
        va="center",
        fontsize=8.5,
        color="#555555"
    )
    ax.set_xlabel("Y")
    ax.set_ylabel("X")
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_linewidth(0.9)
        spine.set_color("#444444")
    ax.tick_params(labelsize=9)

    frame_count = water_map.shape[0]
    state = {"paused": False}

    def update(frame_id):
        image.set_data(water_map[frame_id])
        return [image]

    print("Opening animation...")
    print("Press Space or the Play/Pause button to pause or resume")
    movie = animation.FuncAnimation(
        fig,
        update,
        frames=frame_count,
        interval=FRAME_INTERVAL,
        blit=True
    )

    button_ax = fig.add_axes([0.78, 0.045, 0.12, 0.04])
    play_pause_button = Button(button_ax, "Pause")
    button_ax.set_facecolor("#f3f3f3")
    play_pause_button.label.set_fontsize(8)

    def toggle_animation(*_):
        if state["paused"]:
            movie.event_source.start()
            play_pause_button.label.set_text("Pause")
            state["paused"] = False
        else:
            movie.event_source.stop()
            play_pause_button.label.set_text("Play")
            state["paused"] = True
        fig.canvas.draw_idle()

    def handle_key(event):
        if event.key == " ":
            toggle_animation()

    play_pause_button.on_clicked(toggle_animation)
    fig.canvas.mpl_connect("key_press_event", handle_key)

    plt.show()
    return movie


def main():
    data_file = choose_file()

    try:
        _, _, water_map = load_txt_data(data_file)
        run_viewer(water_map, data_file)
    except Exception as err:
        print("The visualizer did not run successfully.")
        print(f"Error details: {err}")


if __name__ == "__main__":
    main()
