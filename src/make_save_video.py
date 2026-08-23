import os
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation, FFMpegWriter


def create_save_video(
    X,
    filename="Deffuant_Weisbuch.mp4",
    step=10,
    fps=10
):

    N, T = X.shape

    # -------------------------
    # FFmpeg path
    # -------------------------

    ffmpeg_path = r"C:\ffmpeg-8.1.2-essentials_build\bin\ffmpeg.exe"

    if not os.path.exists(ffmpeg_path):
        raise FileNotFoundError(
            f"FFmpeg not found: {ffmpeg_path}"
        )

    # Tell matplotlib where FFmpeg is
    plt.rcParams["animation.ffmpeg_path"] = ffmpeg_path

    # -------------------------
    # Figure
    # -------------------------

    fig, ax = plt.subplots()

    ax.set_xlim(0, N - 1)
    ax.set_ylim(0, 1)

    ax.set_xlabel("Agent")
    ax.set_ylabel("Opinion")

    points, = ax.plot([], [], "o")

    # -------------------------
    # Update
    # -------------------------

    def update(t):

        points.set_data(
            np.arange(N),
            X[:, t]
        )

        ax.set_title(f"Time = {t}")

        return points,

    # -------------------------
    # Animation
    # -------------------------

    ani = FuncAnimation(
        fig,
        update,
        frames=range(0, T, step),
        interval=100,
        blit=True
    )

    # -------------------------
    # Save
    # -------------------------

    folder = "figures-videos"
    os.makedirs(folder, exist_ok=True)

    path = os.path.join(folder, filename)

    writer = FFMpegWriter(fps=fps)

    ani.save(path, writer=writer)

    plt.close(fig)

    print(f"Video saved: {path}")

    return path



def save_opinion_plot(X, filename="final_opinions.png"):

    N = X.shape[0]

    agent = np.arange(1, N + 1)

    fig, ax = plt.subplots()

    ax.plot(agent, X[:, -1], ".")

    ax.set_xlabel("Agent")
    ax.set_ylabel("Opinion")
    ax.set_ylim(0, 1)
    ax.set_title("Final state")

    folder = "figures-videos"
    os.makedirs(folder, exist_ok=True)

    path = os.path.join(folder, filename)

    fig.savefig(path, dpi=300, bbox_inches="tight")

    plt.close(fig)

    print(f"Figure saved: {path}")

    return path


def save_mean_opinion_plot(M, filename="mean_opinions.png"):


    fig, ax = plt.subplots()

    ax.plot(M, ".")

    ax.set_xlabel("Time")
    ax.set_ylabel("Mean Opinion")
    ax.set_ylim(0, 1)
    ax.set_title("Mean opinions")

    folder = "figures-videos"
    os.makedirs(folder, exist_ok=True)

    path = os.path.join(folder, filename)

    fig.savefig(path, dpi=300, bbox_inches="tight")

    plt.close(fig)

    print(f"Figure saved: {path}")

    return path



def save_hist_plot(X, Bin, filename="final_opinions.png"):
    
    


    fig, ax = plt.subplots()

    ax.hist( X[:, -1], bins = Bin)

    ax.set_xlabel("Agent")
    ax.set_ylabel("Number of agents")
    ax.set_title("Final state")

    folder = "figures-videos"
    os.makedirs(folder, exist_ok=True)

    path = os.path.join(folder, filename)

    fig.savefig(path, dpi=300, bbox_inches="tight")

    plt.close(fig)

    print(f"Figure saved: {path}")

    return path