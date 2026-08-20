import os
import numpy as np


def save_run(X):

    folder = "data"

    os.makedirs(folder, exist_ok=True)

    files = [
        f for f in os.listdir(folder)
        if f.startswith("run_") and f.endswith(".npz")
    ]

    run_number = len(files) + 1

    filename = f"run_{run_number:03d}.npz"

    path = os.path.join(folder, filename)

    np.savez(path, X=X)

    print(f"Saved: {path}")

    return path



def load_runs():

    folder = "data"

    files = sorted(
        f for f in os.listdir(folder)
        if f.startswith("run_") and f.endswith(".npz")
    )

    results = []

    for file in files:

        path = os.path.join(folder, file)

        data = np.load(path)

        results.append(data["X"])

        print(f"Loaded: {file}")

    return results