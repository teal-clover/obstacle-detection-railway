import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sn
from ultralytics import YOLO


def plot_mc_curve(
    px: np.ndarray,
    py: np.ndarray,
    save_dir: Path = Path("mc_curve.png"),
    names: dict[int, str] = {},
    xlabel: str = "Confidence",
    ylabel: str = "Metric",
    on_plot=None,
):
    """
    Based on: https://github.com/ultralytics/ultralytics/blob/6dffa0cef3e30e765b1622d5cc02d57b04d7ee8b/ultralytics/utils/metrics.py#L562
    Plot metric-confidence curve.

    Args:
        px (np.ndarray): X values for the metric-confidence curve.
        py (np.ndarray): Y values for the metric-confidence curve.
        save_dir (Path, optional): Path to save the plot.
        names (Dict[int, str], optional): Dictionary mapping class indices to class names.
        xlabel (str, optional): X-axis label.
        ylabel (str, optional): Y-axis label.
        on_plot (callable, optional): Function to call after plot is saved.
    """

    fig, ax = plt.subplots(1, 1, figsize=(9, 6), tight_layout=True)

    if 0 < len(names) < 21:  # display per-class legend if < 21 classes
        for i, y in enumerate(py):
            ax.plot(px, y, linewidth=1, label=f"{names[i]}")  # plot(confidence, metric)
    else:
        ax.plot(px, py.T, linewidth=1, color="grey")  # plot(confidence, metric)

    y = py.mean(0)
    ax.plot(
        px,
        y,
        linewidth=3,
        color="blue",
        label=f"all classes {y.max():.2f} at {px[y.argmax()]:.3f}",
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(bbox_to_anchor=(1.04, 1), loc="upper left")
    ax.set_title(f"{ylabel}-Confidence Curve")
    # fig.savefig(save_dir, dpi=250)
    plt.show()
    # plt.close(fig)
    if on_plot:
        on_plot(save_dir)


parser = argparse.ArgumentParser(
    prog="Script Compare Models",
    description="Compare two YOLO models.",
    epilog="Results were saved in scripts folder.",
)

parser.add_argument("-m", "--model")
parser.add_argument("-d", "--data")
parser.add_argument("-s", "--split")
parser.add_argument("-n", "--name")

args = parser.parse_args()

name: str = args.name
model_path = Path(args.model)
data_path = Path(args.data)

model = YOLO(model_path)

project_path = Path("../../../assets/benchmark")
result = model.val(
    data=args.data,
    name=name,
    project=project_path.resolve(),
    split=args.split,
    conf=0.25,
    # plots=False
)
labels: list[str] = list(result.names.values())
labels.append("background")
heatmap = sn.heatmap(
    result.confusion_matrix.matrix,
    annot=True,
    annot_kws={"size": 20},
    xticklabels=labels,
    yticklabels=labels,
    cmap="crest",
    fmt=".2f",
)
heatmap.set(xlabel="True", ylabel="Predicted")
plt.show()
breakpoint()
# plt.savefig(project_path/ name / "confusion_matrix.png")
# plt.close()

# sn.lineplot(data=result.box.r_curve)
# if result.task == "detect":
#     r_curve: np.ndarray = result.box.r_curve
#     plot_mc_curve(px=np.linspace(0, 1, len(r_curve[0])), py=r_curve, save_dir=project_path/ name / "R_Curve.png", names=result.names)
#     breakpoint()
# if result.task == "segment":
#     r_curve: np.ndarray = result.seg.r_curve
#     plot_mc_curve(px=np.linspace(0, 1, len(r_curve[0])), py=r_curve, save_dir=project_path/ name / "R_Curve.png", names=result.names)
#     breakpoint()
