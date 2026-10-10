"""Shared figure style for the report (light, print-oriented)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
TEXT, TEXT2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
NEUTRAL = "#8a8985"

# colour follows the entity, never its rank
MODEL_COLORS = {"seasonal_naive": NEUTRAL, "sarima": SERIES[0], "additive": SERIES[1],
                "gbm": SERIES[2], "lstm": SERIES[6], "oracle": TEXT}
DAYTYPE_COLORS = {"weekday": SERIES[0], "friday": SERIES[1], "saturday": SERIES[2],
                  "sunday": SERIES[6], "holiday": SERIES[7]}


def apply():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
        "axes.titlesize": 11, "axes.titlecolor": TEXT, "axes.titleweight": "bold",
        "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2.0, "legend.frameon": False, "figure.dpi": 150,
        "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
    })


apply()
