import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="white", context="talk")

NAVY = "#16324F"
NAVY_MID = "#2F5D7E"
NAVY_LIGHT = "#7A9EBE"
SLATE = "#4F6D7A"
GOLD_SOFT = "#C8A96B"
GRAY_LIGHT = "#D9E2EC"
GRAY_MID = "#9FB3C8"

PRIMARY_PALETTE = [NAVY, NAVY_MID, NAVY_LIGHT, SLATE, GOLD_SOFT]
HEATMAP_CMAP = sns.blend_palette(
    ["#F8FBFF", "#D9E7F5", "#AFC7E3", "#6F98C6", "#2F5D7E", "#16324F"],
    as_cmap=True
)

plt.rcParams.update({
    "figure.figsize": (10, 6),
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.edgecolor": NAVY,
    "axes.labelcolor": NAVY,
    "axes.titlecolor": NAVY,
    "xtick.color": NAVY,
    "ytick.color": NAVY,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 18,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "font.size": 12,
})