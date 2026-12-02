"""Complete the four original visualization tasks. Keep plotting separate from fitting."""
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.ticker import MaxNLocator


# Task #1, slides 43-46 - 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    """Background = predicted class regions; dots = measured species."""
    # three class ids (0/1/2) need four edges, so every tile gets a hard border
    levels = [-0.5, 0.5, 1.5, 2.5]
    area_colors = ["#cfe3f5", "#fbe0cf", "#d8ecd4"]
    ax.contourf(xx, yy, region, levels=levels, colors=area_colors, alpha=0.85)
    # 0.5 and 1.5 sit exactly between neighbouring ids, so they trace the boundaries
    ax.contour(xx, yy, region, levels=[0.5, 1.5], colors="0.3", linewidth=1.0)
    # measured labels use a discrete map, otherwise dots and background disagree
    point_cmap = ListedColormap(["#2f6fb0", "#d2691e", "#2e8b57"])
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap=point_cmap,
               vmin=-0.5, vmax=2.5, s=30,
               edgecolors="white", linewidth=0.6, zorder=3)
    ax.set_xlabel("petal length $x_3$ (cm)")
    ax.set_ylabel("petal width $x_4$ (cm)")
    ax.set_xlim(0.6, 7.3)
    ax.set_ylim(-0.1, 2.8)


# Task #1, slides 47-49 - probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """One panel per species; all panels share the same 0-1 scale."""
    # fixed 0..1 levels: without them each panel rescales to its own range
    levels = np.linspace(0, 1, 11)
    for k, name in enumerate(class_names):
        ax = axes[k]
        p = probabilities[..., k]           # last axis holds the three classes
        im = ax.contourf(xx, yy, p, levels=levels, cmap="viridis")
        ax.set_title(f"P({name})", fontsize=11)
        ax.set_xlabel("petal length $x_3$ (cm)")
        if k == 0:                          # only the left panel needs the y label
            ax.set_ylabel("petal width $x_4$ (cm)")
        ax.set_xlim(0.6, 7.3)
        ax.set_ylim(-0.1, 2.8)
        ax.figure.colorbar(im, ax=ax).set_label("probability")


# Task #2, slides 50-52 - binary decision plane
def plot_boundary_3d(ax, model, X, y):
    """Observed flowers plus the plane where P(virginica) = 0.5."""
    # the binary model is fitted in raw centimetres, so the plane comes from coef_
    w2, w3, w4 = model.coef_[0]
    b = model.intercept_[0]

    two = ListedColormap(["#d2691e", "#2e8b57"])
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=y, cmap=two, vmin=1, vmax=2,
               s=22, edgecolors="k", linewidths=0.3, depthshade=False)
    # solve s = 0 for x4 over a grid of (x2, x3)
    g2, g3 = np.meshgrid(np.linspace(1.9, 3.9, 60), np.linspace(2.9, 7.0, 60))
    g4 = -(w2 * g2 + w3 * g3 + b) / w4
    # crop to the observed petal-width range, else the plane stretches the z axis
    g4 = np.ma.masked_outside(g4, 0.8, 2.7)
    ax.plot_surface(g2, g3, g4, color="#9a9a92", alpha=0.35, linewidth=0)

    ax.set_xlabel("sepal width $x_2$ (cm)", fontsize=9)
    ax.set_ylabel("petal length $x_3$ (cm)", fontsize=9)
    ax.set_zlabel("petal width $x_4$ (cm)", fontsize=9)
    ax.set_zlim(0.8, 2.7)
    ax.tick_params(labelsize=8)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.set_box_aspect((1.8, 3.9, 1.5), zoom=1.28)
    ax.view_init(elev=18, azim=-55)
    ax.figure.subplots_adjust(left=0.04, right=0.90, bottom=0.04, top=0.98)


# Task #3, slide 53 - probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    """Probe grid coloured by P(virginica), with the measured flowers outlined."""
    # three 1-D axes -> one 11 x 15 x 11 lattice -> (1815, 3) probe rows
    xs = [np.linspace(X[:, i].min(), X[:, i].max(), n) for i, n in enumerate((11, 15, 11))]
    G = np.meshgrid(*xs, indexing="ij")
    probes = np.c_[G[0].ravel(), G[1].ravel(), G[2].ravel()]
    # classes_ is [1, 2] here, so virginica is column 1 (not column 2 as in Task #1)
    q = model.predict_proba(probes)[:, 1]
    sc = ax.scatter(probes[:, 0], probes[:, 1], probes[:, 2], c=q, cmap="coolwarm",
                    vmin=0, vmax=1, s=14, alpha=0.6, depthshade=False, linewidths=0)
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], facecolors="none", edgecolors="k",
               s=34, linewidths=0.6, depthshade=False)

    ax.set_xlabel("sepal width $x_2$ (cm)", fontsize=9)
    ax.set_ylabel("petal length $x_3$ (cm)", fontsize=9)
    ax.set_zlabel("petal width $x_4$ (cm)", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.set_box_aspect((1.8, 3.9, 1.5), zoom=1.28)
    ax.view_init(elev=18, azim=-55)
    cb = ax.figure.colorbar(sc, ax=ax, shrink=0.5, pad=0.18, aspect=20)
    cb.set_label("P(virginica)", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    ax.figure.subplots_adjust(left=0.07, right=0.80, bottom=0.06, top=0.98)


# Task #4, slides 54-57 - boundary and probabilities in one view
def plot_boundary_with_probes(ax, model, X, y):
    """Overlay the q = 0.5 plane on a probability-coded probe cloud."""
    w2, w3, w4 = model.coef_[0]
    b = model.intercept_[0]

    # 1) the q = 0.5 plane, cropped to the observed petal-width range
    g2, g3 = np.meshgrid(np.linspace(1.9, 3.9, 60), np.linspace(2.9, 7.0, 60))
    g4 = np.ma.masked_outside(-(w2 * g2 + w3 * g3 + b) / w4, 0.9, 2.6)
    ax.plot_surface(g2, g3, g4, color="#7f7f76", alpha=0.38, linewidth=0)

    # 2) sparser probe grid than Task #3, so the plane stays visible
    xs = [np.linspace(X[:, i].min(), X[:, i].max(), n) for i, n in enumerate((8, 10, 8))]
    G = np.meshgrid(*xs, indexing="ij")
    probes = np.c_[G[0].ravel(), G[1].ravel(), G[2].ravel()]
    q = model.predict_proba(probes)[:, 1]
    sc = ax.scatter(probes[:, 0], probes[:, 1], probes[:, 2], c=q, cmap="coolwarm",
                    vmin=0, vmax=1, s=16, alpha=0.65, depthshade=False, linewidths=0)

    # 3) observed flowers as outlined circles
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], facecolors="none", edgecolors="k",
               s=26, linewidths=0.5, depthshade=False)

    # 4) axes, colour bar, layout
    ax.set_xlabel("sepal width $x_2$ (cm)", fontsize=9)
    ax.set_ylabel("petal length $x_3$ (cm)", fontsize=9)
    ax.set_zlabel("petal width $x_4$ (cm)", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.set_box_aspect((1.8, 3.9, 1.5), zoom=1.3)
    ax.view_init(elev=25, azim=-70)
    cb = ax.figure.colorbar(sc, ax=ax, shrink=0.45, pad=0.10, aspect=20)
    cb.set_label("P(virginica)", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    ax.figure.subplots_adjust(left=0.06, right=0.86, bottom=0.05, top=0.98)


# Task #4 alternative, not used: replaying saved (W, b) states from data/learning_states.npz
def draw_frame(ax, state, grid, shape, X, y):
    # The supplied optional hook. This submission chose the overlay extension instead,
    # so no saved-state frame is drawn.
    raise NotImplementedError("Saved-state replay not used in this submission")
