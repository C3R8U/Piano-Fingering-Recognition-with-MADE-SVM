"""Draw the evaluation, selection, and update stages of MADE."""


def plot_workflow(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(8.7, 6.1), layout="constrained")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.text(.06, .96, "Multi-strategy Adaptive Differential Evolution", color="#173843", fontsize=15,
            weight="bold", va="center")
    boxes = [
        (.31, .83, "Initialize bounded population\nand evaluate the objective", "#EAF1F3"),
        (.31, .69, "Compute population dispersion\nand historical fitness gains", "#EAF1F3"),
        (.31, .55, "Set mutation probabilities and\nparabolic scaling factors", "#EAF1F3"),
        (.31, .41, "Mutate, cross over, repair\nbounds and evaluate trials", "#EAF1F3"),
        (.31, .27, "Select survivors and update\ngain and crossover history", "#EAF1F3"),
        (.31, .13, "Is the evaluation budget\nexhausted?", "#FFF0DE"),
        (.79, .13, "Return the best individual", "#E9F3E7"),
    ]
    for x, y, text, fill in boxes:
        ax.add_patch(FancyBboxPatch((x - .20, y - .047), .40, .094, boxstyle="round,pad=.01,rounding_size=.02",
                                    fc=fill, ec="#557078", lw=1))
        ax.text(x, y, text, va="center", ha="center", color="#173843", fontsize=10)
    for upper, lower in zip(boxes[:5], boxes[1:6]):
        ax.annotate("", (lower[0], lower[1] + .057), (upper[0], upper[1] - .057),
                    arrowprops={"arrowstyle": "-|>", "color": "#557078", "lw": 1.2})
    ax.annotate("", (.58, .13), (.52, .13), arrowprops={"arrowstyle": "-|>", "color": "#557078", "lw": 1.2})
    # The loop enters after initialization, which is performed once.
    ax.plot([.10, .063, .063], [.13, .13, .69], color="#557078", lw=1.2)
    ax.add_patch(FancyArrowPatch((.063, .69), (.10, .69), arrowstyle="-|>", color="#557078", mutation_scale=12))
    ax.text(.047, .40, "No", fontsize=9, ha="right", color="#173843")
    ax.text(.55, .16, "Yes", fontsize=9, ha="center", color="#173843")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)
