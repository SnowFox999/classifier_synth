import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, balanced_accuracy_score


def plot_aggregated_confusion_matrix(all_cms, classes, save_path=None):
    cms = np.array(all_cms)
    cm_mean = np.mean(cms, axis=0)
    cm_std = np.std(cms, axis=0)

    plt.figure(figsize=(max(14, len(classes) * 0.7), max(12, len(classes) * 0.6)))
    
    annot = np.empty_like(cm_mean, dtype=object)
    for i in range(cm_mean.shape[0]):
        for j in range(cm_mean.shape[1]):
            annot[i, j] = f"{cm_mean[i, j]:.2f}\n±{cm_std[i, j]:.2f}"

    ax = sns.heatmap(
        cm_mean,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        annot_kws={"size": 18}
    )
    ax.tick_params(axis='both', which='major', labelsize=18)
    plt.xlabel("Predicted", fontsize=20)
    plt.ylabel("True", fontsize=20)

    if save_path:
        plt.savefig(save_path, format="pdf", bbox_inches="tight")
    plt.show()
