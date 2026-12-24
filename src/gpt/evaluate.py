"""Metrics, plots and saving results."""

import json
import platform
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


# Calculate classification accuracy over a DataLoader.
def calc_accuracy_loader(model,data_loader,num_batches=None,device='cuda'):
    model.eval()
    correct_samples,num_samples=0,0
    if num_batches is None:
        num_batches=len(data_loader)
    else:
        num_batches=min(len(data_loader),num_batches)
    for i,(input_batch,target_batch) in enumerate(data_loader):
        if i<num_batches:
            input_batch=input_batch.to(device)
            target_batch=target_batch.to(device)
            with torch.no_grad():
                logits=model(input_batch)[:,-1,:]
            outputs=torch.argmax(logits,dim=-1)
            correct_samples+=(outputs==target_batch).sum().item()
            num_samples+=input_batch.shape[0]

        else:
            break
    return correct_samples/num_samples


def classification_metrics(model, data_loader, device):
    """Accuracy, precision, recall, F1 and confusion matrix (spam = 1)."""
    model.eval()
    labels, predictions = [], []
    with torch.no_grad():
        for input_batch, target_batch in data_loader:
            logits = model(input_batch.to(device))[:, -1, :]
            predictions += torch.argmax(logits, dim=-1).tolist()
            labels += target_batch.tolist()
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", zero_division=0)
    return {
        "examples": len(labels),
        "accuracy": sum(a == b for a, b in zip(labels, predictions)) / len(labels),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        # rows = true [ham, spam], columns = predicted [ham, spam]
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    }


def plot_confusion_matrix(matrix, save_path=None):
    fig, ax = plt.subplots(figsize=(3.5, 3))
    ax.imshow(matrix, cmap="Blues")
    largest = max(max(row) for row in matrix)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, matrix[i][j], ha="center", va="center",
                    color="white" if matrix[i][j] > largest / 2 else "black")
    ax.set_xticks([0, 1], ["ham", "spam"])
    ax.set_yticks([0, 1], ["ham", "spam"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.tight_layout()
    if save_path:
        save_figure(save_path)
    plt.show()


# Visualize Training Progress
def plot_losses(epochs_seen, tokens_seen, train_losses, val_losses, save_path=None):
    fig, ax1 = plt.subplots(figsize=(5, 3))
    ax1.plot(epochs_seen, train_losses, label="Training loss")
    ax1.plot(
    epochs_seen, val_losses, linestyle="-.", label="Validation loss"
    )
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax2 = ax1.twiny()
    ax2.plot(tokens_seen, train_losses, alpha=0)
    ax2.set_xlabel("Tokens seen")
    fig.tight_layout()
    if save_path:
        save_figure(save_path)
    plt.show()


def plot_values(
 epochs_seen, examples_seen, train_values, val_values,
 label="loss", save_path=None):
    fig, ax1 = plt.subplots(figsize=(5, 3))
    
    ax1.plot(epochs_seen, train_values, label=f"Training {label}")
    ax1.plot(
    epochs_seen, val_values, linestyle="-.",
    label=f"Validation {label}"
    )
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel(label.capitalize())
    ax1.legend()
    
    ax2 = ax1.twiny()
    ax2.plot(examples_seen, train_values, alpha=0)
    ax2.set_xlabel("Examples seen")
    fig.tight_layout()
    if save_path:
        save_figure(save_path)
    plt.show()


def save_figure(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150, bbox_inches="tight")


def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def run_info(model, device, training_seconds, **settings):
    """Cost and settings of a training run. Call right after training."""
    cuda = device.type == "cuda"
    return {
        "training_minutes": training_seconds / 60,
        "peak_gpu_memory_gb": torch.cuda.max_memory_allocated() / 1024**3 if cuda else None,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "device": torch.cuda.get_device_name() if cuda else platform.processor() or "cpu",
        "settings": settings,
    }
