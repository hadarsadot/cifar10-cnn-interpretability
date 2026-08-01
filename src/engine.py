"""Training and evaluation loops, plus early stopping."""

import copy

import torch

device = "cuda" if torch.cuda.is_available() else "cpu"


def train_one_epoch(dataloader, model, loss_fn, optimizer, writer=None, epoch=0):
    """One full training epoch: forward -> loss -> backward -> step."""
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.train()
    total_loss, correct = 0, 0

    for X, y in dataloader:
        X, y = X.to(device), y.to(device)

        pred = model(X)
        loss = loss_fn(pred, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        correct += (pred.argmax(1) == y).type(torch.float).sum().item()

    avg_loss = total_loss / num_batches
    accuracy = correct / size
    if writer is not None:
        writer.add_scalar("Loss/train", avg_loss, epoch)
        writer.add_scalar("Accuracy/train", accuracy, epoch)
    return avg_loss, accuracy


def evaluate(dataloader, model, loss_fn, writer=None, epoch=0, split="val"):
    """Evaluate on the val or test split."""
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.eval()
    total_loss, correct = 0, 0

    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            total_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()

    avg_loss = total_loss / num_batches
    accuracy = correct / size

    if writer is not None:
        writer.add_scalar(f"Loss/{split}", avg_loss, epoch)
        writer.add_scalar(f"Accuracy/{split}", accuracy, epoch)

    print(f"  {split}: Accuracy={100 * accuracy:.1f}%, Loss={avg_loss:.6f}")
    return avg_loss, accuracy


class EarlyStopping:
    """Stop training once validation loss stops improving.

    Keeps a copy of the best weights so the model can be restored to its best
    epoch rather than its last one.
    """

    def __init__(self, patience=3, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.best_weights = None
        self.counter = 0

    def step(self, val_loss, model):
        """Return True when training should stop."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_weights = copy.deepcopy(model.state_dict())
            self.counter = 0
            return False

        self.counter += 1
        return self.counter >= self.patience

    def restore(self, model):
        if self.best_weights is not None:
            model.load_state_dict(self.best_weights)
        return model
