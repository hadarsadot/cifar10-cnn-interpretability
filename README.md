# CIFAR-10 CNN: Training and Interpretability

A convolutional network trained from scratch on CIFAR-10 (**88.45% test accuracy**),
followed by a set of interpretability experiments on a pretrained AlexNet that
ask a different question: not *how well does the network classify*, but *what has
it actually learned to look for*.

The two halves are deliberately paired. The first builds a classifier and tunes it
through a documented sequence of hypotheses. The second takes classifiers apart.

---

## Headline result

Gradient ascent on the *input image* rather than the weights turns a sailing boat
that AlexNet labels `wreck` at 13.3% confidence into a `golden retriever` at
99.99% confidence, with perturbations a human reads as texture noise.

![Adversarial example](figures/adversarial_boat_to_dog.png)

The network is not matching anything shape-like about dogs. It is matching
statistical patterns in pixel space that happen to correlate with the class.

---

## Part 1: Training a classifier

### Architecture

Channel width grows with depth (64 → 128 → 256 → 512), each block being
`Conv(3x3, pad=1) → BatchNorm → ReLU → MaxPool(2x2)`. Global average pooling
replaces the usual flatten-plus-large-FC head, which cuts parameters and
regularizes.

Augmentation on the training split only: random horizontal flip, random crop with
padding 4, color jitter, and random erasing. The 50k training set is split
45k/5k with a fixed seed, and the validation subset carries the eval transform so
no augmentation leaks into validation.

### Experiment log

Each round stated a hypothesis before running, and the next round was designed
against what the previous one showed.

**E0 — AdamW baseline, 3x3 grid over learning rate and weight decay**

| lr | wd | val_acc | val_loss | stopped at epoch |
|------|------|---------|----------|------------------|
| 3e-3 | 5e-4 | 74.6% | 0.718 | 11 |
| 3e-3 | 1e-3 | **80.4%** | **0.578** | 22 |
| 3e-3 | 2e-4 | 76.3% | 0.685 | 13 |
| 1e-3 | 5e-4 | 73.0% | 0.774 | 15 |
| 1e-3 | 1e-3 | 73.4% | 0.743 | 15 |
| 1e-3 | 2e-4 | 72.7% | 0.755 | 15 |

Validation accuracy sat *above* training accuracy throughout, which is the
signature of augmentation strong enough to make the training split harder than
the validation split. Three configurations stopped at exactly epoch 15, which
suggested the early-stopping patience was cutting runs short rather than the
models genuinely converging.

**E1 — SGD with momentum + CosineAnnealingLR, and a fourth conv block**

| lr | wd | val_acc | val_loss | stopped at epoch |
|------|------|---------|----------|------------------|
| 0.1 | 5e-4 | 72.7% | 0.767 | 13 |
| 0.1 | 1e-3 | 58.8% | 1.156 | 8 |
| 0.1 | 1e-4 | 87.8% | 0.360 | 30 |
| **0.05** | **5e-4** | **88.5%** | **0.325** | 30 |
| 0.05 | 1e-3 | 71.8% | 0.792 | 11 |
| 0.05 | 1e-4 | 88.1% | 0.346 | 30 |
| 0.01 | 5e-4 | 86.9% | 0.371 | 30 |
| 0.01 | 1e-3 | 88.2% | 0.345 | 30 |
| 0.01 | 1e-4 | 86.2% | 0.393 | 30 |

Two things changed between E0 and E1 (the optimizer/scheduler and the added
256→512 block), so the 8-point jump cannot be attributed to either alone.

What the grid does isolate cleanly is an interaction between the two sources of
regularization. A high learning rate injects gradient noise that itself
regularizes; stacking a high weight decay on top of it over-regularizes and
collapses performance (lr=0.1 with wd=1e-3 lands at 58.8%). At a low learning
rate the same weight decay is fine (lr=0.01 with wd=1e-3 reaches 88.2%). The two
knobs are not independent.

![Training curves](figures/training_curves.png)

**Final evaluation, run once on the held-out test set: 88.45% accuracy, 0.3436 loss.**

---

## Part 2: What the network learned

All of the following freeze a pretrained AlexNet and optimize the *input*.

### Learned first-layer filters

![AlexNet conv1 filters](figures/alexnet_conv1_filters.png)

The 64 first-layer filters are directly viewable as RGB images because they take
3 input channels. Later layers are not: a conv2 filter is a `(64, 5, 5)` tensor,
and there is no faithful way to render 64 channels as one image.

### Activation maximization on a single unit

![Activation maximization, conv1 single unit](figures/actmax_conv1_single_unit.png)

Optimizing for the centre unit of conv1 leaves the image grey everywhere except
an 11x11 patch. That is exactly the receptive field of that unit: every pixel
outside it has zero gradient, so gradient ascent never touches it and it stays at
its 0.5 initialization.

### Across channels, and across depth

![Activation maximization across channels](figures/actmax_conv1_channels.png)

Moving to a different spatial position in the same channel changes *where* the
pattern lands, not *what* it is, since every unit in a channel applies the same
filter.

![Activation maximization across layers](figures/actmax_across_layers.png)

Going deeper, two things grow together: the receptive field, and the complexity of
the pattern. Early layers give oriented edges and color blobs; deeper layers give
combinations and textures. By the fully-connected layers every input pixel
influences the unit, and spatial locality is gone.

### Maximizing a class probability

![Class probability maximization](figures/actmax_class_probability.png)

Maximizing post-softmax `P(golden retriever)` instead of a hidden activation
changes the objective in two ways. It becomes competitive, since raising one
class requires suppressing the other 999. It also suffers vanishing gradients as
the probability saturates, which the step size (alpha=6.0) has to compensate for.

---

## Repository layout

```
src/
  model.py             CNN (3-block) and CNN4 (4-block, best result)
  data.py              transforms, deterministic 45k/5k split, loaders
  engine.py            train / evaluate loops, early stopping
  interpretability.py  FeatureExtractor, gradient ascent, normalization
figures/               all figures in this README
```

## Running it

```bash
pip install -r requirements.txt
```

```python
from src.data import get_loaders
from src.model import CNN4
from src.engine import train_one_epoch, evaluate, EarlyStopping, device

train_loader, val_loader, test_loader = get_loaders()
model = CNN4(dropout=0.3).to(device)
```

Best configuration: SGD with momentum, `lr=0.05`, `weight_decay=5e-4`,
`CosineAnnealingLR`, batch size 64, up to 30 epochs with early stopping
(patience 3) on validation loss.

## License

MIT
