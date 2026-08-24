# CIFAR-10 CNN: Training and Interpretability

## The question

Train a convolutional network from scratch until it is genuinely good at CIFAR-10,
then ask whether being good at the task means seeing what a person sees.

The repo is those two halves. The first builds and tunes a classifier. The second
takes a classifier apart.

## The graph

![A boat becomes a dog](figures/adversarial_boat_to_dog.png)

Gradient ascent run on the *input image* rather than on the weights, against a
frozen pretrained AlexNet.

## What came out

The classifier reaches **88.45% test accuracy**, measured once on the held-out test
set. Best configuration is four conv blocks widening 64 to 512, SGD with momentum,
`lr=0.05`, `weight_decay=5e-4`, cosine annealing.

And it is trivially easy to break. A sailing boat that AlexNet labels `wreck` at
13.3% confidence becomes a `golden retriever` at 99.99% confidence. What changed,
to a human eye, is texture noise. Nothing dog-shaped was added to the image. What
was added is statistical structure in pixel space that happens to correlate with
the class, which is evidently what the network was keying on the whole time.

One tuning result is worth stating on its own. Learning rate and weight decay are
not independent knobs. A high learning rate injects gradient noise that already
regularizes, so stacking heavy weight decay on top of it over-regularizes and
collapses the model: `lr=0.1, wd=1e-3` lands at 58.8% validation accuracy, while
the same weight decay at `lr=0.01` reaches 88.2%.

## Also in figures/

Activation maximization at four depths, showing the receptive field and the pattern
complexity grow together. The 64 learned conv1 filters, viewable directly as RGB
because they take three input channels. A single conv1 unit whose optimized input
stays grey everywhere outside an 11x11 patch, since every pixel beyond its
receptive field has exactly zero gradient. And the training curves.

## Layout

```
src/
  model.py             CNN (3-block) and CNN4 (4-block, best result)
  data.py              transforms, deterministic 45k/5k split, loaders
  engine.py            train / evaluate loops, early stopping
  interpretability.py  FeatureExtractor, gradient ascent, normalization
figures/               figures
```

Augmentation is applied to the training split only: random horizontal flip, random
crop with padding 4, color jitter, random erasing. The validation subset carries
the eval transform, so no augmentation leaks into validation.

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

## License

MIT
