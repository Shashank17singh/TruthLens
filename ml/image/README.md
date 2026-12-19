# Image detector

Run every command from the repository root. Paths below assume `image_core` has been prepared as described in the [ML guide](../README.md).

## Train on Colab

[notebooks/colab_image.ipynb](../../notebooks/colab_image.ipynb) does the whole run on real images: it copies a seeded subset of GenImage ADM (20,000 fakes and 20,000 ImageNet originals) and 4,000 BigGAN fakes out of the Kaggle archives, prepares them, trains ConvNeXt-Tiny with the frequency branch, then evaluates on the held-out ADM test split and on BigGAN as an unseen generator, exports ONNX and packs the results. The steps below are the same run by hand.

Save checkpoints to Google Drive, because a free session's disk disappears when it ends.

```python
from google.colab import drive
drive.mount("/content/drive")
```

```bash
pip install -r ml/requirements.txt
wandb login
python -m ml.image.train model=convnext_tiny use_frequency=true \
  checkpoint_dir=/content/drive/MyDrive/truthlens/checkpoints steps_per_epoch=1500
```

Running the same command again resumes from the last finished epoch. `steps_per_epoch` caps an epoch so a run fits inside one session.

## Results

### Multi-generator model (served)

Two runs of ConvNeXt-Tiny with the frequency branch and `robust` augmentation, on a Kaggle T4. Both used 5,000 AI images and 5,000 ImageNet photos from each of six GenImage generators (ADM, Stable Diffusion 1.4 and 1.5, GLIDE, Wukong, VQDM), split 70/15/15 by group. Midjourney and BigGAN fakes came from GenImage's official validation folders, 6,000 of each. The notebook is [notebooks/kaggle_image_multigen.ipynb](../../notebooks/kaggle_image_multigen.ipynb).

| Run | Midjourney | Test AUC (95% interval) | Unseen AUC (95% interval) | Detected at the threshold |
|---|---|---|---|---|
| `2.0.0-heldout` | held out | 0.986 (0.984 to 0.989), 9,000 images | 0.861 (0.855 to 0.867), Midjourney and BigGAN | Midjourney 45.5%, BigGAN 68.3%, VQDM 87.6%, other generators 96% to 98%; 94.6% of real photos correct |
| `2.0.0` (served) | trained on, 4,187 images | 0.981 (0.978 to 0.983), 9,910 images | 0.906 (0.900 to 0.911), BigGAN | Midjourney 91.1%, BigGAN 52.0%, VQDM 78.5%, other generators 95% to 98%; 93.9% of real photos correct |

- A detector trained on six generators still catches less than half of Midjourney's images. Coverage comes from training on a generator, not from training on many.
- Adding Midjourney cost BigGAN recall (68.3% to 52.0%) and some VQDM recall. Each run was trained once, so part of that gap may be run-to-run noise.
- The served model flags 6.1% of real photos as AI at its threshold, against 4.4% for the ADM-only model below.

### Commercial generators and an outside test

A third run, `3.0.0`, added a Kaggle set of Stable Diffusion, Midjourney and DALL-E images with real photos from Pexels, Unsplash and WikiArt ([`aivr`](../common/datasets.yaml), a 20,000-image subset). Both `2.0.0` and `3.0.0` were then scored on 10,000 AI versions of Shutterstock photos and their originals ([`shutterstock`](../common/datasets.yaml)), which neither model saw, using each model's served calibration and threshold (`evaluate --calibration-from`). The notebooks are [kaggle_image_modern.ipynb](../../notebooks/kaggle_image_modern.ipynb) and [kaggle_image_crosseval.py](../../notebooks/kaggle_image_crosseval.py).

| Test set | Model | AUC (95% interval) | AI images detected | Real photos correct |
|---|---|---|---|---|
| `aivr` test split (3,000) | `2.0.0` | 0.714 (0.696 to 0.730) | 48.7% | 81.6% |
| | `3.0.0` (trained on `aivr`) | 0.964 (0.957 to 0.970) | 87.9% | 93.7% |
| Shutterstock (10,000, unseen by both) | `2.0.0` | **0.837** (0.828 to 0.844) | **69.9%** | 82.3% |
| | `3.0.0` | 0.818 (0.810 to 0.826) | 58.0% | **86.0%** |
| GenImage test split | `3.0.0` | 0.977 (0.974 to 0.979), 12,910 images | 90.7% | 95.0% |

- Training on `aivr` lifted `3.0.0` on `aivr`'s own test split, but not on Shutterstock, where it ranks images slightly worse than `2.0.0`. A gain on a dataset the model trained on says little about new sources.
- Both models mark 14% to 18% of real Shutterstock photos as AI, against about 5% of ImageNet photos. Real-world photos are harder than the benchmark suggests.
- `2.0.0` stays the served model.

### ADM-only model

One run on a Kaggle T4: ConvNeXt-Tiny with the frequency branch and `robust` augmentation, trained on 20,000 GenImage ADM images and 20,000 ImageNet originals with a grouped 70/15/15 split. Each epoch of 583 steps took about 202 seconds. Validation AUC peaked at 0.99985 after epoch 4, and training stopped after epoch 9 when it had not improved for five epochs. The threshold was set on validation to reach 95% precision. Full output is in [ml/eval/results/image/](../eval/results/image/).

| Test set | Images | AUC (95% interval) | At the threshold |
|---|---|---|---|
| ADM test split | 3,000 AI, 3,000 real | 0.9985 (0.9972 to 0.9995) | 97.8% accuracy; 99.97% of ADM images and 95.6% of real photos classified correctly |
| BigGAN, never seen in training | 4,000 AI, the same 3,000 real | 0.901 (0.893 to 0.908) | 77.3% of BigGAN images detected |

The drop from ADM to BigGAN is the number to watch: a detector trained on one diffusion model catches about three quarters of a GAN's images.

### Experiment grid

The grid below was then run on the same data and split, on a Kaggle T4. Every run stopped early, five epochs after its best one, before the 75-minute budget. Each configuration was trained once, so treat differences of a few points in BigGAN AUC as possible noise.

| Backbone | DCT branch | Augmentation | ADM test AUC | BigGAN AUC (unseen) | BigGAN detected |
|---|---|---|---|---|---|
| EfficientNet-B0 | no | robust | 0.9991 | 0.935 | 75.3% |
| EfficientNet-B0 | yes | robust | 0.9995 | 0.918 | 71.6% |
| ConvNeXt-Tiny | no | robust | 0.9992 | 0.956 | 86.0% |
| ConvNeXt-Tiny | yes | robust | 0.9985 | 0.901 | 77.3% |
| ConvNeXt-Tiny | yes | none | 1.0000 | 0.650 | 12.5% |
| ConvNeXt-Tiny | yes | robust without JPEG | 0.9994 | 0.958 | 87.0% |
| ViT-B/16 | no | robust | 0.9986 | 0.959 | 80.8% |
| ViT-B/16 | yes | robust | 0.9979 | **0.980** | **89.9%** |

- ADM can't rank the models: all of them score 0.998 or higher.
- Augmentation matters most. Without it the model still separates ADM perfectly but catches 12.5% of BigGAN images.
- The DCT branch helps ViT-B/16 and hurts the two CNNs on BigGAN.
- Removing JPEG recompression looked like it raised BigGAN AUC from 0.901 to 0.958. Two more seeds of each setting show that most of that gap is run-to-run noise:

| ConvNeXt-Tiny + DCT | Seed 1337 | Seed 2 | Seed 3 | Mean |
|---|---|---|---|---|
| robust | 0.901 | 0.962 | 0.963 | 0.942 |
| robust without JPEG | 0.958 | 0.963 | 0.988 | 0.970 |

- Retraining ViT-B/16 + DCT with the same seed gave 0.947 on BigGAN instead of 0.980, and caught 66.2% of BigGAN images instead of 89.9%. GPU training is not bit-for-bit repeatable, so the 0.980 is one draw, not a property of the architecture. With one run each, the backbone ranking above is not reliable.

The full table, with precision, recall and calibration error, is [ml/eval/results/image_models.csv](../eval/results/image_models.csv). CPU latency was not measured for these runs.

## The experiment grid

Architectures, with and without the frequency branch:

```bash
python -m ml.image.train -m model=efficientnet_b0,convnext_tiny,vit_b16 use_frequency=true,false
```

Augmentation ablation, on the best architecture:

```bash
python -m ml.image.train model=convnext_tiny augment=none
python -m ml.image.train model=convnext_tiny augment.jpeg.enabled=false augment.name=no_jpeg
```

Always set `augment.name` when you change a single flag. The run name comes from it, so without a new name the command would resume the full `robust` run.

## Evaluate and export

```bash
python -m ml.image.evaluate checkpoints/image/<run>/<run>-best.pt
python -m ml.image.export checkpoints/image/<run>/<run>-best.pt
python -m ml.image.results_table
```

| Step | Output |
|---|---|
| `evaluate` | `ml/eval/results/image/<run>/`: `metrics.json` and five figures |
| `export` | `checkpoints/onnx/<run>.onnx` and a `.json` file with the checksum, parity result and latency |
| `results_table` | `ml/eval/results/image_models.csv` and `paper/tables/image_models.tex` |

Export stops with an error if ONNX and PyTorch differ by more than 1e-3.

## Serving

The ONNX model takes a float32 tensor shaped `[batch, 3, 224, 224]` and returns one logit per image. Before inference, scale pixels to 0–1, then apply the `mean` and `std` from the export `.json`. They differ by backbone.

Archived evaluation reports may be gzip-compressed. The evaluation and results-table commands read both formats.

After inference, apply `calibration` and `threshold_choice.threshold` from `metrics.json`:

```python
probability = sigmoid(logit / temperature + bias)
is_fake = probability >= threshold
```
