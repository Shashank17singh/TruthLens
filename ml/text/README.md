# Text detector

Run every command from the repository root, after preparing `mage`, `hc3` and `detector_bias` as described in the [ML guide](../README.md).

The detector has three parts:

1. **Statistics.** GPT-2 and DistilGPT-2 give eight features per text: log perplexity, burstiness, four GLTR rank buckets, mean entropy and a Binoculars score. They run on a CPU.
2. **Transformers.** RoBERTa-base or DeBERTa-v3-small, fine-tuned on 512-token windows. These need a GPU, so they train on Colab or Kaggle.
3. **Ensemble.** A logistic regression over the statistics, with the transformer logit as one more column when a fine-tuned model exists.

## Statistics and the ensemble on a CPU

```bash
python -m ml.text.ensemble extract --manifest data/manifests/mage.csv --split train --limit 1500 --output data/features/text/mage-train.parquet
python -m ml.text.ensemble extract --manifest data/manifests/mage.csv --split val --limit 500 --output data/features/text/mage-val.parquet
python -m ml.text.ensemble extract --manifest data/manifests/mage.csv --split test --limit 800 --output data/features/text/mage-test.parquet
python -m ml.text.ensemble extract --manifest data/manifests/hc3.csv --limit 500 --exclude-groups-of data/manifests/mage.csv --output data/features/text/hc3.parquet
python -m ml.text.ensemble extract --manifest data/manifests/detector_bias.csv --output data/features/text/detector_bias.parquet

python -m ml.text.ensemble fit --train data/features/text/mage-train.parquet --output checkpoints/text/meta.joblib
python -m ml.text.ensemble evaluate --model checkpoints/text/meta.joblib --validation data/features/text/mage-val.parquet \
  --test data/features/text/mage-test.parquet data/features/text/hc3.parquet data/features/text/detector_bias.parquet \
  --output ml/eval/results/text
```

`--limit` draws a sample stratified by label and generator. Extraction saves every 100 texts and resumes where it stopped. `--exclude-groups-of` drops the HC3 rows that open with the same words as MAGE training texts.

`metrics.json` holds the threshold, which is set at the validation equal-error point, plus AUC with a grouped bootstrap interval, per-generator accuracy, and the share of human texts flagged as AI in each domain. On `detector_bias` those domains separate TOEFL essays by non-native writers from native essays, which is the bias check.

## Results

The models were trained on Kaggle with a T4 GPU using [notebooks/colab_text.ipynb](../../notebooks/colab_text.ipynb). RoBERTa-base was fine-tuned for 4 epochs of 3,000 steps on MAGE, and its best validation AUC was 0.996, at epoch 2. DeBERTa-v3-small, trained the same way in a second run, reached 0.9956 at epoch 3, just under RoBERTa's 0.9962, so the ensemble uses RoBERTa.

Archived evaluation reports use gzip-compressed JSON. The robustness tool accepts both formats.

**Ensemble with RoBERTa.** This is a logistic regression over the eight statistics plus the RoBERTa logit, trained on 4,999 MAGE texts. The threshold of 0.732 is the validation equal-error point. The file is `ml/eval/results/text/metrics.json.gz`.

| Test set | Texts | AUC (95% interval) | At the threshold |
|---|---|---|---|
| MAGE validation | 2,001 | 0.996 (0.994 to 0.997) | accuracy 0.969 |
| MAGE test | 3,999 | 0.997 (0.997 to 0.998) | accuracy 0.976 |
| MAGE, unseen LLaMA generators | 1,999 AI | none, AI texts only | 90.1% detected |
| HC3, excluding rows that open like MAGE training texts | 2,000 | 0.997 (0.995 to 0.998) | 99.3% of AI detected, 9.3% of Reddit ELI5 human answers flagged |
| ChatGPT Detector Bias | 831 | 0.794 (0.761 to 0.825) | accuracy 0.752 |

Human texts flagged as AI on the bias set:

| Writers | Essays | Flagged as AI |
|---|---|---|
| TOEFL essays, non-native writers | 89 | 61.8% |
| College essays | 70 | 14.3% |
| Stanford CS224N student writing | 145 | 8.3% |
| US 8th-grade essays (Hewlett) | 88 | 5.7% |

The transformer cuts false positives for native writers. It still flags most TOEFL essays, so the bias that Liang et al. reported for commercial detectors remains. The detector must not be used to judge non-native writers, and the disclaimer says so.

**Version 1.1.0 (served): meta-classifier retrained with learner essays.** The same regression was refit on MAGE train plus 2,682 human essays from the ELLIPSE corpus (English language learners in grades 8-12, CC BY 4.0), split by prompt, with the threshold set on MAGE val plus 579 ELLIPSE essays. RoBERTa itself is unchanged. The TOEFL essays were never used for training or the threshold. Results are in `ml/eval/results/text/ellipse/metrics.json.gz`:

| Test | 1.0.0 | 1.1.0 |
|---|---|---|
| TOEFL essays flagged as AI (89) | 61.8% | 51.7% |
| ELLIPSE test essays flagged (577, prompts unseen in training) | 14.0% | 6.4% |
| College essays flagged (70) | 14.3% | 8.6% |
| US 8th-grade essays flagged (88) | 5.7% | 1.1% |
| Bias set AUC (831) | 0.794 | 0.848 (0.822 to 0.873) |
| MAGE test AUC (3,999) | 0.997 | 0.993 (0.991 to 0.995), accuracy 0.968 |
| MAGE unseen LLaMA texts detected (1,999) | 90.1% | 87.8% |
| HC3 accuracy (2,000) | 0.942 | 0.951, AUC 0.989 (0.984 to 0.994) |

Fewer non-native writers are flagged, at a small cost in AI detection, but half of the TOEFL essays are still flagged.

**Version 1.2.0 (not served): RoBERTa itself fine-tuned on MAGE plus ELLIPSE.** Same recipe as 1.0.0 (4 epochs of 3,000 steps on a Kaggle T4, best validation AUC 0.994), with the ELLIPSE train essays added, then the meta-classifier refit as in 1.1.0 (`roberta-1.2.0/metrics.json.gz`). It detects more AI text (92.9% of unseen LLaMA texts, bias set AUC 0.892) and flags only 1.9% of ELLIPSE test essays, but it does not help on TOEFL (53.9% flagged) and flags more native human writing: 21.4% of college essays and 14.5% of CS224N texts, against 8.6% and 10.3% for 1.1.0. Wrongly flagging people is the harm that matters here, so 1.1.0 stays served. Its robustness is in the table above: close to 1.0.0, slightly weaker against paraphrasing (85.7% against 89.0%).

The tables use the evaluation threshold (0.450 for 1.1.0). The served label is stricter: it says likely AI from 0.65, likely human below 0.35, and mixed in between. On the 1.1.0 features, 2 to 4% of texts fall in that band, and the label flags fewer humans than the threshold does (HC3: 6.2% against 8.2%; bias set: 15.1% against 17.3%), at the cost of a few AI texts (MAGE test: 94.8% labelled likely AI against 96.6% recall).


**Statistics only.** This is the same regression without the transformer, trained on 4,999 MAGE texts. It scores 0.785 AUC on validation (2,001 texts) and 0.782 (0.767 to 0.797) on the test set (3,999 texts), with accuracy 0.721 at its threshold of 0.617. The file is `ml/eval/results/text/statistics/metrics.json`.

Robustness of the text models on the same 300 AI and 300 human MAGE test texts, sampled from the 800-row test feature file, each model at its own validation threshold (`statistics/robustness.json`, `robustness.json` and `ellipse/robustness.json`, run on a Kaggle T4):

| Condition | Statistics only | Statistics + RoBERTa 1.0.0 | 1.1.0 (served) |
|---|---|---|---|
| Full AI texts | 76.3% detected | 97.3% detected | 96.0% detected |
| Paraphrased by T5 | 54.0% detected | 89.0% detected | 85.7% detected |
| A quarter of the sentences replaced by human writing | 46.0% detected | 81.3% detected | 80.7% detected |
| Half of the sentences replaced | 37.7% detected | 60.7% detected | 60.0% detected |
| First 75 words | 52.7% of AI detected, 26.3% of human flagged | 96.7% of AI detected, 22.0% of human flagged | 94.7% of AI detected, 24.7% of human flagged |
| First 50 words | 37.7% of AI detected, 25.0% of human flagged | 92.7% of AI detected, 54.3% of human flagged | 92.0% of AI detected, 62.0% of human flagged |
| First 90 words | 60.3% of AI detected, 27.0% of human flagged | 96.0% of AI detected, 13.3% of human flagged | 93.7% of AI detected, 15.0% of human flagged |
| Full human texts | 32.7% flagged | 1.3% flagged | 1.0% flagged |

The ensemble holds up much better against paraphrasing and mixed-in human writing, but on 50-word excerpts it flags more than half of the human texts as AI. Human false positives fall from 54.3% at 50 words to 22.0% at 75 and 13.3% at 90, against 1.3% for full texts, so the detector gives no verdict under 100 words. An earlier statistics-only run drew its 300 + 300 texts from the full 3,999-text test features instead (71.3% detected, 47.7% after paraphrasing); the column above uses the same texts as the ensemble.

DeBERTa-v3-small's first run crashed: it is published in fp16, transformers 5 kept that precision, and mixed-precision training refused to unscale its gradients. The loader now forces float32, which fixed the second run. On the development laptop, one statistics-only `analyze` call took 0.8 seconds for a 79-word text and 10.7 seconds for a 638-word text, while the laptop was short of memory.

## Robustness

```bash
python -m ml.text.robustness --model checkpoints/text/meta.joblib --features data/features/text/mage-test.parquet \
  --threshold-from ml/eval/results/text/statistics/metrics.json --limit 300 --output ml/eval/results/text/statistics/robustness.json
```

It reports detection rates for AI text that has been paraphrased by a T5 model, AI text with a quarter or half of its sentences swapped for human sentences from the same domain, and AI and human texts cut to their first 50 or 75 words. Add `--no-paraphrase` to skip the 900 MB paraphraser download.

## Transformers on a GPU

[notebooks/colab_text.ipynb](../../notebooks/colab_text.ipynb) prepares the data, trains both models with checkpoints on Drive, and rebuilds the ensemble with the transformer logit.

```bash
python -m ml.text.train model=roberta steps_per_epoch=3000
python -m ml.text.train model=deberta
```

## One text

```python
import joblib
from ml.text.detector import TextDetector
from ml.text.features import ModelPair

detector = TextDetector(ModelPair.pretrained(), joblib.load("checkpoints/text/meta.joblib"), "1.0.0")
result = detector.analyze(text)
```

The backend serves the ensemble with RoBERTa. The overall score comes from the ensemble, while sentences and the confidence band still use the statistics-only model, because RoBERTa can't score a subset of a text's tokens:

```python
from ml.text.model import load_checkpoint, score_text

model, tokenizer, config = load_checkpoint("checkpoints/text/text-roberta-1.0.0/text-roberta-1.0.0-best.pt")
detector = TextDetector(ModelPair.pretrained(), joblib.load("checkpoints/text/meta.joblib"), "1.0.0",
                        ensemble=joblib.load("checkpoints/text/meta-ensemble.joblib"),
                        transformer=lambda text: score_text(model, tokenizer, text, config["max_length"], config["stride"]))
```

The result holds `probability`, `label` (likely human, mixed or likely AI), a 90% `confidence_band`, per-sentence scores with character offsets, warnings for texts under 100 words, and a `disclaimer`. Scores are probabilistic and must never be used alone to decide academic misconduct.

`ml.text.explain.integrated_gradients` attributes a fine-tuned transformer's logit to tokens.
