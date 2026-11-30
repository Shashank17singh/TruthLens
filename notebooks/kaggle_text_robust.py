"""Robustness of the served text ensemble (statistics + RoBERTa logit) on the same 300 + 300 MAGE test texts."""
import glob
import os
import subprocess

HOME = '/tmp/TruthLens'


def run(cmd):
    print('+', cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=HOME if os.path.exists(HOME) else None)


def mounted(name):
    hits = [p for depth in range(0, 4) for p in glob.glob('/kaggle/input/' + '*/' * depth + name)]
    assert hits, f'{name} not found under /kaggle/input'
    return hits[0]


run(f'git clone -q --branch main https://github.com/Shashank17singh/TruthLens.git {HOME}')
run('pip install -q -r ml/requirements.txt')
os.makedirs(f'{HOME}/data/processed/mage', exist_ok=True)
os.symlink(mounted('texts.parquet'), f'{HOME}/data/processed/mage/texts.parquet')
run('python -c "from huggingface_hub import hf_hub_download as d; print(d(\'shashank17singh/truthlens-text-roberta\', '
    '\'text-roberta-1.0.0-best.pt\', local_dir=\'checkpoints/text/text-roberta-1.0.0\'))"')
run(f'python -m ml.text.robustness --model {mounted("meta-ensemble.joblib")} --features {mounted("mage-test.parquet")} '
    '--threshold-from ml/eval/results/text/metrics.json --limit 300 --device cuda '
    '--transformer checkpoints/text/text-roberta-1.0.0/text-roberta-1.0.0-best.pt '
    '--output /kaggle/working/robustness.json')
