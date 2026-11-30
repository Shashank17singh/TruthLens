"""Fine-tune RoBERTa on MAGE plus ELLIPSE learner essays (text 1.2.0), then rebuild the ensemble and evaluate it."""
import os
import subprocess

HOME = '/tmp/TruthLens'
OUT = '/kaggle/working/truthlens'
CKPT = f'{OUT}/checkpoints/text'
FEAT = f'{OUT}/features/text-ensemble'


def run(cmd):
    print('+', cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=HOME if os.path.exists(HOME) else None)


run(f'git clone -q --branch main https://github.com/Shashank17singh/TruthLens.git {HOME}')
run('pip install -q -r ml/requirements.txt')
for name in ('mage', 'hc3', 'detector_bias', 'ellipse'):
    run(f'python -m ml.common.prepare {name} --workers 4')
run('python -m ml.common.prepare --combine mage_ellipse mage ellipse')
run(f'python -m ml.text.train model=roberta manifest=data/manifests/mage_ellipse.csv version=1.2.0 checkpoint_dir={CKPT} '
    'steps_per_epoch=3000 tracker=none max_minutes=240')
best = f'{CKPT}/text-roberta-1.2.0/text-roberta-1.2.0-best.pt'
assert os.path.exists(best), best
for name, split, limit in [('mage-train', 'train', 5000), ('mage-val', 'val', 2000), ('mage-test', 'test', 4000), ('mage-unseen', 'unseen_test', 2000)]:
    run(f'python -m ml.text.ensemble extract --manifest data/manifests/mage.csv --split {split} --limit {limit} --checkpoint {best} --output {FEAT}/{name}.parquet')
run(f'python -m ml.text.ensemble extract --manifest data/manifests/hc3.csv --limit 2000 --exclude-groups-of data/manifests/mage.csv --checkpoint {best} --output {FEAT}/hc3.parquet')
run(f'python -m ml.text.ensemble extract --manifest data/manifests/detector_bias.csv --checkpoint {best} --output {FEAT}/detector_bias.parquet')
for split in ('train', 'val', 'test'):
    run(f'python -m ml.text.ensemble extract --manifest data/manifests/ellipse.csv --split {split} --checkpoint {best} --output {FEAT}/ellipse-{split}.parquet')
run(f'''python -c "import pandas as pd; [pd.concat([pd.read_parquet('{FEAT}/mage-'+s+'.parquet'), pd.read_parquet('{FEAT}/ellipse-'+s+'.parquet')]).to_parquet('{FEAT}/both-'+s+'.parquet') for s in ('train', 'val')]"''')
run(f'python -m ml.text.ensemble fit --train {FEAT}/both-train.parquet --output {CKPT}/meta-ensemble-1.2.0.joblib')
run(f'python -m ml.text.ensemble evaluate --model {CKPT}/meta-ensemble-1.2.0.joblib --validation {FEAT}/both-val.parquet '
    f'--test {FEAT}/mage-test.parquet {FEAT}/mage-unseen.parquet {FEAT}/hc3.parquet {FEAT}/detector_bias.parquet {FEAT}/ellipse-test.parquet --output {OUT}/results/text-1.2.0')
