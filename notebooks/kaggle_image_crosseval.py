"""Score models 2.0.0 and 3.0.0 on the aivr test split and the Shutterstock set with their served calibration."""
import glob
import os
import subprocess

import pandas as pd

HOME = '/tmp/TruthLens'
OUT = '/kaggle/working/truthlens/results/image'


def run(cmd):
    print('+', cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=HOME if os.path.exists(HOME) else None)


def mounted(pattern):
    hits = [p for depth in range(0, 4) for p in glob.glob('/kaggle/input/' + '*/' * depth + pattern)]
    assert hits, f'{pattern} not found under /kaggle/input'
    return hits[0]


run(f'git clone -q --branch main https://github.com/Shashank17singh/TruthLens.git {HOME}')
run('pip install -q -r ml/requirements.txt')
os.makedirs(f'{HOME}/data/raw', exist_ok=True)
os.symlink(mounted('ai-generated-images-vs-real-images'), f'{HOME}/data/raw/aivr')
os.symlink(mounted('ai-vs-human-generated-dataset'), f'{HOME}/data/raw/shutterstock')
run('python -m ml.common.prepare aivr --workers 4 --limit 20000')
run('python -m ml.common.prepare shutterstock --workers 4 --limit 10000')
for name in ('aivr', 'shutterstock'):
    # Same subset and split as the training run, or the aivr test split could overlap training.
    mine = pd.read_csv(f'{HOME}/data/manifests/{name}.csv')[['group_id', 'split']]
    theirs = pd.read_csv(mounted(f'truthlens-image-checkpoint-3-0-0/{name}.csv'))[['group_id', 'split']]
    assert mine.sort_values('group_id').reset_index(drop=True).equals(theirs.sort_values('group_id').reset_index(drop=True)), name
    print(name, 'matches the training run', len(mine), flush=True)
for version in ('2.0.0', '3.0.0'):
    name = f'image-convnext_tiny-freq-robust-{version}'
    checkpoint = mounted(f'*/{name}-best.pt')
    for manifest in ('aivr', 'shutterstock'):
        run(f'python -m ml.image.evaluate {checkpoint} --manifest data/manifests/{manifest}.csv '
            f'--calibration-from ml/eval/results/image/{name}/metrics.json --output {OUT}/{name}-{manifest}')
