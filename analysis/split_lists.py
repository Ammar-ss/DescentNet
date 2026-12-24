#!/usr/bin/env python3
"""Two lists of test images of the de-duplicated split, for the stricter test sets of the paper.

    python3 -I analysis/split_lists.py release/split OUT

  test_near_threshold.csv   test images whose closest training or validation image lies at 0.90 <= r < 0.95
  test_same_patient.csv     test images of the JNU-IFM patients who also have images in the training part. MF-Video frames
                            belong to a patient when they carry the recording time of a JNU-IFM video

Reads benchmark_split.csv, test_closest_train.csv (audit/leak_check.py) and jnu_ifm_patients.csv (from the JNU-IFM corrigendum).
"""
import os
import re
import sys

import pandas as pd

S, OUT = sys.argv[1:3]
os.makedirs(OUT, exist_ok=True)
near = pd.read_csv(os.path.join(S, 'test_closest_train.csv'))
near = near[near.best_r >= 0.90]          # the split holds no test image at r >= 0.95; one just below it is stored rounded, as 0.95
near.to_csv(os.path.join(OUT, 'test_near_threshold.csv'), index=False)

b = pd.read_csv(os.path.join(S, 'benchmark_split.csv'))
patient = pd.read_csv(os.path.join(S, 'jnu_ifm_patients.csv')).set_index('video').patient.to_dict()
video = b.image.map(lambda x: (re.search(r'(20\d{6}T\d{6})', str(x)) or [None, None])[1])
b['patient'] = video.map(patient)
both = set(b[b.split == 'train'].patient.dropna()) & set(b[b.split == 'test'].patient.dropna())
same = b[(b.split == 'test') & b.patient.isin(both)]
same = same.assign(patient=same.patient.astype(int))[['release', 'subset', 'image', 'recording_group', 'merged_unit', 'patient']]
same.to_csv(os.path.join(OUT, 'test_same_patient.csv'), index=False)
print(f'{len(near)} test images at 0.90 <= r < 0.95; {len(same)} test images of {len(both)} patients who are also in training')
