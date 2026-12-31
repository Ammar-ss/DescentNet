#!/usr/bin/env python3
"""Three lists of test images of the de-duplicated split.

    python3 -I analysis/split_lists.py release/split OUT

  test_near_threshold.csv   test images whose closest training or validation image lies at 0.90 <= r < 0.95
  test_same_patient.csv     test images of the JNU-IFM patients who also have images in the training part. MF-Video frames
                            belong to a patient when they carry the recording time of a JNU-IFM video, and PSFHS images when
                            they have a duplicate (r >= 0.99) among the frames of that patient
  test_set_aside.csv        the images of the second list, and those that became near-copies of a training or validation image once
                            crops, shifts and mirroring were reversed. The scores of the paper leave these 333 images out

Reads benchmark_split.csv, test_closest_train.csv (audit/leak_check.py), jnu_ifm_patients.csv (from the JNU-IFM corrigendum),
../overlap/image_matches.csv.gz (audit/step6.py) and ../altered_copies/deduplicated_split_test.csv (audit/altered_copies.py).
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
m = pd.read_csv(os.path.join(S, '..', 'overlap', 'image_matches.csv.gz'))
m = m[(m.dataset == 'PSFHS') & (m['other dataset'] == 'JNU-IFM') & (m.correlation >= 0.99)].set_index('image')['closest image there']
m = m.map(lambda x: patient[re.search(r'(20\d{6}T\d{6})', x)[1]])          # PSFHS names no patients, but a duplicate shows the same one
b['patient'] = b.patient.fillna(b.image.map(m))
both = set(b[b.split == 'train'].patient.dropna()) & set(b[b.split == 'test'].patient.dropna())
same = b[(b.split == 'test') & b.patient.isin(both)]
same = same.assign(patient=same.patient.astype(int))[['release', 'subset', 'image', 'recording_group', 'merged_unit', 'patient']]
same.to_csv(os.path.join(OUT, 'test_same_patient.csv'), index=False)

f = os.path.join(S, '..', 'altered_copies', 'deduplicated_split_test.csv')
if os.path.isfile(f):
    c = pd.read_csv(f)
    c = c[c.r_highest >= 0.95].set_index('image')
    test = b[b.split == 'test'].set_index('image')
    copies = test.loc[[i for i in c.index if i not in set(same.image)]].reset_index()
    copies = copies.assign(patient=pd.NA, reason='near-copy once crops, shifts and mirroring are reversed', r_highest=copies.image.map(c.r_highest),
                           training_image=copies.image.map(c.training_image))
    aside = pd.concat([same.assign(reason='patient in the training part'), copies])
    aside['patient'] = aside.patient.astype('Int64')
    aside['order'] = aside.image.map({i: n for n, i in enumerate(b.image)})
    columns = ['release', 'subset', 'image', 'recording_group', 'merged_unit', 'reason', 'patient', 'r_highest', 'training_image']
    aside.sort_values('order')[columns].to_csv(os.path.join(OUT, 'test_set_aside.csv'), index=False, lineterminator='\r\n')
    print(f'{len(aside)} test images set aside')
print(f'{len(near)} test images at 0.90 <= r < 0.95; {len(same)} test images of {len(both)} patients who are also in training')
