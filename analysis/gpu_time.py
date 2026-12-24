"""gpu_time.py - minutes per training epoch on one T4 GPU, from the start and end times in the Kaggle logs.

    python3 -I gpu_time.py RETRAINING_ZIPS OUT.csv

The time of a run goes from the start of training to the start of scoring, so it includes data loading and validation,
and is divided by the number of epochs. Runs that a session limit interrupted are left out.
"""
import csv, datetime as dt, glob, re, sys, zipfile

when = lambda s: dt.datetime.strptime(s, '%Y-%m-%d %H:%M:%S')
rows = []
for f in sorted(glob.glob(sys.argv[1] + '/results_*.zip')):
    z = zipfile.ZipFile(f)
    for n in z.namelist():
        m = re.match(r'(?:.*/)?(\w+?)__(\w+)__s(\d+)\.log$', n)
        if not m: continue
        t = z.read(n).decode('utf8', 'replace'); steps = re.findall(r'^=+ (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (.*)$', t, re.M)
        a, b = [x for x, c in steps if 'protocol_eval' not in c], [x for x, c in steps if 'protocol_eval' in c]
        if len(a) != 1 or len(b) != 1: continue
        e = re.search(r'(?i)early stop\D*(\d+)', t); e = int(e.group(1)) if e else 100
        minutes = (when(b[0]) - when(a[0])).total_seconds() / 60; rows.append([*m.groups(), e, round(minutes, 1), round(minutes / e, 2)])
with open(sys.argv[2], 'w', newline='') as o:
    w = csv.writer(o); w.writerow(['split', 'network', 'seed', 'epochs', 'minutes', 'minutes_per_epoch']); w.writerows(sorted(rows))
print(len(rows), 'runs'); print(*[r for r in sorted(rows) if r[1] in ('main', 'abl_A4') and r[0] == 'benchmark'], sep='\n')
