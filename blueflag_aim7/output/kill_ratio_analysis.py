#!/usr/bin/env python3
"""Ad-hoc hit-rate breakdown of launches.csv by various launch parameters.

AIM-7 (all variants), player vs player across teams: blue (FA-18C, F-15E, F-15C, F-14B)
vs red (F-16C, Su-27, Su-33, JF-17, Mirage F1, Mirage 2000, F-14A, F-14BU, MiG-29), both directions.
"""
import csv
from collections import defaultdict

RED = {'F-16C_50', 'Su-27', 'Su-33', 'JF-17', 'Mirage-F1EE', 'M-2000C', 'F-14A-135-GR', 'F-14BU', 'MiG-29A', 'MiG-29 Fulcrum'}
BLUE = {'FA-18C_hornet', 'F-15ESE', 'F-15C', 'F-14B'}

rows = [r for r in csv.DictReader(open('launches.csv'))
        if ((r['shooter_name'] in BLUE and r['target_name'] in RED)
            or (r['shooter_name'] in RED and r['target_name'] in BLUE))
        and r['shooter_is_player'] == 'True' and r['target_is_player'] == 'True']

def is_hit(r):
    return r['outcome'].startswith('HIT')

def f(r, k):
    v = r[k]
    return float(v) if v != '' else None

def bucket_stats(rows, key_fn, bucket_fn, order=None, label='bucket'):
    buckets = defaultdict(lambda: [0, 0])  # hits, total
    for r in rows:
        v = key_fn(r)
        if v is None:
            continue
        b = bucket_fn(v)
        buckets[b][1] += 1
        if is_hit(r):
            buckets[b][0] += 1
    keys = order if order else sorted(buckets.keys())
    print(f'\n-- by {label} --')
    for k in keys:
        if k not in buckets:
            continue
        h, n = buckets[k]
        rate = h / n * 100 if n else 0
        print(f'  {k:>18}: {h:3d}/{n:3d}  {rate:5.1f}%')

total = len(rows)
hits = sum(1 for r in rows if is_hit(r))
print(f'Overall: {hits}/{total} = {hits/total*100:.1f}% hit rate')

print(f"\nby side:")
for side, team in [('blue firing', BLUE), ('red firing', RED)]:
    srows = [r for r in rows if r['shooter_name'] in team]
    if srows:
        h = sum(1 for r in srows if is_hit(r))
        print(f'  {side:>18}: {h:3d}/{len(srows):3d}  {h/len(srows)*100:5.1f}%')

print(f"\nby shooter type:")
for s in sorted({r['shooter_name'] for r in rows}):
    srows = [r for r in rows if r['shooter_name'] == s]
    if not srows:
        continue
    h = sum(1 for r in srows if is_hit(r))
    print(f'  {s:>18}: {h:3d}/{len(srows):3d}  {h/len(srows)*100:5.1f}%')

print(f"\nby target type:")
for t in sorted({r['target_name'] for r in rows}):
    trows = [r for r in rows if r['target_name'] == t]
    if not trows:
        continue
    h = sum(1 for r in trows if is_hit(r))
    print(f'  {t:>18}: {h:3d}/{len(trows):3d}  {h/len(trows)*100:5.1f}%')

print(f"\nby missile type:")
for m in sorted(set(r['missile_name'] for r in rows)):
    mrows = [r for r in rows if r['missile_name'] == m]
    h = sum(1 for r in mrows if is_hit(r))
    print(f'  {m:>18}: {h:3d}/{len(mrows):3d}  {h/len(mrows)*100:5.1f}%')

# Range at launch (nmi)
def range_bucket(v):
    for lo, hi, lbl in [(0,5,'0-5'),(5,10,'5-10'),(10,15,'10-15'),(15,20,'15-20'),
                         (20,25,'20-25'),(25,30,'25-30'),(30,999,'30+')]:
        if lo <= v < hi:
            return lbl
bucket_stats(rows, lambda r: f(r,'range_at_launch_nmi'), range_bucket,
             order=['0-5','5-10','10-15','15-20','20-25','25-30','30+'], label='range at launch (nmi)')

# Target aspect (0=tail chase, 180=head-on per script docstring)
def aspect_bucket(v):
    if v < 45: return 'tail (0-45)'
    if v < 90: return 'tail-flank (45-90)'
    if v < 135: return 'nose-flank (90-135)'
    return 'head-on (135-180)'
bucket_stats(rows, lambda r: f(r,'target_aspect_deg'), aspect_bucket,
             order=['tail (0-45)','tail-flank (45-90)','nose-flank (90-135)','head-on (135-180)'],
             label='target aspect at launch')

# Launch altitude (ft)
def alt_bucket(v):
    for lo, hi, lbl in [(0,5000,'0-5k'),(5000,15000,'5-15k'),(15000,25000,'15-25k'),
                         (25000,35000,'25-35k'),(35000,45000,'35-45k'),(45000,999999,'45k+')]:
        if lo <= v < hi:
            return lbl
bucket_stats(rows, lambda r: f(r,'launch_alt_ft'), alt_bucket,
             order=['0-5k','5-15k','15-25k','25-35k','35-45k','45k+'], label='shooter launch altitude (ft)')

# Launch mach
def mach_bucket(v):
    for lo, hi, lbl in [(0,0.8,'<0.8'),(0.8,1.0,'0.8-1.0'),(1.0,1.2,'1.0-1.2'),
                         (1.2,1.4,'1.2-1.4'),(1.4,1.6,'1.4-1.6'),(1.6,99,'1.6+')]:
        if lo <= v < hi:
            return lbl
bucket_stats(rows, lambda r: f(r,'launch_mach'), mach_bucket,
             order=['<0.8','0.8-1.0','1.0-1.2','1.2-1.4','1.4-1.6','1.6+'], label='shooter launch mach')

# Target speed at launch (kt)
def spd_bucket(v):
    for lo, hi, lbl in [(0,200,'<200'),(200,350,'200-350'),(350,500,'350-500'),
                         (500,650,'500-650'),(650,9999,'650+')]:
        if lo <= v < hi:
            return lbl
bucket_stats(rows, lambda r: f(r,'target_speed_kt'), spd_bucket,
             order=['<200','200-350','350-500','500-650','650+'], label='target speed at launch (kt)')

# Target altitude (ft)
bucket_stats(rows, lambda r: f(r,'target_alt_ft'), alt_bucket,
             order=['0-5k','5-15k','15-25k','25-35k','35-45k','45k+'], label='target altitude (ft)')

# altitude delta (shooter - target), positive = shooter above target
def delta_alt_bucket(v):
    if v < -10000: return 'target >10k above'
    if v < -2000: return 'target 2-10k above'
    if v < 2000: return 'co-altitude (+-2k)'
    if v < 10000: return 'shooter 2-10k above'
    return 'shooter >10k above'
def delta_alt(r):
    la, ta = f(r,'launch_alt_ft'), f(r,'target_alt_ft')
    if la is None or ta is None: return None
    return la - ta
bucket_stats(rows, delta_alt, delta_alt_bucket,
             order=['target >10k above','target 2-10k above','co-altitude (+-2k)','shooter 2-10k above','shooter >10k above'],
             label='altitude delta (shooter - target)')

# flight time to impact/end (s)
def ft_bucket(v):
    for lo, hi, lbl in [(0,15,'0-15s'),(15,25,'15-25s'),(25,35,'25-35s'),
                         (35,45,'35-45s'),(45,9999,'45s+')]:
        if lo <= v < hi:
            return lbl
bucket_stats(rows, lambda r: f(r,'flight_time_s'), ft_bucket,
             order=['0-15s','15-25s','25-35s','35-45s','45s+'], label='missile flight time (s)')

# peak mach achieved
bucket_stats(rows, lambda r: f(r,'peak_mach'), mach_bucket,
             order=['<0.8','0.8-1.0','1.0-1.2','1.2-1.4','1.4-1.6','1.6+'], label='missile peak mach')
