#!/usr/bin/env python3
import sys, os, re, io, zipfile
from collections import Counter

folder = '/mnt/c/Users/manos/Downloads/blueflag_data'
files = sorted(f for f in os.listdir(folder) if f.lower().endswith('.acmi'))

def open_acmi(path):
    if zipfile.is_zipfile(path):
        zf = zipfile.ZipFile(path)
        inner = next((n for n in zf.namelist() if not n.endswith('/')), None)
        return io.TextIOWrapper(zf.open(inner), encoding='utf-8-sig', errors='replace')
    return open(path, encoding='utf-8-sig', errors='replace')

name_counter = Counter()
name54_files = Counter()

for i, fn in enumerate(files, 1):
    path = os.path.join(folder, fn)
    try:
        with open_acmi(path) as f:
            for line in f:
                if 'Name=' not in line:
                    continue
                m = re.search(r'Name=([^,]*)', line)
                if not m:
                    continue
                name = m.group(1)
                if 'Missile' in line or 'Weapon' in line:
                    name_counter[name] += 1
                    if '54' in name:
                        name54_files[fn] += 1
    except Exception as e:
        print(f'{fn}: FAILED {e}', file=sys.stderr)
    if i % 50 == 0:
        print(f'...{i}/{len(files)} scanned', file=sys.stderr)

print('\n-- all missile/weapon Name= values seen (count of lines, not launches) --')
for name, cnt in name_counter.most_common(200):
    print(f'{cnt:7d}  {name!r}')

print('\n-- files containing a Name with "54" in it --')
for fn, cnt in name54_files.items():
    print(fn, cnt)
