#!/usr/bin/env python3
"""Tacview ACMI -> CSV for missile energy tests.

Usage:
    python3 -I convert.py <recording.zip.acmi | recording.txt.acmi> [outdir]
    python3 -I convert.py <directory of .acmi recordings> [outdir_base]

Reads positions, computes 3-D speed over a 0.5 s window, writes one CSV per
missile and per aircraft, plus summary.csv with the log-sheet columns
(peak speed, time to peak, speed at 10/20/30 s, outcome).

Objects are found by their ACMI Type field, so no editing is needed between
the M-2000C / Super 530D and F/A-18C / AIM-7 runs.

If given a directory, every .acmi file in it is converted in filename
(chronological) order. The altitude/mach test condition is read from the
directory name (e.g. "500ft 0.7mach") and the missile model from each
recording, and runs are numbered per missile type as they're encountered -
reproducing the existing data/<altitude>ft_m<mach>_<missile>_run<n>/ layout.
"""

import sys, os, re, math, csv, io, zipfile

R = 6371000.0          # mean earth radius, m
WINDOW = 0.5           # speed differencing window, s
MS_TO_KT = 1.943844
M_TO_FT = 3.28084


def split_props(s):
    return re.split(r'(?<!\\),', s)


def unescape(s):
    return s.replace('\\,', ',').replace('\\=', '=')


def open_acmi(path):
    """Return a text stream for a raw .acmi/.txt.acmi or a zipped .zip.acmi."""
    if zipfile.is_zipfile(path):
        zf = zipfile.ZipFile(path)
        inner = next((n for n in zf.namelist() if not n.endswith('/')), None)
        if inner is None:
            sys.exit(f'{path}: zip contains no file')
        return io.TextIOWrapper(zf.open(inner), encoding='utf-8-sig', errors='replace')
    return open(path, encoding='utf-8-sig', errors='replace')


def parse(path):
    refLon = refLat = 0.0
    state, tracks, names, types, removed, events = {}, {}, {}, {}, {}, []
    t = 0.0
    with open_acmi(path) as f:
        for line in f:
            line = line.rstrip('\r\n')
            if not line or line[0] in '/' or line.startswith('FileType') or line.startswith('FileVersion'):
                continue
            if line.startswith('#'):
                try:
                    t = float(line[1:])
                except ValueError:
                    pass
                continue
            if line.startswith('-'):
                removed.setdefault(line[1:].strip(), t)
                continue
            parts = split_props(line)
            oid = parts[0]
            props = {}
            for p in parts[1:]:
                if '=' in p:
                    k, v = p.split('=', 1)
                    props[k] = v
            if oid == '0':
                if 'ReferenceLongitude' in props:
                    refLon = float(props['ReferenceLongitude'])
                if 'ReferenceLatitude' in props:
                    refLat = float(props['ReferenceLatitude'])
                if 'Event' in props:
                    events.append((t, unescape(props['Event'])))
                continue
            st = state.setdefault(oid, {'lon': None, 'lat': None, 'alt': None})
            if 'Name' in props:
                names[oid] = unescape(props['Name'])
            if 'Type' in props:
                types[oid] = unescape(props['Type'])
            if 'T' in props:
                fld = props['T'].split('|')
                for i, key in enumerate(('lon', 'lat', 'alt')):
                    if i < len(fld) and fld[i] != '':
                        st[key] = float(fld[i])
                if None not in (st['lon'], st['lat'], st['alt']):
                    tracks.setdefault(oid, []).append(
                        (t, st['lon'] + refLon, st['lat'] + refLat, st['alt']))
    return tracks, names, types, removed, events


def isa(alt_m):
    """ISA temperature (K) and speed of sound (m/s)."""
    T = 288.15 - 0.0065 * alt_m if alt_m < 11000 else 216.65
    return T, math.sqrt(1.4 * 287.05 * T)


def isa_mach(speed_ms, alt_m):
    return speed_ms / isa(alt_m)[1]


def speeds(track, window=WINDOW):
    """3-D ground speed from position change over >= `window` seconds."""
    out = []
    k = 0
    for i, (t1, lo1, la1, h1) in enumerate(track):
        if i == 0:
            out.append(None)
            continue
        # advance k to the latest index with t <= t1 - window (at least one back)
        while k + 1 < i and track[k + 1][0] <= t1 - window:
            k += 1
        j = k
        t0, lo0, la0, h0 = track[j]
        dt = t1 - t0
        if dt < 1e-6:
            out.append(None)
            continue
        dlat = math.radians(la1 - la0)
        dlon = math.radians(lo1 - lo0)
        coslat = math.cos(math.radians((la1 + la0) / 2))
        dx, dy, dz = dlon * coslat * R, dlat * R, h1 - h0
        out.append(math.sqrt(dx * dx + dy * dy + dz * dz) / dt)
    return out


def samples(track):
    """[(t, alt_m, speed_ms)] with the leading None dropped."""
    return [(tt, h, v) for (tt, lo, la, h), v in zip(track, speeds(track)) if v is not None]


def at_time(rows, launch_t, dt, tol=1.0):
    """Sample nearest to launch_t + dt, or None if nothing within tol."""
    want = launch_t + dt
    best = min(rows, key=lambda r: abs(r[0] - want), default=None)
    return best if best and abs(best[0] - want) <= tol else None


def kind(ty):
    ty = (ty or '').lower()
    if 'missile' in ty:
        return 'missile'
    if 'fixedwing' in ty or 'rotorcraft' in ty:
        return 'aircraft'
    return 'other'


def slug(s):
    return re.sub(r'[^A-Za-z0-9]+', '', s) or 'unknown'


def ground_dist(a, b):
    dlat = math.radians(b[2] - a[2])
    dlon = math.radians(b[1] - a[1])
    coslat = math.cos(math.radians((a[2] + b[2]) / 2))
    return math.hypot(dlon * coslat * R, dlat * R)


def pos_at(track, t):
    return min(track, key=lambda r: abs(r[0] - t), default=None)


def write_csv(path, rows, launch_t):
    with open(path, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['time_since_launch_s', 'recording_time_s', 'altitude_m', 'altitude_ft',
                    'speed_m_s', 'speed_kt', 'mach_isa'])
        for tt, h, v in rows:
            w.writerow([round(tt - launch_t, 2), round(tt, 2), round(h, 1), round(h * M_TO_FT),
                        round(v, 1), round(v * MS_TO_KT, 1), round(isa_mach(v, h), 3)])


def default_outdir(src):
    return os.path.splitext(os.path.splitext(os.path.basename(src))[0])[0] + '_csv'


def missile_slug(name):
    """'Matra Super 530D' -> '530d', 'AIM-7MH' -> '7mh'."""
    return slug(re.split(r'[\s-]+', name)[-1]).lower()


def condition_label(dirname):
    """'500ft 0.7mach' -> '500ft_m07'; falls back to a slugged dirname."""
    m_ft = re.search(r'(\d+)\s*ft', dirname, re.I)
    m_mach = re.search(r'(\d+(?:\.\d+)?)\s*mach', dirname, re.I)
    if m_ft and m_mach:
        mach_code = f'{float(m_mach.group(1)):.1f}'.replace('.', '')
        return f'{m_ft.group(1)}ft_m{mach_code}'
    return slug(dirname)


def convert_dir(indir, outdir_base):
    files = sorted(
        f for f in os.listdir(indir)
        if f.lower().endswith('.acmi') and os.path.isfile(os.path.join(indir, f)))
    if not files:
        sys.exit(f'{indir}: no .acmi files found')

    label = condition_label(os.path.basename(os.path.normpath(indir)))
    run_counts = {}
    for fname in files:
        src = os.path.join(indir, fname)
        tracks, names, types, removed, events = parse(src)
        missiles = [i for i in tracks if kind(types.get(i)) == 'missile']
        if not missiles:
            print(f'{fname}: no missiles found, skipping')
            continue
        missiles.sort(key=lambda i: tracks[i][0][0])
        mname = names.get(missiles[0], types.get(missiles[0], missiles[0]))
        mslug = missile_slug(mname)
        run_counts[mslug] = run_counts.get(mslug, 0) + 1
        outdir = os.path.join(outdir_base, f'{label}_{mslug}_run{run_counts[mslug]}')
        print(f'\n--- {fname} -> {outdir} ---')
        convert_one(src, outdir)


def convert_one(src, outdir):
    os.makedirs(outdir, exist_ok=True)

    tracks, names, types, removed, events = parse(src)
    missiles = [i for i in tracks if kind(types.get(i)) == 'missile']
    aircraft = [i for i in tracks if kind(types.get(i)) == 'aircraft']
    missiles.sort(key=lambda i: tracks[i][0][0])

    if not missiles:
        print('no missiles in this recording; objects seen:')
        for i in tracks:
            print(f'  {i} {names.get(i, "?")} [{types.get(i, "?")}]')
        return

    for i in aircraft:
        write_csv(os.path.join(outdir, f'aircraft_{slug(names.get(i, i))}_{i}.csv'),
                  samples(tracks[i]), tracks[i][0][0])

    summary = []
    for n, mid in enumerate(missiles, 1):
        tr = tracks[mid]
        rows = samples(tr)
        if not rows:
            continue
        launch_t = tr[0][0]
        mname = names.get(mid, types.get(mid, mid))

        # launcher = aircraft closest to the missile at launch
        cands = []
        for a in aircraft:
            p = pos_at(tracks[a], launch_t)
            if p and abs(p[0] - launch_t) <= 2.0:
                cands.append((ground_dist(p, tr[0]), a, p))
        lnch_d, lid, lpos = min(cands, default=(None, None, None))
        lname = names.get(lid, '?') if lid else '?'
        lrows = samples(tracks[lid]) if lid else []
        lshot = at_time(lrows, launch_t, 0.0, tol=2.0)

        # target = other aircraft, by distance from the launcher at launch
        others = [a for a in aircraft if a != lid]
        tgt = None
        if lpos and others:
            tgt = min(((ground_dist(lpos, pos_at(tracks[a], launch_t)), a)
                       for a in others if pos_at(tracks[a], launch_t)), default=(None, None))

        peak_t, peak_h, peak_v = max(rows, key=lambda r: r[2])
        last_t, last_h, last_v = rows[-1]
        marks = {d: at_time(rows, launch_t, d) for d in (10, 20, 30)}
        gone = removed.get(mid)
        ev = [f'{round(tt - launch_t, 1)}s {e}' for tt, e in events
              if mid in e or (lid and lname in e)]

        print(f'\n=== launch {n}: {mname} (id {mid}) ===')
        print(f'  launcher        {lname} (id {lid}), {lnch_d and round(lnch_d)} m from missile at launch')
        if lshot:
            print(f'  at launch       {round(lshot[1] * M_TO_FT)} ft, '
                  f'{round(lshot[2] * MS_TO_KT)} kt, M{isa_mach(lshot[2], lshot[1]):.2f}')
        if tgt and tgt[1]:
            print(f'  target          {names.get(tgt[1], "?")} at {tgt[0] / 1852:.1f} nmi')
        print(f'  peak            M{isa_mach(peak_v, peak_h):.2f} ({round(peak_v * MS_TO_KT)} kt) '
              f'at +{peak_t - launch_t:.1f}s, {round(peak_h * M_TO_FT)} ft')
        for d in (10, 20, 30):
            m = marks[d]
            print(f'  +{d:<2}s           ' + (f'M{isa_mach(m[2], m[1]):.2f} ({round(m[2] * MS_TO_KT)} kt), '
                                              f'{round(m[1] * M_TO_FT)} ft' if m else '-- (track ended)'))
        print(f'  last sample     +{last_t - launch_t:.1f}s, M{isa_mach(last_v, last_h):.2f}, '
              f'{round(last_h * M_TO_FT)} ft')
        print(f'  track ends      +{(gone - launch_t):.1f}s (removed)' if gone else '  track ends      no removal line')
        print(f'  events          {ev if ev else "none naming this missile"}')

        fname = f'missile{n}_{slug(mname)}.csv'
        write_csv(os.path.join(outdir, fname), rows, launch_t)
        summary.append({
            'launch': n, 'missile': mname, 'launcher': lname,
            'launch_alt_ft': round(lshot[1] * M_TO_FT) if lshot else '',
            'launch_mach': round(isa_mach(lshot[2], lshot[1]), 2) if lshot else '',
            'target': names.get(tgt[1], '') if tgt and tgt[1] else '',
            'target_range_nmi': round(tgt[0] / 1852, 1) if tgt and tgt[1] else '',
            'peak_mach': round(isa_mach(peak_v, peak_h), 2),
            'peak_kt': round(peak_v * MS_TO_KT),
            'time_to_peak_s': round(peak_t - launch_t, 1),
            'peak_alt_ft': round(peak_h * M_TO_FT),
        })
        for d in (10, 20, 30):
            m = marks[d]
            summary[-1][f'mach_{d}s'] = round(isa_mach(m[2], m[1]), 2) if m else ''
            summary[-1][f'kt_{d}s'] = round(m[2] * MS_TO_KT) if m else ''
        summary[-1]['flight_time_s'] = round((gone or last_t) - launch_t, 1)
        summary[-1]['csv'] = fname

    with open(os.path.join(outdir, 'summary.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    print(f'\nwrote {len(summary)} missile CSV(s), {len(aircraft)} aircraft CSV(s) '
          f'and summary.csv to {os.path.abspath(outdir)}')
    if events:
        print('\nall recording events:')
        for tt, e in events:
            print(f'  {tt:8.1f}s  {e}')


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    src = sys.argv[1]
    if os.path.isdir(src):
        outdir_base = sys.argv[2] if len(sys.argv) > 2 else 'data'
        convert_dir(src, outdir_base)
    else:
        outdir = sys.argv[2] if len(sys.argv) > 2 else default_outdir(src)
        convert_one(src, outdir)


if __name__ == '__main__':
    main()
