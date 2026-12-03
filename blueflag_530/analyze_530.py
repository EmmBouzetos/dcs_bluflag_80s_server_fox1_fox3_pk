#!/usr/bin/env python3
"""Super 530D launch analysis for Blue Flag DCS server recordings.

This is a DCS World flight-sim data tool: it reads Tacview .zip.acmi replay
files from a DCS multiplayer server and summarizes missile-vs-aircraft
engagements for the in-game "Super 530D" radar missile family, so the results
can be charted or bucketed (see ../blueflag_530/plot_530.py for the style
this mirrors).

For each Super 530D launch found, it records:
  - the shooter (aircraft, pilot, altitude/speed at launch)
  - the target (aircraft, pilot, altitude/speed/aspect at launch, range)
  - whether the target slot was a real player or a scripted AI flight
  - the missile's own speed/altitude profile (peak, time to peak, flight time)
  - an approximate outcome: HIT / MISS, inferred from proximity plus
    near-simultaneous destruction (these recordings carry no explicit
    "Event=" shot/kill lines, so outcome is an estimate)

Usage:
    python3 -I analyze_530.py <folder_of_acmi_files> [-o launches.csv] [--limit N]

Player vs AI target classification
-----------------------------------
Blue Flag spawns a real player's aircraft into a group named
"<airbase>_<aircraft type>_<numeric id>" (e.g. "Marj Ruhayyil_M-2000C_2508").
Scripted AI flights (CAP, SWP, CAS, BOM, supply convoys, ...) use short
role-code group names ("CAP-3", "D2", "Supply Air Convoy | ...") that never
end in "_<digits>". is_player_group() keys off that "_<digits>" suffix (see
analyze_530.py for the original validation note).
"""

import sys, os, re, math, csv, io, zipfile, argparse, time, bisect
from collections import deque, defaultdict

R = 6371000.0            # mean earth radius, m
MS_TO_KT = 1.943844
M_TO_FT = 3.28084
NM = 1852.0

MISSILE_RE = re.compile(r'530D')   # 530D only (M-2000C); excludes Super 530F (Mirage F1).
                                     # Tacview spells the D variant 'Matra Super 530D' or 'M.S530D'.
PLAYER_GROUP_RE = re.compile(r'_\d+$')

HIT_WINDOW_S = 10.0        # target must be destroyed within this long after missile ends...
HIT_MAX_DIST_M = 2000.0    # ...and no farther than this from the missile's last position, to count as a HIT
SHOOTER_MAX_DIST_M = 3000.0  # beyond this, the "nearest same-color aircraft" guess is flagged unsure

# Target evasion: the target's track is sampled about once a second during the missile's flight.
# The last seconds are left out so the end-of-flight geometry (which partly *is* the outcome)
# doesn't feed into the evasion label.
EVADE_TRACK_DT = 1.0
EVADE_EXCLUDE_END_S = 2.0
NO_REACT_TURN_DEG = 30.0      # less total turning than this...
NO_REACT_DIVE_FT = 1500.0     # ...and less altitude lost than this, with no chaff = no reaction
BEAM_FRAC = 0.4               # share of the flight spent 70-110 deg off the missile's line
COLD_FRAC = 0.4               # share spent >= 120 deg off (flying away from the missile)
HOT_FRAC = 0.6                # share spent <= 45 deg off (nose toward the missile)
DIVE_FT = 3000.0
REACT_TURN_DEG = 30.0         # first course change / altitude drop that counts as a reaction
REACT_DIVE_FT = 1000.0
CHAFF_ATTRIB_M = 500.0        # chaff is credited to the nearest aircraft within this distance

# Shared kills: other weapons that ended on the same target at the same moment.
SHARED_MISSILE_DT, SHARED_MISSILE_M = 1.5, 500.0
SHELL_DT, SHELL_M = 2.0, 300.0


def split_props(s):
    return re.split(r'(?<!\\),', s)


def unescape(s):
    return s.replace('\\,', ',').replace('\\=', '=')


def open_acmi(path):
    if zipfile.is_zipfile(path):
        zf = zipfile.ZipFile(path)
        inner = next((n for n in zf.namelist() if not n.endswith('/')), None)
        if inner is None:
            raise ValueError(f'{path}: zip contains no file')
        return io.TextIOWrapper(zf.open(inner), encoding='utf-8-sig', errors='replace')
    # Some server recordings are truncated mid-write (DCS/server crash or
    # disconnect) - they start with a zip local-file-header signature but
    # have no central directory, so is_zipfile() is False. Don't try to
    # read that as text (it's raw deflate bytes); flag it clearly instead.
    with open(path, 'rb') as fh:
        head = fh.read(4)
    if head[:2] == b'PK':
        raise ValueError(f'{path}: looks like a truncated/incomplete zip (no central directory) - skipping')
    return open(path, encoding='utf-8-sig', errors='replace')


def isa(alt_m):
    T = 288.15 - 0.0065 * alt_m if alt_m < 11000 else 216.65
    return T, math.sqrt(1.4 * 287.05 * T)


def isa_mach(speed_ms, alt_m):
    if speed_ms is None:
        return None
    return speed_ms / isa(alt_m)[1]


def ground_dist(lon1, lat1, lon2, lat2):
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    coslat = math.cos(math.radians((lat1 + lat2) / 2))
    return math.hypot(dlon * coslat * R, dlat * R)


def bearing(lon1, lat1, lon2, lat2):
    """Initial great-circle bearing in degrees from point 1 to point 2 (0=N, 90=E)."""
    dlon = math.radians(lon2 - lon1)
    la1, la2 = math.radians(lat1), math.radians(lat2)
    y = math.sin(dlon) * math.cos(la2)
    x = math.cos(la1) * math.sin(la2) - math.sin(la1) * math.cos(la2) * math.cos(dlon)
    return (math.degrees(math.atan2(y, x)) + 360) % 360


def ang_diff(a, b):
    d = abs(a - b) % 360
    return d if d <= 180 else 360 - d


def is_player_group(group):
    return bool(group) and bool(PLAYER_GROUP_RE.search(group))


def apply_T(st, value, ref_lon, ref_lat):
    """Update sticky [lon, lat, alt, heading] state from a T=... field.
    Blank sub-fields mean 'unchanged since the last update'."""
    fields = value.split('|')
    n = len(fields)
    if n > 0 and fields[0] != '':
        st[0] = float(fields[0]) + ref_lon
    if n > 1 and fields[1] != '':
        st[1] = float(fields[1]) + ref_lat
    if n > 2 and fields[2] != '':
        st[2] = float(fields[2])
    if n >= 6 and fields[-1] != '':
        # both the 6-field (lon|lat|alt|u|v|heading) and 9-field
        # (lon|lat|alt|roll|pitch|yaw|u|v|heading) forms end in heading.
        st[3] = float(fields[-1])


def has_target_missile(path):
    """Cheap first pass: does this recording mention an Super 530D at all?"""
    with open_acmi(path) as f:
        for line in f:
            if MISSILE_RE.search(line) and 'Name=' in line:
                return True
    return False


def nearest(oids, from_lon, from_lat, pos, exclude=()):
    best = None
    for aid in oids:
        if aid in exclude:
            continue
        p = pos[aid]
        d = ground_dist(from_lon, from_lat, p[0], p[1])
        if best is None or d < best[0]:
            best = (d, aid)
    return best  # (dist_m, oid) or None


def finite_diff_speed(buf):
    """3-D ground speed from the last two samples in a (t,lon,lat,alt) deque."""
    if buf is None or len(buf) < 2:
        return None
    t0, lo0, la0, al0 = buf[-2]
    t1, lo1, la1, al1 = buf[-1]
    dt = t1 - t0
    if dt < 1e-3:
        return None
    dlat = math.radians(la1 - la0)
    dlon = math.radians(lo1 - lo0)
    coslat = math.cos(math.radians((la1 + la0) / 2))
    dx, dy, dz = dlon * coslat * R, dlat * R, al1 - al0
    return math.hypot(math.hypot(dx, dy), dz) / dt


def snapshot(aid, pos, recent, names, pilots, groups, colors, coalitions):
    if not aid:
        return None
    p = pos[aid]
    return {
        'oid': aid,
        'name': names.get(aid, '?'),
        'pilot': pilots.get(aid, '?'),
        'group': groups.get(aid, ''),
        'color': colors.get(aid, ''),
        'coalition': coalitions.get(aid, ''),
        'lon': p[0], 'lat': p[1], 'alt': p[2], 'heading': p[3],
        'speed_ms': finite_diff_speed(recent.get(aid)),
    }


def dist3(lon1, lat1, alt1, lon2, lat2, alt2):
    return math.hypot(ground_dist(lon1, lat1, lon2, lat2), alt2 - alt1)


def fill_target(rec, shooter_info, target_info, method):
    """Write the target_* fields from the target's state at launch."""
    rec['target_method'] = method
    if not target_info:
        for k in ('target_oid', 'target_name', 'target_pilot', 'target_group', 'range_at_launch_nmi',
                  'target_alt_ft', 'target_speed_kt', 'target_aspect_deg'):
            rec[k] = ''
        rec['target_is_player'] = False
        return
    slon, slat = (shooter_info['lon'], shooter_info['lat']) if shooter_info else (None, None)
    aspect = ''
    if shooter_info and target_info['heading'] is not None:
        b_t2s = bearing(target_info['lon'], target_info['lat'], slon, slat)
        # 0 deg = shooter dead astern of target (stern/tail shot), 180 deg = head-on
        aspect = round(180 - ang_diff(target_info['heading'], b_t2s))
    rng = ground_dist(slon, slat, target_info['lon'], target_info['lat']) if shooter_info else None
    rec['target_oid'] = target_info['oid']
    rec['target_name'] = target_info['name']
    rec['target_pilot'] = target_info['pilot']
    rec['target_group'] = target_info['group']
    rec['target_is_player'] = is_player_group(target_info['group'])
    rec['range_at_launch_nmi'] = round(rng / NM, 1) if rng is not None else ''
    rec['target_alt_ft'] = round(target_info['alt'] * M_TO_FT)
    rec['target_speed_kt'] = round(target_info['speed_ms'] * MS_TO_KT) if target_info['speed_ms'] else ''
    rec['target_aspect_deg'] = aspect


EVASION_FIELDS = ['evasion_class', 'evade_window_s', 'reaction_time_s', 'total_turn_deg', 'max_turn_rate_dps',
                  'alt_change_ft', 'min_alt_ft', 'speed_change_kt', 'beam_frac', 'cold_frac',
                  'hot_frac', 'chaff_count']
EVADE_MIN_WINDOW_S = 10.0


def evasion_features(track, launch_t, end_t, ca_t, chaff_times):
    """Summarise what the target did while the missile was a threat.
    track: [(t, lon, lat, alt, missile_lon, missile_lat, missile_alt)] sampled ~1 Hz.
    The window ends at the missile's closest approach to the target (for a miss, roughly when it was
    defeated; for a hit, the end), at least EVADE_MIN_WINDOW_S after launch, and never inside the
    last EVADE_EXCLUDE_END_S of the flight."""
    out = {k: '' for k in EVASION_FIELDS}
    wend = end_t - EVADE_EXCLUDE_END_S
    if ca_t is not None:
        wend = min(wend, max(ca_t, launch_t + EVADE_MIN_WINDOW_S))
    out['evade_window_s'] = round(max(0.0, wend - launch_t), 1)
    out['chaff_count'] = sum(1 for ct in chaff_times if launch_t <= ct <= wend)
    samples = [s for s in (track or []) if s[0] <= wend]
    pts = []  # (t, course, speed_ms, alt, angle off the missile line)
    for a, b in zip(samples, samples[1:]):
        dt = b[0] - a[0]
        moved = ground_dist(a[1], a[2], b[1], b[2])
        if dt < 0.5 or moved < 30:  # stale or jittery position update
            continue
        course = bearing(a[1], a[2], b[1], b[2])
        to_missile = bearing(b[1], b[2], b[4], b[5])
        # 0 = flying straight at the missile (hot), 90 = beaming, 180 = flying away (cold)
        off = ang_diff(course, to_missile)
        pts.append((b[0], course, math.hypot(moved, b[3] - a[3]) / dt, b[3], off))
    if len(pts) < 2:
        out['evasion_class'] = 'unknown'
        return out

    turns = [(ang_diff(p1[1], p0[1]), p1[0] - p0[0]) for p0, p1 in zip(pts, pts[1:])]
    total_turn = sum(d for d, _ in turns)
    max_rate = max((d / dt for d, dt in turns if dt > 0), default=0.0)
    alts = [s[3] for s in samples]
    alt_change_ft = (alts[-1] - alts[0]) * M_TO_FT
    alt_drop_ft = (alts[0] - min(alts)) * M_TO_FT
    sp = [p[2] for p in pts]
    speed_change = (sum(sp[-2:]) / len(sp[-2:]) - sum(sp[:2]) / len(sp[:2])) * MS_TO_KT
    offs = [p[4] for p in pts]
    beam = sum(70 <= o <= 110 for o in offs) / len(offs)
    cold = sum(o >= 120 for o in offs) / len(offs)
    hot = sum(o <= 45 for o in offs) / len(offs)

    react = ''
    c0, a0 = pts[0][1], alts[0]
    for p in pts:
        if ang_diff(p[1], c0) > REACT_TURN_DEG or (a0 - p[3]) * M_TO_FT > REACT_DIVE_FT:
            react = round(p[0] - launch_t, 1)
            break

    chaff = out['chaff_count']
    if total_turn < NO_REACT_TURN_DEG and alt_drop_ft < NO_REACT_DIVE_FT:
        if cold >= 0.6:
            cls = 'running (already cold)'
        elif beam >= 0.6:
            cls = 'beam/notch'
        else:
            cls = 'chaff only' if chaff else 'no reaction'
    elif beam >= BEAM_FRAC:
        cls = 'beam/notch'
    elif cold >= COLD_FRAC:
        cls = 'drag (cold)'
    elif alt_drop_ft >= DIVE_FT:
        cls = 'dive'
    elif hot >= HOT_FRAC:
        cls = 'turned hot'
    else:
        cls = 'other maneuver'

    out.update({
        'evasion_class': cls, 'reaction_time_s': react,
        'total_turn_deg': round(total_turn), 'max_turn_rate_dps': round(max_rate, 1),
        'alt_change_ft': round(alt_change_ft), 'min_alt_ft': round(min(alts) * M_TO_FT),
        'speed_change_kt': round(speed_change), 'beam_frac': round(beam, 2),
        'cold_frac': round(cold, 2), 'hot_frac': round(hot, 2),
    })
    return out


def end_state(aid, pos, recent, missile_last):
    """Target altitude, speed and angle off the missile line at the moment the missile ended."""
    p, buf = pos.get(aid), recent.get(aid)
    if not p or p[0] is None or p[2] is None:
        return None
    speed = finite_diff_speed(buf)
    off = None
    if buf and len(buf) >= 2 and missile_last:
        a, b = buf[-2], buf[-1]
        if ground_dist(a[1], a[2], b[1], b[2]) > 1:
            course = bearing(a[1], a[2], b[1], b[2])
            off = ang_diff(course, bearing(b[1], b[2], missile_last[1], missile_last[2]))
    return {'alt': p[2], 'speed': speed, 'off': off}


def new_launch(fname, mid, t, lon, lat, alt, mname, mcolor, mcoalition,
               pos, types, names, groups, pilots, colors, coalitions, recent):
    """Returns (csv record, tracking state). The target is decided later from the missile's flight."""
    air_oids = [aid for aid, ty in types.items()
                if aid != mid and ty and ty.startswith('Air+')
                and pos.get(aid) and pos[aid][0] is not None]
    same_side = [aid for aid in air_oids if colors.get(aid) == mcolor]
    other_side = [aid for aid in air_oids if colors.get(aid) and colors.get(aid) != mcolor]

    shooter = nearest(same_side or air_oids, lon, lat, pos)
    shooter_oid, shooter_dist = (shooter[1], shooter[0]) if shooter else (None, None)
    shooter_info = snapshot(shooter_oid, pos, recent, names, pilots, groups, colors, coalitions)

    cands = {aid: snapshot(aid, pos, recent, names, pilots, groups, colors, coalitions)
             for aid in other_side if aid != shooter_oid}
    slon, slat = (shooter_info['lon'], shooter_info['lat']) if shooter_info else (lon, lat)
    near = nearest(list(cands), slon, slat, pos)

    launch_mach = isa_mach(shooter_info['speed_ms'], alt) if shooter_info else None

    rec = {
        'file': fname,
        'missile_oid': mid,
        'missile_name': mname,
        'launch_t': t,
        'shot_color': mcolor or '',
        'shot_coalition': mcoalition or '',

        'shooter_name': shooter_info['name'] if shooter_info else '',
        'shooter_pilot': shooter_info['pilot'] if shooter_info else '',
        'shooter_group': shooter_info['group'] if shooter_info else '',
        'shooter_is_player': is_player_group(shooter_info['group']) if shooter_info else False,
        'shooter_dist_m': round(shooter_dist) if shooter_dist is not None else '',
        'shooter_confident': bool(shooter_dist is not None and shooter_dist <= SHOOTER_MAX_DIST_M),
        'launch_alt_ft': round(alt * M_TO_FT),
        'launch_speed_kt': round(shooter_info['speed_ms'] * MS_TO_KT) if shooter_info and shooter_info['speed_ms'] else '',
        'launch_mach': round(launch_mach, 2) if launch_mach else '',

        'nearest_enemy_at_launch': cands[near[1]]['name'] if near else '',
        'closest_approach_m': '',

        'outcome': '',
        'outcome_note': '',
        'flight_time_s': '',
        'peak_mach': '',
        'peak_alt_ft': '',
        'time_to_peak_s': '',
        'last_mach': '',
        'last_alt_ft': '',
    }
    fill_target(rec, shooter_info, None, '')
    state = {'shooter': shooter_info, 'cands': cands, 'min_d': {aid: math.inf for aid in cands},
             'min_t': {}, 'track': {aid: [] for aid in cands}, 'launch_t': t}
    return rec, state


def finish_trajectory(rec, traj):
    if not traj:
        return
    peak_t, peak_h, peak_v = max(traj, key=lambda r: r[2])
    last_t, last_h, last_v = traj[-1]
    rec['peak_mach'] = round(isa_mach(peak_v, peak_h), 2)
    rec['peak_alt_ft'] = round(peak_h * M_TO_FT)
    rec['time_to_peak_s'] = round(peak_t - rec['launch_t'], 1)
    rec['last_mach'] = round(isa_mach(last_v, last_h), 2)
    rec['last_alt_ft'] = round(last_h * M_TO_FT)


def analyze_file(path, hit_window=HIT_WINDOW_S, hit_dist=HIT_MAX_DIST_M, verbose=False):
    fname = os.path.basename(path)
    ref_lon = ref_lat = 0.0
    t = 0.0

    pos = {}             # oid -> [lon, lat, alt, heading] sticky state (lon/lat already ref-shifted)
    names, types, groups, pilots, colors, coalitions = {}, {}, {}, {}, {}, {}
    removed = {}          # oid -> time removed
    recent = {}           # oid -> deque(maxlen=3) of (t,lon,lat,alt), for finite-diff speed

    missile_traj = {}         # missile oid -> [(t, alt_m, speed_ms), ...]
    missile_last_sample = {}  # missile oid -> (t, lon, lat, alt)
    launch_by_oid = {}
    state_by_oid = {}
    launches = []
    pending = []           # missiles that ended; waiting out the window for a nearby enemy to die

    removed_pos = {}                 # oid -> (lon, lat, alt) where it disappeared
    air_alive = set()
    chaff_seen = set()
    chaff_times = defaultdict(list)  # aircraft oid -> times it released chaff
    msl_rm_t, msl_rm = [], []        # every missile's end: time, (oid, name, lon, lat, alt)
    shell_rm_t, shell_rm = [], []    # every gun shell's end: time, (lon, lat, alt)

    def near_count(times, items, t0, t1, lon, lat, alt, max_d, exclude=None):
        hits = []
        for i in range(bisect.bisect_left(times, t0), bisect.bisect_right(times, t1)):
            it = items[i]
            if exclude is not None and it[0] == exclude:
                continue
            xyz = it[-3:]
            if dist3(lon, lat, alt, *xyz) <= max_d:
                hits.append(it)
        return hits

    def finalize(rec, st, aid, end_t, end_st, missile_oid):
        rec.update(evasion_features(st['track'].get(aid), st['launch_t'], end_t, st['min_t'].get(aid),
                                    chaff_times.get(aid, [])))
        es = end_st.get(aid) if end_st else None
        rec['target_end_alt_ft'] = round(es['alt'] * M_TO_FT) if es else ''
        rec['target_end_speed_kt'] = round(es['speed'] * MS_TO_KT) if es and es['speed'] else ''
        rec['target_end_aspect_deg'] = round(es['off']) if es and es['off'] is not None else ''
        rec['other_missiles_near_kill'] = ''
        rec['shells_near_kill'] = ''
        if rec['outcome'] == 'HIT' and aid in removed_pos and aid in removed:
            kt = removed[aid]
            lon, lat, alt = removed_pos[aid]
            others = near_count(msl_rm_t, msl_rm, kt - SHARED_MISSILE_DT, kt + SHARED_MISSILE_DT,
                                lon, lat, alt, SHARED_MISSILE_M, exclude=missile_oid)
            shells = near_count(shell_rm_t, shell_rm, kt - SHELL_DT, kt + 0.5, lon, lat, alt, SHELL_M)
            rec['other_missiles_near_kill'] = '; '.join(o[1] for o in others)
            rec['shells_near_kill'] = len(shells)

    def closest_target(st):
        if not st['min_d']:
            return None, None
        aid = min(st['min_d'], key=st['min_d'].get)
        d = st['min_d'][aid]
        return aid, (d if d != math.inf else None)

    def resolve_pending(now_t, force=False):
        # Decide the target from what happened, not from who was nearest at launch:
        # an enemy destroyed near the missile's end point right after it ended is a kill;
        # otherwise the target is the enemy the missile came closest to during its flight.
        still_pending = []
        for p in pending:
            if not force and now_t - p['end_t'] <= hit_window:
                still_pending.append(p)
                continue
            rec, st, end_t, end_d = p['rec'], p['state'], p['end_t'], p['end_d']
            killed = [(end_d[aid], aid) for aid in end_d
                      if aid in removed and end_t - 0.5 <= removed[aid] <= end_t + hit_window
                      and end_d[aid] <= hit_dist]
            ca_aid, ca_d = closest_target(st)
            if killed:
                d, aid = min(killed)
                fill_target(rec, st['shooter'], st['cands'][aid], 'kill_near_missile_end')
                rec['outcome'] = 'HIT'
                rec['outcome_note'] = f'enemy destroyed {removed[aid] - end_t:.1f}s after missile ended, {d:.0f} m away'
                ca_d = min(st['min_d'][aid], d)
            else:
                aid = ca_aid
                fill_target(rec, st['shooter'], st['cands'].get(ca_aid), 'closest_approach')
                ed = end_d.get(ca_aid)
                rec['outcome'] = 'MISS (close approach, target survived)' if ed is not None and ed <= hit_dist else 'MISS'
                rec['outcome_note'] = (f'missile ended {ed:.0f} m from target' if ed is not None
                                        else 'no enemy aircraft tracked')
            rec['closest_approach_m'] = round(ca_d) if ca_d is not None else ''
            finalize(rec, st, aid, end_t, p['end_state'], p['missile_oid'])
        pending[:] = still_pending

    with open_acmi(path) as f:
        for line in f:
            line = line.rstrip('\r\n')
            if not line:
                continue
            c0 = line[0]

            if c0 == '#':
                try:
                    t = float(line[1:])
                except ValueError:
                    pass
                if pending:
                    resolve_pending(t)
                continue

            if c0 == '-':
                oid = line[1:].strip()
                removed[oid] = t
                air_alive.discard(oid)
                chaff_seen.discard(oid)
                p = pos.get(oid)
                if p and p[0] is not None and p[2] is not None:
                    removed_pos[oid] = (p[0], p[1], p[2])
                    ty = types.get(oid, '')
                    if ty.startswith('Weapon+Missile'):
                        msl_rm_t.append(t)
                        msl_rm.append((oid, names.get(oid, '?'), p[0], p[1], p[2]))
                    elif ty.startswith('Projectile'):
                        shell_rm_t.append(t)
                        shell_rm.append((p[0], p[1], p[2]))
                if oid in missile_traj and oid in launch_by_oid and not launch_by_oid[oid]['outcome']:
                    rec = launch_by_oid[oid]
                    finish_trajectory(rec, missile_traj[oid])
                    rec['flight_time_s'] = round(t - rec['launch_t'], 1)
                    last = missile_last_sample.get(oid)
                    st = state_by_oid[oid]
                    end_d, end_st = {}, {}
                    if last:
                        for aid in st['cands']:
                            p = pos.get(aid)
                            if p and p[0] is not None and p[2] is not None:
                                end_d[aid] = dist3(last[1], last[2], last[3], p[0], p[1], p[2])
                                end_st[aid] = end_state(aid, pos, recent, last)
                    pending.append({'rec': rec, 'state': st, 'end_t': t, 'end_d': end_d,
                                    'end_state': end_st, 'missile_oid': oid})
                continue

            if c0 == '/' or line.startswith('FileType') or line.startswith('FileVersion'):
                continue

            comma = line.find(',')
            if comma == -1:
                continue
            oid = line[:comma]
            rest = line[comma + 1:]

            if oid == '0':
                m = re.search(r'ReferenceLongitude=([-\d.]+)', rest)
                if m:
                    ref_lon = float(m.group(1))
                m = re.search(r'ReferenceLatitude=([-\d.]+)', rest)
                if m:
                    ref_lat = float(m.group(1))
                continue

            st = pos.get(oid)
            if st is None:
                st = [None, None, None, None]
                pos[oid] = st
            if oid in removed:
                # DCS reuses object ids: a line after a removal means a new, live object
                del removed[oid]

            if ('Name=' in rest) or ('Pilot=' in rest) or ('Group=' in rest) or ('Type=' in rest) or ('Color=' in rest):
                for p in split_props(rest):
                    if '=' not in p:
                        continue
                    k, v = p.split('=', 1)
                    if k == 'Name':
                        names[oid] = unescape(v)
                    elif k == 'Type':
                        types[oid] = unescape(v)
                    elif k == 'Pilot':
                        pilots[oid] = unescape(v)
                    elif k == 'Group':
                        groups[oid] = unescape(v)
                    elif k == 'Color':
                        colors[oid] = v
                    elif k == 'Coalition':
                        coalitions[oid] = unescape(v)
                    elif k == 'T':
                        apply_T(st, v, ref_lon, ref_lat)
                if types.get(oid, '').startswith('Air+'):
                    air_alive.add(oid)
            else:
                ti = rest.find('T=')
                if ti == -1:
                    continue
                end = rest.find(',', ti)
                v = rest[ti + 2:] if end == -1 else rest[ti + 2:end]
                apply_T(st, v, ref_lon, ref_lat)

            if st[0] is None or st[1] is None or st[2] is None:
                continue
            lon, lat, alt = st[0], st[1], st[2]

            buf = recent.get(oid)
            if buf is None:
                buf = deque(maxlen=3)
                recent[oid] = buf
            if not buf or buf[-1][0] != t:
                buf.append((t, lon, lat, alt))

            if oid not in chaff_seen and types.get(oid) == 'Misc+Decoy+Chaff':
                chaff_seen.add(oid)
                best = None
                for aid in air_alive:
                    ap = pos.get(aid)
                    if ap and ap[0] is not None and ap[2] is not None:
                        d = dist3(lon, lat, alt, ap[0], ap[1], ap[2])
                        if d <= CHAFF_ATTRIB_M and (best is None or d < best[0]):
                            best = (d, aid)
                if best:
                    chaff_times[best[1]].append(t)
                continue

            is_missile_candidate = oid in missile_traj or (
                MISSILE_RE.search(names.get(oid, '')) and 'Missile' in types.get(oid, ''))
            if is_missile_candidate:
                if oid not in missile_traj:
                    missile_traj[oid] = []
                    rec, st = new_launch(fname, oid, t, lon, lat, alt, names.get(oid, '?'),
                                         colors.get(oid), coalitions.get(oid),
                                         pos, types, names, groups, pilots, colors, coalitions, recent)
                    launches.append(rec)
                    launch_by_oid[oid] = rec
                    state_by_oid[oid] = st
                    if verbose:
                        print(f'  launch: {fname} t={t:.1f}s {rec["missile_name"]} '
                              f'shooter={rec["shooter_pilot"]!r}')
                mst = state_by_oid[oid]
                md, mt, tracks = mst['min_d'], mst['min_t'], mst['track']
                for aid in md:
                    if aid in removed:
                        continue
                    p = pos.get(aid)
                    if p and p[0] is not None and p[2] is not None:
                        d = dist3(lon, lat, alt, p[0], p[1], p[2])
                        if d < md[aid]:
                            md[aid] = d
                            mt[aid] = t
                        trk = tracks[aid]
                        if not trk or t - trk[-1][0] >= EVADE_TRACK_DT:
                            trk.append((t, p[0], p[1], p[2], lon, lat, alt))
                last = missile_last_sample.get(oid)
                if last is not None:
                    lt, llon, llat, lalt = last
                    dt = t - lt
                    if dt > 1e-6:
                        dlat = math.radians(lat - llat)
                        dlon = math.radians(lon - llon)
                        coslat = math.cos(math.radians((lat + llat) / 2))
                        dx, dy, dz = dlon * coslat * R, dlat * R, alt - lalt
                        speed = math.hypot(math.hypot(dx, dy), dz) / dt
                        missile_traj[oid].append((t, alt, speed))
                missile_last_sample[oid] = (t, lon, lat, alt)

    resolve_pending(t, force=True)
    for oid, traj in missile_traj.items():
        rec = launch_by_oid[oid]
        if not rec['outcome']:
            finish_trajectory(rec, traj)
            rec['flight_time_s'] = round(t - rec['launch_t'], 1)
            st = state_by_oid[oid]
            ca_aid, ca_d = closest_target(st)
            fill_target(rec, st['shooter'], st['cands'].get(ca_aid), 'closest_approach')
            rec['closest_approach_m'] = round(ca_d) if ca_d is not None else ''
            rec['outcome'] = 'UNRESOLVED (recording ended in flight)'
            finalize(rec, st, ca_aid, t, None, oid)

    return launches


FIELDNAMES = [
    'file', 'missile_oid', 'missile_name', 'launch_t',
    'shot_color', 'shot_coalition',
    'shooter_name', 'shooter_pilot', 'shooter_group', 'shooter_is_player',
    'shooter_dist_m', 'shooter_confident',
    'launch_alt_ft', 'launch_speed_kt', 'launch_mach',
    'target_oid', 'target_name', 'target_pilot', 'target_group', 'target_is_player',
    'range_at_launch_nmi', 'target_alt_ft', 'target_speed_kt', 'target_aspect_deg',
    'target_method', 'nearest_enemy_at_launch', 'closest_approach_m',
    'outcome', 'outcome_note', 'flight_time_s',
    'peak_mach', 'peak_alt_ft', 'time_to_peak_s', 'last_mach', 'last_alt_ft',
    *EVASION_FIELDS,
    'target_end_alt_ft', 'target_end_speed_kt', 'target_end_aspect_deg',
    'other_missiles_near_kill', 'shells_near_kill',
]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folder', help='directory of .acmi / .zip.acmi recordings')
    ap.add_argument('-o', '--out', default='output/launches.csv', help='output CSV path')
    ap.add_argument('--limit', type=int, default=None, help='only process the first N files (for testing)')
    ap.add_argument('--hit-window', type=float, default=HIT_WINDOW_S)
    ap.add_argument('--hit-dist', type=float, default=HIT_MAX_DIST_M)
    ap.add_argument('-v', '--verbose', action='store_true')
    args = ap.parse_args()

    files = sorted(f for f in os.listdir(args.folder) if f.lower().endswith('.acmi'))
    if args.limit:
        files = files[:args.limit]
    print(f'{len(files)} recordings to scan in {args.folder}')

    t0 = time.time()
    all_launches = []
    scanned = skipped = 0
    for i, fn in enumerate(files, 1):
        path = os.path.join(args.folder, fn)
        try:
            if not has_target_missile(path):
                skipped += 1
                continue
        except Exception as e:
            print(f'[{i}/{len(files)}] {fn}: pass-1 scan failed ({e}), skipping')
            continue
        scanned += 1
        print(f'[{i}/{len(files)}] {fn}: Super 530D present, analyzing... ({time.time()-t0:.0f}s elapsed)')
        try:
            launches = analyze_file(path, args.hit_window, args.hit_dist, args.verbose)
        except Exception as e:
            print(f'  FAILED: {e}')
            continue
        print(f'  -> {len(launches)} launch(es)')
        all_launches.extend(launches)

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        w.writeheader()
        w.writerows(all_launches)

    print(f'\n{scanned} files had Super 530D activity, {skipped} skipped (no Super 530D mentioned)')
    print(f'{len(all_launches)} total launches written to {os.path.abspath(args.out)}')
    print(f'done in {time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
