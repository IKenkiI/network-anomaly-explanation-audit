"""Prepare private offline tables from two released flow datasets."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

SEED = 15042
ID_FIELDS = ['source_address', 'destination_address', 'source_port', 'destination_port']
COMMON = ['duration', 'packet_count', 'protocol']
SOURCE = {
    'Src IP': 'source_address', 'Dst IP': 'destination_address',
    'Src Port': 'source_port', 'Dst Port': 'destination_port',
    'Protocol': 'protocol', 'Timestamp': 'timestamp', 'Flow Duration': 'duration',
    'Total Fwd Packet': 'packets_fwd', 'Total Bwd packets': 'packets_bwd',
    'Total Length of Fwd Packet': 'payload_fwd', 'Total Length of Bwd Packet': 'payload_bwd',
    'Packet Length Std': 'length_variation', 'Flow IAT Mean': 'interarrival',
    'SYN Flag Count': 'flag_syn', 'ACK Flag Count': 'flag_ack',
    'Label': 'label', 'Attempted Category': 'attempted',
}
RICH = ['duration', 'packet_count', 'protocol', 'payload_fwd', 'payload_bwd',
        'length_variation', 'interarrival', 'flag_syn', 'flag_ack']
TARGET = {0: 'source_address', 1: 'source_port', 2: 'destination_address',
          3: 'destination_port', 4: 'protocol', 6: 'duration', 16: 'packets_fwd',
          17: 'packets_bwd', 28: 'timestamp', 48: 'label'}


def sha256(path):
    with path.open('rb') as data:
        return hashlib.file_digest(data, 'sha256').hexdigest()


def read_source(path):
    rows = []
    removed_attempted = 0
    with ZipFile(path) as archive:
        for day in ('tuesday', 'wednesday', 'thursday', 'friday'):
            with archive.open(f'{day}.csv') as stream:
                frame = pd.read_csv(stream, usecols=SOURCE.keys(), low_memory=False)
            frame.rename(columns=SOURCE, inplace=True)
            filter_attempts = pd.to_numeric(frame.pop('attempted'), errors='coerce') != -1
            removed_attempted += int(filter_attempts.sum())
            frame = frame.loc[~filter_attempts].copy()
            label = frame['label'].astype(str).str.strip().str.casefold()
            frame['label'] = (label != 'benign').astype('int8')
            frame['protocol'] = pd.to_numeric(frame['protocol'], errors='coerce').map(
                {6: 'tcp', 17: 'udp', 1: 'icmp', 58: 'ipv6-icmp'}).fillna('other')
            frame['duration'] = pd.to_numeric(frame['duration'], errors='coerce') / 1e6
            frame['interarrival'] = pd.to_numeric(frame['interarrival'], errors='coerce') / 1e6
            times = pd.to_datetime(frame.pop('timestamp'), dayfirst=True, format='mixed', errors='coerce')
            frame['block'] = np.where(times.notna(), times.dt.hour * 2 + times.dt.minute // 30, -1).astype(int)
            frame['capture'] = day
            rows.append(frame)
    return pd.concat(rows, ignore_index=True), removed_attempted


def read_target(paths):
    chunks = []
    for index, path in enumerate(paths, start=1):
        frame = pd.read_csv(path, header=None, usecols=sorted(TARGET), low_memory=False)
        frame.rename(columns=TARGET, inplace=True)
        frame['label'] = pd.to_numeric(frame['label'], errors='coerce')
        frame = frame.loc[frame['label'].isin([0, 1])].copy()
        frame['label'] = frame['label'].astype('int8')
        frame['protocol'] = frame['protocol'].astype(str).str.strip().str.casefold()
        frame['protocol'] = frame['protocol'].where(frame['protocol'].isin(['tcp', 'udp', 'icmp', 'ipv6-icmp']), 'other')
        times = pd.to_numeric(frame.pop('timestamp'), errors='coerce')
        frame['block'] = times.fillna(0).astype('int64') // 1800
        frame['capture'] = f'part{index}'
        chunks.append(frame)
    return pd.concat(chunks, ignore_index=True)


def prepare(frame, features):
    frame['packet_count'] = sum(pd.to_numeric(frame.pop(c), errors='coerce')
                                for c in ('packets_fwd', 'packets_bwd'))
    for col in ('source_address', 'destination_address'):
        frame[col] = frame[col].fillna('missing').astype(str).str.strip()
    for col in ('source_port', 'destination_port'):
        values = frame[col].fillna('missing').astype(str).str.strip().str.casefold()
        hexadecimal = values.str.startswith('0x')
        values.loc[hexadecimal] = values.loc[hexadecimal].map(lambda code: str(int(code, 16)))
        valid = pd.to_numeric(values, errors='coerce').where(lambda x: x.between(0, 65535))
        frame[col] = valid.fillna(-1).astype(int).astype(str)
    for col in [c for c in features if c not in ID_FIELDS + ['protocol']]:
        values = pd.to_numeric(frame[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
        frame[col] = values.where(values >= 0)
    before = len(frame)
    frame = frame.loc[frame[features].notna().all(axis=1)].copy()
    frame['key'] = pd.util.hash_pandas_object(frame[features], index=False).to_numpy()
    # Discard ambiguous duplicate vectors and retain the first occurrence of other duplicates.
    changes = frame.groupby('key', sort=False)['label'].transform('nunique')
    frame = frame.loc[changes == 1].drop_duplicates('key')
    return frame, {'eligible_before_cleaning': before, 'unique_after_cleaning': len(frame)}


def sample(frame, size, seed):
    return frame.sample(n=min(size, len(frame)), random_state=seed).reset_index(drop=True)


def make_cohorts(indir, private):
    cic_file = indir / 'CICIDS2017_improved.zip'
    unsw_files = [indir / f'UNSW-NB15_{n}.csv' for n in range(1, 5)]
    files = [cic_file, *unsw_files]
    manifest = {p.name: {'sha256': sha256(p), 'bytes': p.stat().st_size} for p in files}
    source, attempted = read_source(cic_file)
    source, cic_counts = prepare(source, RICH + ID_FIELDS)
    external, unsw_counts = prepare(read_target(unsw_files), COMMON + ID_FIELDS)
    training = sample(source.query("capture != 'friday'"), 50000, SEED)
    holdout = sample(source.query("capture == 'friday'"), 30000, SEED + 1)
    external = sample(external, 50000, SEED + 2)
    # Remove projected duplicates across source training and holdout even in the smaller comparison schema.
    projected_train = pd.util.hash_pandas_object(training[COMMON + ID_FIELDS], index=False)
    projected_holdout = pd.util.hash_pandas_object(holdout[COMMON + ID_FIELDS], index=False)
    holdout = holdout.loc[~projected_holdout.isin(set(projected_train))]
    pilot_source = sample(holdout, 40, SEED + 3)
    pilot_external = sample(external, 40, SEED + 4)
    held = holdout.loc[~holdout['key'].isin(pilot_source['key'])]
    target = external.loc[~external['key'].isin(pilot_external['key'])]
    # A separate randomly chosen source-only calibration set supports group ranking for H3.
    calibration = sample(training, 1000, SEED + 5)
    training = training.loc[~training['key'].isin(calibration['key'])]
    cohorts = {'train': training, 'calibrate': calibration, 'source_test': held, 'target_test': target,
               'pilot_source': pilot_source, 'pilot_target': pilot_external}
    private.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, rows in cohorts.items():
        rows.reset_index(drop=True).to_parquet(private / f'{name}.parquet', index=False)
    return {
        'inputs': manifest, 'cic': {**cic_counts, 'attempted_excluded': attempted},
        'unsw': unsw_counts,
        'cohorts': {name: {'n': len(frame), 'positive': int(frame['label'].sum()),
                           'time_blocks': int(frame['block'].nunique())}
                    for name, frame in cohorts.items()},
    }


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('private_work', type=Path)
    args = parser.parse_args()
    result = make_cohorts(args.input, args.private_work)
    (args.private_work / 'cohorts.json').write_text(json.dumps(result, indent=2) + '\n')
    print({name: item['n'] for name, item in result['cohorts'].items()})
