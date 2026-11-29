"""Prepare a validated HIV experiment copy from the preserved source archive."""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator

FEATURE_SOURCE = Path(__file__).resolve().parents[1] / 'sources' / 'new_loss'
sys.path.insert(0, str(FEATURE_SOURCE))
from SDF_dispose import molecule_to_pyg_graph

SPLITS = {
    'train': ('train/811HIV.sdf', 32901, {22558, 22559, 27502}),
    'validation': ('validation/HIV.sdf', 4113, {1028, 2731}),
    'test': ('test/HIV.sdf', 4113, {29, 302}),
}
NAME = re.compile(rb'(?m)^(>\s*<name>[^\r\n]*\r?\n)name([0-9]+)(?=\r?$)')
LABEL = re.compile(rb'(?m)^>\s*<Active>[^\r\n]*\r?\n([01])(?=\r?$)')


def output_path(root, relative):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def records(stream):
    record = []
    for line in stream:
        record.append(line)
        if line.rstrip(b'\r\n') == b'$$$$':
            yield b''.join(record)
            record.clear()
    if any(line.strip() for line in record):
        raise ValueError('Source SDF ends in an incomplete record')


def prepare_split(archive, prefix, stage, split, relative, size, excluded, map_writer):
    old_to_new, all_labels, labels = {}, [], []
    removed = []
    expected = hashlib.sha256()
    path = output_path(stage, relative)
    with archive.open(prefix + relative) as stream, path.open('wb') as target:
        for index, record in enumerate(records(stream)):
            name = NAME.findall(record)
            label = LABEL.findall(record)
            if len(name) != 1 or int(name[0][1]) != index or len(label) != 1:
                raise ValueError(f'{split} record {index} has unexpected original ID or label')
            label = int(label[0])
            all_labels.append(label)
            if index in excluded:
                if label != 0 or next(Chem.ForwardSDMolSupplier(io.BytesIO(record)), None) is not None:
                    raise ValueError(f'{split} record {index} does not match the approved exclusion')
                removed.append(index)
                map_writer.writerow((split, index, '', label, 'RDKit default sanitization failure'))
                continue
            new_index = len(labels)
            labels.append(label)
            old_to_new[index] = new_index
            if index != new_index:
                record = NAME.sub(lambda m: m[1] + f'name{new_index}'.encode(), record)
            target.write(record)
            expected.update(record)
            map_writer.writerow((split, index, new_index, label, ''))
    if len(all_labels) != size or set(removed) != excluded:
        raise ValueError(f'{split} original SDF record count or exclusions differ from the audit')
    if sha256(path) != expected.hexdigest():
        raise ValueError(f'{split} written SDF differs from filtered source records')
    return old_to_new, all_labels, labels, expected.hexdigest()


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def scan_split(path, labels):
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp_buffer = np.empty(2048, dtype=np.float32)
    counts = Counter()
    problems = []
    no_bonds = 0
    scanned = 0
    for index, mol in enumerate(Chem.SDMolSupplier(str(path))):
        scanned += 1
        if mol is None:
            problems.append([index, 'RDKit default parse or sanitization failure'])
            continue
        try:
            if mol.GetProp('name') != f'name{index}':
                raise ValueError('SDF name does not match the row number')
            label = mol.GetProp('Active')
            if label not in ('0', '1') or int(label) != labels[index]:
                raise ValueError('invalid or changed label')
            if mol.GetNumAtoms() == 0:
                raise ValueError('molecule has no atoms')
            graph = molecule_to_pyg_graph(mol)
            if graph.x.ndim != 2 or graph.x.size(0) != mol.GetNumAtoms() or not torch.isfinite(graph.x).all():
                raise ValueError('invalid node feature tensor')
            edges = mol.GetNumBonds() * 2
            if graph.edge_index.shape != (2, edges) or graph.edge_attr.shape != (edges, 11):
                raise ValueError('invalid edge feature shape')
            if edges and (int(graph.edge_index.min()) < 0 or int(graph.edge_index.max()) >= mol.GetNumAtoms()):
                raise ValueError('edge refers to an atom outside the graph')
            DataStructs.ConvertToNumpyArray(generator.GetFingerprint(mol), fp_buffer)
            if fp_buffer.shape != (2048,) or not np.isin(fp_buffer, [0, 1]).all():
                raise ValueError('invalid ECFP4')
            no_bonds += edges == 0
            counts[label] += 1
        except Exception as exc:
            problems.append([index, str(exc)])
    result = {'records_scanned': scanned, 'class_counts': dict(counts), 'bondless_graphs': no_bonds,
              'parse_graph_fingerprint_or_label_problems': problems}
    print(path.name, result, flush=True)
    if scanned != len(labels) or problems or sum(counts.values()) != len(labels):
        raise ValueError(f'Cleaned HIV SDF failed a complete rescan: {path}: {result}')
    return result


def matrix_id(label, index):
    return f'active{label}_{index}'.encode('ascii')


def prepare_matrix(archive, prefix, stage, label, old_to_new, old_labels, new_labels):
    relative = f'matrix/811HIV_similarity_active_{label}.csv'
    old_cols = [i for i, active in enumerate(old_labels) if active == label]
    old_rows = [i for i, active in enumerate(old_labels) if active == 1]
    new_cols = [i for i, active in enumerate(new_labels) if active == label]
    new_rows = [i for i, active in enumerate(new_labels) if active == 1]
    if [old_to_new[i] for i in old_rows] != new_rows:
        raise ValueError('Positive anchors changed after filtering')
    kept_cols = [j for j, i in enumerate(old_cols) if i in old_to_new]
    if [old_to_new[old_cols[j]] for j in kept_cols] != new_cols:
        raise ValueError('Similarity column mapping disagrees with labels')
    removed_positions = [j for j, i in enumerate(old_cols) if i not in old_to_new]
    target_header = b','.join([b''] + [matrix_id(label, i) for i in new_cols]) + b'\n'
    target_hash = hashlib.sha256(target_header)
    path = output_path(stage, relative)
    read_rows = 0
    with archive.open(prefix + relative) as source, path.open('wb') as target:
        header = source.readline().rstrip(b'\r\n').split(b',')
        if header != [b''] + [matrix_id(label, i) for i in old_cols]:
            raise ValueError(f'Source matrix {relative} column IDs do not match original SDF')
        target.write(target_header)
        for j, line in enumerate(source):
            row, sep, values = line.rstrip(b'\r\n').partition(b',')
            if j >= len(old_rows) or not sep or row != matrix_id(1, old_rows[j]):
                raise ValueError(f'Source {relative} unexpected anchor at row {j}')
            read_rows += 1
            if removed_positions:
                fields = values.split(b',')
                if len(fields) != len(old_cols):
                    raise ValueError(f'{relative} invalid source width at row {j}')
                for pos in reversed(removed_positions):
                    del fields[pos]
                values = b','.join(fields)
            row_content = matrix_id(1, new_rows[j]) + b',' + values + b'\n'
            target.write(row_content)
            target_hash.update(row_content)
    if read_rows != len(old_rows):
        raise ValueError(f'{relative} unexpected source row count')
    verify_matrix(path, target_header, new_rows, len(new_cols), target_hash.hexdigest())
    result = {'rows': len(new_rows), 'columns': len(new_cols), 'original_columns': len(old_cols),
              'excluded_original_column_ids': [old_cols[j] for j in removed_positions],
              'finite_scores_checked': len(new_rows) * len(new_cols), 'sha256': target_hash.hexdigest()}
    print(relative, result, flush=True)
    return result


def verify_matrix(path, expected_header, expected_rows, width, expected_hash):
    written_hash = hashlib.sha256()
    read_rows = 0
    with path.open('rb') as matrix:
        header = matrix.readline()
        if header != expected_header:
            raise ValueError(f'{path} written column IDs are incorrect')
        written_hash.update(header)
        for j, line in enumerate(matrix):
            written_hash.update(line)
            row, sep, values = line.partition(b',')
            if j >= len(expected_rows) or not sep or row != matrix_id(1, expected_rows[j]):
                raise ValueError(f'{path} invalid anchor at row {j}')
            row_values = np.fromstring(values.rstrip(b'\r\n'), sep=',', dtype=np.float64)
            if (row_values.size != width or not np.isfinite(row_values).all()
                    or row_values.min() < -1e-6 or row_values.max() > 1 + 1e-6):
                raise ValueError(f'{path} invalid similarity scores at row {j}')
            read_rows += 1
    if written_hash.hexdigest() != expected_hash or read_rows != len(expected_rows):
        raise ValueError(f'{path} does not match its exact filtered source')


def archive_prefix(archive, requested):
    paths = set(archive.namelist())
    training = SPLITS['train'][0]
    required = [entry[0] for entry in SPLITS.values()]
    required.extend(f'matrix/811HIV_similarity_active_{label}.csv' for label in (0, 1))
    if requested is None:
        candidates = [name.removesuffix(training) for name in paths if name.endswith(training)]
    else:
        prefix = requested.strip('/')
        candidates = [prefix + '/' if prefix else '']
    matches = [prefix for prefix in candidates if all(prefix + name in paths for name in required)]
    if len(matches) != 1:
        raise ValueError('Specify a unique --archive-prefix containing the original HIV splits and two matrices')
    return matches[0]


def prepare(archive_path, stage, requested_prefix):
    mapfile = 'data_audit/hiv_record_index_mapping.csv'
    reportfile = 'data_audit/hiv_filter_report.json'
    src_stat = archive_path.stat()
    report = {'original_archive': archive_path.name, 'rdkit_version': rdBase.rdkitVersion,
              'molecular_feature_source_sha256': sha256(FEATURE_SOURCE / 'SDF_dispose.py'),
              'index_base': 0, 'splits': {}, 'training_similarity_matrices': {},
              'mapping_file': mapfile}
    with ZipFile(archive_path) as archive, output_path(stage, mapfile).open('w', newline='', encoding='utf-8') as mapping:
        prefix = archive_prefix(archive, requested_prefix)
        map_writer = csv.writer(mapping)
        map_writer.writerow(('split', 'original_index', 'experiment_index', 'active', 'excluded_reason'))
        train_data = None
        for split, (relative, size, excluded) in SPLITS.items():
            lookup, originals, labels, digest = prepare_split(archive, prefix, stage, split, relative, size, excluded, map_writer)
            if split == 'train':
                train_data = lookup, originals, labels
            scan = scan_split(stage / relative, labels)
            report['splits'][split] = {'path': relative, 'original_records': size,
                                      'excluded_original_indices': sorted(excluded), 'sha256': digest, **scan}
        for label in (0, 1):
            report['training_similarity_matrices'][str(label)] = prepare_matrix(archive, prefix, stage, label, *train_data)
    end_stat = archive_path.stat()
    if (src_stat.st_size, src_stat.st_mtime_ns) != (end_stat.st_size, end_stat.st_mtime_ns):
        raise ValueError('Original archive was modified during preparation')
    report['original_archive_size'] = src_stat.st_size
    report['original_archive_mtime_ns'] = src_stat.st_mtime_ns
    report['status'] = 'validated'
    report['effective_records'] = sum(s['records_scanned'] for s in report['splits'].values())
    report['total_excluded'] = sum(len(s['excluded_original_indices']) for s in report['splits'].values())
    output_path(stage, reportfile).write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True, help='ZIP containing the original HIV splits and matrices')
    parser.add_argument('--output', type=Path, required=True, help='New directory for the processed HIV data and audit')
    parser.add_argument('--archive-prefix', help='Common ZIP member prefix, discovered automatically by default')
    args = parser.parse_args()
    destination = args.output.resolve()
    if destination.exists():
        parser.error(f'Output directory already exists: {destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with TemporaryDirectory(dir=destination.parent, prefix='.hiv-preparation-') as pending:
        stage = Path(pending) / 'verified'
        prepare(args.archive.resolve(), stage, args.archive_prefix)
        os.rename(stage, destination)
    print(f'Validated HIV experiment files saved to {destination}', flush=True)


if __name__ == '__main__':
    main()
