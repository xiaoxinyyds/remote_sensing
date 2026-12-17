"""Recompute the class and pixel metrics of archived JSON result matrices."""
from collections import Counter
import csv
import json
import math
from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parents[1] / 'results'


def check(record, label):
    matrix = record.get('confusion_matrix')
    scores = record.get('metrics')
    if not isinstance(matrix, list) or not isinstance(scores, dict) or not {'mIoU', 'OA', 'macro_F1'} <= scores.keys():
        return False
    width = len(matrix)
    if not width or any(len(row) != width for row in matrix) or any(type(x) is not int or x < 0 for row in matrix for x in row):
        raise ValueError(f'Invalid confusion matrix in {label}')
    tp = [matrix[i][i] for i in range(width)]
    row = list(map(sum, matrix))
    col = list(map(sum, zip(*matrix)))
    support = [i for i in range(width) if row[i] + col[i] > 0]
    if not support:
        raise ValueError(f'Empty evaluation in {label}')
    expected = {
        'mIoU': 100 * sum(tp[i] / (row[i] + col[i] - tp[i]) for i in support) / len(support),
        'OA': 100 * sum(tp) / sum(row),
        'macro_F1': 100 * sum(2 * tp[i] / (row[i] + col[i]) for i in support) / len(support),
    }
    for metric, value in expected.items():
        if not math.isclose(scores[metric], value, rel_tol=0, abs_tol=1e-8):
            raise ValueError(f'{label}: {metric} is {scores[metric]} but matrix implies {value}')
    return True


def check_fivefold(directory, reference):
    """Verify the four normal-observation OATF comparison archives."""
    overall = json.loads((directory / 'overall_results.json').read_bytes())
    pooled = [[0] * 19 for _ in range(19)]
    covered = set()
    if len(overall['folds']) != 5:
        raise ValueError(f'Expected five folds in {directory}')
    for fold, summary in enumerate(overall['folds'], start=1):
        folder = directory / f'fold_{fold}'
        report = json.loads((folder / 'test_results.json').read_bytes())
        split = json.loads((folder / 'split_patch_ids.json').read_bytes())
        if split != json.loads((reference / folder.name / 'split_patch_ids.json').read_bytes()):
            raise ValueError(f'Inconsistent PASTIS-R split in {folder}')
        scenario = report['scenarios']['none']
        ids = set(split['test'])
        if not (report['formal_result'] and report['training_completion_verified']
                and not report['smoke_run'] and report['experiment'] == overall['experiment']
                and report['experiment_fold'] == summary['fold'] == fold
                and report['checkpoint_epoch'] == report['best_epoch'] == summary['best_epoch']
                and report['checkpoint_sha256'] == scenario['checkpoint_sha256'] == summary['checkpoint_sha256']):
            raise ValueError(f'Inconsistent run or selected checkpoint in {folder}')
        if (not scenario['complete_coverage'] or covered.intersection(ids)
                or not len(ids) == len(split['test']) == scenario['sample_count'] == summary['patches']
                or sorted(scenario['patch_ids']) != sorted(ids)):
            raise ValueError(f'Invalid test coverage in {folder}')
        covered.update(ids)
        matrix = scenario['confusion_matrix']
        if not check(scenario, folder) or len(matrix) != 19:
            raise ValueError(f'Expected a scored 19-class matrix in {folder}')
        if any(not math.isclose(summary[k], scenario['metrics'][k], abs_tol=1e-8, rel_tol=0)
               for k in ('mIoU', 'OA', 'macro_F1')):
            raise ValueError(f'Inconsistent fold summary in {folder}')
        for total, values in zip(pooled, matrix):
            for i, pixels in enumerate(values):
                total[i] += pixels
    if not (len(covered) == overall['patches'] == 2433 and sum(map(sum, pooled)) == 36022492
            and pooled == overall['confusion_matrix'] and check(overall, directory)):
        raise ValueError(f'Inconsistent pooled result in {directory}')


def check_ghana():
    directory = ROOT / 'ghana_baseline'
    report = json.loads((directory / 'test_results.json').read_bytes())
    split = json.loads((directory / 'data_check.json').read_bytes())
    history = json.loads((directory / 'history.json').read_bytes())
    hashes = json.loads((directory / 'checkpoint_sha256.json').read_bytes())
    result = report['test_metrics']
    matrix = result['confusion_matrix']
    metrics = {key: 100 * result[key.lower()] for key in ('mIoU', 'OA', 'macro_F1')}
    if len(matrix) != 4 or not check({'confusion_matrix': matrix, 'metrics': metrics}, directory):
        raise ValueError('Expected a scored four-class Ghana confusion matrix')
    if not (report['num_test_samples'] == split['grids'][2] == 323
            and sum(map(sum, matrix)) == result['valid_pixels'] == split['valid_pixels'][2] == 59256):
        raise ValueError('Unexpected Ghana test coverage')
    for i, row in enumerate(matrix):
        item = result['per_class'][str(i)]
        actual, predicted = sum(row), sum(r[i] for r in matrix)
        if not (actual == item['support_true'] and predicted == item['support_pred']
                and math.isclose(item['iou'], row[i] / (actual + predicted - row[i]))
                and math.isclose(item['f1'], 2 * row[i] / (actual + predicted))):
            raise ValueError(f'Inconsistent Ghana per-class metrics for class {i}')
    epochs = history['history']
    best = max(epochs, key=lambda e: e['val_miou'])
    if not (best['epoch'] == report['best_epoch'] == history['best']['epoch']
            and best['val_miou'] == report['best_val_miou'] == history['best']['miou']
            and hashes['best.pt'] == hashes[f"ckpt_epoch_{best['epoch']:04d}.pt"]
            and hashes['last.pt'] == hashes[f"ckpt_epoch_{len(epochs):04d}.pt"]):
        raise ValueError('Inconsistent Ghana checkpoint selection')


def check_fixed_splits():
    """Verify each new run against the training protocol, selection and public CSV."""
    project = ROOT.parent / 'code' / 'oatf_next'
    summary = runpy.run_path(str(project / 'summarize.py'))
    versions = runpy.run_path(str(project / 'restore_sources.py'))['EXPECTED']
    directory = ROOT / 'oatf_next'
    with (directory / 'metrics.csv').open(encoding='utf8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    by_id = {(r['dataset'], r['method']): r for r in rows}
    expected = {(ds, m) for ds in ('ghana', 'sickle') for m in summary['METHODS']}
    if set(by_id) != expected or len(rows) != len(expected):
        raise ValueError('Missing or duplicate fixed-split runs')
    for dataset, split, metric, n, samples, pixels in (
            ('ghana', 'test', 'miou', 4, 323, 59256),
            ('sickle', 'val', 'paddy_iou', 2, 227, 9860)):
        inputs = set()
        for method in summary['METHODS']:
            row = by_id[dataset, method]
            folder = directory / dataset / method / 'seed_1'
            name = 'test_results.json' if split == 'test' else 'validation_results.json'
            report = json.loads((folder / name).read_bytes())
            result = summary['single_run'](folder, dataset, method, 1, split)
            inputs.add(result['data'])
            cfg, scores = report['config'], report['metrics']
            version = 'ghana-rsff' if (dataset, method) == ('ghana', 'rsff') else dataset
            if cfg['code_sha256'] != versions[version]:
                raise ValueError(f'{folder}: incorrect training revision')
            if version == 'ghana-rsff':
                migration = json.loads((folder / 'migration.json').read_bytes())
                if (migration['parent'] != versions['ghana'] or migration['fixed'] != versions[version]
                        or migration['cursor']['step'] != 500 or cfg['precision_policy'] != 'fp32_qk_topk_softmax_v1'):
                    raise ValueError('Inconsistent Ghana RSFF migration')
            matrix = scores['confusion_matrix']
            pooled = {key: 100 * scores[key.lower()] for key in ('mIoU', 'OA', 'macro_F1')}
            if not (len(matrix) == n and scores['samples'] == samples and scores['valid_pixels'] == pixels
                    and check({'confusion_matrix': matrix, 'metrics': pooled}, folder)):
                raise ValueError(f'{folder}: unexpected coverage')
            for i, values in enumerate(matrix):
                item = scores['per_class'][str(i)]
                actual, predicted = sum(values), sum(r[i] for r in matrix)
                if not (actual == item['support_true'] and predicted == item['support_pred']
                        and math.isclose(item['iou'], values[i] / (actual + predicted - values[i]))
                        and math.isclose(item['f1'], 2 * values[i] / (actual + predicted))):
                    raise ValueError(f'{folder}: invalid class {i}')
            hashes = json.loads((folder / 'checkpoint_sha256.json').read_bytes())
            end = report['epochs']
            keep = 3 if dataset == 'ghana' or method in ('anysat', 'rsff', 'maestro') else 2
            names = {'best.pt', 'last.pt'} | {f'ckpt_epoch_{e:04d}.pt' for e in range(end-keep+1, end+1)}
            if not (set(hashes) == names and all(summary['valid_sha'](v) for v in hashes.values())
                    and hashes['best.pt'] == report['best_sha256']
                    and hashes['last.pt'] == hashes[f'ckpt_epoch_{end:04d}.pt']):
                raise ValueError(f'{folder}: checkpoint manifest mismatch')
            fields = dict(seed=1, split=split, metric=metric, epochs=end, best_epoch=report['best']['epoch'],
                          samples=samples, valid_pixels=pixels, report=(folder / name).relative_to(directory).as_posix(),
                          code_sha256=cfg['code_sha256'], best_sha256=hashes['best.pt'])
            if any(row[k] != str(v) for k, v in fields.items()) or any(
                    not math.isclose(float(row[k]), v, rel_tol=0, abs_tol=1e-12) for k, v in
                    [('score', result['percent'] / 100), ('oa', scores['oa']), ('macro_f1', scores['macro_f1'])]):
                raise ValueError(f'{folder}: metrics.csv differs from report')
        if len(inputs) != 1:
            raise ValueError(f'{dataset}: runs do not share the same inputs')
    return len(rows)


def main():
    formal = ROOT / 'formal_fivefold'
    reference = formal / 'oatf_v21'
    for method in ('oatf_v21', 'oatf_v2/ours', 'oatf_v2/utae_segmask', 'oatf_v2/maestro_lr1e4'):
        check_fivefold(formal / method, reference)
    counts = Counter()
    check_ghana()
    counts['Ghana test_metrics'] += 1
    for file in sorted(ROOT.rglob('*.json')):
        if file.name not in {'validation_results.json', 'test_results.json', 'results.json', 'overall_results.json'}:
            continue
        record = json.loads(file.read_bytes())
        if not isinstance(record, dict):
            continue
        label = file.relative_to(ROOT).as_posix()
        if check(record, label):
            counts[file.name] += 1
        for name, scenario in record.get('scenarios', {}).items():
            if isinstance(scenario, dict) and check(scenario, f'{label}/{name}'):
                counts['scenario in summary'] += 1
    if sum(counts.values()) < 131:
        raise ValueError('The published result matrices are incomplete')
    counts['Ghana and SICKLE seed-1 reports'] = check_fixed_splits()
    print(json.dumps({'verified_matrix_records': sum(counts.values()), 'by_file_type': counts}, indent=2))


if __name__ == '__main__':
    main()
