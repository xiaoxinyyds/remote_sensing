"""Recompute the class and pixel metrics of archived JSON result matrices."""
from collections import Counter
import json
import math
from pathlib import Path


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


def main():
    formal = ROOT / 'formal_fivefold'
    reference = formal / 'oatf_v21'
    for method in ('oatf_v21', 'oatf_v2/ours', 'oatf_v2/utae_segmask', 'oatf_v2/maestro_lr1e4'):
        check_fivefold(formal / method, reference)
    counts = Counter()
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
    print(json.dumps({'verified_matrix_records': sum(counts.values()), 'by_file_type': counts}, indent=2))


if __name__ == '__main__':
    main()
