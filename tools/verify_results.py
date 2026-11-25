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


def main():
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
