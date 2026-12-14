"""Sequential, isolated local CUDA capacity measurements; no server access."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT / 'outputs/local_capacity'


def run_case(preset, variant, crop, data_root, worst=False):
    name = f'{preset}_{variant}_{crop}_' + ('max_sequence' if worst else 'real_batches')
    target = OUTPUT / (name+'.json')
    log = OUTPUT / (name+'.log')
    command = [sys.executable, '-B', str(PROJECT/'tools/benchmark_local_capacity.py'),
               '--preset', preset, '--variant', variant, '--crop-size', str(crop),
               '--batches', '5', '--output', str(target), '--data-root', str(data_root)]
    if worst:
        command.append('--worst-shape')
    print(json.dumps({'case': name, 'status': 'starting'}), flush=True)
    with log.open('w', encoding='utf-8') as stream:
        try:
            result = subprocess.run(command, cwd=PROJECT, stdout=stream, stderr=subprocess.STDOUT, timeout=240)
        except subprocess.TimeoutExpired:
            return {'case':name,'status':'timeout','log':str(log)}
    if not target.is_file():
        return {'case':name,'status':'missing_report','exit_code':result.returncode,'log':str(log)}
    report = json.loads(target.read_text(encoding='utf-8'))
    summary = {'case': name, 'status': report['status'], 'preset': preset, 'variant': variant,
               'crop_size':crop, 'worst_shape':worst, 'report':str(target),
               'budget_mib':report.get('memory_budget',{}).get('budget_mib'),
               'peak_allocated_mib':report.get('peak_allocated_mib'),
               'peak_reserved_mib':report.get('peak_reserved_mib'),
               'successful_updates':report.get('successful_updates',0),
               'measured_summary':report.get('measured_summary'),
               'rough_epoch_projection':report.get('rough_epoch_projection_excluding_validation_checkpoint'),
               'error_stage':report.get('stage') if report['status']!='passed' else None}
    print(json.dumps(summary), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True, help='Path to PASTIS-R')
    data_root = parser.parse_args().data_root.resolve()
    if not data_root.is_dir():
        parser.error('--data-root must name an existing PASTIS-R directory')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summaries=[]
    # Each case gets a new process so failed allocations and caches are released.
    for preset,crop in [('local',128),('full',128),('full',64)]:
        pair=[]
        for variant in ['b2','m1']:
            summary=run_case(preset,variant,crop,data_root)
            summaries.append(summary);pair.append(summary)
            if summary['status'] in ['error','missing_report','timeout']:
                raise RuntimeError('Inspect failed measurement: '+json.dumps(summary))
        if all(item['status']=='passed' for item in pair):
            for variant in ['b2','m1']:
                summaries.append(run_case(preset,variant,crop,data_root,worst=True))
    report={'status':'measurement_complete','checked_at_utc':datetime.now(timezone.utc).isoformat(),
            'scope':'Short, desktop-budgeted local CUDA capacity/throughput; not full epoch accuracy results',
            'cases':summaries}
    (OUTPUT/'suite_summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':report['status'],'cases':len(summaries),'summary':str(OUTPUT/'suite_summary.json')}),flush=True)


if __name__=='__main__':
    main()
