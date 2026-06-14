"""Minimum-Viable-Paper experiment runner (sequential, resumable, MPS-friendly).

Covers the four blocks from PUBLICATION_PLAN.md section 7b:
  M1 main table     base + C_global on every benchmark, no PAMR
  M2 ablation       base -> +L2 -> +L4 -> +L4G(=C_global) on VOC20 + ADE20K
  M3 injection      L5 attention-gate vs L4 propagation-gate on VOC20 + ADE20K
  M4 PAMR parity    C_global + PAMR on VOC20 + VOC21

Each experiment is one (config, benchmark, pamr) cell. Benchmarks whose data is
absent are reported SKIPPED(data) rather than crashed, so the matrix is explicit
about coverage. Finished cells are cached in mvp_results.json and skipped on rerun.

Usage:
  python run_mvp.py --smoke 2     # end-to-end dry run, 2 images per cell
  python run_mvp.py --full        # real full-set runs
"""
import argparse
import json
import logging
import os
import re
import subprocess
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent
PYTHON = ROOT / '.venv-naclip' / 'bin' / 'python'
RESULTS_JSON = ROOT / 'mvp_results.json'
RESULTS_MD = ROOT / 'mvp_results.md'
MIOU_RE = re.compile(r'mIoU: ([0-9.]+)')

CGLOBAL = 'ml_layers=4-9,ml_alpha=0.5,prop_beta=0.8,prop_iters=10,prop_knn=16,prop_global=1'
L2 = 'ml_layers=4-9,ml_alpha=0.5'
L4 = 'prop_beta=0.8,prop_iters=10,prop_knn=16'
L5 = 'scope_layers=4-9,scope_tau=2.0'

# benchmark -> (config path, data-existence probe relative to nothing i.e. absolute)
BENCHMARKS = {
    'voc20':         ('./configs/cfg_voc20.py',          'datasets/VOCdevkit/VOC2012/JPEGImages'),
    'voc21':         ('./configs/cfg_voc21.py',          'datasets/VOCdevkit/VOC2012/JPEGImages'),
    'ade20k':        ('./configs/cfg_ade20k.py',         'datasets/ADEChallengeData2016/images/validation'),
    'cityscapes':    ('./configs/cfg_city_scapes.py',    '/Volumes/code_files/datasets/cityscapes/leftImg8bit/val'),
    'coco_object':   ('./configs/cfg_coco_object.py',    'datasets/coco/annotations/val2017'),
    'coco_stuff164k':('./configs/cfg_coco_stuff164k.py', 'datasets/coco/annotations/val2017'),
    'context59':     ('./configs/cfg_context59.py',      'datasets/VOCdevkit/VOC2010/SegmentationClassContext'),
    'context60':     ('./configs/cfg_context60.py',      'datasets/VOCdevkit/VOC2010/SegmentationClassContext'),
}
HOME_DATA = Path.home() / 'Desktop/coding-projects/research_papers/segmentation'

# Experiment matrix: (exp_id, group, benchmark, overrides, pamr)
MAIN_BENCHES = ['voc20', 'voc21', 'ade20k', 'cityscapes', 'coco_object', 'coco_stuff164k',
                'context59', 'context60']
ABLATION_BENCHES = ['voc20', 'ade20k']


def build_matrix() -> list:
    rows = []
    for b in MAIN_BENCHES:                                  # M1
        rows.append((f'M1.base.{b}', 'M1_main', b, '', 'off'))
        rows.append((f'M1.cglobal.{b}', 'M1_main', b, CGLOBAL, 'off'))
    for b in ABLATION_BENCHES:                              # M2 (base/C_global reused from M1)
        rows.append((f'M2.L2.{b}', 'M2_ablation', b, L2, 'off'))
        rows.append((f'M2.L4.{b}', 'M2_ablation', b, L4, 'off'))
    for b in ABLATION_BENCHES:                              # M3 (L4 reused from M2)
        rows.append((f'M3.L5.{b}', 'M3_injection', b, L5, 'off'))
    for b in ['voc20', 'voc21']:                            # M4
        rows.append((f'M4.cglobal_pamr.{b}', 'M4_pamr', b, CGLOBAL, 'on'))
    return rows


def data_present(benchmark: str) -> bool:
    probe = BENCHMARKS[benchmark][1]
    p = Path(probe) if probe.startswith('/') else HOME_DATA / probe
    return p.exists()


def load_results() -> list:
    return json.loads(RESULTS_JSON.read_text()) if RESULTS_JSON.exists() else []


def run_cell(row: tuple, smoke: int) -> dict:
    exp_id, group, benchmark, overrides, pamr = row
    config = BENCHMARKS[benchmark][0]
    cmd = [str(PYTHON), 'eval.py', '--config', config, '--pamr', pamr,
           '--work-dir', f'./work_logs/mvp_{exp_id}']
    if smoke > 0:
        cmd += ['--smoke', str(smoke)]
    if overrides:
        cmd += ['--model-set', overrides]
    logger.info('RUN %s [%s/%s pamr=%s] %s', exp_id, benchmark, smoke or 'full', pamr,
                overrides or '(defaults)')
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT,
                          env={**os.environ, 'PYTORCH_ENABLE_MPS_FALLBACK': '1'})
    matches = MIOU_RE.findall(proc.stdout + proc.stderr)
    if not matches:
        logger.error('FAILED %s -- tail:\n%s', exp_id, (proc.stdout + proc.stderr)[-1200:])
        return {'exp_id': exp_id, 'group': group, 'benchmark': benchmark, 'overrides': overrides,
                'pamr': pamr, 'smoke': smoke, 'miou': None, 'status': 'failed'}
    miou = float(matches[-1])
    logger.info('DONE %s mIoU=%.2f', exp_id, miou)
    return {'exp_id': exp_id, 'group': group, 'benchmark': benchmark, 'overrides': overrides,
            'pamr': pamr, 'smoke': smoke, 'miou': miou, 'status': 'ok'}


def render_md(results: list) -> None:
    lines = ['# MVP Experiment Results', '',
             'One row per experiment cell. smoke>0 means a dry run, not a reportable number.', '']
    lines.append('| exp_id | group | benchmark | pamr | smoke | mIoU | status |')
    lines.append('|---|---|---|---|---|---|---|')
    for r in results:
        miou = f'{r["miou"]:.2f}' if r.get('miou') is not None else '-'
        lines.append(f'| {r["exp_id"]} | {r["group"]} | {r["benchmark"]} | {r["pamr"]} | '
                     f'{r["smoke"] or "full"} | {miou} | {r["status"]} |')
    RESULTS_MD.write_text('\n'.join(lines) + '\n')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', type=int, default=0, help='images per cell; 0 = full set')
    parser.add_argument('--full', action='store_true', help='alias for --smoke 0')
    args = parser.parse_args()
    smoke = 0 if args.full else args.smoke

    results = load_results()
    done = {(r['exp_id'], r['smoke']) for r in results if r.get('status') == 'ok'}
    matrix = build_matrix()
    logger.info('MVP matrix: %d cells, mode=%s', len(matrix), 'full' if smoke == 0 else f'smoke{smoke}')
    for row in matrix:
        exp_id, group, benchmark = row[0], row[1], row[2]
        if (exp_id, smoke) in done:
            logger.info('SKIP %s (cached)', exp_id)
            continue
        if not data_present(benchmark):
            logger.warning('SKIP %s -- data missing for %s (%s)', exp_id, benchmark,
                           BENCHMARKS[benchmark][1])
            results.append({'exp_id': exp_id, 'group': group, 'benchmark': benchmark,
                            'overrides': row[3], 'pamr': row[4], 'smoke': smoke, 'miou': None,
                            'status': 'skipped_data'})
            RESULTS_JSON.write_text(json.dumps(results, indent=2))
            render_md(results)
            continue
        row_result = run_cell(row, smoke)
        results.append(row_result)
        RESULTS_JSON.write_text(json.dumps(results, indent=2))
        render_md(results)
    n_ok = sum(1 for r in results if r.get('status') == 'ok' and r['smoke'] == smoke)
    n_skip = sum(1 for r in results if r.get('status') == 'skipped_data' and r['smoke'] == smoke)
    logger.info('MVP %s complete: %d ok, %d skipped(data). Results in %s',
                'smoke' if smoke else 'full', n_ok, n_skip, RESULTS_MD)


if __name__ == '__main__':
    main()
