"""Sequential ablation runner for NACLIP levers (MPS-friendly, one eval at a time).

Usage:
    python run_ablation.py --stage triage   # all levers, ADE20K[250] + VOC20[250]
    python run_ablation.py --stage confirm  # winners on larger subsets (edit WINNERS)

Appends one row per finished run to ablation_results.json and regenerates
ablation_results.md. Safe to re-run: finished (stage, name, benchmark) triples are skipped.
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
RESULTS_JSON = ROOT / 'ablation_results.json'
RESULTS_MD = ROOT / 'ablation_results.md'

# name -> --model-set overrides ('' = baseline defaults)
LEVERS = {
    'base': '',
    'L1_anomaly': 'anomaly_repair=1',
    'L2_multilayer': 'ml_layers=4-9,ml_alpha=0.5',
    'L3a_meanlogit': 'template_fusion=mean_logit',
    'L3b_maxlogit': 'template_fusion=max_logit',
    'L4_prop': 'prop_beta=0.8,prop_iters=10,prop_knn=16',
    'L5_selfscope': 'scope_layers=4-9,scope_tau=2.0',
    # round2: combos/tunings of triage winners (L4 clear keep, L2 keep-and-tune)
    'C_L2L4': 'ml_layers=4-9,ml_alpha=0.5,prop_beta=0.8,prop_iters=10,prop_knn=16',
    'L4_strong': 'prop_beta=0.9,prop_iters=20,prop_knn=24',
    'L2_soft_L4': 'ml_layers=3-8,ml_alpha=0.3,prop_beta=0.8,prop_iters=10,prop_knn=16',
    # round3: cross-window global propagation (the ADE unlock hypothesis)
    'L4_global': 'prop_beta=0.8,prop_iters=10,prop_knn=16,prop_global=1',
    'C_global': 'ml_layers=4-9,ml_alpha=0.5,prop_beta=0.8,prop_iters=10,prop_knn=16,prop_global=1',
}

BENCHMARKS = {
    'voc20': './configs/cfg_voc20.py',
    'ade20k': './configs/cfg_ade20k.py',
    'voc21': './configs/cfg_voc21.py',
    'cityscapes': './configs/cfg_city_scapes.py',
}

STAGES = {
    # stage -> (lever names, [(benchmark, smoke_n)])
    # Order front-loads the decision-critical deltas: base ref, then L2/L5 (the 46.9 bets), then L1
    'triage': (['base', 'L2_multilayer', 'L5_selfscope', 'L1_anomaly',
                'L3a_meanlogit', 'L3b_maxlogit', 'L4_prop'], [('ade20k', 250), ('voc20', 250)]),
    'confirm': (['base', 'C_global'], [('voc20', 0), ('ade20k', 1000)]),
    'round2': (['C_L2L4', 'L4_strong', 'L2_soft_L4'], [('voc20', 250), ('ade20k', 250)]),
    'round3': (['L4_global', 'C_global'], [('ade20k', 250)]),
    # remaining full-set benchmarks for the frozen winner, fastest-first so partial
    # results stay interpretable; each benchmark finishes its base+C_global pair before
    # the next. ade20k[full]=2000 is a new key, distinct from the ade20k[1000] confirm run.
    'remaining': (['base', 'C_global'],
                  [('voc21', 0), ('ade20k', 0), ('cityscapes', 0)]),
}

MIOU_RE = re.compile(r'mIoU: ([0-9.]+)')


def load_results() -> list:
    if RESULTS_JSON.exists():
        return json.loads(RESULTS_JSON.read_text())
    return []


def run_one(name: str, overrides: str, benchmark: str, smoke: int) -> dict | None:
    cmd = [str(PYTHON), 'eval.py', '--config', BENCHMARKS[benchmark], '--pamr', 'off',
           '--work-dir', f'./work_logs/abl_{name}_{benchmark}_{smoke}']
    if smoke > 0:
        cmd += ['--smoke', str(smoke)]
    if overrides:
        cmd += ['--model-set', overrides]
    logger.info('RUN %s/%s[%s] %s', name, benchmark, smoke or 'full', overrides or '(defaults)')
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT,
                          env={**os.environ, 'PYTORCH_ENABLE_MPS_FALLBACK': '1'})
    matches = MIOU_RE.findall(proc.stdout + proc.stderr)
    if not matches:
        logger.error('FAILED %s/%s — tail:\n%s', name, benchmark, (proc.stdout + proc.stderr)[-1500:])
        return None
    miou = float(matches[-1])
    logger.info('DONE %s/%s[%s] mIoU=%.2f', name, benchmark, smoke or 'full', miou)
    return {'name': name, 'benchmark': benchmark, 'smoke': smoke, 'overrides': overrides, 'miou': miou}


def render_md(results: list) -> None:
    lines = ['# NACLIP Lever Ablations (ViT-B/16, no PAMR)', '']
    keys = sorted({(r['benchmark'], r['smoke']) for r in results})
    base = {(r['benchmark'], r['smoke']): r['miou'] for r in results if r['name'] == 'base'}
    lines.append('| config | ' + ' | '.join(f'{b}[{s or "full"}]' for b, s in keys) + ' |')
    lines.append('|---' * (len(keys) + 1) + '|')
    for name in dict.fromkeys(r['name'] for r in results):
        row = [name]
        for key in keys:
            r = next((x for x in results if x['name'] == name and (x['benchmark'], x['smoke']) == key), None)
            if r is None:
                row.append('-')
            else:
                delta = f' ({r["miou"] - base[key]:+.2f})' if name != 'base' and key in base else ''
                row.append(f'{r["miou"]:.2f}{delta}')
        lines.append('| ' + ' | '.join(row) + ' |')
    RESULTS_MD.write_text('\n'.join(lines) + '\n')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', default='triage', choices=list(STAGES))
    args = parser.parse_args()

    names, benches = STAGES[args.stage]
    results = load_results()
    done = {(r['name'], r['benchmark'], r['smoke']) for r in results}
    for benchmark, smoke in benches:
        for name in names:
            if (name, benchmark, smoke) in done:
                logger.info('SKIP %s/%s[%s] (already done)', name, benchmark, smoke or 'full')
                continue
            row = run_one(name, LEVERS[name], benchmark, smoke)
            if row is not None:
                results.append(row)
                RESULTS_JSON.write_text(json.dumps(results, indent=2))
                render_md(results)
    logger.info('Stage %s complete. Results in %s', args.stage, RESULTS_MD)


if __name__ == '__main__':
    main()
