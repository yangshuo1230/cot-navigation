"""Run a native study module in its own interpreter, preserving its CLI and cwd."""
import argparse
import subprocess
import sys

STUDIES = {'analysis': ['audit_natural_mixed','natural_mixed','report_natural_mixed','dfs_probe.length_fields', 'dfs_probe.pooled_fields', 'dfs_probe.run', 'dfs_probe.separator_run', 'error_awareness', 'error_training_controls', 'followup', 'followup_report', 'followup_verify', 'legal_history', 'probe_controls', 'report', 'report_error_awareness', 'report_scale_error_awareness', 'scale_error_awareness', 'scale_followup', 'verify_error_awareness', 'verify_scale_error_awareness'], 'rl': ['pilot', 'continue_rl', 'one_edge', 'lookup_sft', 'dfs_warm_rl', 'parent_return_ab', 'frontier_rl', 'a2c_recovery']}

def main(stage, argv):
    parser=argparse.ArgumentParser(prog=f'nav.py {stage} study' if stage=='analysis' else 'nav.py rl baseline')
    parser.add_argument('study',choices=STUDIES[stage])
    args=parser.parse_args(argv[:1])
    prefix='cot_navigation.analysis.reachability' if stage=='analysis' else 'cot_navigation.rl.reachability.baselines'
    return subprocess.run([sys.executable,'-m',prefix+'.'+args.study,*argv[1:]]).returncode
