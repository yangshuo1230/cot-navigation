"""Check a historical working repository against the captured Git state before cutover."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from cot_navigation.tools.restore_source import REPOSITORIES, git, source_record, verify_changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repository', choices=REPOSITORIES)
    parser.add_argument('checkout', type=Path)
    args = parser.parse_args()
    root = args.checkout.resolve(strict=True)
    expected = source_record(args.repository)
    refs = dict(line.split(' ', 1) for line in git(root, 'for-each-ref',
                '--format=%(refname) %(objectname)').decode().splitlines())
    head = git(root, 'symbolic-ref', 'HEAD').decode().strip()
    upstreams = dict(line.split(' ', 1) for line in git(root, 'config', '--local', '--get-regexp',
                     r'^branch\..*\.(remote|merge)$').decode().splitlines())
    if refs != expected['refs'] or head != expected['head_ref'] or upstreams != expected['branch_config']:
        raise ValueError(f'Git branches, HEAD or tracking configuration changed: {root}')
    if git(root, 'diff', '--cached', '--name-only', '-z', 'HEAD'):
        raise ValueError(f'Git index contains uncaptured changes: {root}')
    verify_changes(root, expected)
    print(json.dumps(dict(repository=args.repository, commit=refs[head], branch=head, refs=len(refs),
                          tracked_diff_sha256=expected['tracked_diff_sha256'])))


if __name__ == '__main__':
    main()
