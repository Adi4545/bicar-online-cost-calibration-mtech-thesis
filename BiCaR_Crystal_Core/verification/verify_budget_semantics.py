"""Execute the pinned X5v2 stop function on two indistinguishable pre-call states."""
import argparse
import ast
import hashlib
from pathlib import Path
import runpy

import numpy as np

def verify(source, router, expected_hash):
    raw = source.read_bytes()
    git_hash = hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()
    if git_hash != expected_hash:
        raise ValueError(f'Unexpected X5v2 source blob: {git_hash}')
    module = ast.parse(raw, filename=str(source))
    stop_def, = (node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == 'run_hard_stop_router')
    env = runpy.run_path(str(router))
    exec(compile(ast.Module(body=[stop_def], type_ignores=[]), str(source), 'exec'), env)
    score = np.array([[.8]])
    prediction = np.array([[.5]])
    low, high = (env['run_hard_stop_router'](score, prediction, np.array([[charge]]), score, 1., .02)
                 for charge in (.8, 1.2))
    assert low['completion_rate'] == 1. and np.isclose(low['budget_ratio'], .8)
    assert high['completion_rate'] == 0. and high['budget_ratio'] == 0.
    print(f'Pinned X5v2 stop, Git blob {git_hash}')
    print(f'Same prompt, prediction $0.50, budget $1, quote unavailable before dispatch.')
    print('Realized bill $0.80:', low)
    print('Realized bill $1.20:', high)

if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('x5_runner', type=Path)
    cli.add_argument('repaired_router', type=Path)
    cli.add_argument('--source-hash', required=True, help='Git blob of pinned X5v2 source')
    args = cli.parse_args()
    verify(args.x5_runner, args.repaired_router, args.source_hash)
