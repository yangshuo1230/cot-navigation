"""Report current-UID processes that depend on one of the legacy project trees."""
from functools import lru_cache
import json
import os
from pathlib import Path
import socket


PATH_VARIABLES = {
    'PATH', 'LD_LIBRARY_PATH', 'PYTHONPATH', 'PYTHONHOME', 'PYTHONPYCACHEPREFIX',
    'VIRTUAL_ENV', 'CONDA_PREFIX', 'COT_ARTIFACT_ROOT', 'COT_N16_DATA', 'WANDB_DIR',
    'TORCHINDUCTOR_CACHE_DIR', 'TORCH_EXTENSIONS_DIR', 'TRITON_CACHE_DIR',
    'CUDA_CACHE_PATH', 'XDG_CACHE_HOME', 'TMPDIR',
}


def main():
    roots = tuple(str(Path.home() / name) for name in (
        'cot-navigation-unified', 'cot-n16-rloo-pilot-20261125', 'cot-navigation'))

    def matches(path):
        return any(path == root or path.startswith(root + '/') for root in roots)

    @lru_cache(maxsize=8192)
    def referenced_path(cwd, value):
        if not value or (not cwd and not os.path.isabs(value)):
            return None
        path = os.path.normpath(os.path.join(cwd or '', value))
        if matches(path):
            return path
        target = os.path.realpath(path)
        return target if matches(target) else None

    rows, denied = [], {}
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        pid = int(proc.name)
        paths = {}

        def observe(field, read):
            try:
                return read()
            except PermissionError:
                denied.setdefault(pid, []).append(field)
                return None

        try:
            if proc.stat().st_uid != os.getuid():
                continue
            cwd = observe('cwd', lambda: os.readlink(proc/'cwd'))
            exe = observe('executable', lambda: os.readlink(proc/'exe'))
            paths['cwd'] = [cwd]
            paths['executable'] = [exe]
            argv = observe('argv', lambda: (proc/'cmdline').read_bytes())
            paths['argv'] = []
            for arg in (argv or b'').decode(errors='replace').split('\0'):
                value = arg.partition('=')[2] if arg.startswith('-') and '=' in arg else arg
                if (value.startswith(('/', './', '../')) or
                        ('/' in value and not any(c.isspace() for c in value)) or value.endswith(('.py', '.sh'))):
                    paths['argv'].append(referenced_path(cwd, value))
            env = observe('environment', lambda: (proc/'environ').read_bytes())
            for entry in (env or b'').decode(errors='replace').split('\0'):
                key, sep, value = entry.partition('=')
                if sep and key in PATH_VARIABLES:
                    field = 'pythonpath' if key == 'PYTHONPATH' else 'env.' + key
                    paths[field] = [referenced_path(cwd, p) for p in value.split(os.pathsep) if p]
            paths['fds'] = []
            for fd in observe('fds', lambda: list((proc/'fd').iterdir())) or []:
                try:
                    paths['fds'].append(observe('fd', lambda: os.readlink(fd)))
                except FileNotFoundError:
                    pass
            maps = observe('maps', lambda: (proc/'maps').read_text())
            paths['maps'] = [fields[5] for line in (maps or '').splitlines()
                             if len(fields := line.split(None, 5)) == 6]
            refs = {k: sorted({p for p in values if p and matches(p)}) for k, values in paths.items()}
            refs = {k:v for k,v in refs.items() if v}
            if refs:
                name = observe('comm', lambda: (proc/'comm').read_text().strip())
                rows.append(dict(pid=pid, name=name, paths=refs))
        except (FileNotFoundError, ProcessLookupError):
            denied.pop(pid, None)
        except PermissionError:
            denied.setdefault(pid, []).append('proc')
    print(json.dumps(dict(host=socket.gethostname(), uid=os.getuid(), processes=rows,
                          permission_denied=sorted(denied),
                          unreadable_fields={pid: sorted(set(fields)) for pid, fields in denied.items()}), indent=2))


if __name__ == '__main__':
    main()
