"""Restore and verify selected paths from the project asset snapshot into a fresh tree."""
import argparse
from functools import cache
import io
import json
import os
from pathlib import Path, PurePosixPath
import sqlite3
import stat
import tempfile
import zipfile
from cot_navigation.tools.artifacts import sha_file as file_hash
from cot_navigation.tools.asset_archive import groups, sync_dir
from cot_navigation.tools.dfs_checkpoints import merge_into_staging
from cot_navigation.tools.restore_source import REPOSITORIES, attach_history, extra_path, restore_checkout


def safe(key):
    path = PurePosixPath(key)
    if path.is_absolute() or '..' in path.parts or not path.parts or path.parts[0] not in ('unified','rl','origin','wandb_logs'):
        raise ValueError(f'invalid archive path: {key}')
    return str(path)


def open_catalog(base, published_only):
    manifest_path=base/'manifest.json'
    manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    if manifest is None and not published_only:
        raise ValueError(f'archive is unfinished: {base}')
    info=json.loads((base/'catalog.json').read_text())
    catalog=base/'inventory.sqlite'
    if file_hash(catalog)!=info['sha256'] or (manifest and manifest['catalog_sha256']!=info['sha256']):raise ValueError('catalog SHA-256 mismatch')
    db=sqlite3.connect(f'{catalog.as_uri()}?mode=ro&immutable=1',uri=True)
    return db, manifest, info['original_roots']


def restore_catalog(stage, base, db, manifest, roots, original_roots, hardlinks, shadowed, source_cache, evidence):
    def selected(key):
        return key not in shadowed and any(key == r or key.startswith(r + '/') for r in roots)

    external = []
    links = []
    count = 0
    for index, rows in enumerate(groups(db)):
        wanted=[row for row in rows if selected(row[0]+'/'+row[1])]
        if not wanted:continue
        folder=base/'packs'/f'{index:06d}'
        if not (folder/'receipt.json').is_file():
            raise ValueError(f'required pack has not been published: {index}')
        record=manifest['packs'][index] if manifest else dict(pack=folder.name,**json.loads((folder/'receipt.json').read_text()))
        if record['pack']!=f'{index:06d}' or record['first']!=list(rows[0][:2]) or record['last']!=list(rows[-1][:2]):
            raise ValueError(f'pack range mismatch: {index}')
        pack=base/'packs'/record['pack']; bundle=pack/'files.zip'
        if file_hash(bundle)!=record['sha256']:raise ValueError(f'pack SHA-256 mismatch: {index}')
        digests=json.loads((pack/'files.json').read_text())
        with zipfile.ZipFile(bundle) as archive:
            refs = json.loads(archive.read('.cot-source-refs.json')) if record.get('source_refs') else {}
            forensic = json.loads(archive.read('.cot-evidence-refs.json')) if record.get('evidence_refs') else {}
            for repo,name,size,dev,ino,mtime in wanted:
                key=safe(repo+'/'+name);path=stage/key
                path.parent.mkdir(parents=True,exist_ok=True)
                if (dev,ino) in hardlinks:
                    first=hardlinks[dev,ino]
                    if first[1]!=digests[key]:raise ValueError(f'hardlink content mismatch: {key}')
                    os.link(first[0],path)
                else:
                    if key in forensic:
                        source = io.BytesIO(evidence().payload(forensic[key]))
                    elif key in refs:
                        namespace, source_name = refs[key]
                        if namespace not in REPOSITORIES:
                            raise ValueError(f'invalid source namespace: {namespace}')
                        checkout = source_cache / namespace
                        if not checkout.exists():
                            restore_checkout(namespace, checkout)
                        source = extra_path(checkout, source_name).open('rb')
                    else:
                        source = archive.open(key)
                    with source as src,path.open('xb') as out:
                        for chunk in iter(lambda:src.read(1<<20),b''):out.write(chunk)
                        out.flush()
                        os.fsync(out.fileno())
                    if path.stat().st_size!=size or file_hash(path)!=digests[key]:raise ValueError(f'restore SHA-256 mismatch: {key}')
                    mode,nlink=db.execute('select mode,nlink from entries where repo=? and path=?',(repo,name)).fetchone()
                    path.chmod(stat.S_IMODE(mode));os.utime(path,ns=(mtime,mtime))
                    if nlink>1:hardlinks[dev,ino]=(path,digests[key])
                count+=1
    directories=[]
    for repo,name,kind,target,mode,mtime in db.execute("select repo,path,kind,target,mode,mtime from entries where kind!='f'"):
        key=repo+'/'+name
        if not selected(key):continue
        path=stage/safe(key)
        if kind=='d':
            path.mkdir(parents=True,exist_ok=True)
            directories.append((path,mode,mtime))
        elif kind=='l':
            original=Path(os.path.normpath(original_roots[repo]/Path(name).parent/target))
            mapped=None
            for other,old in original_roots.items():
                if original.is_relative_to(old):
                    mapped=stage/other/original.relative_to(old)
                    break
            if mapped is None:external.append({'path':key,'target':str(original)})
            path.parent.mkdir(parents=True,exist_ok=True)
            path.symlink_to(os.path.relpath(mapped,path.parent) if mapped is not None else original)
            links.append(path)
            os.utime(path,ns=(mtime,mtime),follow_symlinks=False)
        else:raise ValueError(f'unhandled filesystem object: {key}')
    return count, external, links, directories


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('archive', type=Path)
    ap.add_argument('--also-archive', type=Path, action='append', default=[],
                    help='Restore matching namespaces from a second catalog into the same new tree')
    ap.add_argument('--delta', type=Path, action='append', default=[],
                    help='Apply one completed change archive per matching original inventory')
    ap.add_argument('--dfs-archive', nargs=2, metavar=('RUN_PATH', 'ARCHIVE'), action='append', default=[],
                    help='Merge published recovery checkpoints and evaluations into a selected DFS run')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--with-git', action='store_true',
                    help='Attach captured Git branches and verify working files for each fully selected repository')
    ap.add_argument('--git-admin', type=Path,
                    help='Use the private complete .git archives with --with-git to retain reflogs and local Git state')
    ap.add_argument('--published-only', action='store_true',
                    help='Allow an unfinished archive if all requested packs are available')
    ap.add_argument('--require-link-targets', action='store_true',
                    help='Verify selected links resolve inside the restored tree before publishing')
    ap.add_argument('paths', nargs='+', help='Namespace or namespace/relative/path')
    args = ap.parse_args(argv)
    dest = args.out.absolute()
    if os.path.lexists(dest):
        ap.error('destination must be new')
    selectors = {safe(key) for key in args.paths}
    git_repos = sorted(set(REPOSITORIES) & selectors) if args.with_git else []
    if args.git_admin is not None and not args.with_git:
        ap.error('--git-admin requires --with-git')
    if args.with_git and not git_repos:
        ap.error('--with-git requires at least one whole repository namespace')
    dest.parent.mkdir(parents=True, exist_ok=True)
    pending = set(selectors)
    occupied = set()
    original_roots = {}
    restored_files = 0
    external = []
    links = []
    hardlinks = {}
    directories = []
    layers = {}
    for supplied in args.delta:
        folder = supplied.resolve()
        meta = json.loads((folder/'delta.json').read_bytes())
        identity = meta['before_sha256']
        if identity in layers:
            raise ValueError(f'multiple deltas for base inventory {identity}')
        layers[identity] = (folder, meta)
    with tempfile.TemporaryDirectory(dir=dest.parent) as scratch, tempfile.TemporaryDirectory(dir=dest.parent) as source_cache:
        stage = Path(scratch)
        @cache
        def evidence():
            from cot_navigation.tools.historical_evidence import Evidence
            return Evidence(source_cache)

        for archive in [args.archive, *args.also_archive]:
            base = archive.resolve()
            db, manifest, mappings = open_catalog(base, args.published_only)
            delta_db = None
            try:
                for repo, old in mappings.items():
                    if repo in original_roots and original_roots[repo] != Path(old):
                        raise ValueError(f'inconsistent original path for {repo}')
                    original_roots[repo] = Path(old)
                repos = {row[0] for row in db.execute('select distinct repo from entries')}
                if occupied & repos:
                    raise ValueError(f'duplicate archive namespaces: {sorted(occupied & repos)}')
                occupied.update(repos)
                series = []
                changed, removed = set(), set()
                base_sha = json.loads((base/'catalog.json').read_bytes())['sha256']
                layer = layers.pop(base_sha, None)
                if layer:
                    folder, meta = layer
                    delta_db, delta_manifest, delta_roots = open_catalog(folder, False)
                    if delta_manifest['catalog_sha256'] != meta['delta_sha256'] or delta_roots != mappings:
                        raise ValueError('delta inventory identity or roots mismatch')
                    changed = {r+'/'+p for r,p in delta_db.execute('select repo,path from entries')}
                    removed = {r+'/'+p for r,p in delta_db.execute('select repo,path from removed')}
                    if changed & removed or any(key.split('/',1)[0] not in repos for key in changed | removed):
                        raise ValueError('delta entries outside base inventory namespaces')
                    series.append((folder, delta_db, delta_manifest, set()))
                series.insert(0, (base, db, manifest, changed | removed))
                roots = {key for key in selectors if key.split('/', 1)[0] in repos}
                for key in roots:
                    if key in removed or ('/' in key and key not in changed and not db.execute(
                            'select 1 from entries where repo=? and path=?', key.split('/', 1)).fetchone()):
                        raise ValueError(f'unknown selector: {key}')
                if roots:
                    for pack_root, catalog, receipts, shadowed in series:
                        count, outside, restored_links, restored_dirs = restore_catalog(
                            stage, pack_root, catalog, receipts, roots, original_roots, hardlinks, shadowed,
                            Path(source_cache), evidence)
                        restored_files += count
                        external.extend(outside)
                        links.extend(restored_links)
                        directories.extend(restored_dirs)
                    pending.difference_update(roots)
            finally:
                db.close()
                if delta_db is not None:
                    delta_db.close()
        if layers:
            raise ValueError(f'delta base inventories missing: {sorted(layers)}')
        if pending:
            raise ValueError(f'missing archive namespaces: {sorted(pending)}')
        recovered_runs = {}
        for run_path, archive in args.dfs_archive:
            key = safe(run_path)
            if key in recovered_runs or not any(key == r or key.startswith(r + '/') for r in selectors):
                raise ValueError(f'DFS recovery requires a selected, unique run directory: {key}')
            run = stage / key
            if not run.is_dir() or run.resolve() != run:
                raise ValueError(f'DFS recovery requires a real restored directory: {key}')
            recovered_runs[key] = merge_into_staging(Path(archive), run)
        histories = {repo: attach_history(repo, stage/repo, args.git_admin) for repo in git_repos}
        if args.require_link_targets:
            for link in links:
                target = link.resolve(strict=True)
                if not target.is_relative_to(stage):
                    raise ValueError(f'link leaves restored tree: {link.relative_to(stage)}')
        for path, mode, mtime in sorted(directories, key=lambda item: len(item[0].parts), reverse=True):
            path.chmod(stat.S_IMODE(mode))
            os.utime(path, ns=(mtime, mtime))
        sync_dir(stage)
        stage.rename(dest)
        sync_dir(dest.parent)
    print(json.dumps(dict(out=str(dest), regular_files=restored_files,
                          links=len(links), external_links=external, dfs_recovery=recovered_runs, git_checkouts=histories), indent=2))


if __name__=='__main__':main()
