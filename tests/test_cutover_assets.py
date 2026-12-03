import os
from pathlib import Path
import sqlite3
import stat
import sys

import pytest


def test_archive_restores_contents_links_and_modes_and_rejects_damage(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'checks/cutover'))
    import pack_assets
    import restore_assets
    root=tmp_path/'old'; root.mkdir()
    payload=root/'payload';payload.write_bytes(b'checkpoint-data')
    payload.chmod(0o640)
    os.link(payload,root/'alias')
    (root/'link').symlink_to(payload)
    (root/'empty').mkdir()
    monkeypatch.setattr(pack_assets,'ROOTS',{'unified':root})
    catalog=tmp_path/'assets.sqlite'
    with sqlite3.connect(catalog) as db:
        db.execute('create table entries(repo,path,kind,bytes,dev,ino,nlink,mtime,mode,target,primary key(repo,path))')
        for p in root.iterdir():
            s=p.lstat()
            k='l' if p.is_symlink() else 'd' if p.is_dir() else 'f'
            db.execute('insert into entries values(?,?,?,?,?,?,?,?,?,?)',
                       ('unified',p.name,k,s.st_size,s.st_dev,s.st_ino,s.st_nlink,s.st_mtime_ns,s.st_mode,os.readlink(p) if k=='l' else None))
    archive=tmp_path/'archive'
    # The space threshold is for the real shared volume, not a fixture.
    from collections import namedtuple
    space=namedtuple('space','free')
    monkeypatch.setattr(pack_assets.shutil,'disk_usage',lambda _:space(1024**4))
    monkeypatch.setattr(sys,'argv',['pack',str(catalog),str(archive)])
    pack_assets.main()
    root.rename(tmp_path/'retired')
    dest=tmp_path/'restored'
    def restore(to):
        monkeypatch.setattr(sys,'argv',['restore',str(archive),'--out',str(to),'unified'])
        restore_assets.main()
    restore(dest)
    lib=dest/'unified'
    assert (lib/'link').resolve()==lib/'payload'
    assert (lib/'payload').read_bytes()==b'checkpoint-data'
    assert (lib/'empty').is_dir() and (lib/'alias').samefile(lib/'payload')
    assert stat.S_IMODE((lib/'payload').stat().st_mode)==0o640
    bundle=next((archive/'packs').glob('*/files.zip'))
    with bundle.open('ab') as f:f.write(b'corrupt')
    with pytest.raises(ValueError,match='SHA-256 mismatch'):restore(tmp_path/'bad')
    assert not (tmp_path/'bad').exists()


def inventory_tree(root, db_path):
    with sqlite3.connect(db_path) as db:
        db.execute('create table entries(repo,path,kind,bytes,dev,ino,nlink,mtime,mode,target,primary key(repo,path))')
        for path in root.rglob('*'):
            st = path.lstat()
            db.execute('insert into entries values(?,?,?,?,?,?,?,?,?,?)',
                       ('unified', str(path.relative_to(root)), 'd' if path.is_dir() else 'f',
                        st.st_size, st.st_dev, st.st_ino, st.st_nlink, st.st_mtime_ns, st.st_mode, None))


def test_delta_replaces_removes_and_adds_files_while_preserving_unchanged_directory(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'checks/cutover'))
    import delta_catalog
    import pack_assets
    import restore_assets
    from types import SimpleNamespace
    root = tmp_path / 'live'
    root.mkdir()
    folder = root / 'nested'
    folder.mkdir()
    old_file = folder / 'edited'
    deleted = root / 'deleted'
    new_file = root / 'added'
    old_file.write_bytes(b'original')
    deleted.write_bytes(b'deleted')
    monkeypatch.setattr(pack_assets, 'ROOTS', {'unified': root})
    monkeypatch.setattr(pack_assets.shutil, 'disk_usage', lambda _: SimpleNamespace(free=1024**4))

    def pack(db, out):
        monkeypatch.setattr(sys, 'argv', ['pack', str(db), str(out)])
        pack_assets.main()

    before, after = tmp_path / 'before.db', tmp_path / 'after.db'
    base, layer = tmp_path / 'base', tmp_path / 'layer'
    inventory_tree(root, before)
    pack(before, base)
    old_file.write_bytes(b'updated')
    deleted.unlink()
    new_file.write_bytes(b'new')
    inventory_tree(root, after)
    meta = tmp_path / 'delta'
    result = delta_catalog.build(before, after, meta)
    assert result['removed'] == 1
    pack(meta / 'assets.sqlite', layer)
    (layer / 'delta.json').write_bytes((meta / 'delta.json').read_bytes())
    out = tmp_path / 'recovered'
    monkeypatch.setattr(sys, 'argv', ['restore', str(base), '--delta', str(layer),
                                     '--out', str(out), 'unified'])
    restore_assets.main()
    recovered = out / 'unified'
    assert (recovered / 'nested' / 'edited').read_bytes() == b'updated'
    assert (recovered / 'added').read_bytes() == b'new'
    assert not (recovered / 'deleted').exists()
    assert (recovered / 'nested').stat().st_mtime_ns == folder.stat().st_mtime_ns


def test_dfs_archive_merges_verified_run_and_rolls_back_on_conflict(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from cot_navigation.tools import dfs_checkpoints, restore_assets
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'checks/cutover'))
    import pack_assets

    root = tmp_path / 'source'
    run = root / 'run'
    run.mkdir(parents=True)
    (run / 'config.json').write_bytes(b'{}')
    (run / 'grpo_21000.pt').write_bytes(b'base checkpoint')
    db = tmp_path / 'inventory.sqlite'
    inventory_tree(root, db)
    base = tmp_path / 'base'
    monkeypatch.setattr(pack_assets, 'ROOTS', {'unified': root})
    monkeypatch.setattr(pack_assets.shutil, 'disk_usage', lambda _: SimpleNamespace(free=1024**4))
    monkeypatch.setattr(sys, 'argv', ['pack', str(db), str(base)])
    pack_assets.main()

    for name in ['grpo_22000.pt', 'val_22000.json', 'test_22000.json']:
        (run / name).write_bytes(name.encode())
    archive = tmp_path / 'recovery'
    def snapshot(target):
        dfs_checkpoints.main(['snapshot', '--run', str(run), '--archive', str(target)])
    def restore(target, target_archive):
        restore_assets.main([str(base), '--out', str(target), '--dfs-archive',
                             'unified/run', str(target_archive), 'unified/run'])
    snapshot(archive)
    (run / 'train.log').write_bytes(b'completed training log')
    dfs_checkpoints.publish(run / 'train.log', archive / 'artifacts')
    dest = tmp_path / 'merged'
    restore(dest, archive)
    for file in run.iterdir():
        assert (dest / 'unified/run' / file.name).read_bytes() == file.read_bytes()
    (run / 'grpo_21000.pt').write_bytes(b'another training branch')
    other = tmp_path / 'other'
    snapshot(other)
    with pytest.raises(ValueError, match='conflicts with existing'):
        restore(tmp_path / 'conflict', other)
    assert not (tmp_path / 'conflict').exists()
    (archive / 'artifacts' / 'val_22000.json' / '00000').write_bytes(b'bad')
    with pytest.raises(ValueError, match='invalid chunk'):
        restore(tmp_path / 'corrupt', archive)
    assert not (tmp_path / 'corrupt').exists()
