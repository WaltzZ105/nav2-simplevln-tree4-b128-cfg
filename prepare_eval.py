"""Combine the released full R2R runner with the peak-only HKU ms-swift inference code."""
from pathlib import Path
import argparse
import json
import os
import shutil
import tempfile

from prepare_peak import HERE, NEW, edit, manifest, require


def adapt(dst):
    # Preserve the 1839-runner checks, and require the complete new train/export signature.
    edit(dst / "identity.py",
         '    recipe = s.get("tuning", {})',
         '    from tuning import require_cfg\n'
         '    require_cfg(s)\n'
         '    recipe = s.get("tuning", {})')
    edit(dst / "identity.py", 'tree4-b128-cfg15-r32-a64-lr100-head60-v1', NEW)
    edit(dst / "identity.py", 'return dict(update=k, cfg=cfg,',
         'return dict(update=k, target_policy=s["target_policy"], cfg=cfg,')
    edit(dst / 'eval_server.py', '    args = p.parse_args()',
         '    p.add_argument("--sha", required=True)\n'
         '    args = p.parse_args()\n'
         '    from training.tree4_labels import sha\n'
         '    from identity import inspect_export\n'
         '    if sha(args.checkpoint) != args.sha:\n'
         '        raise ValueError("Weight changed after preflight")\n'
         '    inspect_export(args.checkpoint)')
    edit(dst / 'run.py', "ROOT/'panel1839.json',", "ROOT/'config/peer_dp4.json',ROOT/'panel1839.json',")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('code', 'bundle', 'out'):
        parser.add_argument('--'+k, type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    dest = args.out.resolve()
    if args.out.is_symlink() or dest.exists():
        raise FileExistsError(dest)
    manifest_src = json.loads((HERE / 'eval_sources.json').read_text())
    roots = dict(hku=args.code.resolve(), hf=args.bundle.resolve())
    if any(dest.is_relative_to(root) for root in roots.values()):
        raise ValueError("Choose a new directory outside the two source trees.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        dst = Path(tmp) / 'eval'
        for key, files in manifest_src.items():
            for name, digest in files.items():
                src = roots[key] / name
                require(src, digest)
                (dst / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst / name)
        adapt(dst)
        for p in dst.rglob('*.py'):
            compile(p.read_bytes(), str(p), 'exec')
        # Use a separately verified --data path if the archive was already unpacked.
        archive = roots['hf'] / 'r2r1839.tar'
        if archive.is_file():
            require(archive, '036e7448798c1dfdc79dbd2397e8b8f9de2110d8f8db68c09a33a7e3dd0ce124')
            (dst / 'r2r1839.tar').symlink_to(archive)
        else:
            print('No archive here. Supply --data /path/to/verified/unpacked for every run.py command.')
        digest = manifest(dst)
        if dest.exists():
            raise FileExistsError(dest)
        dst.rename(dest)
    print('Peak-only R2R evaluator', dest, digest)


if __name__ == '__main__':
    main()
