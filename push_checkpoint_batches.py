#!/usr/bin/env python3
"""Upload XAI checkpoint pairs in ordinary Git batches, without Git LFS.

Python 3.5+; standard library only. Run from ~/XAI after committing code changes.
Default is a read-only preview. --upload commits and pushes each batch separately.

  python3 push_checkpoint_batches.py
  python3 -u push_checkpoint_batches.py --upload --batch-mib 500

Only complete model.ckpt-N.index / model.ckpt-N.data-I-of-T groups beneath
project_feature/models are selected. Existing ignore rules remain unchanged;
only these exact files are force-added. No datasets, .meta files or checkpoint
pointer files are added. Existing tracked checkpoint files are never replaced.

Committed work is resumed from HEAD. If interrupted during staging, a rerun
rebuilds the staging selection only when it contains new checkpoint files from
this same scan; unrelated staged changes cause an explicit stop. If interrupted
after commit but before push, pending commits are pushed oldest first before any
new batches. No force-push, reset of history, or deletion of working files occurs.

500 MiB is an upper bound on source bytes per commit, NOT a measurement of the
resulting Git transfer. Compression/delta processing changes transfer sizes.
Full 111 GiB uploads can still create a very large repository and take substantial
time and local disk space. GitHub's per-push limit and repository guidance apply.
Do not run another Git writer or train/update checkpoint files during uploading.
"""
from __future__ import print_function

import argparse
import collections
import fcntl
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

MIB = 1024 ** 2
INDEX = re.compile(r"^model\.ckpt-(\d+)\.index$")
DATA = re.compile(r"^model\.ckpt-(\d+)\.data-(\d+)-of-(\d+)$")


def git(root, *arguments, **options):
    capture = options.pop('capture', False)
    check = options.pop('check', True)
    if options:
        raise TypeError('Unknown subprocess options')
    command = ['git', '-C', str(root)] + list(arguments)
    if capture:
        return subprocess.check_output(command)
    code = subprocess.call(command)
    if check and code:
        raise RuntimeError('Git command failed (exit {}); stop and rerun after resolving the error.'.format(code))
    return code


def paths_from_git(root, *arguments):
    return set(os.fsdecode(p) for p in git(root, *arguments, capture=True).split(b'\0') if p)


def snapshot(path):
    stat = path.stat()
    return (stat.st_size, stat.st_mtime_ns)


def scan(root, models):
    groups = collections.defaultdict(dict)
    fingerprints = {}
    for path in sorted(models.rglob('model.ckpt-*')):
        index = INDEX.match(path.name)
        data = DATA.match(path.name)
        if not index and not data:
            continue
        if path.is_symlink() or not path.is_file():
            raise RuntimeError('Expected a regular checkpoint file: {}'.format(path))
        relative = path.relative_to(root).as_posix()
        info = snapshot(path)
        if info[0] > 100 * MIB:
            raise RuntimeError('File exceeds the ordinary GitHub 100 MiB limit: {}'.format(relative))
        fingerprints[relative] = info
        match = index or data
        key = (path.parent.relative_to(root).as_posix(), int(match.group(1)))
        if index:
            if 'index' in groups[key]:
                raise RuntimeError('Duplicate numeric checkpoint ID: {}'.format(key))
            groups[key]['index'] = relative
        else:
            shards = groups[key].setdefault('shards', [])
            shards.append((int(data.group(2)), int(data.group(3)), relative))
    complete = []
    incomplete = []
    for key, entries in sorted(groups.items()):
        shards = entries.get('shards', [])
        totals = set(total for number, total, path in shards)
        valid = len(totals) == 1 and next(iter(totals), 0) > 0
        if valid:
            total = next(iter(totals))
            valid = len(shards) == total and set(n for n, t, p in shards) == set(range(total))
        if 'index' not in entries or not valid:
            incomplete.append('{}/model.ckpt-{}'.format(*key))
            continue
        complete.append([entries['index']] + [p for n, t, p in sorted(shards)])
    if incomplete:
        raise RuntimeError('Incomplete checkpoint groups found (nothing uploaded):\n  ' + '\n  '.join(incomplete[:20]))
    return complete, fingerprints


def plan_batches(groups, sizes, limit, max_files):
    batch = []
    size = 0
    for group in groups:
        group_size = sum(sizes[p][0] for p in group)
        if group_size > limit or len(group) > max_files:
            raise RuntimeError('One checkpoint group exceeds the batch settings: {}'.format(group[0]))
        if batch and (size + group_size > limit or len(batch) + len(group) > max_files):
            yield batch
            batch = []
            size = 0
        batch.extend(group)
        size += group_size
    if batch:
        yield batch


def add_paths(root, paths):
    # Limit command-line length, including long nested paths.
    for start in range(0, len(paths), 100):
        git(root, '--literal-pathspecs', 'add', '-f', '--', *paths[start:start + 100])


def unstage_new_paths(root, paths):
    for start in range(0, len(paths), 100):
        git(root, '--literal-pathspecs', 'restore', '--staged', '--', *paths[start:start + 100])


def ensure_unchanged(root, paths, fingerprints):
    for relative in paths:
        path = root / relative
        if not path.is_file() or path.is_symlink() or snapshot(path) != fingerprints[relative]:
            raise RuntimeError('Checkpoint changed during upload; stopped: {}'.format(relative))


def push(root, remote, branch, commit):
    # Normal fast-forward push. Rejections and network errors stop the process.
    git(root, '-c', 'gc.auto=0', '-c', 'push.followTags=false', 'push', remote,
        '{}:refs/heads/{}'.format(commit, branch))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--upload', action='store_true', help='Commit and push; otherwise only preview')
    parser.add_argument('--repo', default='.', help='Existing XAI checkout; default current directory')
    parser.add_argument('--models-dir', default='project_feature/models', help='Relative path within checkout')
    parser.add_argument('--remote', default='origin')
    parser.add_argument('--branch', default=None, help='Must match checked-out branch; default current branch')
    parser.add_argument('--batch-mib', type=int, default=500)
    parser.add_argument('--max-files', type=int, default=1000)
    args = parser.parse_args()
    if args.batch_mib < 1 or args.batch_mib > 1000 or args.max_files < 2:
        parser.error('Use batch-mib between 1 and 1000, and max-files >= 2')
    if not re.match(r'^[A-Za-z0-9_.-]+$', args.remote) or args.remote.startswith('-'):
        parser.error('Invalid remote name')
    root = Path(os.fsdecode(git(Path(args.repo).resolve(), 'rev-parse', '--show-toplevel', capture=True)).strip()).resolve()
    models = (root / args.models_dir).resolve()
    try:
        models.relative_to(root)
    except ValueError:
        parser.error('Models directory must be inside this checkout')
    if not models.is_dir():
        parser.error('Models directory missing: {}'.format(models))
    branch = os.fsdecode(git(root, 'symbolic-ref', '--quiet', '--short', 'HEAD', capture=True)).strip()
    if args.branch and args.branch != branch:
        parser.error('Check out the intended branch first; current branch is {}'.format(branch))
    git(root, 'check-ref-format', '--branch', branch, capture=True)
    # Confirm that the named remote exists without printing any embedded credential.
    git(root, 'remote', 'get-url', args.remote, capture=True)
    git_dir = Path(os.fsdecode(git(root, 'rev-parse', '--git-dir', capture=True)).strip())
    if not git_dir.is_absolute():
        git_dir = root / git_dir

    lock = None
    if args.upload:
        lock_path = Path(os.fsdecode(git(root, 'rev-parse', '--git-path', 'checkpoint_upload.lock', capture=True)).strip())
        if not lock_path.is_absolute():
            lock_path = root / lock_path
        lock = open(str(lock_path), 'a')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another checkpoint uploader is already running in this checkout')

    groups, fingerprints = scan(root, models)
    tracked = paths_from_git(root, 'ls-tree', '-r', '--name-only', '-z', 'HEAD')
    pending_groups = [[p for p in group if p not in tracked] for group in groups]
    pending_groups = [group for group in pending_groups if group]
    new_paths = set(p for group in pending_groups for p in group)
    staged = paths_from_git(root, 'diff', '--cached', '--name-only', '-z')
    unrelated = staged - new_paths
    if unrelated:
        raise RuntimeError('Commit your existing code/input changes first. Unrelated staged paths:\n  ' + '\n  '.join(sorted(unrelated)[:20]))
    # Staged checkpoint updates to existing tracked files are also unrelated.
    dirty = paths_from_git(root, 'diff', '--name-only', '-z')
    if dirty:
        raise RuntimeError('Commit or resolve tracked working-file changes first:\n  ' + '\n  '.join(sorted(dirty)[:20]))
    batches = list(plan_batches(pending_groups, fingerprints, args.batch_mib * MIB, args.max_files))
    total = sum(fingerprints[p][0] for p in new_paths)
    print('Repository: {}'.format(root), flush=True)
    print('Target: {}/{}'.format(args.remote, branch), flush=True)
    print('Complete checkpoint groups on disk: {}'.format(len(groups)), flush=True)
    print('New checkpoint files: {}'.format(len(new_paths)), flush=True)
    print('New source bytes: {:.2f} GiB'.format(total / 1024.0 ** 3), flush=True)
    print('Free disk for local Git objects: {:.2f} GiB (additional storage is needed)'.format(
        shutil.disk_usage(str(git_dir)).free / 1024.0 ** 3), flush=True)
    print('Planned batches: {} (at most {} MiB source bytes each)'.format(len(batches), args.batch_mib), flush=True)
    if not args.upload:
        print('Preview only. Add --upload to commit and push.', flush=True)
        return

    # Verify identity before changing the index.
    git(root, 'var', 'GIT_AUTHOR_IDENT', capture=True)
    git(root, 'var', 'GIT_COMMITTER_IDENT', capture=True)
    if staged:
        print('Resuming {} newly staged checkpoint files; rebuilding batch boundaries.'.format(len(staged)), flush=True)
        unstage_new_paths(root, sorted(staged))

    target_ref = 'refs/remotes/{}/{}'.format(args.remote, branch)
    git(root, '-c', 'gc.auto=0', 'fetch', '--no-tags', args.remote,
        'refs/heads/{}:{}'.format(branch, target_ref))
    if git(root, 'merge-base', '--is-ancestor', target_ref, 'HEAD', check=False):
        raise RuntimeError('Remote branch is ahead or diverged. Integrate remote changes before rerunning; no force-push was attempted.')
    # Resume an already committed batch whose push failed, without combining it
    # with new commits into an oversized push. Also handles unpushed code commits.
    pending_commits = os.fsdecode(git(root, 'rev-list', '--reverse', target_ref + '..HEAD', capture=True)).splitlines()
    for commit in pending_commits:
        print('Pushing existing local commit {}'.format(commit[:12]), flush=True)
        push(root, args.remote, branch, commit)

    for number, batch in enumerate(batches, 1):
        ensure_unchanged(root, batch, fingerprints)
        size = sum(fingerprints[p][0] for p in batch)
        if shutil.disk_usage(str(git_dir)).free < 2 * size + 64 * MIB:
            raise RuntimeError('Insufficient free disk for the next batch and temporary Git packing. Free space, then rerun to resume.')
        print('Batch {}/{}: {} files, {:.2f} MiB'.format(number, len(batches), len(batch), size / float(MIB)), flush=True)
        add_paths(root, batch)
        actual = paths_from_git(root, 'diff', '--cached', '--name-only', '-z')
        if actual != set(batch):
            raise RuntimeError('Staged paths differ from this batch; stopped before committing. Do not run another Git writer concurrently.')
        ensure_unchanged(root, batch, fingerprints)
        message = 'Add XAI checkpoint batch {} ({} files, {:.1f} MiB)'.format(number, len(batch), size / float(MIB))
        git(root, '-c', 'gc.auto=0', 'commit', '--quiet', '-m', message)
        commit = os.fsdecode(git(root, 'rev-parse', 'HEAD', capture=True)).strip()
        push(root, args.remote, branch, commit)
        print('Pushed batch {}/{}: {}'.format(number, len(batches), commit[:12]), flush=True)
    print('All selected checkpoint files are committed and pushed.', flush=True)
    if lock:
        lock.close()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nInterrupted. Rerun the same command to resume.', file=sys.stderr)
        sys.exit(130)
    except (RuntimeError, OSError, subprocess.CalledProcessError) as error:
        print('ERROR: {}'.format(error), file=sys.stderr)
        sys.exit(1)
