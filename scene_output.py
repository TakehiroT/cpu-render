"""書き出した動画とマニフェストを揃えて公開する。"""

import fcntl
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def staged_outputs(paths):
    paths = [p.resolve() for p in paths]
    with ExitStack() as resources:
        folders = {}
        for parent in sorted({p.parent for p in paths}):
            parent.mkdir(parents=True, exist_ok=True)
            folders[parent] = Path(
                resources.enter_context(TemporaryDirectory(dir=parent))
            )
        staged = [folders[p.parent] / p.name for p in paths]
        yield staged
        # 同じ出力先への並行実行は、完成品を交換する短い間だけ直列化する。
        for parent in folders:
            fd = os.open(parent, os.O_RDONLY)
            resources.callback(os.close, fd)
            fcntl.flock(fd, fcntl.LOCK_EX)
        backups = {}
        for i, path in enumerate(paths):
            if path.exists():
                if not path.is_file():
                    raise ValueError(f"出力先が通常ファイルではありません: {path}")
                backup = folders[path.parent] / f".previous-{i}"
                os.link(path, backup)
                backups[path] = backup
        published = []
        try:
            for source, dest in zip(staged, paths, strict=True):
                source.replace(dest)
                published.append(dest)
        except OSError:
            for path in reversed(published):
                if path in backups:
                    backups[path].replace(path)
                else:
                    path.unlink()
            raise
