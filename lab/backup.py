from __future__ import annotations

import re
import sqlite3
import zipfile
from contextlib import closing
from datetime import datetime
from pathlib import Path

KEEP = 14


def copy_db(source: Path, target: Path) -> None:
    part = target.with_suffix(".part")
    part.unlink(missing_ok=True)
    with closing(sqlite3.connect(source)) as a, closing(sqlite3.connect(part)) as b:
        a.backup(b)
        if b.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise RuntimeError("Копия базы повреждена")
    part.replace(target)


def daily(data: Path) -> None:
    folder = data / "backups"
    target = folder / f"lab-{datetime.now():%Y-%m-%d}.db"
    if not (data / "lab.db").exists() or target.exists():
        return
    folder.mkdir(exist_ok=True)
    copy_db(data / "lab.db", target)
    for old in sorted(folder.glob("lab-????-??-??.db"))[:-KEEP]:
        old.unlink()


def full(data: Path, target: Path) -> None:
    db = target.with_suffix(".db")
    try:
        copy_db(data / "lab.db", db)
        with closing(sqlite3.connect(db)) as con:
            ids = [r[0] for r in con.execute("SELECT id FROM fields ORDER BY id")]
        with zipfile.ZipFile(target, "w", zipfile.ZIP_STORED) as z:
            z.write(db, "lab.db")
            for i in ids:
                if (data / "fields" / f"{i}.png").exists():
                    z.write(data / "fields" / f"{i}.png", f"fields/{i}.png")
            for f in sorted((data / "models").glob("*-lab-*/*")):
                z.write(f, f.relative_to(data).as_posix())
    finally:
        db.unlink(missing_ok=True)


def restore(archive: Path, data: Path) -> int:
    if (data / "lab.db").exists():
        raise SystemExit(f"В папке {data} уже есть база. Укажите пустую папку: --data имя_папки")
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        if "lab.db" not in names or any(not re.fullmatch(r"lab\.db|fields/\d+\.png|models/[\w-]+/(s\d\.pt|info\.json)", n) for n in names) or z.testzip():
            raise SystemExit("Это не резервная копия CytoShift, или файл повреждён")
        z.extractall(data, [n for n in names if n != "lab.db"])
        z.extract("lab.db", data)
    return sum(n.startswith("fields/") for n in names)
