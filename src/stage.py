"""Данные на Google Drive хранятся компактно (архивы + снимки CRIC), а работаем с локальной копией.

Почему: бесплатный Drive — 15 ГБ, а архив + его распакованная копия занимают вдвое больше места.
К тому же тысячи мелких файлов на Drive читаются медленно, а при переполненном Drive
распакованные файлы молча не сохраняются. Поэтому в начале каждой сессии Colab:

    stage_data(DRIVE_DATA, LOCAL_DATA)   # архивы распаковываются, остальное копируется в /content/data

Локальный диск Colab (~100 ГБ) очищается при перезапуске среды — тогда stage_data просто
запускается снова (несколько минут).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

ARCHIVES = {".zip", ".7z", ".rar"}
DATASETS = ("sipakmed", "herlev", "cric", "mendeley_lbc")


def _unpack(archive: Path, dst: Path) -> None:
    if archive.suffix.lower() == ".zip":
        cmd = ["unzip", "-q", "-o", str(archive), "-d", str(dst)]
    else:
        if shutil.which("7z") is None:
            raise RuntimeError("Нет 7z: выполните !apt-get -qq install -y p7zip-full p7zip-rar")
        cmd = ["7z", "x", "-y", "-aos", str(archive), f"-o{dst}"]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


def stage_data(drive_root: str | Path, local_root: str | Path, datasets=DATASETS) -> None:
    """Распаковывает архивы и копирует остальные файлы с Drive в локальную папку.

    Повторный запуск ничего не делает заново: распакованные архивы отмечаются файлом-меткой,
    а файлы копируются только если их ещё нет.
    """
    drive_root, local_root = Path(drive_root), Path(local_root)
    for ds in datasets:
        src, dst = drive_root / ds, local_root / ds
        dst.mkdir(parents=True, exist_ok=True)
        if not src.exists():
            print(f"{ds}: нет папки на Drive — пропускаю")
            continue
        archives = [p for p in src.iterdir() if p.is_file() and p.suffix.lower() in ARCHIVES]
        for p in sorted(archives):
            marker = dst / f".unpacked_{p.name}"
            if marker.exists():
                continue
            print(f"{ds}: распаковываю {p.name} ({p.stat().st_size / 1e6:.0f} МБ)")
            _unpack(p, dst)
            marker.touch()
        # Остальное (снимки CRIC, разметка, PDF и уже распакованные на Drive папки) — копируем
        # недостающее. Папки, которые есть в архивах, распакованы выше и не перезаписываются.
        names = {p.name for p in archives}
        others = [p for p in src.iterdir() if p not in archives
                  and not (p.is_dir() and (f"{p.name}.7z" in names
                                           or (ds != "sipakmed" and any(n.endswith(".zip") for n in names))))]
        if others:
            subprocess.run(["cp", "-rn", *map(str, others), str(dst)], check=True)
        n = sum(1 for p in dst.rglob("*") if p.is_file())
        print(f"{ds}: готово, файлов локально: {n}")


def drive_usage(drive_root: str | Path, datasets=DATASETS) -> None:
    """Сколько места занимает каждый набор на Drive: архивы и распакованные копии."""
    drive_root = Path(drive_root)
    for ds in datasets:
        src = drive_root / ds
        if not src.exists():
            continue
        arch = sum(p.stat().st_size for p in src.iterdir() if p.is_file() and p.suffix.lower() in ARCHIVES)
        other = sum(p.stat().st_size for p in src.rglob("*") if p.is_file()) - arch
        print(f"{ds:13s} архивы {arch / 1e9:5.2f} ГБ | остальное {other / 1e9:5.2f} ГБ")


def drive_remove_unpacked(drive_root: str | Path, dry_run: bool = True) -> list[Path]:
    """Удаляет с Drive распакованные копии, у которых рядом лежит архив (архив остаётся).

    SIPaKMeD: папка im_<Класс>, если есть im_<Класс>.7z.
    Herlev, Mendeley LBC: все папки, если в наборе есть архив .zip.
    CRIC не трогается (у него нет архива — снимки и есть данные).
    dry_run=True — только показать, что будет удалено.
    Удалённое попадает в корзину Drive; место освобождается после её очистки.
    """
    drive_root = Path(drive_root)
    targets: list[Path] = []
    sip = drive_root / "sipakmed"
    if sip.exists():
        for d in sip.iterdir():
            if d.is_dir() and (sip / f"{d.name}.7z").exists():
                targets.append(d)
    for ds in ("herlev", "mendeley_lbc"):
        folder = drive_root / ds
        if folder.exists() and any(p.suffix.lower() == ".zip" for p in folder.iterdir()):
            targets += [d for d in folder.iterdir() if d.is_dir()]
    for d in targets:
        print(("будет удалено: " if dry_run else "удаляю: ") + str(d))
        if not dry_run:
            shutil.rmtree(d)
    if not targets:
        print("Распакованных копий рядом с архивами нет — удалять нечего.")
    return targets
