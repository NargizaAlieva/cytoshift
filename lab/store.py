from __future__ import annotations

import json
import secrets
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

UNSAT = "Неудовлетворительный материал"
CATEGORIES = ["NILM", "ASC-US", "LSIL", "ASC-H", "HSIL", "SCC", "AGC", UNSAT]
MARKS = ["норма", "изменения", "сомнительно", "не клетка"]
ROLES = ["цитолог", "врач"]
SPECIMENS = ["обычный мазок", "жидкостная цитология"]
OPEN = ("на просмотре", "у врача", "повторная проверка")
DEFAULTS = dict(lab="", diameter=None, diameter_lbc=None, rescreen=10, demo=False, calibration=None, tuning=None, split=None, model=None)

SCHEMA = """
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS cases (id INTEGER PRIMARY KEY, number TEXT UNIQUE, specimen TEXT, risk INTEGER, status TEXT,
    created TEXT, model TEXT, diameter REAL, error TEXT);
CREATE TABLE IF NOT EXISTS fields (id INTEGER PRIMARY KEY AUTOINCREMENT, case_id INTEGER, name TEXT, sha TEXT, format TEXT,
    width INTEGER, height INTEGER, nuclei INTEGER, notes TEXT DEFAULT '[]');
CREATE TABLE IF NOT EXISTS cells (id INTEGER PRIMARY KEY, case_id INTEGER, field_id INTEGER, x REAL, y REAL, p REAL,
    source TEXT, mark TEXT, person TEXT);
CREATE TABLE IF NOT EXISTS signs (id INTEGER PRIMARY KEY, case_id INTEGER, stage TEXT, person TEXT, role TEXT,
    category TEXT, glass INTEGER, comment TEXT, time TEXT, active INTEGER DEFAULT 1);
CREATE TABLE IF NOT EXISTS log (id INTEGER PRIMARY KEY, time TEXT, case_id INTEGER, person TEXT, action TEXT, detail TEXT);
CREATE TRIGGER IF NOT EXISTS log_fixed BEFORE UPDATE ON log BEGIN SELECT RAISE(ABORT, 'log'); END;
CREATE TRIGGER IF NOT EXISTS log_kept BEFORE DELETE ON log BEGIN SELECT RAISE(ABORT, 'log'); END;
"""


class Refused(Exception):
    pass


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def same_scale(a: float | None, b: float | None) -> bool:
    return bool(a and b) and abs(a / b - 1) <= 0.05


class Store:
    def __init__(self, path: str | Path):
        self.path, self.lock = str(path), threading.RLock()
        with self.open() as db:
            db.executescript(SCHEMA)
            have = {r["name"] for r in db.execute("PRAGMA table_info(fields)")}
            for name, kind in (("look", "TEXT"), ("strange", "INTEGER DEFAULT 0")):
                if name not in have:
                    db.execute(f"ALTER TABLE fields ADD COLUMN {name} {kind}")
            db.execute("UPDATE cases SET status = 'новый', error = 'Анализ был прерван, запустите его снова' WHERE status = 'анализ'")

    @contextmanager
    def open(self):
        with self.lock:
            db = sqlite3.connect(self.path)
            db.row_factory = sqlite3.Row
            try:
                with db:
                    yield db
            finally:
                db.close()

    @staticmethod
    def note(db, case_id, person, action, detail=""):
        db.execute("INSERT INTO log (time, case_id, person, action, detail) VALUES (?,?,?,?,?)",
                   (now(), case_id, person, action, detail))

    @staticmethod
    def _case(db, case_id: int, *statuses: str) -> sqlite3.Row:
        c = db.execute("SELECT * FROM cases WHERE id = ?", (case_id,)).fetchone()
        if c is None:
            raise Refused("Случай не найден")
        if statuses and c["status"] not in statuses:
            raise Refused(f"Сейчас это нельзя сделать: статус «{c['status']}»")
        return c

    def settings(self) -> dict:
        with self.open() as db:
            return DEFAULTS | {r["key"]: json.loads(r["value"]) for r in db.execute("SELECT * FROM settings")}

    def save_settings(self, person: str, values: dict) -> None:
        with self.open() as db:
            for k, v in values.items():
                db.execute("INSERT OR REPLACE INTO settings VALUES (?,?)", (k, json.dumps(v, ensure_ascii=False)))
            self.note(db, None, person, "настройки", json.dumps(values, ensure_ascii=False))

    def save_result(self, person: str, action: str, text: str, **values) -> None:
        with self.open() as db:
            for k, v in values.items():
                db.execute("INSERT OR REPLACE INTO settings VALUES (?,?)", (k, json.dumps(v, ensure_ascii=False)))
            self.note(db, None, person, action, text)

    def tune_marks(self, diameter: float | None) -> list[dict]:
        rows = self.rows("SELECT k.case_id, k.field_id, k.x, k.y AS top, k.mark, c.diameter FROM cells k JOIN cases c ON c.id = k.case_id "
                         "WHERE c.status = 'готов' AND c.model IS NOT NULL AND k.mark IN ('норма', 'изменения') AND c.specimen = ? ORDER BY k.field_id, k.id", (SPECIMENS[0],))
        return [dict(case_id=r["case_id"], field_id=r["field_id"], xy=(r["x"], r["top"]), diameter=r["diameter"], y=int(r["mark"] == "изменения"))
                for r in rows if same_scale(r["diameter"], diameter)]

    def local_marks(self, model: str, diameter: float | None) -> list[dict]:
        rows = self.rows("SELECT k.case_id, k.p, k.mark, c.diameter FROM cells k JOIN cases c ON c.id = k.case_id "
                         "WHERE c.status = 'готов' AND c.model = ? AND k.p IS NOT NULL AND k.mark IS NOT NULL ORDER BY k.id", (model,))
        return [dict(case_id=r["case_id"], p=r["p"], y=int(r["mark"] in ("изменения", "сомнительно")))
                for r in rows if same_scale(r["diameter"], diameter)]

    def local_looks(self, case_ids: list[int]) -> list[list[float]]:
        rows = self.rows("SELECT case_id, look FROM fields WHERE look IS NOT NULL AND look != 'null'")
        return [json.loads(r["look"]) for r in rows if r["case_id"] in set(case_ids)]

    def new_case(self, person: str, number: str, specimen: str, risk: bool) -> int:
        with self.open() as db:
            if db.execute("SELECT 1 FROM cases WHERE number = ?", (number,)).fetchone():
                raise Refused("Случай с таким номером уже есть")
            cur = db.execute("INSERT INTO cases (number, specimen, risk, status, created) VALUES (?,?,?,'новый',?)",
                             (number, specimen, int(risk), now()))
            self.note(db, cur.lastrowid, person, "создан", specimen)
            return cur.lastrowid

    def add_field(self, person: str, case_id: int, **f) -> int:
        with self.open() as db:
            self._case(db, case_id, "новый")
            if db.execute("SELECT 1 FROM fields WHERE case_id = ? AND sha = ?", (case_id, f["sha"])).fetchone():
                raise Refused("Этот снимок уже загружен")
            cur = db.execute("INSERT INTO fields (case_id, name, sha, format, width, height) VALUES (?,?,?,?,?,?)",
                             (case_id, f["name"], f["sha"], f["format"], f["width"], f["height"]))
            self.note(db, case_id, person, "снимок загружен", f["name"])
            return cur.lastrowid

    def remove_field(self, person: str, case_id: int, field_id: int) -> None:
        with self.open() as db:
            self._case(db, case_id, "новый")
            f = db.execute("SELECT name FROM fields WHERE id = ? AND case_id = ?", (field_id, case_id)).fetchone()
            if f is None:
                raise Refused("Снимок не найден")
            db.execute("DELETE FROM fields WHERE id = ?", (field_id,))
            self.note(db, case_id, person, "снимок убран", f["name"])

    def set_status(self, case_id: int, status: str, person: str, error: str = "", only_from: tuple = (),
                   model: str | None = None, diameter: float | None = None) -> None:
        with self.open() as db:
            self._case(db, case_id, *only_from)
            db.execute("UPDATE cases SET status = ?, error = ?, model = ?, diameter = ? WHERE id = ?",
                       (status, error, model, diameter, case_id))
            self.note(db, case_id, person, f"статус: {status}", error)

    def finish_analysis(self, case_id: int, person: str, fields: dict, cells: list[dict]) -> None:
        with self.open() as db:
            self._case(db, case_id, "анализ")
            for fid, (n, notes, look, strange) in fields.items():
                db.execute("UPDATE fields SET nuclei = ?, notes = ?, look = ?, strange = ? WHERE id = ?",
                           (n, json.dumps(notes, ensure_ascii=False), json.dumps(look), int(strange), fid))
            db.executemany("INSERT INTO cells (case_id, field_id, x, y, p, source) VALUES (?,?,?,?,?,?)",
                           [(case_id, c["field_id"], c["x"], c["y"], c["p"], c["source"]) for c in cells])
            db.execute("UPDATE cases SET status = 'на просмотре' WHERE id = ?", (case_id,))
            self.note(db, case_id, person, "анализ готов", f"клеток в галерее: {len(cells)}")

    def mark(self, person: str, cell_ids: list[int], mark: str) -> None:
        with self.open() as db:
            for cid in cell_ids:
                c = db.execute("SELECT * FROM cells WHERE id = ?", (cid,)).fetchone()
                if c is None:
                    raise Refused("Клетка не найдена")
                self._case(db, c["case_id"], *OPEN)
                db.execute("UPDATE cells SET mark = ?, person = ? WHERE id = ?", (mark, person, cid))
                self.note(db, c["case_id"], person, "отметка", f"клетка {cid}: {c['mark'] or '—'} → {mark}")

    def add_cell(self, person: str, case_id: int, field_id: int, x: float, y: float, mark: str) -> int:
        with self.open() as db:
            self._case(db, case_id, *OPEN)
            f = db.execute("SELECT * FROM fields WHERE id = ? AND case_id = ?", (field_id, case_id)).fetchone()
            if f is None or not (0 <= x < f["width"] and 0 <= y < f["height"]):
                raise Refused("Точка вне снимка")
            cur = db.execute("INSERT INTO cells (case_id, field_id, x, y, source, mark, person) VALUES (?,?,?,?,'человек',?,?)",
                             (case_id, field_id, x, y, mark, person))
            self.note(db, case_id, person, "клетка добавлена", f"клетка {cur.lastrowid}: {mark}")
            return cur.lastrowid

    def sign(self, person: str, role: str, case_id: int, category: str, glass: bool, comment: str) -> str:
        comment = comment.strip()
        rescreen = self.settings()["rescreen"]
        with self.open() as db:
            c = self._case(db, case_id, *OPEN)
            marks = [r["mark"] for r in db.execute("SELECT mark FROM cells WHERE case_id = ?", (case_id,))]
            signs = db.execute("SELECT * FROM signs WHERE case_id = ? ORDER BY id", (case_id,)).fetchall()
            if None in marks:
                raise Refused(f"Сначала просмотрите всю галерею: без отметки осталось {marks.count(None)}")
            if category == UNSAT and "изменения" in marks:
                raise Refused("Если есть изменённые клетки, материал считается пригодным. Выберите категорию по изменениям")
            if category == "NILM" and {"изменения", "сомнительно"} & set(marks) and not comment:
                raise Refused("В галерее есть изменённые или сомнительные клетки. Для NILM объясните решение в комментарии")
            stage = "первый просмотр" if c["status"] == "на просмотре" else c["status"]
            if stage != "первый просмотр" and person.casefold() in [s["person"].casefold() for s in signs if s["active"]]:
                raise Refused("Здесь нужна подпись другого человека")
            if stage == "у врача" and role != "врач":
                raise Refused("На этом этапе заключение подписывает врач")
            fixed = any(not s["active"] for s in signs)
            if category != "NILM" and role != "врач":
                status = "у врача"
            elif stage == "первый просмотр" and category == "NILM" and (c["risk"] or fixed or secrets.randbelow(100) < rescreen):
                status = "повторная проверка"
            else:
                status = "готов"
            db.execute("INSERT INTO signs (case_id, stage, person, role, category, glass, comment, time) VALUES (?,?,?,?,?,?,?,?)",
                       (case_id, stage, person, role, category, int(glass), comment, now()))
            db.execute("UPDATE cases SET status = ? WHERE id = ?", (status, case_id))
            self.note(db, case_id, person, "заключение", f"{stage}: {category}")
            return status

    def reopen(self, person: str, case_id: int, reason: str) -> None:
        with self.open() as db:
            self._case(db, case_id, "готов")
            db.execute("UPDATE signs SET active = 0 WHERE case_id = ?", (case_id,))
            db.execute("UPDATE cases SET status = 'на просмотре' WHERE id = ?", (case_id,))
            self.note(db, case_id, person, "исправление", reason)

    def cases(self) -> list[dict]:
        return self.rows("""SELECT c.id, c.number, c.status, (SELECT COUNT(*) FROM fields f WHERE f.case_id = c.id) AS n_fields,
            CASE WHEN c.status = 'готов' THEN (SELECT category FROM signs s WHERE s.case_id = c.id AND active = 1
            ORDER BY id DESC LIMIT 1) END AS result FROM cases c ORDER BY c.id DESC""")

    def case(self, case_id: int) -> dict:
        with self.open() as db:
            c = dict(self._case(db, case_id))
            for t in ("fields", "cells", "signs", "log"):
                c[t] = [dict(r) for r in db.execute(f"SELECT * FROM {t} WHERE case_id = ? ORDER BY id", (case_id,))]
            for f in c["fields"]:
                f["notes"] = json.loads(f["notes"])
            return c

    def rows(self, sql: str, values: tuple = ()) -> list[dict]:
        with self.open() as db:
            return [dict(r) for r in db.execute(sql, values)]

    def statistics(self) -> dict:
        cells = self.rows("SELECT mark, source FROM cells WHERE mark IS NOT NULL")

        def share(source, *marks):
            xs = [c["mark"] for c in cells if c["source"] == source]
            return [sum(m in marks for m in xs), len(xs)]

        pairs = self.rows("""SELECT a.category AS a, b.category AS b FROM signs a JOIN signs b ON a.case_id = b.case_id
            WHERE a.active = 1 AND b.active = 1 AND a.stage = 'первый просмотр' AND b.stage = 'повторная проверка'""")
        results = [c["result"] for c in self.cases() if c["result"]]
        return dict(
            done=[dict(category=k, n=results.count(k)) for k in CATEGORIES if k in results],
            confirmed=share("ai", "изменения", "сомнительно"), junk=share("ai", "не клетка"),
            missed=share("control", "изменения", "сомнительно"), added=share("человек", "изменения")[0],
            rescreen=[sum(p["a"] != p["b"] for p in pairs), len(pairs)],
            today=self.rows("""SELECT person, COUNT(DISTINCT case_id) AS n FROM signs
                WHERE date(time) = date('now', 'localtime') GROUP BY person"""))
