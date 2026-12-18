from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import re
import shutil
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, Request
from starlette.background import BackgroundTask
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from PIL import Image
from starlette.middleware.trustedhost import TrustedHostMiddleware

from src.prepare import CROP_PX, TARGET_NUC_PX, crop_square

from . import backup, local, tune
from .engine import Engine, choose_cells, cut_cells, measure_diameter, read_image
from .store import CATEGORIES, MARKS, OPEN, ROLES, SPECIMENS, Refused, Store, now, same_scale

PAGE = Path(__file__).parent / "page.html"
MAX_UPLOAD = 130 * 2**20
REPORT_CSS = """body{font:15px/1.5 "Segoe UI",system-ui,sans-serif;max-width:800px;margin:32px auto;padding:0 20px;color:#17222d}
h1{font-size:22px;margin:0}h2{font-size:16px}.result{font-size:26px;font-weight:650;margin:20px 0}table{border-collapse:collapse;width:100%}
td,th{border-bottom:1px solid #d3dae0;padding:6px 8px 6px 0;text-align:left;vertical-align:top}figure{display:inline-block;margin:8px 10px 8px 0}
figure img{width:110px;display:block}figcaption{font-size:12px}.warn{border:2px solid #b23a2e;padding:10px 14px;margin:20px 0}@media print{button{display:none}}"""


def need(ok, text: str) -> None:
    if not ok:
        raise Refused(text)


def png(rgb: np.ndarray, size: int | None = None) -> Response:
    im, buf = Image.fromarray(rgb), io.BytesIO()
    if size:
        im = im.resize((size, size), Image.Resampling.LANCZOS)
    im.save(buf, "PNG", compress_level=1)
    return Response(buf.getvalue(), media_type="image/png")


def create_app(data: Path, engine, hosts: list[str], lbc=None) -> FastAPI:
    (data / "fields").mkdir(parents=True, exist_ok=True)
    backup.daily(data)
    store, worker, scale_photo = Store(data / "lab.db"), ThreadPoolExecutor(1), {}
    trainer, job, tuned = ThreadPoolExecutor(1), dict(on=False, stop=False, error=""), data / "models"
    if store.settings()["model"]:
        try:
            engine.use(tuned / store.settings()["model"])
        except Exception:
            traceback.print_exc()
            print("Подстроенная модель не загрузилась, работает исходная", flush=True)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.exception_handler(Refused)
    async def refused(request, e):
        return JSONResponse(dict(error=str(e)), 400)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.method != "GET" and request.headers.get("x-lab") != "1":
            return JSONResponse(dict(error="Запрос отклонён"), 403)
        response = await call_next(request)
        response.headers.update({"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})
        return response

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts)

    def person(name) -> str:
        name = str(name or "").strip()
        need(1 < len(name) <= 60, "Сначала укажите вверху, кто работает")
        return name

    def field_path(field_id: int) -> Path:
        return data / "fields" / f"{field_id}.png"

    @lru_cache(8)
    def pixels(field_id: int) -> np.ndarray:
        with Image.open(field_path(field_id)) as im:
            return np.asarray(im.convert("RGB"))

    async def body(request: Request) -> tuple[bytes, np.ndarray, str]:
        raw = bytearray()
        async for part in request.stream():
            raw += part
            need(len(raw) <= MAX_UPLOAD, "Файл больше 130 МБ")
        try:
            return bytes(raw), *read_image(bytes(raw))
        except ValueError as e:
            raise Refused(str(e))
        except Exception:
            raise Refused("Файл не открывается. Подходят PNG, TIFF, BMP и JPEG")

    readers = {SPECIMENS[0]: (engine, "diameter")} | ({SPECIMENS[1]: (lbc, "diameter_lbc")} if lbc else {})

    def analyse(case_id: int, who: str, diameter: float, reader) -> None:
        try:
            cells, info = [], {}
            for f in store.case(case_id)["fields"]:
                found, notes, look = reader.inspect(pixels(f["id"]), diameter, f["format"])
                ref = familiar(diameter) if reader is engine else reader.known
                strange = bool(look and ref and local.distance(look, ref) > ref["limit"])
                if strange:
                    notes.insert(0, "Снимок не похож на знакомые по цвету или контрасту. Подсказкам ИИ здесь доверять нельзя")
                info[f["id"]] = (len(found), notes, look, strange)
                cells += [dict(c, field_id=f["id"]) for c in found]
            need(cells, "На снимках не найдено ни одного ядра")
            store.finish_analysis(case_id, who, info, choose_cells(cells, case_id))
        except Exception as e:
            traceback.print_exc()
            known = isinstance(e, (Refused, ValueError))
            store.set_status(case_id, "новый", who, str(e) if known else "Ошибка анализа, подробности в окне программы")

    def calibration(diameter) -> dict | None:
        cal = store.settings()["calibration"]
        return cal if cal and cal["model"] == engine.version and same_scale(cal["diameter"], diameter) else None

    def familiar(diameter) -> dict | None:
        return (calibration(diameter) or {}).get("look") or engine.look or engine.known

    def show_percents(c: dict) -> dict:
        demo, cal = store.settings()["demo"], calibration(c["diameter"]) if c["model"] == engine.version else None
        strange = {f["id"] for f in c["fields"] if f["strange"]}
        c["percents"] = "" if c["specimen"] != SPECIMENS[0] else "показ" if demo and c["model"] else "местные" if cal else ""
        for k in c["cells"]:
            p = k.pop("p")
            if p is None or not c["percents"]:
                continue
            if demo:
                k["percent"] = int(np.clip(round(100 * p), 1, 99))
            elif k["mark"] and k["field_id"] not in strange:
                k["percent"] = local.percent(p, cal)
        return c

    @app.get("/")
    def page():
        return FileResponse(PAGE, media_type="text/html; charset=utf-8")

    @app.get("/api/state")
    def state():
        try:
            backup.daily(data)
        except Exception:
            traceback.print_exc()
        s = store.settings()
        own = (calibration(s["diameter"]) or {}).get("look") or engine.look
        s.pop("split")
        if s["calibration"]:
            s["calibration"].pop("look")
        copies = sorted((data / "backups").glob("lab-*.db"))
        return dict(cases=store.cases(), settings=s, progress=local.progress(store.local_marks(engine.version, s["diameter"])),
                    calibrated=bool(calibration(s["diameter"])), known="снимки вашей лаборатории" if own else "CRIC, Бразилия" if engine.known else "", copy=copies[-1].stem[4:] if copies else "",
                    tune=dict(tune.progress(store.tune_marks(s["diameter"])), **job), tuned=engine.version != engine.base, model=engine.version, categories=CATEGORIES, marks=MARKS,
                    roles=ROLES, open=OPEN, specimens=SPECIMENS, ai=list(readers), lbc=lbc.version if lbc else "", statistics=store.statistics())

    @app.post("/api/settings")
    def settings(d: dict):
        diameter, diameter_lbc, rescreen = d.get("diameter"), d.get("diameter_lbc"), d.get("rescreen")
        need(all(v is None or 8 <= v <= 400 for v in (diameter, diameter_lbc)), "Диаметр ядра должен быть от 8 до 400 пикселей")
        need(isinstance(rescreen, int) and 10 <= rescreen <= 100, "Доля повторной проверки должна быть от 10 до 100%")
        store.save_settings(person(d.get("person")), dict(lab=str(d.get("lab", "")).strip()[:120], diameter=diameter, diameter_lbc=diameter_lbc, rescreen=rescreen,
                                                           demo=bool(d.get("demo"))))
        return {}

    @app.post("/api/calibrate")
    def calibrate(d: dict):
        who, diameter = person(d.get("person")), store.settings()["diameter"]
        cells = store.local_marks(engine.version, diameter)
        need(local.progress(cells)["ready"], "Для калибровки пока мало отметок")
        cal, text = local.calibrate(cells)
        if cal:
            looks = store.local_looks([c["case_id"] for c in cells])
            cal |= dict(model=engine.version, diameter=diameter, time=now(),
                        look=local.fit_look(looks) if len(looks) >= local.MIN_FIELDS else None)
            text = f"случаев {cal['cases']}, клеток {cal['cells']}, расхождение {100 * cal['error']:.1f} п. п."
        store.save_result(who, "калибровка", text, calibration=cal)
        return dict(ok=bool(cal), text=text)

    def train(who: str, cells: list[dict], parts: dict, diameter: float) -> None:
        out = tuned / "new"

        def tick():
            job["step"] += 1
            if job["stop"]:
                raise tune.Cancelled

        try:
            crops = []
            for fid in dict.fromkeys(c["field_id"] for c in cells):
                g = [c for c in cells if c["field_id"] == fid]
                crops += cut_cells(pixels(fid), g[0]["diameter"], [c["xy"] for c in g])
            crops, y = np.stack(crops), np.array([c["y"] for c in cells])
            case = np.array([c["case_id"] for c in cells])
            test = np.isin(case, parts["test"])
            before = worker.submit(engine.score, list(crops[test])).result()
            r = tune.run(engine.files, crops, y, test, engine.device, out, tick)
            score = tune.compare(y[test], before, r.pop("p"), case[test])
            looks = store.local_looks(list(set(case.tolist())))
            version = tune.save(out, tuned, engine.base, r | dict(look=local.fit_look(looks) if len(looks) >= local.MIN_FIELDS else None))
            result = dict(score, version=version, ok=score["low"] > 0 and score["after"] - score["before"] >= tune.MIN_GAIN, compared=engine.version, diameter=diameter, time=now(), train=int((~test).sum()),
                          test=int(test.sum()), test_changed=int(y[test].sum()), test_cases=len(np.unique(case[test])))
            store.save_result(who, "подстройка", f"{version}: AUC {score['before']:.3f} → {score['after']:.3f}", tuning=result)
            for old in tuned.glob("*-lab-*"):
                if old.name not in (version, engine.version):
                    shutil.rmtree(old, ignore_errors=True)
        except tune.Cancelled:
            job["error"] = "Подстройка остановлена"
        except Exception as e:
            traceback.print_exc()
            job["error"] = str(e) if isinstance(e, (Refused, ValueError)) else "Ошибка подстройки, подробности в окне программы"
        finally:
            shutil.rmtree(out, ignore_errors=True)
            job["on"] = False

    @app.post("/api/tune")
    def start_tuning(d: dict):
        who, s = person(d.get("person")), store.settings()
        need(not job["on"], "Подстройка уже идёт")
        cells = store.tune_marks(s["diameter"])
        need(tune.progress(cells)["ready"], "Для подстройки пока мало отметок")
        parts = tune.split_cases(cells, s["split"])
        for k in ("train", "test"):
            y = [c["y"] for c in cells if c["case_id"] in parts[k]]
            need(min(sum(y), len(y) - sum(y)) >= tune.MIN_TEST, "Изменённые клетки собраны в слишком малом числе случаев. Нужны ещё случаи")
        job.update(on=True, stop=False, error="", step=0, total=tune.STEPS * len(engine.files), began=time.time())
        store.save_result(who, "подстройка начата", f"клеток {len(cells)}", split=parts)
        trainer.submit(train, who, cells, parts, s["diameter"])
        return {}

    @app.post("/api/tune/stop")
    def stop_tuning(d: dict):
        person(d.get("person"))
        job["stop"] = True
        return {}

    @app.post("/api/model")
    def choose_model(d: dict):
        who, s = person(d.get("person")), store.settings()
        need(not job["on"], "Дождитесь конца подстройки")
        need(all(c["status"] != "анализ" for c in store.cases()), "Дождитесь конца анализа")
        version = None
        if d.get("tuned"):
            r = s["tuning"]
            need(r and r["ok"] and (tuned / r["version"]).exists(), "Нет новой модели, которая прошла проверку")
            need(same_scale(r["diameter"], s["diameter"]), "После подстройки сменился размер ядра. Подстройте модель заново")
            version = r["version"]
        worker.submit(engine.use, tuned / version if version else None).result()
        store.save_result(who, "модель", engine.version, model=version)
        return dict(model=engine.version)

    @app.get("/backup.zip")
    def full_copy():
        (data / "backups").mkdir(exist_ok=True)
        path = data / "backups" / f"full-{uuid.uuid4().hex}.zip"
        backup.full(data, path)
        return FileResponse(path, media_type="application/zip", filename=f"cytoshift-{now()[:10]}.zip",
                            background=BackgroundTask(path.unlink, missing_ok=True))

    @app.post("/api/scale/photo")
    async def scale_image(request: Request):
        _, scale_photo["rgb"], _ = await body(request)
        return png(scale_photo["rgb"])

    @app.post("/api/scale/measure")
    def scale_measure(d: dict):
        need(scale_photo, "Сначала загрузите снимок")
        return dict(diameter=measure_diameter(scale_photo["rgb"], d["x"], d["y"]))

    @app.post("/api/cases")
    def new_case(d: dict):
        number = str(d.get("number", "")).strip()
        need(re.fullmatch(r"[\w/.-]{1,30}", number) and re.search(r"\d", number),
             "В номере случая нужны цифры, без пробелов. Имя пациентки не вводите")
        need(d.get("specimen") in SPECIMENS, "Выберите тип материала")
        return dict(id=store.new_case(person(d.get("person")), number, d["specimen"], bool(d.get("risk"))))

    @app.post("/api/cases/{case_id}/fields")
    async def add_field(case_id: int, request: Request, name: str = "", who: str = ""):
        who = person(who)
        raw, rgb, fmt = await body(request)
        fid = store.add_field(who, case_id, name=Path(name).name[:80], sha=hashlib.sha256(raw).hexdigest(), format=fmt,
                              width=rgb.shape[1], height=rgb.shape[0])
        Image.fromarray(rgb).save(field_path(fid), compress_level=1)
        return dict(id=fid)

    @app.post("/api/cases/{case_id}/fields/{field_id}/remove")
    def remove_field(case_id: int, field_id: int, d: dict):
        store.remove_field(person(d.get("person")), case_id, field_id)
        field_path(field_id).unlink(missing_ok=True)
        return {}

    @app.post("/api/cases/{case_id}/analyse")
    def start(case_id: int, d: dict):
        who, c = person(d.get("person")), store.case(case_id)
        need(c["fields"], "Сначала загрузите снимки")
        if c["specimen"] not in readers:
            store.set_status(case_id, "на просмотре", who, only_from=("новый",))
            return {}
        reader, size = readers[c["specimen"]]
        diameter = store.settings()[size]
        need(diameter, f"Сначала укажите в настройках размер нормального ядра: {c['specimen']}")
        store.set_status(case_id, "анализ", who, only_from=("новый",), model=reader.version, diameter=diameter)
        worker.submit(analyse, case_id, who, diameter, reader)
        return {}

    @app.get("/api/cases/{case_id}")
    def case(case_id: int):
        return show_percents(store.case(case_id))

    @app.post("/api/cells/mark")
    def mark(d: dict):
        need(d.get("mark") in MARKS, "Неизвестная отметка")
        store.mark(person(d.get("person")), d["ids"], d["mark"])
        return {}

    @app.post("/api/cases/{case_id}/cells")
    def add_cell(case_id: int, d: dict):
        return dict(id=store.add_cell(person(d.get("person")), case_id, d["field_id"], d["x"], d["y"], "сомнительно"))

    @app.post("/api/cases/{case_id}/sign")
    def sign(case_id: int, d: dict):
        need(d.get("category") in CATEGORIES, "Выберите категорию")
        need(d.get("role") in ROLES, "Выберите роль")
        return dict(status=store.sign(person(d.get("person")), d["role"], case_id, d["category"], bool(d.get("glass")),
                                      str(d.get("comment", ""))[:2000]))

    @app.post("/api/cases/{case_id}/reopen")
    def reopen(case_id: int, d: dict):
        reason = str(d.get("reason", "")).strip()[:500]
        need(len(reason) >= 5, "Укажите причину исправления")
        store.reopen(person(d.get("person")), case_id, reason)
        return {}

    @app.get("/image/{field_id}")
    def image(field_id: int):
        need(field_path(field_id).exists(), "Снимок не найден")
        return FileResponse(field_path(field_id), media_type="image/png")

    @app.get("/cell/{case_id}/{cell_id}")
    def cell(case_id: int, cell_id: int):
        c = store.case(case_id)
        k = next((k for k in c["cells"] if k["id"] == cell_id), None)
        need(k, "Клетка не найдена")
        diameter = c["diameter"] or store.settings()["diameter" if c["specimen"] == SPECIMENS[0] else "diameter_lbc"] or 48
        return png(crop_square(pixels(k["field_id"]), k["x"], k["y"], round(CROP_PX * diameter / TARGET_NUC_PX))[0], 288)

    @app.get("/report/{case_id}")
    def report(case_id: int):
        c, lab = store.case(case_id), store.settings()["lab"]
        need(c["status"] == "готов", "Отчёт доступен после окончательного заключения")
        e = lambda v: html.escape(str(v))
        when = lambda x: e(x["time"].replace("T", " "))
        active = [x for x in c["signs"] if x["active"]]
        fixed = "".join(f"<p><b>Исправленный отчёт.</b> {when(x)}, {e(x['person'])}: {e(x['detail'])}</p>"
                        for x in c["log"] if x["action"] == "исправление")
        signs = "".join(f"<tr><td>{e(x['stage'])}<td>{e(x['category'])}<td>{e(x['person'])}, {e(x['role'])}<td>{when(x)}"
                        f"<td>{'да' if x['glass'] else 'нет'}<td>{e(x['comment'] or '—')}</tr>" for x in active)
        marked = [k for k in c["cells"] if k["mark"] in ("изменения", "сомнительно")]
        cells = "".join(f"<figure><img src='/cell/{case_id}/{k['id']}' alt=''><figcaption>{e(k['mark'])}</figcaption></figure>" for k in marked[:12])
        ai = (f"модель {e(c['model'])}, нормальное ядро {e(c['diameter'])} px. ИИ только отбирал клетки для просмотра"
              if c["model"] else "не применялся")
        return HTMLResponse(f"""<!doctype html><html lang="ru"><head><meta charset="utf-8"><title>Отчёт {e(c['number'])}</title>
<style>{REPORT_CSS}</style></head><body><h1>Цитологическое исследование шейки матки</h1><p>{e(lab or 'Лаборатория не указана')}</p>
<div class="warn"><b>Исследовательский прототип, не медицинское изделие.</b> Отчёт нельзя выдавать пациентке и использовать для лечения.</div>
{fixed}<p>Случай <b>{e(c['number'])}</b>, {e(c['specimen'])}, снимков: {len(c['fields'])}</p><div class="result">{e(active[-1]['category'])}</div>
<table><tr><th>Этап<th>Категория<th>Кто<th>Когда<th>Стекло под микроскопом<th>Комментарий</tr>{signs}</table>
{f'<h2>Отмеченные клетки: {len(marked)}</h2>{cells}' if marked else ''}
<p>ИИ: {ai}. Заключение дал человек. Просмотрены отдельные снимки, а не весь мазок.</p>
<button onclick="print()">Печать или PDF</button></body></html>""")

    @app.get("/export.csv")
    def export():
        rows = store.rows("""SELECT c.number AS случай, f.name AS снимок, k.x, k.y, k.p AS оценка_ии, k.source AS источник,
            k.mark AS отметка, k.person AS кто, c.model AS модель, c.diameter AS диаметр FROM cells k
            JOIN cases c ON c.id = k.case_id JOIN fields f ON f.id = k.field_id WHERE k.mark IS NOT NULL ORDER BY k.id""")
        need(rows, "Отметок пока нет")
        safe = lambda v: "'" + v if isinstance(v, str) and v[:1] in "=+-@" else v
        out = io.StringIO()
        w = csv.DictWriter(out, rows[0])
        w.writeheader()
        w.writerows({k: safe(v) for k, v in r.items()} for r in rows)
        return Response("﻿" + out.getvalue(), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": f"attachment; filename=cytoshift-{now()[:10]}.csv"})

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="models")
    ap.add_argument("--data", default="lab_data")
    ap.add_argument("--port", type=int, default=7870)
    ap.add_argument("--any-host", action="store_true", help="только для Colab")
    ap.add_argument("--restore", metavar="ФАЙЛ.zip", help="восстановить резервную копию в пустую папку --data")
    a = ap.parse_args()
    if a.restore:
        Path(a.data).mkdir(parents=True, exist_ok=True)
        print(f"Восстановлено в {a.data}, снимков: {backup.restore(Path(a.restore), Path(a.data))}")
        return
    if not Path(a.models, "demo.json").exists():
        raise SystemExit(f"Нет моделей в папке {a.models}. Скопируйте туда CytoShift/demo/models с Google Drive.")
    print("Загружаю модели…", flush=True)
    lbc = Engine(a.models, "lbc") if Path(a.models, "lbc.json").exists() else None
    app = create_app(Path(a.data), Engine(a.models), ["*"] if a.any_host else ["localhost", "127.0.0.1"], lbc)
    print(f"Откройте в браузере: http://localhost:{a.port}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
