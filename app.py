from __future__ import annotations

import html
import json
import os
from pathlib import Path

try:
    import spaces
except ImportError:
    spaces = None

import gradio as gr
import matplotlib
import numpy as np
import torch
from PIL import Image

from src.evaluate import ensemble_logit, sigmoid
from src.explain import gradcam
from src.prepare import CROP_PX, TARGET_NUC_PX, crop_square, resize
from src.train import load_checkpoint, predict

HERE = Path(__file__).parent
MODELS = HERE / "models"
EXAMPLES = HERE / "examples"
MAX_PIXELS = 40_000_000
DEVICE = "cuda" if os.environ.get("SPACES_ZERO_GPU") else "cpu"
on_gpu = spaces.GPU(duration=15) if spaces else (lambda f: f)

NAME = {"sipakmed": "SIPaKMeD (Греция)", "cric": "CRIC (Бразилия)", "both": "Оба набора"}
CHOICES = [(name, run) for run, name in NAME.items()]

settings = json.loads((MODELS / "demo.json").read_text(encoding="utf-8"))
models = {run: [load_checkpoint(MODELS / f, DEVICE) for f in s["files"]] for run, s in settings.items()}


def make_crop(image: np.ndarray, point, diameter: float) -> np.ndarray:
    h, w = image.shape[:2]
    x, y = point or (w / 2, h / 2)
    scale = TARGET_NUC_PX / diameter
    if h * w * scale ** 2 > MAX_PIXELS:
        raise gr.Error("Снимок слишком большой для такого размера ядра. Обрежьте снимок или проверьте размер.")
    return crop_square(resize(image, scale), x * scale, y * scale, CROP_PX)[0]


def to_tensor(crop: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(crop.copy()).permute(2, 0, 1)[None]


def ask(run: str, crop: np.ndarray) -> float:
    x = to_tensor(crop)
    logits = [predict(m, x, ck["cfg"], DEVICE) / t for (m, ck), t in zip(models[run], settings[run]["temperature"])]
    return float(ensemble_logit(logits)[0])


def heatmap(run: str, crop: np.ndarray, logit: float) -> np.ndarray:
    x, total = to_tensor(crop), 0
    for model, ck in models[run]:
        cam = gradcam(model, x, ck["cfg"], DEVICE, sign=1.0 if logit >= 0 else -1.0)[1][0]
        total = total + cam / max(cam.max(), 1e-9)
    cam = (total / max(total.max(), 1e-9))[..., None]
    color = matplotlib.colormaps["YlOrRd"](cam[..., 0])[..., :3] * 255
    return (crop * (1 - 0.7 * cam) + color * 0.7 * cam).astype(np.uint8)


@on_gpu
def compute(run: str, crop: np.ndarray) -> tuple[dict, np.ndarray]:
    logits = {r: ask(r, crop) for r in models}
    return logits, heatmap(run, crop, logits[run])


def enlarge(image: np.ndarray) -> Image.Image:
    return Image.fromarray(image).resize((384, 384), Image.Resampling.BICUBIC)


def describe(run: str, logit: float) -> dict:
    return dict(answer="Изменения" if logit >= 0 else "Норма", p=float(sigmoid(logit)),
                refer=abs(logit) < settings[run]["cut"])


def verdict_html(run: str, r: dict) -> str:
    if r["refer"]:
        flag = "<div class='flag refer'>⚠ Показать цитологу: модель не уверена</div>"
    else:
        flag = "<div class='flag'>Уверенность выше порога, но на снимках другой лаборатории ответ всё равно может быть неверным</div>"
    return (f"<div class='verdict'><div class='by'>Модель обучена на: {html.escape(NAME[run])}</div>"
            f"<div class='answer'>{r['answer']}</div>"
            f"<div>Вероятность изменений: <b>{r['p']:.0%}</b></div>{flag}</div>")


def table_html(results: dict, selected: str) -> str:
    rows = "".join(
        f"<tr class='{'on' if run == selected else ''}'><td>{html.escape(NAME[run])}</td><td>{r['answer']}</td>"
        f"<td>{r['p']:.0%}</td><td>{'⚠ да' if r['refer'] else 'нет'}</td></tr>" for run, r in results.items())
    return ("<table class='compare'><thead><tr><th>Модель обучена на</th><th>Ответ</th><th>Вероятность изменений</th>"
            f"<th>К цитологу</th></tr></thead><tbody>{rows}</tbody></table>")


def analyse(image, point, run, diameter):
    if image is None:
        return "<div class='verdict'>Загрузите снимок или выберите пример ниже.</div>", None, None, ""
    if not diameter or diameter < 4:
        raise gr.Error("Размер ядра должен быть не меньше 4 пикселей.")
    if point is None and max(image.shape[:2]) * TARGET_NUC_PX / diameter > 2 * CROP_PX:
        return "<div class='verdict'>На снимке много клеток. Нажмите на ядро той, которую нужно проверить.</div>", None, None, ""
    crop = make_crop(image, point, float(diameter))
    logits, picture = compute(run, crop)
    results = {r: describe(r, z) for r, z in logits.items()}
    return (verdict_html(run, results[run]), enlarge(crop), enlarge(picture),
            table_html(results, run))


def new_image(image, run, diameter):
    return (None, *analyse(image, None, run, diameter))


def new_point(image, run, diameter, event: gr.SelectData):
    point = tuple(event.index)
    return (point, *analyse(image, point, run, diameter))


def open_example(event: gr.SelectData):
    item = examples[event.index]
    return np.asarray(Image.open(EXAMPLES / item["file"]).convert("RGB")), TARGET_NUC_PX


examples = json.loads((EXAMPLES / "examples.json").read_text(encoding="utf-8"))

CSS = """
#photo img {width: 100%; height: 100%; object-fit: contain}
#cells .grid-wrap {max-height: none}
.verdict {padding: 16px; border: 1px solid var(--border-color-primary); border-radius: 8px}
.verdict .by {color: var(--body-text-color-subdued); font-size: 14px}
.verdict .answer {font-size: 32px; font-weight: 600; line-height: 1.3}
.verdict .flag {margin-top: 12px; padding-left: 10px; border-left: 3px solid var(--border-color-primary)}
.verdict .flag.refer {border-left-color: #d97706; font-weight: 600}
.compare {width: 100%; border-collapse: collapse}
.compare th, .compare td {padding: 8px; text-align: left; border-bottom: 1px solid var(--border-color-primary)}
.compare tr.on td {font-weight: 600}
"""

INTRO = """
# CytoShift

Модель делит клетки из мазка шейки матки на «норма» и «изменения». Одну и ту же клетку оценивают модели, обученные на данных
разных лабораторий: их ответы могут сильно расходиться.

**Это учебный исследовательский проект, а не медицинское изделие. Результат нельзя использовать для диагностики.**
"""

HELP = """
1. Загрузите снимок или выберите пример.
2. Нажмите на ядро клетки. Если на снимке одна клетка по центру, нажимать не нужно.
   Нажимайте только на ядра клеток эпителия: на эритроцитах и лейкоцитах ответ не имеет смысла.
3. Укажите, сколько пикселей занимает ядро **обычной здоровой** клетки на этом снимке, а не той, которую проверяете.
   Так модель узнаёт масштаб. Для примеров размер подставляется сам, для исходных снимков CRIC он равен 25,
   Herlev — 32, SIPaKMeD — 45.

Лучше загружать PNG, TIFF или BMP. Сжатие JPEG и WebP может заметно изменить ответ модели.

Не загружайте снимки с именем или другими данными пациентки.
"""

ABOUT = """
Каждый ответ — среднее трёх моделей EfficientNet-B0 с калибровкой на своих данных. «К цитологу» попадают клетки, в которых модель
уверена меньше, чем в 80% клеток своей проверочной выборки. На чужих данных этот порог работает хуже. Тепловая карта Grad-CAM грубая:
она показывает область, а не причину ответа.

Примеры: тестовые клетки CRIC Cervix, вырезаны и приведены к общему масштабу
([Rezende et al., 2021](https://doi.org/10.6084/m9.figshare.c.4960286), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
В подписи сначала стоит класс по разметке. «Своя» модель обучена на CRIC, «чужая» — на SIPaKMeD.
Примеры подобраны, чтобы показать разные случаи; по ним нельзя судить о точности.

[Код проекта](https://github.com/NargizaAlieva/cytoshift)
"""

with gr.Blocks(title="CytoShift") as demo:
    gr.Markdown(INTRO)
    point = gr.State(None)
    with gr.Row():
        with gr.Column():
            image = gr.Image(label="Снимок: нажмите на ядро клетки", type="numpy", image_mode="RGB", format="png",
                             sources=["upload", "clipboard"], height=360, elem_id="photo")
            run = gr.Radio(CHOICES, value="sipakmed", label="Модель обучена на")
            diameter = gr.Number(TARGET_NUC_PX, label="Диаметр ядра обычной здоровой клетки, пикселей", minimum=4)
            with gr.Accordion("Как пользоваться", open=False):
                gr.Markdown(HELP)
        with gr.Column():
            verdict = gr.HTML(analyse(None, None, None, None)[0])
            with gr.Row():
                seen = gr.Image(label="Что видит модель", interactive=False, buttons=[])
                cam = gr.Image(label="Что важно для ответа", interactive=False, buttons=[])
            table = gr.HTML()
    gallery = gr.Gallery([(str(EXAMPLES / e["file"]), e["title"]) for e in examples], label="Примеры из CRIC",
                         columns=3, height=None, elem_id="cells", allow_preview=False, object_fit="contain", buttons=[])
    gr.Markdown(ABOUT)

    result = [verdict, seen, cam, table]
    image.change(new_image, [image, run, diameter], [point, *result])
    image.select(new_point, [image, run, diameter], [point, *result])
    run.change(analyse, [image, point, run, diameter], result)
    diameter.change(analyse, [image, point, run, diameter], result)
    gallery.select(open_example, None, [image, diameter])

if __name__ == "__main__":
    demo.launch(css=CSS)
