# ДЗ 3. LoRA: учим Qwen3.5-0.8B вызывать инструменты

**ФИО:** `Галайда Матвей Константинович`  
**Группа:** `М05-601а`  
**Адаптер:** https://huggingface.co/CobhamBoss/qwen3.5-0.8b-tools-lora

## Что в репозитории

- `train.ipynb` — обучение и эксперименты (Colab, T4).
- `predict.py` — генерация вызовов; `--adapter none` даёт базовую модель.
- `requirements.txt` — закреплённые версии библиотек.
- `experiments.csv` — сравнение вариантов адаптеров.
- `report.md` — отчёт.
- `test_answers_base.jsonl`, `test_answers.jsonl` — ответы на тест.
- `score.py` — метрика из материалов задания.

Данные и веса базовой модели в репозиторий не входят. Положите рядом с ноутбуком:

```text
data/train.jsonl
data/dev.jsonl
data/test_inputs.jsonl
```

## Обучение

Откройте `train.ipynb` в Google Colab, включите GPU T4 и последовательно выполните ячейки. Ноутбук:

1. ставит зависимости из `requirements.txt`;
2. измеряет базовую модель на dev (zero-shot и 3-shot) и сохраняет `test_answers_base.jsonl`;
3. добавляет к train синтетические примеры с пустым ответом;
4. обучает варианты LoRA/QLoRA на подвыборке и пишет `experiments.csv`;
5. обучает итоговый адаптер на всём train и сохраняет его в `adapters/adapter_final`;
6. считает dev-метрику и сохраняет `test_answers.jsonl`.

Команда для обучения — выполнить ноутбук в Colab (`Runtime → Run all`) или ячейки по порядку. Для полного прогона из терминала:

```bash
jupyter nbconvert --to notebook --execute train.ipynb --inplace
```

Ноутбук сам устанавливает зависимости первой ячейкой.

## Предсказания

```bash
pip install -r requirements.txt

# базовая модель, zero-shot
python predict.py --adapter none \
  --input data/test_inputs.jsonl \
  --output test_answers_base.jsonl

# итоговый адаптер (локальная папка или id на Hugging Face Hub)
python predict.py --adapter CobhamBoss/qwen3.5-0.8b-tools-lora \
  --input data/test_inputs.jsonl \
  --output test_answers.jsonl
```

Финальный адаптер — обычная LoRA, поэтому `--load-in-4bit` не нужен.

Проверка на dev:

```bash
python predict.py --adapter CobhamBoss/qwen3.5-0.8b-tools-lora \
  --input data/dev.jsonl --output dev_answers.jsonl
python score.py --pred dev_answers.jsonl --ref data/dev.jsonl --errors errors.jsonl
```

Генерация жадная (`do_sample=False`), seed фиксирован, поэтому ответы воспроизводятся на T4.

## Данные

`train.jsonl`, `dev.jsonl`, `test_inputs.jsonl` — из материалов курса (Salesforce/xlam-function-calling-60k, CC BY 4.0). Используется только `train.jsonl`; синтетические примеры строятся из него же.

## Помощь ИИ

При подготовке использовался ассистент для написания кода, проверки API библиотек и оформления. Все запуски и цифры — из ноутбука `train.ipynb`; это отражено в `report.md`.
