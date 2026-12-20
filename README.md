# Проект 47 · MoE в causal Transformer

Python 3.12, CPU. Запуск из корня проекта

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python check.py
python experiment.py
```

[Текст Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) включён в архив. Сохраняйте переводы строк LF. Скрипт проверяет SHA-256. Первые 90% текста используются для обучения, остальные для валидации.

Один pre-LN блок с causal attention (4 головы, d=32), контекст 32 символа. Каждый токен попадает в один FFN 32→64→32. Скрипт меняет порядок конфигураций между seed и перезаписывает results.json после всех девяти запусков. Время зависит от CPU.

- curve — validation cross-entropy на шагах 0, 100, …, 1000.
- shares — доли назначений на валидации после обучения.
- seconds — суммарное время шагов обучения без валидации и подготовки окон.
- total и active — все параметры и параметры с одним активным экспертом на токен.

check.py проверяет причинность, сумму долей и прохождение градиентов. В legacy/ сохранена первоначальная версия для истории. Для новой работы она не нужна.
