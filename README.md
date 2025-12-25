# PINN (SIRD) в DeepXDE + LLM-агент для тюнинга по документации

Этот проект представлен ноутбуком `PINN_DeepXDE_agent_docs_tuner.ipynb` и объединяет:

1) **PINN-инверсную задачу SIRD** в библиотеке **DeepXDE** (backend: PyTorch): по временным рядам `S, I, D, R` оцениваются параметры модели `α, β, γ`.

2) **LLM-помощника по DeepXDE**, который отвечает на вопросы и даёт рекомендации **с опорой на ReadTheDocs** (краулер → TF‑IDF индекс → выбор релевантных фрагментов → запрос в LLM).

3) **Агент‑тюнер**: вы передаёте компактный JSON со статусом обучения (лоссы по компонентам, метрики train/test, параметры), а агент предлагает правки (lr/iterations/loss_weights/callbacks) и выдаёт `next_run_config`.

---

## Что внутри ноутбука

### A) PINN SIRD (инверсная постановка)
- Читает данные из CSV `вторая_волна.csv`
- Берёт первые `T=299` точек и обучается на `x_train=190`
- Нормализует выходы **min–max** по всей серии `T`
- Определяет систему SIRD через резидуалы PDE в терминах нормализованных выходов сети
- Ищет параметры `α, β, γ` через `dde.Variable(...)` и `external_trainable_variables=[alpha,beta,gamma]`
- Обучает сеть (Adam), опционально можно добавить L‑BFGS
- Сохраняет предсказание в `pinn_pred_deepxde.csv` и строит графики сравнений

### B) LLM-агент по документации DeepXDE
- Краулер страниц `https://deepxde.readthedocs.io/` (версия задаётся переменной окружения)
- Кэширует страницы в `.cache/deepxde_docs`
- Делит текст на чанки, строит простой TF‑IDF индекс
- Функция `answer_from_docs(question)`:
  - извлекает релевантные чанки;
  - отправляет их в LLM;
  - просит ответ с указанием источников (URL).

### C) Агент‑тюнер
- `collect_pinn_state(...)` собирает JSON состояния:
  - подписи компонент лосса (`loss.labels`),
  - последние значения и тренд,
  - MAE/RMSE на train/test,
  - метрики пика `I(t)` (амплитуда/время/площадь),
  - текущая конфигурация (lr/iterations/loss_weights) и параметры `α,β,γ`.
- `tuning_advice(state)`:
  - подтягивает тематические выдержки из документации,
  - просит LLM вернуть **строго валидный JSON** с рекомендациями и `next_run_config`.

---

## Требования

### Python
Рекомендуется Python 3.10+.

### Библиотеки
Минимально необходимы:
- `deepxde`
- `torch` (как backend для DeepXDE)
- `numpy`, `pandas`, `matplotlib`
- `requests`, `beautifulsoup4` (краулер документации)
- `pydantic`, `python-dotenv`
- (опционально) `openai` — если используете официальный клиент; в ноутбуке есть HTTP‑обёртка под OpenAI‑compatible API

Установка (pip):
```bash
pip install deepxde torch numpy pandas matplotlib requests beautifulsoup4 pydantic python-dotenv openai
```

---

## Данные

Ожидается файл `вторая_волна.csv` в корне проекта (или рядом с ноутбуком).

Ожидаемые колонки:
- `t` (или `Unnamed: 0`, который переименуется в `t`)
- `S`, `I`, `D`, `R`

---

## Конфигурация окружения (LLM)

Ноутбук работает с **OpenAI-compatible** endpoint (например, LiteLLM proxy).

Переменные окружения:
- `LITELLM_BASE_URL` — базовый URL, например `http://<host>:<port>/v1`
- `LITELLM_API_KEY` — токен доступа (не храните в ноутбуке/репозитории)
- `MODEL_NAME` — имя модели на вашей стороне (пример: `qwen3-32b`)
- `DEEPXDE_DOC_VERSION` — версия доков DeepXDE: `stable` / `latest` / `vX.Y.Z`

Пример `.env`:
```dotenv
LITELLM_BASE_URL=http://localhost:4000/v1
LITELLM_API_KEY=***YOUR_KEY***
MODEL_NAME=qwen3-32b
DEEPXDE_DOC_VERSION=stable
```

> Примечание по безопасности: не коммитьте ключи в git. Рекомендуется хранить их в `.env`, а `.env` добавить в `.gitignore`.

---

## Как запустить

1) Откройте `PINN_DeepXDE_agent_docs_tuner.ipynb` в Jupyter/Colab.
2) Запустите блок установки зависимостей (если требуется).
3) Убедитесь, что backend задан **до импорта DeepXDE**:
   - `os.environ["DDE_BACKEND"] = "pytorch"`
4) Запустите блок чтения данных и обучения PINN.
5) После обучения:
   - получите `pinn_pred_deepxde.csv`,
   - посмотрите графики (data vs pred, train/test split),
   - при необходимости включите этап L‑BFGS.

6) (Опционально) Запустите блоки краулера/индексации документации и используйте:
   - `answer_from_docs("...")`

7) (Опционально) Запустите тюнер:
   - сформируйте `state = collect_pinn_state(...)`
   - `advice = tuning_advice(state)`
   - `print_advice(advice)`

---

## Выходные артефакты

В ходе работы могут появляться:
- `pinn_pred_deepxde.csv` — предсказанные `S,I,D,R` на всей сетке `t`
- `variables.dat` — лог значений `α,β,γ` (callback `VariableValue`)
- графики/логи DeepXDE (`dde.saveplot(...)`)
- `.cache/deepxde_docs/` — кэш страниц документации

---


## Типовые проблемы

- **DeepXDE выбрал не тот backend:** убедитесь, что `os.environ["DDE_BACKEND"]="pytorch"` выполняется *до* `import deepxde`.
- **LLM не отвечает / 401:** проверьте `LITELLM_BASE_URL` и `LITELLM_API_KEY`.
- **Краулер медленный или без интернета:** уменьшите `max_pages`, либо используйте уже заполненный `.cache/deepxde_docs`.
- **Несоответствие длины `loss_weights`:** полезно держать assert:
  - `len(loss_weights) == pde_count + len(bcs)`

---
