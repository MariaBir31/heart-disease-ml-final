# Heart Disease Predictor — Team 21

Web app for our Introduction to Machine Learning final exam.
It uses our best model from the project: **Random Forest (500 trees)**, trained on the
UCI Cleveland Heart Disease dataset. Test accuracy 0.85, 5-fold CV 0.809 ± 0.075.

## Files

| File | What it is |
|---|---|
| `app.py` | The Streamlit app: inputs, Predict button, prediction |
| `preprocessing.py` | The same preprocessing as our notebook (RiskScore, HR_percent, log, one-hot) |
| `model.joblib` | Saved model: Random Forest + fitted StandardScaler + column order |
| `train_model.py` | Script that trained and saved `model.joblib` (same steps as `Team_21_Week3_Modelling.ipynb`) |
| `processed.cleveland.data` | The dataset (needed only for `train_model.py`) |
| `requirements.txt` | Libraries with exact versions (scikit-learn 1.9.0, the version used to save the model) |

## Run locally (backup for the exam)

```
pip install -r requirements.txt
streamlit run app.py
```

---

# Инструкция по деплою (на русском)

## Шаг 1. Загрузить файлы в репозиторий
1. Откройте репозиторий `heart-disease-ml-final` на GitHub (он уже публичный).
2. **Add file → Upload files** → перетащите: `app.py`, `preprocessing.py`, `model.joblib`, `train_model.py`, `requirements.txt`, `README.md`.
3. ⚠️ `requirements.txt` в репозитории **заменится** новым. Это нужно: в старом стоит scikit-learn 1.10.0, а модель сохранена в 1.9.0, и со старым файлом приложение упадёт.
4. Внизу нажмите **Commit changes**.

Файлы Кирилла (`heart_disease_predictor.joblib`, его ноутбук) можно не удалять, они не мешают.

## Шаг 2. Деплой на Streamlit Community Cloud
1. Откройте **share.streamlit.io** → войдите через **GitHub** (аккаунт, у которого есть доступ к репозиторию).
2. **Create app** → **Deploy a public app from GitHub**.
3. Repository: `MariaBir31/heart-disease-ml-final`, Branch: `main`, Main file path: `app.py`.
4. **Advanced settings → Python version: 3.13** (на этой версии всё проверено).
5. **Deploy**. Первая сборка занимает 2–5 минут.
6. Скопируйте ссылку вида `https://....streamlit.app`, откройте её **на телефоне** и проверьте, что работает без входа.
7. Отправьте ссылку в задание преподавателя.

## Шаг 3. В день экзамена
- Откройте приложение **за 15–30 минут** до демо: бесплатные приложения «засыпают».
- Держите **запасной вариант**: на ноутбуке в папке с файлами выполнить `pip install -r requirements.txt`, потом `streamlit run app.py`.
