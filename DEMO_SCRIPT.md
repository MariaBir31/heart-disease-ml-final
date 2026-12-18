# Demo script — 3 minutes (Team 21)

Every member speaks. Before you start: app open in the browser, sidebar visible.

## 0:00–0:30 · The problem — Mariya
> "Our app predicts whether a patient has heart disease from standard clinical and exercise-test data. The model was trained on the UCI Cleveland Heart Disease dataset: 297 patients after cleaning, 13 features like age, blood pressure, cholesterol, max heart rate and the thallium stress test. The original target had 5 levels, so we made it binary: heart disease or no heart disease."

## 0:30–1:00 · The model — Kirill
> "We use our best model from the project, a Random Forest with 500 trees. On the test set of 60 patients it has 0.85 accuracy, and 5-fold cross-validation gives 0.809. It finds 79% of sick patients. The app loads the saved model from a joblib file, so it is not retrained, and it applies exactly the same preprocessing as our notebook."

## 1:00–2:00 · Live demo — Mariya
1. Click **High-risk patient (sick)** → **Predict**.
> "This is a real patient from our test set: a 58-year-old man with no typical chest pain, exercise-induced angina, ST depression of 3, two blocked vessels and a reversible defect on the thallium test. The model predicts heart disease with 99%: 494 of the 500 trees voted for disease. That's correct."

2. Click **Low-risk patient (healthy)** → **Predict**.
> "Now a 50-year-old woman with a normal thallium test, no blocked vessels and a high max heart rate of 162. The model predicts no heart disease, only 3%. Also correct."

3. (If time) Change **thal** to *7 – Reversible defect* → **Predict**, and show that the probability goes up.
> "If we change only the thallium test to a reversible defect, the probability rises from 3% to about 25%, because thal is our strongest feature."

## 2:00–3:00 · Wrap up — Adilkhan
> "One thing the model does well: it is very confident and correct on clear cases, and it has few false alarms, only 3 of 32 healthy patients in the test set.
> One limitation: it misses some sick patients with mixed signals."

Click **Borderline patient (sick, missed)** → **Predict**.
> "This patient really has heart disease: three blocked vessels. But the stress ECG is normal, so the model gives 48%, just below the 0.50 cutoff, and predicts healthy. To catch such patients, we would lower the threshold, chosen with cross-validation, accepting a few more false alarms."

---

# Likely questions about the app

**How does the app work?**
> "The user enters 13 values. The app turns them into the same 20 features as in training: RiskScore, HR_percent, log of cholesterol and oldpeak, one-hot encoding. Then it scales the numeric features with the saved scaler, and the saved Random Forest predicts."

**Is the model retrained when I click Predict?**
> "No. The model is loaded once from model.joblib. Training happened only once, in train_model.py, with the same steps as our notebook."

**What does the percentage mean?**
> "It's the share of the 500 trees that voted for heart disease. If it's 50% or more, the prediction is heart disease."

**Why is the scaler saved too?**
> "New patients must be scaled with the mean and standard deviation of the training set, exactly like the test set in our notebook. Otherwise the inputs would be on a different scale."

**Why do you ask for cholesterol if it's a weak feature?**
> "It's still one of the model's inputs, and it's used in RiskScore. It's weak on its own, but the model can combine it with other features."

**What if the internet fails?**
> "We run the same app locally with `streamlit run app.py`."

**Why scikit-learn 1.9.0 in requirements.txt?**
> "The model was saved with 1.9.0. A different version may fail to load it or give different results."

**Is it a medical diagnosis tool?**
> "No, it's an educational project. A real tool would need much more data and clinical testing."
