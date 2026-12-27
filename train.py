import joblib, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, make_scorer
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline

df = pd.read_csv("data/messages.csv")
own, ai = df[df.source != "ai"], df[df.source == "ai"]
if len(own) < 20:
    raise SystemExit("Add your own messages to data/messages.csv first (aim for 100+).")

split = GroupShuffleSplit(n_splits=1, test_size=0.4, random_state=42)
tr, te = next(split.split(own, groups=own.template_id))
train, test = pd.concat([own.iloc[tr], ai]), own.iloc[te]

def build(**kw):
    return make_pipeline(TfidfVectorizer(**kw),
                         LogisticRegression(max_iter=1000, class_weight="balanced"))

en = pd.read_csv("data/SMSSpamCollection", sep="\t", names=["label", "text"], quoting=3)
base = build().fit(en.text, en.label.map({"spam": "scam", "ham": "genuine"}))
print("BASELINE\n", classification_report(test.label, base.predict(test.text)))

models = {"word": build(ngram_range=(1, 2)),
          "char": build(analyzer="char_wb", ngram_range=(3, 5))}
scorer = make_scorer(f1_score, pos_label="scam")
scores = {n: cross_val_score(m, train.text, train.label, groups=train.template_id,
                             cv=GroupKFold(5), scoring=scorer).mean()
          for n, m in models.items()}
print(scores)

best = models[max(scores, key=scores.get)].fit(train.text, train.label)
pred = best.predict(test.text)
print("FINAL\n", classification_report(test.label, pred))
print(test[pred != test.label][["text", "label"]])
joblib.dump(best, "model.joblib")