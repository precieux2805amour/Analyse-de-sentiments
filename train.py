import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
import joblib

# ── Chargement ──────────────────────────────────────────────
df = pd.read_csv("dataset_final_fr.csv").dropna()
print(f"Total : {len(df)} exemples")
print(df["label"].value_counts())

X = df["text"]
y = df["label"]

# ── Split train/test ────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain : {len(X_train)} | Test : {len(X_test)}")

# ── Vectorisation TF-IDF ────────────────────────────────────
vectorizer = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    min_df=2
)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec  = vectorizer.transform(X_test)

# ── Entraînement ────────────────────────────────────────────
print("\nEntraînement en cours...")
model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    C=1.0,
    solver="lbfgs",
    multi_class="multinomial"
)
model.fit(X_train_vec, y_train)

# ── Évaluation ──────────────────────────────────────────────
y_pred = model.predict(X_test_vec)
print("\n── Résultats ──")
print(classification_report(y_test, y_pred))

# ── Sauvegarde ──────────────────────────────────────────────
joblib.dump(model, "modele_sentiment.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")
print("\nModèle sauvegardé !")
print("  → modele_sentiment.pkl")
print("  → vectorizer.pkl")