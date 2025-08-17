from pathlib import Path
import numpy as np, joblib, matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

def main():
    # 1) Load dataset
    X, y = load_iris(return_X_y=True, as_frame=True)

    # 2) Split data
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # 3) Create pipeline (scaler + logistic regression)
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    pipe.fit(Xtr, ytr)

    # 4) Evaluate
    ypred = pipe.predict(Xte)
    print(f"Accuracy: {accuracy_score(yte, ypred):.3f}")
    print(classification_report(yte, ypred))

    # 5) Save results
    Path("artifacts").mkdir(exist_ok=True)
    Path("runs").mkdir(exist_ok=True)

    cm = confusion_matrix(yte, ypred)
    fig, ax = plt.subplots()
    ax.imshow(cm)
    ax.set_title("Confusion Matrix"); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, int(v), ha="center", va="center")
    fig.tight_layout(); fig.savefig("artifacts/confusion_matrix.png")

    joblib.dump(pipe, "runs/model.joblib")
    print("Saved artifacts/confusion_matrix.png and runs/model.joblib")

if __name__ == "__main__":
    main()
