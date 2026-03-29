import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

X, y = make_moons(noise=0.25, random_state=42)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

model = MLPClassifier(
    hidden_layer_sizes=(16, 8),
    activation="relu",
    solver="adam",
    max_iter=2000,
    random_state=42
)

model.fit(X_train, y_train)


y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred)

print("Accuracy modelu:", accuracy)
print("\nRaport klasyfikacji:")
print(report)



plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)
plt.xlabel("Predykcja")
plt.ylabel("Rzeczywista klasa")
plt.title("Macierz pomyłek – MLP (make_moons)")
plt.show()



activations = ["logistic", "tanh", "relu"]
results = {}

print("\nPorównanie funkcji aktywacji:\n")

for act in activations:
    clf = MLPClassifier(
        hidden_layer_sizes=(16, 8),
        activation=act,
        solver="adam",
        max_iter=2000,
        random_state=42
    )

    clf.fit(X_train, y_train)
    y_pred_act = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred_act)

    results[act] = acc
    print(f"Funkcja aktywacji: {act} -> Accuracy: {acc:.4f}")

print("\nPodsumowanie:")
for act, acc in results.items():
    print(f"{act}: {acc:.4f}")
