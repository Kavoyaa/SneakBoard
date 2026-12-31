
import os
import glob
import numpy as np
import librosa
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from extractor import SR, describe

DATA = "triggers"
TOLERANCE = 1.1

X, y, groups = [], [], []

# Load clips from each trigger folder
for label in os.listdir(DATA):
    folder = os.path.join(DATA, label)

    if not os.path.isdir(folder):
        continue

    for path in glob.glob(os.path.join(folder, "*.wav")):
        filename = os.path.basename(path)

        try:
            audio, _ = librosa.load(path, sr=SR)
            X.append(describe(audio))
            y.append(label)

            # Clips sharing the same timestamp belong
            # to the same original recording.
            groups.append(filename.split("_")[0])

        except Exception as e:
            print("Skipping:", path, e)

X = np.array(X)
y = np.array(y)
groups = np.array(groups)

print("Total samples:", len(X))
print("Classes:", np.unique(y))

# Split by original recording group
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

# Standardize using training data only
scaler = StandardScaler().fit(X_train)

X_train = scaler.transform(X_train)
X_test = scaler.transform(X_test)

# Train the nearest-neighbor model
model = NearestNeighbors(n_neighbors=1).fit(X_train)

# Calculate class-specific distance thresholds
limits = {}

for label in np.unique(y_train):

    own = X_train[y_train == label]

    if len(own) < 2:
        raise ValueError(
            f"Not enough training samples for {label}"
        )

    distances, _ = NearestNeighbors(
        n_neighbors=2
    ).fit(own).kneighbors(own)

    limits[label] = (
        np.percentile(distances[:, 1], 95)
        * TOLERANCE
    )

# Predict using the same threshold logic as SneakBoard
distances, indices = model.kneighbors(X_test)

predictions = []

for distance, index in zip(distances[:, 0], indices[:, 0]):

    label = y_train[index]

    if distance <= limits[label]:
        predictions.append(label)
    else:
        predictions.append("Unknown")

predictions = np.array(predictions)

# Performance
print("\nAccuracy:", accuracy_score(y_test, predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    labels=list(np.unique(y)),
    zero_division=0
))

# Confusion matrix, including rejected sounds
class_names = list(np.unique(y)) + ["Unknown"]

cm = confusion_matrix(
    y_test,
    predictions,
    labels=class_names
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

disp.plot(cmap="Purples", values_format="d")
plt.title("SneakBoard - Confusion Matrix")
plt.tight_layout()
plt.show()
