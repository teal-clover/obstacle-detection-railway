from pathlib import Path

import pandas as pd
from matplotlib import pyplot as plt

# Load CSV
csv_path = Path("./assets/res.csv")
results = pd.read_csv(csv_path)
epochs = results["epoch"]
precision = results["metrics/precision(M)"]
recall = results["metrics/recall(M)"]

plt.plot(epochs, precision, epochs, recall)
plt.legend(["precision", "recall"])
plt.show()
