import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

data = pd.read_csv(
    "Data2.txt",
    sep=r"\s+",
    header=None,
    names=["longitude", "latitude", "gravity_anomaly"]
)

long = data["longitude"].to_numpy()
lat = data["latitude"].to_numpy()
grav = data["gravity_anomaly"].to_numpy()

fig, ax = plt.subplots(figsize=(10, 7))

plot = ax.scatter(long, lat, c=grav, cmap="seismic", s=5)

fig.colorbar(plot, ax=ax, label="Gravity anomaly (mGal)")

ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.set_title("Original Gravity Measurements")

plt.show()