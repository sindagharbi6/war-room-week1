
from sklearn.datasets import fetch_california_housing  # type: ignore

data = fetch_california_housing(as_frame=True)
df = data.frame
df.to_csv("california_housing_raw.csv", index=False)

print("Dataset generated: california_housing_raw.csv")
