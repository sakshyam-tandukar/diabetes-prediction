import pandas as pd
import numpy as np

def predict_diabetes(patient_input, artifact):
  model = artifact["model"]
  threshold = artifact["threshold"]
  features = artifact["features"]
  invalid_columns = artifact["invalid_zero_columns"]
  expected = set(features)
  provided = set(patient_input.keys())
  missing = expected - provided
  unexpected = provided - expected
  if missing: raise ValueError("Missing columns: {}".format(missing))
  if unexpected: raise ValueError("Unexpected columns: {}".format(unexpected))
  patient_input = pd.DataFrame(
      [patient_input], columns=features
  )
  patient_input = patient_input.apply(pd.to_numeric, errors="raise")
  if patient_input.lt(0).any().any(): raise ValueError("Negative values are not allowed.")
  if np.isinf(patient_input).any().any(): raise ValueError("Invalid values")
  for column in invalid_columns:
    patient_input.loc[patient_input[column] == 0, column] = np.nan
  probability = float(model.predict_proba(patient_input)[0, 1])
  prediction = int(probability >= threshold)
  return {
    "probability": probability,
    "prediction": prediction,
    "threshold": threshold
  }