# Model evaluation protocol

Compare models on the same held-out flights, dates, target definition and
eligibility rules. Differences in available weather or route references must
be reconciled before interpreting a score difference.

Report test population size, positive rate, ROC-AUC, PR-AUC and threshold-specific
precision, recall and confusion counts. Include coverage by airline, airport,
month and missing-weather status. Select thresholds using validation evidence;
do not optimize them on the final held-out test population.

The supplied tests check feature order, float32 numerical inputs, categorical
level restoration, invalid probabilities and release-manifest compatibility.
Their classifier adapters isolate inference contracts. They do not measure a
trained model's predictive quality, calibration or live MLflow availability.

Retrieve numerical evaluation results from the actual training runs. Record
the model URI, training run, feature version, split boundaries, library versions
and evaluation dataset identity alongside every published comparison.
