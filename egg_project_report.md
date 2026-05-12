# Dragon Egg Species Classification Project

## 1. Data Exploration

The dataset contains 500 dragon eggs with the following features:
- `SPEC`: target species label (`Dragon`, `Wyvern`, `Hydra`)
- `MASS`: egg mass in kilograms
- `VOL`: egg volume in litres
- `AGE`: age in days since laying
- `NEST`: habitat type (`Volcanic`, `Forest`, `Mountain`, `Coastal`, `Swamp`)
- `SPOT`: number of visible shell spots
- `TEMP`: surface temperature in centigrade

The analysis also generates visualizations saved in the `plots/` directory:
- `species_distribution.png`
- `nest_distribution.png`
- `mass_vs_volume.png`
- `spot_vs_mass.png`
- `feature_correlation.png`

### Key observations
- Class imbalance exists: `Hydra` is the largest class, `Dragon` is the smallest.
- The dataset includes a typo in `NEST` (`Swampp` instead of `Swamp`).
- Some rows contain physically impossible measurements: zero or negative mass/volume.
- There is a duplicate target column `SPC` that matches `SPEC`; it was dropped.

## 2. Feature Selection and Engineering

### Variables chosen for modeling
- `MASS`, `VOL`, `AGE`, `SPOT`, `TEMP` are the natural predictors based on the egg data.
- `NEST` is included as a categorical habitat feature because species distribution often depends on environment.

### Transformations applied
- `DENSITY = MASS / VOL`
  - This combination encodes the physical relationship between mass and volume.
  - Density is important because different dragon species may hatch from eggs with different shell/substance ratios.
- Log transforms (`LOG_MASS`, `LOG_VOL`, `LOG_AGE`, `LOG_SPOT`)
  - These help handle skewed numeric distributions and reduce the influence of very large values.

### Data cleaning decisions
- Removed invalid eggs where `MASS <= 0` or `VOL <= 0`.
  - This is justified by real-world physical constraints: mass and volume cannot be zero or negative.
  - Removing these examples improves model reliability and avoids misleading feature engineering.
- Corrected the nest typo `Swampp` to `Swamp` for consistent categorical encoding.

## 3. Model Construction

### Chosen algorithm
- Logistic regression with a One-vs-Rest multiclass strategy.
- Reasoning:
  - The project instructions explicitly recommend logistic regression or related methods.
  - Logistic regression is interpretable and works well for this medium-sized tabular dataset.
  - One-vs-Rest handles the three-species multiclass target cleanly.

### Preprocessing pipeline
- Numeric features were median-imputed and standardized.
- `NEST` was one-hot encoded with `drop='first'`.

### Train/validation/test split
- 60% training, 20% validation, 20% test
- Stratified split preserved the class balance across sets.

## 4. Model Evaluation

### Final hold-out results
- Test accuracy: **0.7579** (approximately 75.8%)

### Confusion matrix on the test set
- `Dragon` is the hardest class to predict correctly, likely because it is the smallest class.
- `Hydra` is the easiest class for the model, with strong precision and recall.

### Classification report
- `Dragon`: lower recall than the other species
- `Hydra`: best recall, strong overall performance
- `Wyvern`: good precision and recall but some confusion remains

### Strengths and weaknesses
- Strengths:
  - The model uses interpretable coefficients.
  - Performance is solid given three classes and real-world measurement noise.
  - Engineered density and log-transform features improve classification.
- Weaknesses:
  - `Dragon` predictions are still the weakest, reflecting class imbalance and overlap with other species.
  - Temperature and age are less predictive than mass/volume and nest type.

## 5. Interpretation

### Most important features
- `SPOT` is highly informative, especially for distinguishing `Wyvern` and `Dragon`.
- `VOL` and `DENSITY` are strong predictors for species identity.
- `NEST` categories are also important, meaning habitat information contributes to species prediction.

### Surprising findings
- `Dragon` eggs are not always the heaviest, but they do have distinctive density and nest signatures.
- `Hydra` and `Wyvern` are separated more by `SPOT` and `VOL` than by `AGE` or `TEMP`.
- Temperature is less decisive than expected, indicating that shell properties and nest type carry more signal.

## 6. Project files
- `egg_project.py`: complete analysis, preprocessing, model training, evaluation, and interpretation.
- `egg_data(1).csv`: original dataset.
- `egg_project_report.md`: this project summary.

## 7. How to run

Execute the analysis with:

```bash
python egg_project.py
```

This will print the exploration results, training/validation/test accuracies, the confusion matrix, and the most important model coefficients.
