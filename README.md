# Parkinson's Disease Classification Using Voice Features

This repository contains the experimental Python code from my undergraduate thesis, *Application of Artificial Neural Networks for the Diagnosis of Individuals with Parkinson's Disease*, completed at the Department of Digital Systems, University of Piraeus, in November 2025.

The project compares four supervised learning models on pre-extracted biomedical voice measurements to investigate how machine learning and artificial neural networks can distinguish recordings from people with and without Parkinson's disease.

## Dataset

The project uses the [UCI Parkinsons dataset](https://archive.ics.uci.edu/dataset/174/parkinsons), created by Max Little and collaborators. UCI describes the dataset as 195 recordings from 31 people, 23 of whom had Parkinson's disease. The supplied data contains 22 numerical input features, 147 positive recordings and 48 control recordings. Features include fundamental frequency, jitter, shimmer, noise-to-harmonics measures and nonlinear voice measurements.

The `status` column is the binary target (`1` = Parkinson's disease, `0` = control); the `name` column is excluded from model inputs. The files `parkinsons.data` and `parkinsons.names` are included unchanged. The data is provided under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) as stated by UCI; this license applies to the dataset, not the thesis code.

## Methodology

- Load the dataset with pandas and separate the features from the target.
- Use a stratified 80/20 train/test split with `random_state=42` (156 training recordings and 39 test recordings).
- Fit `StandardScaler` on the training data only, then transform the training and test features.
- Train and evaluate each classifier independently.
- Report accuracy, precision, recall, F1-score, confusion matrices and ROC curves/AUC.

| Model | Configuration |
| --- | --- |
| Logistic Regression | Maximum 1,000 iterations |
| Support Vector Machine | RBF kernel, C = 1.0, gamma = scale |
| Random Forest | 100 decision trees |
| Multilayer Perceptron | Dense layers: 64 and 32 ReLU units, 1 sigmoid output; Adam, binary cross-entropy, up to 100 epochs, early stopping |

## Results

The following recording-level test results are reported in the thesis. Precision, recall and F1-score refer to the positive class and are rounded to two decimal places.

| Model | Accuracy | Precision | Recall | F1-score |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 92.31% | 0.93 | 0.97 | 0.95 |
| SVM | 92.31% | 0.91 | 1.00 | 0.95 |
| Random Forest | 92.31% | 0.93 | 0.97 | 0.95 |
| MLP | 94.87% | 0.96 | 0.96 | 0.96 |

The MLP accuracy corresponds to 37 correct predictions out of 39 in the reported experiment. The three classical models achieved 36 out of 39. The MLP's random initialization is not explicitly seeded in the original script, so repeated runs can produce different results.

The Logistic Regression, SVM and Random Forest scripts were rerun during repository preparation and reproduced the reported accuracies and confusion matrices. The MLP was not rerun because TensorFlow was unavailable in the preparation environment. These are academic experimental results, not clinically validated diagnostic performance.

## Repository structure

```text
.
├── .github/workflows/python-ci.yml
├── Logistic_Regression.py
├── SVM.py
├── Random_Forest.py
├── MLP.py
├── parkinsons.data
├── parkinsons.names
├── requirements.txt
├── .gitignore
└── README.md
```

The four original scripts are preserved without changes. They read the dataset from the current working directory.

## Getting started

Use Python 3.11 (recommended for the TensorFlow environment). From the repository root:

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Run any model independently:

```bash
python Logistic_Regression.py
python SVM.py
python Random_Forest.py
python MLP.py
```

Each script prints its evaluation metrics and displays a ROC plot. Run from the repository root so the relative dataset path resolves correctly. For headless environments, set the `MPLBACKEND` environment variable to `Agg` to prevent interactive plot windows.

## Continuous integration

The supplied GitHub Actions workflow is intended to run on pushes and pull requests. It installs the dependencies, checks Python syntax and executes all four original scripts using a non-interactive Matplotlib backend. This is a smoke test, not a medical model validation or deployment pipeline. See the Actions tab for run status.

## Limitations

- The dataset is small and imbalanced, with multiple recordings per participant.
- The original split is performed by recording, not by participant. The same participant can therefore appear in both training and test sets, potentially inflating measured performance. A future study should use participant-grouped splitting or cross-validation and an independent external dataset.
- Early stopping uses a validation subset of the training recordings. The reported MLP architecture was selected in the thesis experiments; an independent evaluation would be needed to establish generalization after model selection.
- The code works with pre-extracted acoustic features rather than raw audio and is intended for educational and research use only, not medical diagnosis.

## References and attribution

- Little, M. (2008). *Parkinsons* [Dataset]. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/174/parkinsons
- Little, M. A., McSharry, P. E., Roberts, S. J., Costello, D. A. E., & Moroz, I. M. (2007). *Exploiting nonlinear recurrence and fractal scaling properties for voice disorder detection*. BioMedical Engineering OnLine, 6, 23.
- Little, M. A., McSharry, P. E., Hunter, E. J., Spielman, J., & Ramig, L. O. *Suitability of dysphonia measurements for telemonitoring of Parkinson's disease*. IEEE Transactions on Biomedical Engineering.

## Author

Panagiotis Papadopoulos — undergraduate thesis, Department of Digital Systems, University of Piraeus (2025).
