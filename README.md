# csci1420_capstone

Ziqi Shen

This project uses multiple binary classification models to test an EEG Alzheimer dataset.
We wanted to see if we could predict whether a patient has Alzheimer's disease, in contrast
to healthy individuals. The models we use are:

- Majority Classifier (baseline)
- Logistic Regression (L1, L2, and Elastic Net regularization)
- Support Vector Machine (Both linear and RBF kernels)
- Two-layer Neural Network

In the first stage of our project, we probe the capability of the baseline forms of these models,
many adapted from homework. In the second stage, we improve the preprocessing of the
data and provide some add-ons to the models (e.g., Elastic net for Log Reg and dropout for NN).

## Required Dependencies

Python 3.12 with the packages from the course environment:

| Package | Version used |
|---|---|
| numpy | 2.3.5 |
| pandas | 2.2.3 |
| matplotlib | 3.9.2 |
| scikit-learn | 1.6.1 (for the sole purpose of `sklearn.svm.SVC`) |

```
pip install numpy==2.3.5 pandas==2.2.3 matplotlib==3.9.2 scikit-learn==1.6.1
```

A laptop's compute suffices for the computation required for this project. For an intel i9 core 2019
Macbook Pro, one round takes less than 6 minutes for the other models combined, and 6 for each neural network. 

## Setting things up

I directly included the data as CSV files in the `data/` folder. This dataset is publicly available; the CSV files were obtained from a public GitHub copy (Yoshihara, 2019; see Citations).

Only `ADvsHCFourier.csv` is used by default; `CASEVsHCFourier.csv` (AD + MCI vs HC) can be
selected through `DATASET` in `main.py`. The other two files are not used.

| File | Subjects | Classes |
|---|---|---|
| ADvsHCFourier.csv | 72 | 49 AD, 23 healthy controls (HC) |
| CASEVsHCFourier.csv | 109 | 86 AD + MCI, 23 HC |

Each row is one subject's EEG from 19 channels x 16 Fourier coefficients per channel (304 features). 

## How to run the code

Entering the directory, run

```
python main.py
```
in the terminal. The code will run all the models and generate plots of each model's performance.

The stage is chosen with the `STAGE` constant at the top of `main.py`. Stage 2 is an upgrade of stage 1
with better preprocessing and some model add-ons. Output is saved in the `results/` folder.

Results are reproducible with `SEED = 1420`. The NN ablation study in the report (Table 2) was run separately and is not included in this code.

## How the code is organized

`main.py`: constants and hyperparameter grids; data loading and preprocessing; nested cross-validation; metrics; plots; `main()`
`models.py`: `MajorityBaseline`, `RegularizedLogisticRegression`, `KernelSVM`, `TwoLayerNN`, and helper functions

For each model, we

1. Load the features and labels; in stage 2, we normalize each subject and pool over channels.
2. Outer leave-one-out cross-validation (`nested_cv`). Inside each outer training fold:
   - fit a z-score scaler on the training fold;
   - choose hyperparameters by stratified 5-fold CV on balanced accuracy;
   - refit the chosen model on the whole training fold and predict the held-out subject.
3. Pool the 72 held-out predictions and compute balanced accuracy, sensitivity, specificity
   and ROC-AUC (`evaluate`).
4. Print and save the results.


## Own work and adapted code

Logistic regression, SVM, and TwoLayerNN are all strong adaptations from our homework (homeworks 4, 8, 9).
However, we have multiple add-ons to these raw code, including regularization (L1 for Log Reg, L2 for NN), class weights, dropout, early stoping, and a more robust cross-validation procedure. We also used `sklearn.svm.SVC` for an easier SVM implementation.

MajorityBaseline, the KernelSVM wrapper, and most of the helper functions are written from scratch.
Almost all the setup in `main.py` are also my own work, which includes hyperparameter definitions, data
loading and preprocessing, cross-validation, and plotting. The only exceptions are small conventions from homework 4: the bias column, and the k-fold split and validation-curve plot, which we rewrote with stratification and balanced accuracy.


## Citations

- Fiscon, G., Weitschek, E., Felici, G., Bertolazzi, P., De Salvo, S., Bramanti, P., & De Cola,
  M. C. (2014). Alzheimer's disease patients classification through EEG signals processing. In
  *2014 IEEE Symposium on Computational Intelligence and Data Mining (CIDM)* (pp. 105–112). IEEE.
  https://doi.org/10.1109/CIDM.2014.7008655

- Fiscon, G., Weitschek, E., Cialini, A., Felici, G., Bertolazzi, P., De Salvo, S., Bramanti, A., Bramanti, P., & De Cola, M. C.
  (2018). Combining EEG signal processing with supervised methods for Alzheimer's patients classification.
  *BMC Medical Informatics and Decision Making, 18*, 35. https://doi.org/10.1186/s12911-018-0613-y

- Yoshihara, T. (2019). *Alzheimer-s-Classification-EEG* [Computer software and data]. GitHub.
  https://github.com/tsyoshihara/Alzheimer-s-Classification-EEG (source of the CSV files in `data/`)
