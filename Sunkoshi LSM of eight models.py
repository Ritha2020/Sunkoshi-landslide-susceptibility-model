#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# ================================================================
# LANDSLIDE SUSCEPTIBILITY MAPPING: DEEP LEARNING AND HYBRID ENSEMBLE ML
# WITH SPATIAL BLOCK CROSS-VALIDATION, DNN-SHAP AND PS-InSAR COMPARISON
# Upper Sunkoshi River basin, Nepal
#
# This script follows the revised manuscript, Supplementary Information
# (Table S2, S3.1.2) and the response letter:
#   - 18 conditioning factors (22 candidates minus REL, RDLS, NDVI, NDWI)
#   - 8 models: DNN, BPNN, RNN, 2D-CNN (DL) and Voting, Stacking,
#     Hybrid Boosting (AdaBoost + XGBoost), Meta-Learning (ensembles)
#   - 5-fold spatial block cross-validation, 2 km x 2 km blocks
#   - training AND testing metrics
#   - SHAP computed on the FINAL DNN (the same model used for mapping)
#   - fixed susceptibility classes at 0.2 / 0.4 / 0.6 / 0.8
#   - PS-InSAR used ONLY for post-hoc qualitative corroboration
#     (never as a model input)
#
# REQUIREMENTS (install once):
#   pip install numpy pandas rasterio scikit-learn tensorflow shap
#   pip install xgboost lightgbm statsmodels scipy openpyxl joblib
#
# BEFORE RUNNING: check every path and the items marked  >>> CHECK <<<
# ================================================================


# ========================= 1. IMPORTS ============================

import os
import gc
import warnings
import joblib
import numpy as np
import pandas as pd
import rasterio
import matplotlib.pyplot as plt
import tensorflow as tf

from rasterio.transform import rowcol
from scipy.stats import spearmanr
from scipy.spatial import cKDTree

from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    AdaBoostClassifier,
    VotingClassifier
)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    cohen_kappa_score,
    roc_curve,
    confusion_matrix,
    classification_report
)

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    Dense,
    Dropout,
    SimpleRNN,
    BatchNormalization,
    Conv2D,
    MaxPooling2D,
    Flatten
)

warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)


# ========================= 2. PATHS AND SETTINGS =================

RASTER_DIR = r"H:\SECONDPAPER\FACTORS_ALIGNED"
INVENTORY_FILE = r"H:\SECONDPAPER\landslide points.xlsx"
OUTPUT_DIR = r"H:\SECONDPAPER\LSM_2KM_RESULTS"

# Optional PS-InSAR point table used ONLY for post-hoc comparison.
# Required columns: X_coord, Y_coord (EPSG:32645), VLOS (mm/yr).
# >>> CHECK <<< set the path, or leave as is to skip Section 22.
PS_FILE = r"H:\SECONDPAPER\PS_points_VLOS.csv"

os.makedirs(OUTPUT_DIR, exist_ok=True)

INVENTORY_CRS = "EPSG:32645"

TARGET_COLUMN = "landslides"
X_COLUMN = "X_coord"
Y_COLUMN = "Y_coord"

BLOCK_SIZE = 2000        # 2 km spatial blocks (manuscript Section 2.2)
N_SPLITS = 5             # 5-fold spatial block CV
BATCH_SIZE = 32
EPOCHS = 20              # Table S2: 20 epochs for all deep learning models
LEARNING_RATE = 0.001    # Table S2
MAP_BATCH_SIZE = 3000
MAP_NODATA = -9999.0
BUFFER_M = 500           # minimum distance of non-landslide points

# PS-InSAR comparison settings (Section 22)
# >>> CHECK <<< use the lower |V_LOS| limit of the "high" deformation
# class that you used in the manuscript (Table of PS/DS classes).
DEFORMING_ABS_VLOS = 26.54   # mm/yr
MIN_PS_PER_BLOCK = 5         # S3.1.3: blocks with at least five PS points
N_BOOTSTRAP = 2000           # S3.1.3: 2,000 bootstrap resamples

# ---------------------------------------------------------------
# 18 retained conditioning factors (manuscript Section 4.1, Table S1).
# Removed after correlation analysis: REL, RDLS, NDVI, NDWI.
#
# >>> CHECK <<< (1) the rainfall file name below is a placeholder;
# use your actual aligned rainfall raster.
# (2) Your existing files end in "class1_aligned.tif", which suggests
# reclassified (class-coded) rasters. SI S1 says continuous variables
# were resampled bilinearly. Make sure the files used here are the same
# ones described in the SI, or update the SI to say they are classified.
# ---------------------------------------------------------------

factor_files = {
    "Elevation":          "elevclass1_aligned.tif",
    "Slope":              "slopeclass1_aligned.tif",
    "Aspect":             "aspectclass1_aligned.tif",
    "Curvature":          "curvclass1_aligned.tif",
    "TRI":                "triclass1_aligned.tif",
    "TPI":                "tpiclass1_aligned.tif",
    "Drainage_density":   "drainclass1_aligned.tif",
    "Distance_river":     "disriverclass1_aligned.tif",
    "TWI":                "twiclass1_aligned.tif",
    "Rainfall":           "rainfallclass1_aligned.tif",   # <<< CHECK
    "SPI":                "spiclass1_aligned.tif",
    "STI":                "sticlass1_aligned.tif",
    "Distance_fault":     "disfaultclass1_aligned.tif",
    "Geology":            "geolreclass1_aligned.tif",
    "PGA":                "pgaclass1_aligned.tif",
    "LULC":               "lulcclass1_aligned.tif",
    "Distance_road":      "disroadclass1_aligned.tif",
    "Population_density": "popclass1_aligned.tif"
}

factor_names = list(factor_files.keys())
raster_files = list(factor_files.values())
N_FACTORS = len(factor_names)

assert N_FACTORS == 18, f"Expected 18 factors, found {N_FACTORS}."
# The 2D-CNN input is arranged as 6 x 3 (see Section 8), so 18 factors are required.


# ========================= 3. LOAD AND CHECK RASTERS =============

reference_path = os.path.join(RASTER_DIR, raster_files[0])

with rasterio.open(reference_path) as ref:
    reference_profile = ref.profile.copy()
    reference_crs = ref.crs
    reference_transform = ref.transform
    reference_bounds = ref.bounds
    HEIGHT = ref.height
    WIDTH = ref.width
    reference_res = ref.res

print("\nREFERENCE GRID")
print("CRS:", reference_crs)
print("Dimensions:", WIDTH, "columns x", HEIGHT, "rows")
print("Resolution:", reference_res)
print("Bounds:", reference_bounds)

if str(reference_crs) != INVENTORY_CRS:
    raise ValueError(
        f"Reference raster CRS is {reference_crs}, "
        f"but INVENTORY_CRS is set to {INVENTORY_CRS}."
    )

raster_arrays = []

for filename in raster_files:
    path = os.path.join(RASTER_DIR, filename)

    if not os.path.exists(path):
        raise FileNotFoundError(f"Raster not found: {path}")

    with rasterio.open(path) as src:
        aligned = (
            src.crs == reference_crs
            and src.width == WIDTH
            and src.height == HEIGHT
            and src.transform == reference_transform
            and src.bounds == reference_bounds
        )
        if not aligned:
            raise ValueError(
                f"{filename} is not aligned to the reference raster."
            )

        masked = src.read(1, masked=True)
        arr = np.asarray(
            masked.astype(np.float32).filled(np.nan),
            dtype=np.float32
        )
        raster_arrays.append(arr)
        print(
            f"Loaded {filename}: shape={arr.shape}, "
            f"valid_pixels={np.isfinite(arr).sum():,}"
        )

# (factors, rows, columns)
raster_stack = np.stack(raster_arrays, axis=0)
del raster_arrays
gc.collect()
print("Raster stack:", raster_stack.shape)


# ========================= 4. READ INVENTORY =====================

inventory = pd.read_excel(INVENTORY_FILE)

required = [X_COLUMN, Y_COLUMN, TARGET_COLUMN]
missing_columns = [c for c in required if c not in inventory.columns]
if missing_columns:
    raise ValueError(f"Missing inventory columns: {missing_columns}")

inventory = inventory.copy()
for col in required:
    inventory[col] = pd.to_numeric(inventory[col], errors="coerce")

inventory = inventory.dropna(subset=required).copy()
inventory = inventory[inventory[TARGET_COLUMN].isin([0, 1])].copy()
inventory[TARGET_COLUMN] = inventory[TARGET_COLUMN].astype(int)

x_all = inventory[X_COLUMN].to_numpy(dtype=float)
y_all = inventory[Y_COLUMN].to_numpy(dtype=float)
target_all = inventory[TARGET_COLUMN].to_numpy(dtype=int)

point_rows, point_cols = rowcol(reference_transform, x_all, y_all)
point_rows = np.asarray(point_rows, dtype=int)
point_cols = np.asarray(point_cols, dtype=int)

inside = (
    (point_rows >= 0) & (point_rows < HEIGHT)
    & (point_cols >= 0) & (point_cols < WIDTH)
)

print("\nINVENTORY CHECK")
print("Inventory records:", len(inventory))
print("Inside raster extent:", int(inside.sum()))
print("Outside raster extent:", int((~inside).sum()))

point_rows = point_rows[inside]
point_cols = point_cols[inside]
x_coords = x_all[inside]
y_coords = y_all[inside]
y_initial = target_all[inside]

X_raw = raster_stack[:, point_rows, point_cols].T
valid_samples = np.isfinite(X_raw).all(axis=1)

print(f"Points with all {N_FACTORS} valid factors:", int(valid_samples.sum()))
print("Points removed because of raster NoData:",
      int((~valid_samples).sum()))

X = X_raw[valid_samples].astype(np.float32)
y = y_initial[valid_samples].astype(int)
x_coords = x_coords[valid_samples]
y_coords = y_coords[valid_samples]
point_rows = point_rows[valid_samples]
point_cols = point_cols[valid_samples]

if len(np.unique(y)) != 2:
    raise ValueError("The extracted dataset must contain both classes.")

n_pos = int(np.sum(y == 1))
n_neg = int(np.sum(y == 0))

print("\nFINAL DATASET")
print("Samples:", len(y))
print("Landslide points:", n_pos)
print("Non-landslide points:", n_neg)
print("Predictors:", X.shape[1])

# Manuscript reports 1158 landslide + 1158 non-landslide points.
if n_pos != 1158 or n_neg != 1158:
    print(
        "WARNING: sample counts differ from the 1158 + 1158 reported in "
        "the manuscript. Update the manuscript or check NoData removal."
    )

model_data = pd.DataFrame(X, columns=factor_names)
model_data["X_coord"] = x_coords
model_data["Y_coord"] = y_coords
model_data["landslides"] = y
model_data.to_csv(
    os.path.join(OUTPUT_DIR, "Extracted_18_Conditioning_Factors.csv"),
    index=False
)


# ========================= 4b. NON-LANDSLIDE BUFFER CHECK ========

# Manuscript Section 2.2: non-landslide points were selected only outside
# a 500 m buffer around mapped landslides. This is a verification step
# (the sampling itself was done in GIS). The check uses landslide POINTS;
# if the buffer was drawn around landslide polygons, the polygon-based
# check in GIS remains the reference.

if n_pos > 0 and n_neg > 0:
    tree = cKDTree(np.c_[x_coords[y == 1], y_coords[y == 1]])
    dist, _ = tree.query(np.c_[x_coords[y == 0], y_coords[y == 0]])
    print("\nNON-LANDSLIDE BUFFER CHECK")
    print(f"Minimum distance to nearest landslide point: {dist.min():.1f} m")
    print(f"Points closer than {BUFFER_M} m: {int((dist < BUFFER_M).sum())}")
    pd.Series(dist, name="Distance_to_nearest_landslide_m").to_csv(
        os.path.join(OUTPUT_DIR, "NonLandslide_Buffer_Check.csv"),
        index=False
    )


# ========================= 5. VIF AND TOLERANCE ==================

try:
    from statsmodels.stats.outliers_influence import (
        variance_inflation_factor
    )

    X_vif = pd.DataFrame(X, columns=factor_names)
    X_vif = X_vif.loc[:, X_vif.nunique(dropna=False) > 1]

    vif_rows = []
    for i, col in enumerate(X_vif.columns):
        value = variance_inflation_factor(X_vif.to_numpy(dtype=float), i)
        tol = 1.0 / value if np.isfinite(value) and value > 0 else np.nan
        vif_rows.append({"Factor": col, "VIF": value, "Tolerance": tol})

    vif_df = pd.DataFrame(vif_rows).sort_values("VIF", ascending=False)
    vif_df.to_csv(os.path.join(OUTPUT_DIR, "VIF_Tolerance.csv"), index=False)

    print("\nVIF AND TOLERANCE (18 retained factors)")
    print(vif_df.to_string(index=False))

except ImportError:
    print("statsmodels not installed: pip install statsmodels")


# ========================= 6. SPATIAL BLOCKS =====================

block_x = np.floor((x_coords - reference_bounds.left) / BLOCK_SIZE).astype(int)
block_y = np.floor((reference_bounds.top - y_coords) / BLOCK_SIZE).astype(int)
groups = np.array([f"{bx}_{by}" for bx, by in zip(block_x, block_y)])

n_blocks = len(np.unique(groups))
print("\nOccupied 2-km blocks:", n_blocks)
if n_blocks != 134:
    print(
        "WARNING: occupied blocks differ from the 134 reported in "
        "Section 2.2 / S1. Update the manuscript or check the sample set."
    )

pd.DataFrame({
    "X_coord": x_coords, "Y_coord": y_coords,
    "landslides": y, "Block_ID": groups
}).to_csv(
    os.path.join(OUTPUT_DIR, "Spatial_Block_Assignments.csv"), index=False
)

pd.DataFrame({"Block_ID": groups, "landslides": y}).groupby(
    "Block_ID"
).agg(
    Samples=("landslides", "size"),
    Landslide_points=("landslides", "sum"),
    Classes=("landslides", "nunique")
).to_csv(os.path.join(OUTPUT_DIR, "Spatial_Block_Summary.csv"))


# ========================= 7. ENSEMBLE MODELS (Table S2) =========

def make_pipeline(classifier):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", classifier)
    ])


class SpatialStacking:
    """
    Two-level stacking. Meta-features are cross-validated (out-of-fold)
    predictions of the base learners, generated with GroupKFold so that
    the inner folds are also spatially separated.
    """

    def __init__(self, estimators, meta_model, n_splits=3):
        self.estimators = estimators
        self.meta_model = meta_model
        self.n_splits = n_splits
        self.fitted_estimators = []

    def fit(self, X_train, y_train, groups_train):
        n_inner = min(self.n_splits, len(np.unique(groups_train)))
        if n_inner < 2:
            raise ValueError("Insufficient spatial groups for stacking.")

        splitter = GroupKFold(n_splits=n_inner)
        oof = np.full((len(y_train), len(self.estimators)), np.nan)

        for tr, va in splitter.split(X_train, y_train, groups_train):
            for j, (name, est) in enumerate(self.estimators):
                fitted = clone(est)
                fitted.fit(X_train[tr], y_train[tr])
                oof[va, j] = fitted.predict_proba(X_train[va])[:, 1]

        usable = np.isfinite(oof).all(axis=1)
        if usable.sum() == 0 or len(np.unique(y_train[usable])) < 2:
            raise ValueError("Insufficient OOF predictions for meta-model.")

        self.meta_model.fit(oof[usable], y_train[usable])

        self.fitted_estimators = []
        for name, est in self.estimators:
            fitted = clone(est)
            fitted.fit(X_train, y_train)
            self.fitted_estimators.append((name, fitted))
        return self

    def predict_proba(self, X_test):
        meta = np.column_stack([
            m.predict_proba(X_test)[:, 1]
            for _, m in self.fitted_estimators
        ])
        return self.meta_model.predict_proba(meta)


def build_ensemble_models():
    # (a) Voting: LR + KNN (k = 3) + SVC, soft voting
    voting = VotingClassifier(
        estimators=[
            ("LR", make_pipeline(
                LogisticRegression(max_iter=2000, random_state=SEED))),
            ("KNN", make_pipeline(KNeighborsClassifier(n_neighbors=3))),
            ("SVC", make_pipeline(
                SVC(probability=True, random_state=SEED)))
        ],
        voting="soft"
    )

    # (b) Stacking: DT + GNB + SVC base learners, RF meta-learner
    stacking = SpatialStacking(
        estimators=[
            ("DT", make_pipeline(
                DecisionTreeClassifier(random_state=SEED))),
            ("GNB", make_pipeline(GaussianNB())),
            ("SVC", make_pipeline(
                SVC(probability=True, random_state=SEED)))
        ],
        meta_model=RandomForestClassifier(
            n_estimators=100, random_state=SEED
        ),
        n_splits=3
    )

    # (c) Hybrid bagging + boosting: AdaBoost (decision stumps) + XGBoost,
    # combined by soft voting (average of predicted probabilities).
    hybrid_boosting = VotingClassifier(
        estimators=[
            ("AdaBoost", make_pipeline(
                AdaBoostClassifier(
                    estimator=DecisionTreeClassifier(max_depth=1),
                    n_estimators=150,
                    learning_rate=0.05,
                    random_state=SEED
                ))),
            ("XGBoost", make_pipeline(
                XGBClassifier(
                    n_estimators=150,
                    learning_rate=0.05,
                    max_depth=4,
                    eval_metric="logloss",
                    random_state=SEED,
                    n_jobs=-1
                )))
        ],
        voting="soft"
    )

    # (d) Meta-learning: RF + LGBM + MLP base learners, LR meta-model
    # Base learners: depth 5, 50 estimators each (Table S2).
    meta_learner = SpatialStacking(
        estimators=[
            ("RF", make_pipeline(
                RandomForestClassifier(
                    n_estimators=50, max_depth=5,
                    random_state=SEED, n_jobs=-1))),
            ("LGBM", make_pipeline(
                LGBMClassifier(
                    n_estimators=50, max_depth=5,
                    random_state=SEED, verbose=-1, n_jobs=-1))),
            ("MLP", make_pipeline(
                MLPClassifier(
                    hidden_layer_sizes=(64, 32), max_iter=400,
                    random_state=SEED)))
        ],
        meta_model=LogisticRegression(max_iter=2000, random_state=SEED),
        n_splits=3
    )

    return {
        "Voting": voting,
        "Stacking": stacking,
        "Hybrid_Boosting": hybrid_boosting,
        "Meta_Learner": meta_learner
    }


# ========================= 8. DEEP LEARNING MODELS (S3.1.2) ======

CNN_SHAPE = (6, 3, 1)   # 18 factors arranged row-wise as a 6 x 3 array


def compile_model(model):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model


def build_dnn(input_dim):
    # Three hidden layers (128, 64, 32), ReLU, dropout 0.1, sigmoid output
    return compile_model(Sequential([
        Input(shape=(input_dim,)),
        Dense(128, activation="relu"),
        Dropout(0.1),
        Dense(64, activation="relu"),
        Dropout(0.1),
        Dense(32, activation="relu"),
        Dropout(0.1),
        Dense(1, activation="sigmoid")
    ]))


def build_bpnn(input_dim):
    # Two hidden layers (64, 32), ReLU, sigmoid output
    return compile_model(Sequential([
        Input(shape=(input_dim,)),
        Dense(64, activation="relu"),
        Dense(32, activation="relu"),
        Dense(1, activation="sigmoid")
    ]))


def build_rnn(input_dim):
    # Two stacked SimpleRNN layers (128, 64), dropout 0.3 and batch
    # normalisation after each, dense layer (32, ReLU), sigmoid output
    return compile_model(Sequential([
        Input(shape=(input_dim, 1)),
        SimpleRNN(128, activation="tanh", return_sequences=True),
        Dropout(0.3),
        BatchNormalization(),
        SimpleRNN(64, activation="tanh"),
        Dropout(0.3),
        BatchNormalization(),
        Dense(32, activation="relu"),
        Dense(1, activation="sigmoid")
    ]))


def build_cnn():
    # 18 standardized factors arranged as a 6 x 3 single-channel array.
    # Two Conv2D layers (128, 64 filters, 3 x 3), 2 x 2 max-pooling,
    # flatten, dense layer, sigmoid output. The 6 x 3 arrangement does
    # NOT contain geographic neighbourhood information.
    return compile_model(Sequential([
        Input(shape=CNN_SHAPE),
        Conv2D(128, kernel_size=(3, 3), padding="same", activation="relu"),
        Conv2D(64, kernel_size=(3, 3), padding="same", activation="relu"),
        MaxPooling2D(pool_size=(2, 2)),
        Flatten(),
        Dense(64, activation="relu"),
        Dense(1, activation="sigmoid")
    ]))


NEURAL_MODELS = ["DNN", "BPNN", "RNN", "2D_CNN"]


def reshape_for_model(model_name, X_scaled):
    if model_name == "RNN":
        return X_scaled.reshape(len(X_scaled), X_scaled.shape[1], 1)
    if model_name == "2D_CNN":
        return X_scaled.reshape(len(X_scaled), *CNN_SHAPE)
    return X_scaled


def build_neural(model_name, input_dim):
    if model_name == "DNN":
        return build_dnn(input_dim)
    if model_name == "BPNN":
        return build_bpnn(input_dim)
    if model_name == "RNN":
        return build_rnn(input_dim)
    if model_name == "2D_CNN":
        return build_cnn()
    raise ValueError(f"Unknown neural model: {model_name}")


def fit_neural_model(model_name, X_train_scaled, y_train):
    tf.keras.utils.set_random_seed(SEED)
    model = build_neural(model_name, X_train_scaled.shape[1])
    model.fit(
        reshape_for_model(model_name, X_train_scaled).astype(np.float32),
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=0
    )
    return model


def predict_neural(model_name, model, X_scaled):
    return model.predict(
        reshape_for_model(model_name, X_scaled).astype(np.float32),
        verbose=0
    ).ravel()


def prepare_nn_data(X_train, X_test):
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(imputer.fit_transform(X_train))
    test_scaled = scaler.transform(imputer.transform(X_test))
    return train_scaled, test_scaled, imputer, scaler


# ========================= 9. METRICS HELPER =====================

def compute_metrics(y_true, prob):
    pred = (prob >= 0.5).astype(int)
    return {
        "AUC": roc_auc_score(y_true, prob),
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "F1_score": f1_score(y_true, pred, zero_division=0),
        "Kappa": cohen_kappa_score(y_true, pred)
    }


# ========================= 10. SPATIAL CV SPLITS =================

if n_blocks < N_SPLITS:
    raise ValueError("Fewer occupied blocks than requested folds.")

try:
    cv_splits = list(
        StratifiedGroupKFold(
            n_splits=N_SPLITS, shuffle=True, random_state=SEED
        ).split(X, y, groups)
    )
except (ImportError, TypeError, ValueError):
    print("StratifiedGroupKFold failed; using GroupKFold.")
    cv_splits = list(GroupKFold(n_splits=N_SPLITS).split(X, y, groups))

for fold, (tr, te) in enumerate(cv_splits, start=1):
    print(f"Fold {fold}: train={len(tr)}, test={len(te)}, "
          f"blocks_train={len(np.unique(groups[tr]))}, "
          f"blocks_test={len(np.unique(groups[te]))}")
    if len(np.unique(y[tr])) != 2 or len(np.unique(y[te])) != 2:
        raise ValueError(f"Fold {fold} lacks both classes.")
    if set(groups[tr]) & set(groups[te]):
        raise ValueError(f"Fold {fold}: blocks shared by train and test.")


# ========================= 11. RUN EIGHT MODELS ==================

model_names = [
    "DNN", "BPNN", "RNN", "2D_CNN",
    "Voting", "Stacking", "Hybrid_Boosting", "Meta_Learner"
]

oof_predictions = {n: np.full(len(y), np.nan) for n in model_names}
fold_results = []

for fold_number, (train_idx, test_idx) in enumerate(cv_splits, start=1):
    print("\n" + "=" * 65)
    print("SPATIAL CROSS-VALIDATION FOLD", fold_number)
    print("=" * 65)

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    groups_train = groups[train_idx]

    # Preprocessing fitted on the training fold only
    X_train_s, X_test_s, _, _ = prepare_nn_data(X_train, X_test)

    # Deep learning models
    for name in NEURAL_MODELS:
        print("Training", name)
        model = fit_neural_model(name, X_train_s, y_train)
        p_train = predict_neural(name, model, X_train_s)
        p_test = predict_neural(name, model, X_test_s)
        oof_predictions[name][test_idx] = p_test

        for phase, yt, pp in (("Training", y_train, p_train),
                              ("Testing", y_test, p_test)):
            fold_results.append(
                {"Fold": fold_number, "Model": name, "Phase": phase,
                 **compute_metrics(yt, pp)}
            )
        del model
        tf.keras.backend.clear_session()
        gc.collect()

    # Hybrid ensemble models
    for name, model in build_ensemble_models().items():
        print("Training", name)
        if isinstance(model, SpatialStacking):
            model.fit(X_train, y_train, groups_train)
        else:
            model.fit(X_train, y_train)

        p_train = model.predict_proba(X_train)[:, 1]
        p_test = model.predict_proba(X_test)[:, 1]
        oof_predictions[name][test_idx] = p_test

        for phase, yt, pp in (("Training", y_train, p_train),
                              ("Testing", y_test, p_test)):
            fold_results.append(
                {"Fold": fold_number, "Model": name, "Phase": phase,
                 **compute_metrics(yt, pp)}
            )

    print("Completed fold", fold_number)

fold_df = pd.DataFrame(fold_results)
fold_df.to_csv(
    os.path.join(OUTPUT_DIR, "Spatial_CV_Fold_Results.csv"), index=False
)

for name in model_names:
    if not np.isfinite(oof_predictions[name]).all():
        raise ValueError(f"OOF predictions incomplete for {name}.")


# ========================= 12. SUMMARY METRICS (TABLE 1) =========

metric_cols = ["AUC", "Accuracy", "Precision", "Recall", "F1_score", "Kappa"]

# Mean and SD across the five folds, for training and testing
summary = (
    fold_df.groupby(["Model", "Phase"])[metric_cols]
    .agg(["mean", "std"])
)
summary.columns = [f"{m}_{s}" for m, s in summary.columns]
summary = summary.reset_index()
summary.to_csv(
    os.path.join(OUTPUT_DIR, "Table1_Fold_Mean_SD_Training_Testing.csv"),
    index=False
)

# Pooled out-of-fold testing metrics
pooled = []
for name in model_names:
    pooled.append({"Model": name,
                   **compute_metrics(y, oof_predictions[name])})
pooled_df = pd.DataFrame(pooled).sort_values("AUC", ascending=False)
pooled_df.to_csv(
    os.path.join(OUTPUT_DIR, "Final_Pooled_Spatial_CV_Metrics.csv"),
    index=False
)

print("\nFOLD-MEAN TRAINING / TESTING METRICS")
print(summary[["Model", "Phase", "AUC_mean", "AUC_std",
               "Accuracy_mean"]].to_string(index=False))
print("\nPOOLED OUT-OF-FOLD TESTING METRICS")
print(pooled_df.to_string(index=False))
print(
    "\nNOTE: state in Table 1 whether values are fold means or pooled "
    "out-of-fold values, and use the same convention in the text."
)


# ========================= 13. ROC CURVES ========================

plt.figure(figsize=(10, 8))
for name in model_names:
    fpr, tpr, _ = roc_curve(y, oof_predictions[name])
    auc_value = roc_auc_score(y, oof_predictions[name])
    plt.plot(fpr, tpr, linewidth=2.5,
             label=f"{name} (AUC = {auc_value:.3f})")
plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1.5, color="black")
plt.xlabel("False Positive Rate", fontsize=14, fontweight="bold")
plt.ylabel("True Positive Rate", fontsize=14, fontweight="bold")
plt.legend(loc="lower right", fontsize=9, frameon=False)
plt.grid(False)
plt.tight_layout()
for ext in ("tif", "jpg"):
    plt.savefig(
        os.path.join(OUTPUT_DIR, f"Spatial_CV_Pooled_OOF_ROC.{ext}"),
        dpi=300, bbox_inches="tight"
    )
plt.close()


# ========================= 14. CONFUSION MATRICES ================

for name in model_names:
    pred = (oof_predictions[name] >= 0.5).astype(int)
    pd.DataFrame(
        confusion_matrix(y, pred, labels=[0, 1]),
        index=["Actual_0", "Actual_1"],
        columns=["Predicted_0", "Predicted_1"]
    ).to_csv(os.path.join(OUTPUT_DIR, f"{name}_Confusion_Matrix.csv"))
    with open(
        os.path.join(OUTPUT_DIR, f"{name}_Classification_Report.txt"),
        "w", encoding="utf-8"
    ) as f:
        f.write(classification_report(
            y, pred, labels=[0, 1],
            target_names=["Non-landslide", "Landslide"], zero_division=0
        ))


# ========================= 15. TRAIN FINAL MODELS ================

final_models = {}

# Final preprocessing for neural networks (all samples)
final_imputer = SimpleImputer(strategy="median")
final_scaler = StandardScaler()
X_all_scaled = final_scaler.fit_transform(final_imputer.fit_transform(X))
joblib.dump(
    {"imputer": final_imputer, "scaler": final_scaler,
     "factor_names": factor_names},
    os.path.join(OUTPUT_DIR, "Final_Neural_Preprocessors.joblib")
)

for name in NEURAL_MODELS:
    print("Final fit:", name)
    model = fit_neural_model(name, X_all_scaled, y)
    final_models[name] = model
    model.save(os.path.join(OUTPUT_DIR, f"{name}_final_model.keras"))

for name, model in build_ensemble_models().items():
    print("Final fit:", name)
    if isinstance(model, SpatialStacking):
        model.fit(X, y, groups)
    else:
        model.fit(X, y)
    final_models[name] = model
    joblib.dump(model, os.path.join(OUTPUT_DIR, f"{name}_final_model.joblib"))

print("All eight final models trained and saved.")


# ========================= 16. SHAP ON THE FINAL DNN =============

# SHAP is computed for the FINAL DNN (the same model that produces the
# susceptibility map), as stated in the response to the editor.
# Explained samples: random subset of the full sample set.
# Background: random subset of the standardized training samples.

try:
    import shap

    final_dnn = final_models["DNN"]
    rng = np.random.default_rng(SEED)

    background_n = min(100, len(X_all_scaled))
    explain_n = min(300, len(X_all_scaled))
    bg_idx = rng.choice(len(X_all_scaled), size=background_n, replace=False)
    ex_idx = rng.choice(len(X_all_scaled), size=explain_n, replace=False)

    X_background = X_all_scaled[bg_idx].astype(np.float32)
    X_explain_scaled = X_all_scaled[ex_idx].astype(np.float32)
    X_explain_original = X[ex_idx].astype(np.float32)

    try:
        explainer = shap.GradientExplainer(final_dnn, X_background)
        shap_values = explainer.shap_values(X_explain_scaled)
        shap_method = "GradientExplainer"
    except Exception as err:
        print("GradientExplainer failed, using KernelExplainer:",
              str(err)[:300])
        kernel_explainer = shap.KernelExplainer(
            lambda z: final_dnn.predict(
                np.asarray(z, dtype=np.float32), verbose=0
            ).ravel(),
            X_background[:40]
        )
        X_explain_scaled = X_explain_scaled[:100]
        X_explain_original = X_explain_original[:100]
        shap_values = kernel_explainer.shap_values(
            X_explain_scaled, nsamples=100
        )
        shap_method = "KernelExplainer"

    shap_array = np.asarray(
        shap_values[0] if isinstance(shap_values, list) else shap_values
    )
    if shap_array.ndim == 3 and shap_array.shape[-1] == 1:
        shap_array = shap_array[..., 0]
    elif shap_array.ndim == 3 and shap_array.shape[1] == N_FACTORS:
        shap_array = shap_array[:, :, 0]
    if shap_array.ndim != 2 or shap_array.shape[1] != N_FACTORS:
        raise ValueError(f"Unexpected SHAP shape {shap_array.shape}")

    shap_importance = pd.DataFrame({
        "Factor": factor_names,
        "Mean_Absolute_SHAP": np.mean(np.abs(shap_array), axis=0)
    }).sort_values("Mean_Absolute_SHAP", ascending=False)
    shap_importance.to_csv(
        os.path.join(OUTPUT_DIR, "DNN_SHAP_Feature_Importance.csv"),
        index=False
    )
    print("SHAP method:", shap_method)
    print(shap_importance.to_string(index=False))

    shap.summary_plot(shap_array, X_explain_original,
                      feature_names=factor_names, show=False)
    plt.tight_layout()
    for ext in ("tif", "jpg"):
        plt.savefig(
            os.path.join(OUTPUT_DIR, f"DNN_SHAP_Summary_Beeswarm.{ext}"),
            dpi=300, bbox_inches="tight"
        )
    plt.close()

    shap.summary_plot(shap_array, X_explain_original,
                      feature_names=factor_names, plot_type="bar",
                      show=False)
    plt.tight_layout()
    for ext in ("tif", "jpg"):
        plt.savefig(
            os.path.join(OUTPUT_DIR, f"DNN_SHAP_Global_Importance.{ext}"),
            dpi=300, bbox_inches="tight"
        )
    plt.close()

    pd.DataFrame(shap_array, columns=factor_names).to_csv(
        os.path.join(OUTPUT_DIR, "DNN_SHAP_Values.csv"), index=False
    )
    pd.DataFrame(X_explain_original, columns=factor_names).to_csv(
        os.path.join(OUTPUT_DIR, "DNN_SHAP_Explained_Input_Original.csv"),
        index=False
    )

    with open(
        os.path.join(OUTPUT_DIR, "DNN_SHAP_Run_Information.txt"),
        "w", encoding="utf-8"
    ) as f:
        f.write(f"Explainer: {shap_method}\n")
        f.write("Model: FINAL DNN (trained on all samples; used for the map)\n")
        f.write(f"Background samples: {len(X_background)}\n")
        f.write(f"Explained samples: {len(X_explain_scaled)}\n")
        f.write("SHAP input scale: standardized predictors\n")
        f.write("Plot colour: original predictor values/classes\n")
        f.write(f"Seed: {SEED}\n")

except ImportError:
    print("SHAP not installed: pip install shap")
except Exception as shap_error:
    print("DNN SHAP analysis failed:", repr(shap_error))


# ========================= 17. CONTINUOUS SUSCEPTIBILITY MAPS ====

map_valid = np.isfinite(raster_stack).all(axis=0)
valid_rows, valid_cols = np.where(map_valid)
print("\nPixels with all factors valid:", len(valid_rows))

probability_profile = reference_profile.copy()
probability_profile.update(
    driver="GTiff", count=1, dtype="float32",
    nodata=MAP_NODATA, compress="lzw"
)

for name in model_names:
    print("Mapping:", name)
    model = final_models[name]
    output_map = np.full((HEIGHT, WIDTH), MAP_NODATA, dtype=np.float32)

    for start in range(0, len(valid_rows), MAP_BATCH_SIZE):
        end = min(start + MAP_BATCH_SIZE, len(valid_rows))
        br = valid_rows[start:end]
        bc = valid_cols[start:end]
        X_batch = raster_stack[:, br, bc].T

        if name in NEURAL_MODELS:
            X_scaled = final_scaler.transform(final_imputer.transform(X_batch))
            probs = predict_neural(name, model, X_scaled)
        else:
            probs = model.predict_proba(X_batch)[:, 1]

        output_map[br, bc] = probs.astype(np.float32)

    out_path = os.path.join(
        OUTPUT_DIR, f"{name}_Continuous_Susceptibility.tif"
    )
    with rasterio.open(out_path, "w", **probability_profile) as dst:
        dst.write(output_map, 1)
    print("Saved:", out_path)


# ========================= 18. FIVE SUSCEPTIBILITY CLASSES =======

# Fixed equal-interval probability thresholds (manuscript Section 4.4):
# 1 Very Low [0, 0.2), 2 Low [0.2, 0.4), 3 Moderate [0.4, 0.6),
# 4 High [0.6, 0.8), 5 Very High [0.8, 1.0].
# These are NOT natural-break or quantile thresholds.

thresholds = [0.2, 0.4, 0.6, 0.8]
class_names = ["Very Low", "Low", "Moderate", "High", "Very High"]

class_profile = reference_profile.copy()
class_profile.update(
    driver="GTiff", count=1, dtype="uint8", nodata=0, compress="lzw"
)

pixel_area_km2 = (
    abs(reference_transform.a) * abs(reference_transform.e)
) / 1_000_000

area_rows = []

for name in model_names:
    with rasterio.open(
        os.path.join(OUTPUT_DIR, f"{name}_Continuous_Susceptibility.tif")
    ) as src:
        probability = src.read(1)

    valid = (probability != MAP_NODATA) & np.isfinite(probability)
    classes = np.zeros(probability.shape, dtype=np.uint8)
    classes[valid] = np.digitize(probability[valid], thresholds) + 1

    with rasterio.open(
        os.path.join(OUTPUT_DIR, f"{name}_Five_Susceptibility_Classes.tif"),
        "w", **class_profile
    ) as dst:
        dst.write(classes, 1)

    total_valid = int(valid.sum())
    for value, cname in enumerate(class_names, start=1):
        count = int(np.sum(classes == value))
        area_rows.append({
            "Model": name, "Class": value, "Class_Name": cname,
            "Pixel_Count": count,
            "Area_km2": count * pixel_area_km2,
            "Area_percent": 100.0 * count / total_valid
        })

area_df = pd.DataFrame(area_rows)
area_df.to_csv(
    os.path.join(OUTPUT_DIR, "All_Models_Susceptibility_Class_Areas.csv"),
    index=False
)

print("\nHigh + Very High share of the basin by model (%):")
print(
    area_df[area_df["Class"] >= 4]
    .groupby("Model")["Area_percent"].sum().round(1).to_string()
)


# ========================= 19. LANDSLIDE POINTS PER DNN CLASS ====

# Uses OUT-OF-FOLD DNN predictions, so the counts are not inflated by
# training on the same points. Report which version is used in the text.

oof_class = np.digitize(oof_predictions["DNN"], thresholds) + 1
cls_rows = []
for value, cname in enumerate(class_names, start=1):
    in_cls = oof_class == value
    cls_rows.append({
        "Class": cname,
        "Landslide_points": int(np.sum(in_cls & (y == 1))),
        "Non_landslide_points": int(np.sum(in_cls & (y == 0))),
        "Landslide_percent": 100.0 * np.sum(in_cls & (y == 1)) / max(n_pos, 1)
    })
pd.DataFrame(cls_rows).to_csv(
    os.path.join(OUTPUT_DIR, "DNN_Landslide_Points_Per_Class_OOF.csv"),
    index=False
)


# ========================= 20. DISPLAY EIGHT MAPS ================

fig, axes = plt.subplots(4, 2, figsize=(15, 20))
axes = axes.ravel()
for i, name in enumerate(model_names):
    with rasterio.open(
        os.path.join(OUTPUT_DIR, f"{name}_Five_Susceptibility_Classes.tif")
    ) as src:
        arr = np.ma.masked_equal(src.read(1), 0)
    im = axes[i].imshow(arr, vmin=1, vmax=5, cmap="RdYlGn_r")
    axes[i].set_title(name.replace("_", " "), fontsize=13, fontweight="bold")
    axes[i].axis("off")

cbar = fig.colorbar(im, ax=axes.tolist(), fraction=0.025, pad=0.02,
                    ticks=[1, 2, 3, 4, 5])
cbar.ax.set_yticklabels(class_names)
cbar.set_label("Landslide susceptibility", fontsize=12, fontweight="bold")
plt.savefig(os.path.join(OUTPUT_DIR, "All_Eight_Susceptibility_Maps.tif"),
            dpi=300, bbox_inches="tight")
plt.close()


# ========================= 21. RUN SUMMARY =======================

pd.Series({
    "Number_of_factors": N_FACTORS,
    "Factors": ";".join(factor_names),
    "Number_of_inventory_samples": int(len(y)),
    "Landslide_samples": n_pos,
    "Non_landslide_samples": n_neg,
    "Occupied_blocks": n_blocks,
    "Block_size_m": BLOCK_SIZE,
    "CV_folds": N_SPLITS,
    "Epochs": EPOCHS,
    "Learning_rate": LEARNING_RATE,
    "Raster_CRS": str(reference_crs),
    "Raster_width": WIDTH,
    "Raster_height": HEIGHT,
    "Pixel_size_x": float(reference_transform.a),
    "Pixel_size_y": float(abs(reference_transform.e)),
    "Seed": SEED
}).to_csv(os.path.join(OUTPUT_DIR, "Run_Summary.csv"), header=["Value"])


# ========================= 22. PS-InSAR COMPARISON (POST-HOC) ====

# PS-InSAR is NOT a model input. It is compared with the finished DNN map
# as qualitative corroboration only (manuscript Section 4.5, S3.1.3).
#
# Outputs
#  (a) share of deforming PS points in each DNN susceptibility class
#  (b) Spearman rho between the mean DNN score and the mean absolute
#      LOS velocity of 2 km blocks with >= 5 PS points, with a
#      bootstrap 95% confidence interval (blocks resampled)

if os.path.exists(PS_FILE):
    print("\nPS-InSAR COMPARISON")
    ps = pd.read_csv(PS_FILE)

    needed = {"X_coord", "Y_coord", "VLOS"}
    if not needed.issubset(ps.columns):
        raise ValueError(f"PS file must contain columns {needed}")

    ps = ps.dropna(subset=list(needed)).copy()

    with rasterio.open(
        os.path.join(OUTPUT_DIR, "DNN_Continuous_Susceptibility.tif")
    ) as src:
        dnn_map = src.read(1)

    ps_r, ps_c = rowcol(
        reference_transform,
        ps["X_coord"].to_numpy(float), ps["Y_coord"].to_numpy(float)
    )
    ps_r = np.asarray(ps_r, dtype=int)
    ps_c = np.asarray(ps_c, dtype=int)
    ok = (ps_r >= 0) & (ps_r < HEIGHT) & (ps_c >= 0) & (ps_c < WIDTH)
    ps = ps.loc[ok].copy()
    ps_r, ps_c = ps_r[ok], ps_c[ok]

    ps["DNN_score"] = dnn_map[ps_r, ps_c]
    ps = ps[(ps["DNN_score"] != MAP_NODATA) & np.isfinite(ps["DNN_score"])]
    ps["abs_VLOS"] = ps["VLOS"].abs()
    ps["DNN_class"] = np.digitize(ps["DNN_score"], thresholds) + 1
    ps["Deforming"] = ps["abs_VLOS"] >= DEFORMING_ABS_VLOS

    print("PS points on the valid susceptibility map:", len(ps))
    print("Deforming PS points:", int(ps["Deforming"].sum()))

    # (a) per-class distribution of deforming PS points
    with rasterio.open(
        os.path.join(OUTPUT_DIR, "DNN_Five_Susceptibility_Classes.tif")
    ) as src:
        dnn_classes = src.read(1)
    valid_px = dnn_classes > 0

    n_def = int(ps["Deforming"].sum())
    rows = []
    for value, cname in enumerate(class_names, start=1):
        n_class_ps = int((ps["DNN_class"] == value).sum())
        n_class_def = int(((ps["DNN_class"] == value) & ps["Deforming"]).sum())
        area_km2 = int(np.sum(dnn_classes == value)) * pixel_area_km2
        rows.append({
            "DNN_class": cname,
            "Area_percent": 100.0 * np.sum(dnn_classes == value)
                            / valid_px.sum(),
            "PS_points": n_class_ps,
            "Deforming_PS_points": n_class_def,
            "Share_of_deforming_PS_percent":
                100.0 * n_class_def / max(n_def, 1),
            "Deforming_PS_per_km2": n_class_def / area_km2
                                    if area_km2 > 0 else np.nan
        })
    ps_class_df = pd.DataFrame(rows)
    ps_class_df.to_csv(
        os.path.join(OUTPUT_DIR, "PSInSAR_Deforming_Points_per_DNN_Class.csv"),
        index=False
    )
    print(ps_class_df.round(2).to_string(index=False))

    hv_share = ps_class_df.loc[
        ps_class_df["DNN_class"].isin(["High", "Very High"]),
        "Share_of_deforming_PS_percent"
    ].sum()
    hv_area = ps_class_df.loc[
        ps_class_df["DNN_class"].isin(["High", "Very High"]),
        "Area_percent"
    ].sum()
    print(f"High + Very High DNN classes: {hv_share:.1f}% of deforming "
          f"PS points, {hv_area:.1f}% of the mapped basin")

    # (b) block-level Spearman correlation with bootstrap CI
    ps_bx = np.floor(
        (ps["X_coord"].to_numpy(float) - reference_bounds.left) / BLOCK_SIZE
    ).astype(int)
    ps_by = np.floor(
        (reference_bounds.top - ps["Y_coord"].to_numpy(float)) / BLOCK_SIZE
    ).astype(int)
    ps["Block_ID"] = [f"{a}_{b}" for a, b in zip(ps_bx, ps_by)]

    block_stats = ps.groupby("Block_ID").agg(
        n_ps=("DNN_score", "size"),
        mean_score=("DNN_score", "mean"),
        mean_abs_vlos=("abs_VLOS", "mean")
    )
    block_stats = block_stats[block_stats["n_ps"] >= MIN_PS_PER_BLOCK]
    block_stats.to_csv(
        os.path.join(OUTPUT_DIR, "PSInSAR_Block_Statistics.csv")
    )

    n_b = len(block_stats)
    rho, pval = spearmanr(
        block_stats["mean_score"], block_stats["mean_abs_vlos"]
    )

    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(N_BOOTSTRAP):
        sample = block_stats.iloc[rng.integers(0, n_b, n_b)]
        r_b, _ = spearmanr(sample["mean_score"], sample["mean_abs_vlos"])
        if np.isfinite(r_b):
            boot.append(r_b)
    ci_low, ci_high = np.percentile(boot, [2.5, 97.5])

    print(f"\nBlocks with >= {MIN_PS_PER_BLOCK} PS points: {n_b}")
    print(f"Spearman rho = {rho:.2f} "
          f"(95% CI {ci_low:.2f} to {ci_high:.2f}), p = {pval:.3g}")
    print("This is spatial agreement only, not independent validation.")

    pd.Series({
        "Blocks_used": n_b,
        "Spearman_rho": rho,
        "p_value": pval,
        "CI95_low": ci_low,
        "CI95_high": ci_high,
        "Deforming_threshold_abs_VLOS_mm_yr": DEFORMING_ABS_VLOS,
        "Bootstrap_resamples": N_BOOTSTRAP
    }).to_csv(
        os.path.join(OUTPUT_DIR, "PSInSAR_Spearman_Result.csv"),
        header=["Value"]
    )

    if n_b != 134:
        print(
            f"NOTE: {n_b} blocks have >= {MIN_PS_PER_BLOCK} PS points, "
            "while 134 blocks are occupied by inventory samples. "
            "Report each number with its own definition in the text."
        )
else:
    print(f"\nPS file not found ({PS_FILE}); Section 22 skipped.")


print("\n" + "=" * 65)
print("WORKFLOW COMPLETED")
print("=" * 65)
print("Results folder:", OUTPUT_DIR)

