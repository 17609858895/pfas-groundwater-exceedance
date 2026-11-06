"""Shared data loading, CV splits and the classifier zoo."""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier,
                              GradientBoostingClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier, StackingClassifier)
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, RepeatedStratifiedKFold, StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, SplineTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
TAB = ROOT / "tables"
RES.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)
FEATURES = ["depth_m", "popdensity2000", "n_sep2010", "dist_pfas_sites",
            "nwalt2002_pcturb", "dtw_m", "rech48_mmyr", "avg_clay"]
LOG_FEATS = ["depth_m", "popdensity2000", "n_sep2010", "dist_pfas_sites", "dtw_m", "rech48_mmyr"]
SEED = 2024


def load():
    df = pd.read_csv(RES / "analysis_table.csv", index_col="well_id")
    return df


def signed_log(x):
    x = np.asarray(x, float)
    return np.sign(x) * np.log1p(np.abs(x))


def dense_prep(features=FEATURES):
    """Median impute + missing flags + signed-log for skewed covariates + scaling."""
    idx_log = [features.index(f) for f in features if f in LOG_FEATS]

    def _tx(X):
        X = np.array(X, float, copy=True)
        X[:, idx_log] = signed_log(X[:, idx_log])
        return X

    return make_pipeline(FunctionTransformer(_tx), SimpleImputer(strategy="median", add_indicator=True),
                         StandardScaler())


def model_zoo(features=FEATURES, seed=SEED):
    """Twenty-two classifiers spanning linear, kernel, instance, tree, boosting and neural families."""
    P = lambda m: make_pipeline(dense_prep(features), m)
    zoo = {
        "LR": P(LogisticRegression(C=1.0, max_iter=2000)),
        "LR-L1": P(LogisticRegression(C=0.3, penalty="l1", solver="liblinear")),
        "LR-EN": P(LogisticRegression(C=0.3, penalty="elasticnet", l1_ratio=0.5, solver="saga", max_iter=5000)),
        "GAM-spline": make_pipeline(dense_prep(features), SplineTransformer(n_knots=5, degree=3),
                                    LogisticRegression(C=0.3, max_iter=3000)),
        "LDA": P(LinearDiscriminantAnalysis()),
        "QDA": P(QuadraticDiscriminantAnalysis(reg_param=0.3)),
        "GNB": P(GaussianNB()),
        "KNN": P(KNeighborsClassifier(n_neighbors=25, weights="distance")),
        "SVM-RBF": P(SVC(C=1.0, gamma="scale", probability=True, random_state=seed)),
        "SVM-Lin": P(CalibratedClassifierCV(LinearSVC(C=0.1, dual="auto"), cv=3)),
        "GPC": P(GaussianProcessClassifier(ConstantKernel() * RBF(1.0), random_state=seed)),
        "MLP": P(MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-2, early_stopping=True,
                               max_iter=2000, random_state=seed)),
        "CART": DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=seed),
        "Bagging": BaggingClassifier(DecisionTreeClassifier(min_samples_leaf=5), n_estimators=300,
                                     random_state=seed, n_jobs=4),
        "RF": RandomForestClassifier(n_estimators=500, min_samples_leaf=3, max_features="sqrt",
                                     random_state=seed, n_jobs=4),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=500, min_samples_leaf=3, random_state=seed, n_jobs=4),
        "AdaBoost": AdaBoostClassifier(n_estimators=300, learning_rate=0.05, random_state=seed, algorithm="SAMME"),
        "GBDT": GradientBoostingClassifier(n_estimators=300, learning_rate=0.03, max_depth=3, subsample=0.8,
                                           random_state=seed),
        "HistGB": HistGradientBoostingClassifier(learning_rate=0.03, max_iter=400, max_leaf_nodes=15,
                                                 l2_regularization=1.0, random_state=seed),
        "XGBoost": XGBClassifier(n_estimators=400, learning_rate=0.03, max_depth=3, subsample=0.8,
                                 colsample_bytree=0.8, min_child_weight=3, reg_lambda=1.0,
                                 random_state=seed, n_jobs=4, verbosity=0),
        "LightGBM": LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                                   random_state=seed, n_jobs=4, verbose=-1),
        "CatBoost": CatBoostClassifier(iterations=600, learning_rate=0.03, depth=4, l2_leaf_reg=5,
                                       random_seed=seed, verbose=0, thread_count=4),
    }
    # trees without native NaN support need imputation
    for k in ["CART", "Bagging", "RF", "ExtraTrees", "AdaBoost", "GBDT"]:
        zoo[k] = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), zoo[k])
    return zoo


def stacking(base_names, zoo, seed=SEED):
    est = [(n, clone(zoo[n])) for n in base_names]
    return StackingClassifier(est, final_estimator=LogisticRegression(C=1.0, max_iter=2000),
                              cv=5, stack_method="predict_proba", n_jobs=1)


def splits(df, y, scheme, seed=SEED):
    """random: 5x5 repeated stratified CV; network: 10-fold stratified-group CV by USGS network."""
    if scheme == "random":
        return list(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=seed).split(df, y))
    if scheme == "network":
        return list(StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
                    .split(df, y, groups=df["network"].values))
    if scheme == "aquifer":
        g = df["aquifer"].values
        return list(GroupKFold(n_splits=min(10, len(np.unique(g)))).split(df, y, groups=g))
    raise ValueError(scheme)
