"""Reproducción complementaria del candidato congelado (no recupera los commits locales).
No modifica el modelo servido ni selecciona hiperparámetros o umbrales.
"""
import hashlib
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score, log_loss,
                             matthews_corrcoef, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split

from preprocesamiento_datos import (FEATURES, TARGET, GeoRiskPreprocessor,
    validate_and_clean_dataset, verify_scenario_dataset, logical_csv_sha256)

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "evidence_professional"
FROZEN = dict(n_estimators=100, criterion="gini", max_depth=5,
              min_samples_split=20, min_samples_leaf=10, max_features=.5,
              bootstrap=True, max_samples=None, class_weight="balanced_subsample",
              n_jobs=1)


def metrics(y, probability, threshold):
    probability = np.asarray(probability)
    if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise ValueError("Probabilidades inválidas")
    pred = probability >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
                precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0), f1=f1_score(y, pred, zero_division=0),
                f1_macro=f1_score(y, pred, average="macro"), roc_auc=roc_auc_score(y, probability),
                average_precision=average_precision_score(y, probability), mcc=matthews_corrcoef(y, pred),
                brier=brier_score_loss(y, probability), log_loss=log_loss(y, probability, labels=[0,1]),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def pipeline(params, smote):
    return Pipeline([("preprocessing", GeoRiskPreprocessor(winsorize=False)),
                     ("balance", SMOTE(random_state=SEED, k_neighbors=5) if smote else "passthrough"),
                     ("model", RandomForestClassifier(random_state=SEED, **params))])


def run(scenario):
    name = "Dataset_10000_Bolivia_Sintetico" + ("_B" if scenario == "B" else "") + ".csv"
    path = ROOT / name
    verify_scenario_dataset(path, scenario)
    raw = pd.read_csv(path)
    frame, _ = validate_and_clean_dataset(raw, scenario=scenario,
        generator_version="scenario-b-coherent-rain-v1" if scenario == "B" else "original-scenario-a")
    expected = (5618,4382,4755) if scenario == "A" else (5772,4228,0)
    rain = raw[FEATURES[:3]]
    actual = (int((raw[TARGET]==0).sum()), int((raw[TARGET]==1).sum()),
              int(((rain.iloc[:,0]>rain.iloc[:,1])|(rain.iloc[:,1]>rain.iloc[:,2])).sum()))
    if actual != expected or len(frame) != 10000 or raw["id_registro"].duplicated().any():
        raise ValueError("Dataset inesperado")
    if scenario == "B" and logical_csv_sha256(path) != "b85a0233be42d9c3ffd5b67a531f6152b5c003973863685e5a06beee076dcc46":
        raise ValueError("Hash portátil B no reconocido")
    X, y = frame[FEATURES], frame[TARGET]
    inner, reserved = train_test_split(np.arange(len(frame)), test_size=.2, stratify=y, random_state=SEED)
    train, audit = train_test_split(inner, test_size=.25, stratify=y.iloc[inner], random_state=SEED)
    assert len(train)==6000 and len(audit)==2000 and len(reserved)==2000
    assert not set(train)&set(audit) and not set(train)&set(reserved) and not set(audit)&set(reserved)
    Xtr, Xte, ytr, yte = X.iloc[train], X.iloc[audit], y.iloc[train], y.iloc[audit]
    old = dict(n_estimators=100, max_depth=10, class_weight="balanced", n_jobs=1)
    current = dict(old, max_depth=5, min_samples_split=10)
    models = {
        "historical_configuration": pipeline(old, True),
        "current_configuration": pipeline(current, True),
        "frozen_raw": pipeline(FROZEN, False),
        "frozen_sigmoid": CalibratedClassifierCV(pipeline(FROZEN, False), method="sigmoid",
                            cv=StratifiedKFold(3, shuffle=True, random_state=SEED), ensemble=True),
    }
    folder=OUTPUT/scenario
    folder.mkdir(parents=True,exist_ok=True)
    rows, curves = [], []
    predictions = pd.DataFrame({"id_registro":frame.iloc[audit]["id_registro"].to_numpy(), "actual":yte.to_numpy()})
    for key, model in models.items():
        start=time.perf_counter()
        model.fit(Xtr,ytr)
        elapsed=time.perf_counter()-start
        prob=model.predict_proba(Xte)[:,1]
        predictions[key]=prob
        for threshold in ([.5,.48] if key=="frozen_sigmoid" else [.5]):
            rows.append(dict(model=key,threshold=threshold,fit_seconds=elapsed,**metrics(yte,prob,threshold)))
        observed, predicted=calibration_curve(yte,prob,n_bins=10,strategy="uniform")
        curves.extend(dict(model=key,mean_prediction=p,event_rate=o) for p,o in zip(predicted,observed))
    p=permutation_importance(models["frozen_raw"],Xte,yte,n_repeats=5,random_state=SEED,scoring="f1_macro",n_jobs=1)
    pd.DataFrame(dict(feature=FEATURES,mean_drop=p.importances_mean,sd=p.importances_std)).to_csv(folder/"permutation.csv",index=False)
    pd.DataFrame(rows).to_csv(folder/"metrics.csv",index=False)
    pd.DataFrame(curves).to_csv(folder/"calibration.csv",index=False)
    predictions.to_csv(folder/"predictions.csv",index=False)
    ids=frame["id_registro"].to_numpy()
    meta=dict(scenario=scenario,protocol="complementary fixed-config experiment, 6000/2000/2000; not exact recovery of prior worktree",
              dataset_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),logical_sha256=logical_csv_sha256(path),
              python=platform.python_version(),versions={p:version(p) for p in ["numpy","pandas","scikit-learn","imbalanced-learn","scipy"]},
              seed=SEED,frozen=dict(FROZEN, random_state=SEED),train_ids=ids[train].tolist(),audit_ids=ids[audit].tolist(),reserved_ids=ids[reserved].tolist(),
              note="A and B independently generated; do not infer causality. No holdout used to select candidate.")
    (folder/"protocol.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=="__main__":
    for scenario in ("A","B"):
        run(scenario)
