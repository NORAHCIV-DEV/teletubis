import numpy as np
from experiments.rf_frozen_ab import metrics, FROZEN, pipeline


def test_frozen_configuration_unchanged():
    model = pipeline(FROZEN, False).named_steps["model"]
    assert model.max_depth == 5 and model.min_samples_split == 20
    assert model.min_samples_leaf == 10 and model.max_features == .5
    assert model.class_weight == "balanced_subsample"


def test_threshold_and_confusion_are_consistent():
    y = np.array([0, 0, 1, 1])
    p = np.array([.1, .49, .48, .9])
    a, b = metrics(y,p,.5), metrics(y,p,.48)
    assert (a["tn"], a["fp"], a["fn"], a["tp"]) == (2,0,1,1)
    assert (b["tn"], b["fp"], b["fn"], b["tp"]) == (1,1,0,2)
    assert a["brier"] == b["brier"]
