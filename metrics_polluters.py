import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# Metrics
def consistency(feature_lens, rep_lens):
    m = len(feature_lens)
    return 1 - (1 / m) * sum([(replacement / n) for replacement, n in zip(rep_lens, feature_lens)])

def completeness(feature_lens, desired_feature_len=None):
    if desired_feature_len is None:
        desired_feature_len = max(feature_lens)
    return 1 - (1 / len(feature_lens) * sum([((desired_feature_len - feature_len) / desired_feature_len) for feature_len in feature_lens]))

def target_accuracy(mismatches, feature_lens):
    assert len(mismatches) == len(feature_lens)
    n_cat = len(mismatches)
    return (1 / n_cat) * sum([(1 - (c_mismatches / n)) for c_mismatches, n in zip(mismatches, feature_lens)])

def uniqueness(unique_samples, number_of_samples):
    return (unique_samples - 1) / (number_of_samples - 1)

def target_class_balance(feature_lens):
    m = len(feature_lens)
    n_cmax = max(feature_lens)
    epsilon = np.ceil(m/2) * np.floor(m/2) * n_cmax
    imbalance_d = 0.5 * sum([abs(i-j) for i,j in itertools.combinations(feature_lens, 2)])
    return 1 - (imbalance_d / epsilon)