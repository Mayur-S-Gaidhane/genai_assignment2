import numpy as np
from sklearn.metrics import roc_auc_score
def simple_confidence_auc(member_probs, nonmember_probs):
    member_conf = member_probs.max(axis=1)
    nonmember_conf = nonmember_probs.max(axis=1)
    labels = np.concatenate([np.ones(len(member_conf)), np.zeros(len(nonmember_conf))])
    scores = np.concatenate([member_conf, nonmember_conf])
    return roc_auc_score(labels, scores)
