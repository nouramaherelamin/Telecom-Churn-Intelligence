"""Phase 4 statistical inference helpers."""
from scipy import stats
from statsmodels.stats.multitest import multipletests

def welch_ttest(x1, x0):
    return stats.ttest_ind(x1, x0, equal_var=False)

def mann_whitney(x1, x0):
    return stats.mannwhitneyu(x1, x0, alternative="two-sided")

def bh_adjust(p_values, alpha=0.05):
    return multipletests(p_values, alpha=alpha, method="fdr_bh")
