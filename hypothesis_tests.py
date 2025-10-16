import pandas as pd
import numpy as np

CSV_PATH = r"c:\Users\test\Desktop\DSC-Project\flipkart.csv"
print("Loading", CSV_PATH)
df = pd.read_csv(CSV_PATH, encoding="utf-8", header=0)


def map_sent(r):
    try:
        r = int(r)
    except Exception:
        return "unknown"
    if r >= 4:
        return "positive"
    if r == 3:
        return "neutral"
    return "negative"


if "Rating" in df.columns:
    df["sentiment"] = df["Rating"].apply(map_sent)

# ensure review lengths
df["Review"] = df["Review"].astype(str)
df["char_count"] = df["Review"].str.len()

# groups
pos = df[df["sentiment"] == "positive"]["char_count"].dropna().values
neg = df[df["sentiment"] == "negative"]["char_count"].dropna().values
neu = df[df["sentiment"] == "neutral"]["char_count"].dropna().values

print(
    "\nGroup sizes: positive=%d, negative=%d, neutral=%d"
    % (len(pos), len(neg), len(neu))
)

# Try scipy
use_scipy = True
try:
    from scipy import stats
except Exception as e:
    print("\nscipy not available:", e)
    use_scipy = False

if use_scipy:
    tstat, pval = stats.ttest_ind(pos, neg, equal_var=False)
    print(
        "\nT-test (positive vs negative) Welch t-test: t=%.4f, p=%.4g" % (tstat, pval)
    )

    fstat, p_anova = stats.f_oneway(pos, neg, neu)
    print("ANOVA (3 groups) F=%.4f, p=%.4g" % (fstat, p_anova))

    # Chi-square: presence of word 'battery' vs sentiment (positive/negative)
    df["has_battery"] = df["Review"].str.lower().str.contains("battery")
    contingency = pd.crosstab(df["sentiment"], df["has_battery"])
    print("\nContingency table for sentiment vs has_battery:")
    print(contingency)
    try:
        chi2, p_chi, dof, expected = stats.chi2_contingency(contingency)
        print("\nChi-square test: chi2=%.4f, p=%.4g, dof=%d" % (chi2, p_chi, dof))
    except Exception as e:
        print("Chi-square computation failed:", e)
else:
    # Manual Welch t-test
    def welch_ttest(a, b):
        na = len(a)
        nb = len(b)
        ma = np.mean(a)
        mb = np.mean(b)
        sa = np.var(a, ddof=1)
        sb = np.var(b, ddof=1)
        t = (ma - mb) / np.sqrt(sa / na + sb / nb)
        df_denom = (sa / na + sb / nb) ** 2
        df_num = (sa / na) ** 2 / (na - 1) + (sb / nb) ** 2 / (nb - 1)
        dfw = df_denom / df_num
        # p-value via t-dist from scipy unavailable -> approximate with normal
        from math import erf, sqrt

        # use normal approx
        p = 2 * (1 - 0.5 * (1 + erf(abs(t) / sqrt(2))))
        return t, p

    t, p = welch_ttest(pos, neg)
    print("\nManual Welch t-test approx: t=%.4f, p~%.4g" % (t, p))

    # ANOVA manual
    groups = [pos, neg, neu]
    k = len(groups)
    n = sum(len(g) for g in groups)
    grand_mean = np.mean(np.concatenate(groups))
    ss_between = sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in groups)
    ss_within = sum(((g - np.mean(g)) ** 2).sum() for g in groups)
    df_between = k - 1
    df_within = n - k
    ms_between = ss_between / df_between
    ms_within = ss_within / df_within
    F = ms_between / ms_within
    print(
        "Manual ANOVA: F=%.4f (df_between=%d, df_within=%d)"
        % (F, df_between, df_within)
    )

print("\nDone.")
