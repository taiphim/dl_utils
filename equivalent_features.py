import numpy as np
import pandas as pd

from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

from sklearn.metrics import (
    roc_auc_score,
    mean_squared_error,
    mean_absolute_error,
    r2_score
)
from sklearn.feature_selection import mutual_info_classif
from lightgbm import LGBMRegressor, LGBMClassifier


TARGET = "bad_22m"
RV_SCORE = "riskview_score"

CORR_THRESHOLD = 0.70
TOP_N_RV = 50
RANDOM_STATE = 42

def prepare_shap_importance(
    shap_df,
    feature_col="feature",
    importance_col="mean_abs_shap"
):
    out = shap_df[[feature_col, importance_col]].copy()

    out.columns = ["feature", "mean_abs_shap"]

    out = (
        out.groupby("feature", as_index=False)
        ["mean_abs_shap"]
        .mean()
    )

    out["shap_pct"] = (
        out["mean_abs_shap"]
        / out["mean_abs_shap"].sum()
        * 100
    )

    out = out.sort_values(
        "mean_abs_shap",
        ascending=False
    ).reset_index(drop=True)

    out["shap_rank"] = np.arange(1, len(out) + 1)
    out["cum_shap_pct"] = out["shap_pct"].cumsum()

    return out

rv_imp = prepare_shap_importance(rv_shap_df)
sc_imp = prepare_shap_importance(sc_shap_df)

rv_features = rv_imp["feature"].tolist()
sc_features = sc_imp["feature"].tolist()

top_rv_features = rv_imp.head(TOP_N_RV)["feature"].tolist()

all_features = list(dict.fromkeys(
    rv_features + sc_features
))

all_features = [
    f for f in all_features
    if f in train_df.columns
]

print("Total features:", len(all_features))

all_features = list(dict.fromkeys(
    rv_features + sc_features
))

all_features = [
    f for f in all_features
    if f in train_df.columns
]

print("Total features:", len(all_features))

def clean_feature_list(df, features):
    valid = []
    removed = []

    for f in features:
        if f not in df.columns:
            removed.append((f, "missing"))
            continue

        if df[f].nunique(dropna=True) <= 1:
            removed.append((f, "constant"))
            continue

        valid.append(f)

    return valid, pd.DataFrame(
        removed,
        columns=["feature", "reason"]
    )

all_features, removed_features = clean_feature_list(
    train_df,
    all_features
)

print("Valid:", len(all_features))
print("Removed:", len(removed_features))

def get_sample(df, n=100_000, random_state=42):
    if len(df) <= n:
        return df.copy()

    return df.sample(
        n=n,
        random_state=random_state
    )

corr_df = get_sample(
    train_df,
    n=100_000,
    random_state=RANDOM_STATE
)

def variable_clustering(
    df,
    features,
    corr_threshold=0.70
):
    corr = df[features].corr(
        method="spearman"
    )

    # Undefined pairwise correlations
    corr = corr.fillna(0)

    np.fill_diagonal(
        corr.values,
        1
    )

    distance = 1 - corr.abs()

    # Ensure symmetry
    distance = (
        distance + distance.T
    ) / 2

    np.fill_diagonal(
        distance.values,
        0
    )

    condensed_dist = squareform(
        distance.values,
        checks=True
    )

    Z = linkage(
        condensed_dist,
        method="average"
    )

    cluster_ids = fcluster(
        Z,
        t=1 - corr_threshold,
        criterion="distance"
    )

    clusters = pd.DataFrame({
        "feature": features,
        "cluster": cluster_ids
    })

    return clusters, corr, Z

clusters, corr_matrix, Z = variable_clustering(
    df=corr_df,
    features=all_features,
    corr_threshold=CORR_THRESHOLD
)

print(
    "Number of clusters:",
    clusters["cluster"].nunique()
)

clusters["rv_selected"] = (
    clusters["feature"].isin(rv_features)
)

clusters["sc_selected"] = (
    clusters["feature"].isin(sc_features)
)


cluster_summary = (
    clusters
    .groupby("cluster")
    .agg(
        n_features=("feature", "size"),
        features=("feature", list),
        n_rv=("rv_selected", "sum"),
        n_sc=("sc_selected", "sum")
    )
    .reset_index()
)


cluster_summary["coverage"] = np.select(
    [
        (cluster_summary["n_rv"] > 0)
        & (cluster_summary["n_sc"] > 0),

        (cluster_summary["n_rv"] > 0)
        & (cluster_summary["n_sc"] == 0),

        (cluster_summary["n_rv"] == 0)
        & (cluster_summary["n_sc"] > 0)
    ],
    [
        "Shared",
        "RV only",
        "SC only"
    ],
    default="Neither"
)

print(
    cluster_summary["coverage"]
    .value_counts()
)

display(
    cluster_summary.sort_values(
        "n_features",
        ascending=False
    )
)

clusters = (
    clusters
    .merge(
        rv_imp[
            ["feature", "shap_pct", "shap_rank"]
        ].rename(columns={
            "shap_pct": "rv_shap_pct",
            "shap_rank": "rv_shap_rank"
        }),
        on="feature",
        how="left"
    )
    .merge(
        sc_imp[
            ["feature", "shap_pct", "shap_rank"]
        ].rename(columns={
            "shap_pct": "sc_shap_pct",
            "shap_rank": "sc_shap_rank"
        }),
        on="feature",
        how="left"
    )
)

clusters[
    ["rv_shap_pct", "sc_shap_pct"]
] = clusters[
    ["rv_shap_pct", "sc_shap_pct"]
].fillna(0)

cluster_importance = (
    clusters
    .groupby("cluster")
    .agg(
        n_features=("feature", "size"),
        features=("feature", list),
        rv_cluster_shap_pct=("rv_shap_pct", "sum"),
        sc_cluster_shap_pct=("sc_shap_pct", "sum"),
        n_rv=("rv_selected", "sum"),
        n_sc=("sc_selected", "sum")
    )
    .reset_index()
)

cluster_importance = (
    cluster_importance
    .sort_values(
        "rv_cluster_shap_pct",
        ascending=False
    )
)

display(cluster_importance.head(20))

def find_best_sc_proxies(
    rv_features,
    sc_features,
    corr_matrix
):
    rv = [
        f for f in rv_features
        if f in corr_matrix.index
    ]

    sc = [
        f for f in sc_features
        if f in corr_matrix.columns
    ]

    results = []

    for rv_f in rv:
        candidates = [
            f for f in sc
            if f != rv_f
        ]

        # Same feature appears in both models
        if rv_f in sc_features:
            results.append({
                "rv_feature": rv_f,
                "best_sc_proxy": rv_f,
                "spearman": 1.0,
                "abs_spearman": 1.0,
                "same_feature": True
            })
            continue

        if len(candidates) == 0:
            continue

        x = corr_matrix.loc[
            rv_f,
            candidates
        ]

        best = x.abs().idxmax()

        results.append({
            "rv_feature": rv_f,
            "best_sc_proxy": best,
            "spearman": x[best],
            "abs_spearman": abs(x[best]),
            "same_feature": False
        })

    return pd.DataFrame(results)

proxy_df = find_best_sc_proxies(
    rv_features=rv_features,
    sc_features=sc_features,
    corr_matrix=corr_matrix
)

rv_analysis = (
    rv_imp
    .merge(
        clusters[
            ["feature", "cluster"]
        ],
        on="feature",
        how="left"
    )
    .merge(
        proxy_df,
        left_on="feature",
        right_on="rv_feature",
        how="left"
    )
    .drop(columns=["rv_feature"])
)

cluster_sizes = (
    clusters.groupby("cluster")
    .size()
    .rename("cluster_size")
)

rv_analysis = rv_analysis.merge(
    cluster_sizes,
    on="cluster",
    how="left"
)

sc_clusters = set(
    clusters.loc[
        clusters["sc_selected"],
        "cluster"
    ]
)

rv_analysis["sc_in_cluster"] = (
    rv_analysis["cluster"]
    .isin(sc_clusters)
)

rv_analysis["coverage"] = np.select(
    [
        rv_analysis["same_feature"].fillna(False),

        rv_analysis["abs_spearman"] >= 0.80,

        rv_analysis["abs_spearman"] >= 0.70
    ],
    [
        "Same feature",
        "Very strong proxy",
        "Strong proxy"
    ],
    default="No strong direct proxy"
)

display(
    rv_analysis.head(50)
)

top_rv = rv_analysis.head(TOP_N_RV).copy()

top_rv["covered"] = (
    top_rv["abs_spearman"] >= 0.70
)

feature_coverage_pct = (
    top_rv["covered"].mean() * 100
)

print(
    f"Top-{TOP_N_RV} feature coverage: "
    f"{feature_coverage_pct:.1f}%"
)

shap_coverage_pct = (
    top_rv.loc[
        top_rv["covered"],
        "shap_pct"
    ].sum()
    /
    top_rv["shap_pct"].sum()
    * 100
)

print(
    f"SHAP-weighted coverage: "
    f"{shap_coverage_pct:.1f}%"
)

shap_coverage_pct = (
    top_rv.loc[
        top_rv["covered"],
        "shap_pct"
    ].sum()
    /
    top_rv["shap_pct"].sum()
    * 100
)

print(
    f"SHAP-weighted coverage: "
    f"{shap_coverage_pct:.1f}%"
)

uncovered_rv = (
    top_rv[
        ~top_rv["covered"]
    ]
    .sort_values(
        "shap_pct",
        ascending=False
    )
)

display(uncovered_rv)

def subgroup_proxy_correlations(
    df,
    proxy_df,
    rv_score_col,
    cutoffs=(545, 600)
):
    results = []

    groups = {
        "All": df,
        f"RV < {cutoffs[0]}":
            df[df[rv_score_col] < cutoffs[0]],

        f"{cutoffs[0]} <= RV < {cutoffs[1]}":
            df[
                (df[rv_score_col] >= cutoffs[0])
                & (df[rv_score_col] < cutoffs[1])
            ],

        f"RV >= {cutoffs[1]}":
            df[df[rv_score_col] >= cutoffs[1]]
    }

    for _, row in proxy_df.iterrows():
        rv_f = row["rv_feature"]
        sc_f = row["best_sc_proxy"]

        if rv_f == sc_f:
            continue

        for group_name, group_df in groups.items():

            tmp = group_df[
                [rv_f, sc_f]
            ].dropna()

            if len(tmp) < 100:
                continue

            rho, _ = spearmanr(
                tmp[rv_f],
                tmp[sc_f]
            )

            results.append({
                "rv_feature": rv_f,
                "sc_feature": sc_f,
                "group": group_name,
                "n": len(tmp),
                "spearman": rho,
                "abs_spearman": abs(rho)
            })

    return pd.DataFrame(results)

corr_test_df = get_sample(
    test_df,
    n=200_000,
    random_state=RANDOM_STATE
)

subgroup_corr = subgroup_proxy_correlations(
    df=corr_test_df,
    proxy_df=proxy_df,
    rv_score_col=RV_SCORE,
    cutoffs=(545, 600)
)

display(subgroup_corr)

corr_comparison = (
    subgroup_corr
    .pivot_table(
        index=["rv_feature", "sc_feature"],
        columns="group",
        values="abs_spearman"
    )
    .reset_index()
)

display(corr_comparison)

def bad_rate_by_bins(
    df,
    feature,
    target,
    n_bins=10
):
    temp = df[
        [feature, target]
    ].dropna().copy()

    try:
        temp["bin"] = pd.qcut(
            temp[feature],
            q=n_bins,
            duplicates="drop"
        )
    except ValueError:
        temp["bin"] = temp[feature]

    result = (
        temp
        .groupby(
            "bin",
            observed=True
        )
        .agg(
            volume=(target, "size"),
            bads=(target, "sum"),
            bad_rate=(target, "mean"),
            feature_mean=(feature, "mean")
        )
        .reset_index()
    )

    return result

bad_rate_results = {}

for feature in uncovered_rv["feature"]:
    bad_rate_results[feature] = (
        bad_rate_by_bins(
            test_df,
            feature,
            TARGET,
            n_bins=10
        )
    )

display(
    bad_rate_results[
        uncovered_rv.iloc[0]["feature"]
    ]
)

def univariate_auc(df, feature, target):
    temp = df[
        [feature, target]
    ].dropna()

    if temp[feature].nunique() <= 1:
        return np.nan, np.nan

    auc = roc_auc_score(
        temp[target],
        temp[feature]
    )

    auc = max(
        auc,
        1 - auc
    )

    gini = 2 * auc - 1

    return auc, gini

def feature_mutual_information(
    df,
    feature,
    target,
    sample_size=100_000
):
    temp = df[
        [feature, target]
    ].dropna()

    if len(temp) > sample_size:
        temp = temp.sample(
            sample_size,
            random_state=RANDOM_STATE
        )

    X = temp[[feature]]
    y = temp[target]

    mi = mutual_info_classif(
        X,
        y,
        random_state=RANDOM_STATE
    )[0]

    return mi

target_metrics = []

for feature in uncovered_rv["feature"]:

    auc, gini = univariate_auc(
        test_df,
        feature,
        TARGET
    )

    mi = feature_mutual_information(
        test_df,
        feature,
        TARGET
    )

    target_metrics.append({
        "feature": feature,
        "auc": auc,
        "gini": gini,
        "mutual_information": mi
    })

target_metrics = pd.DataFrame(
    target_metrics
)

candidate_summary = (
    uncovered_rv
    .merge(
        target_metrics,
        on="feature",
        how="left"
    )
    .sort_values(
        "shap_pct",
        ascending=False
    )
)

display(candidate_summary)

SC_PD = "scorecard_pred"

test_analysis = test_df.copy()

test_analysis["sc_pd_bin"] = pd.qcut(
    test_analysis[SC_PD],
    q=20,
    duplicates="drop"
)

def conditional_bad_rate(
    df,
    feature,
    target,
    score_bin,
    feature_bins=3
):
    temp = df[
        [feature, target, score_bin]
    ].dropna().copy()

    temp["feature_group"] = pd.qcut(
        temp[feature],
        q=feature_bins,
        labels=False,
        duplicates="drop"
    )

    result = (
        temp
        .groupby(
            [score_bin, "feature_group"],
            observed=True
        )
        .agg(
            volume=(target, "size"),
            bad_rate=(target, "mean"),
            feature_mean=(feature, "mean")
        )
        .reset_index()
    )

    return result

def conditional_bad_rate(
    df,
    feature,
    target,
    score_bin,
    feature_bins=3
):
    temp = df[
        [feature, target, score_bin]
    ].dropna().copy()

    temp["feature_group"] = pd.qcut(
        temp[feature],
        q=feature_bins,
        labels=False,
        duplicates="drop"
    )

    result = (
        temp
        .groupby(
            [score_bin, "feature_group"],
            observed=True
        )
        .agg(
            volume=(target, "size"),
            bad_rate=(target, "mean"),
            feature_mean=(feature, "mean")
        )
        .reset_index()
    )

    return result

feature = uncovered_rv.iloc[0]["feature"]

conditional_result = conditional_bad_rate(
    test_analysis,
    feature=feature,
    target=TARGET,
    score_bin="sc_pd_bin",
    feature_bins=3
)

display(conditional_result)

def conditional_calibration(
    df,
    feature,
    target,
    pred_col,
    score_bin,
    feature_bins=3
):
    temp = df[
        [feature, target, pred_col, score_bin]
    ].dropna().copy()

    temp["feature_group"] = pd.qcut(
        temp[feature],
        q=feature_bins,
        labels=False,
        duplicates="drop"
    )

    result = (
        temp
        .groupby(
            [score_bin, "feature_group"],
            observed=True
        )
        .agg(
            volume=(target, "size"),
            actual_br=(target, "mean"),
            predicted_br=(pred_col, "mean"),
            feature_mean=(feature, "mean")
        )
        .reset_index()
    )

    result["calibration_gap"] = (
        result["actual_br"]
        - result["predicted_br"]
    )

    result["actual_pred_ratio"] = (
        result["actual_br"]
        / result["predicted_br"]
    )

    return result

calibration_results = {}

for feature in uncovered_rv["feature"]:

    calibration_results[feature] = (
        conditional_calibration(
            test_analysis,
            feature=feature,
            target=TARGET,
            pred_col=SC_PD,
            score_bin="sc_pd_bin",
            feature_bins=3
        )
    )

low_rv_test = test_analysis[
    test_analysis[RV_SCORE] < 545
].copy()

low_rv_calibration = {}

for feature in uncovered_rv["feature"]:

    low_rv_calibration[feature] = (
        conditional_calibration(
            low_rv_test,
            feature=feature,
            target=TARGET,
            pred_col=SC_PD,
            score_bin="sc_pd_bin",
            feature_bins=3
        )
    )

rv_545_600 = test_analysis[
    (test_analysis[RV_SCORE] >= 545)
    & (test_analysis[RV_SCORE] < 600)
]

rv_600_plus = test_analysis[
    test_analysis[RV_SCORE] >= 600
]

def surrogate_regression_test(
    train_df,
    test_df,
    target_feature,
    predictor_features
):
    cols = (
        predictor_features
        + [target_feature]
    )

    train = train_df[
        cols
    ].dropna(subset=[target_feature])

    test = test_df[
        cols
    ].dropna(subset=[target_feature])

    model = LGBMRegressor(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model.fit(
        train[predictor_features],
        train[target_feature]
    )

    pred = model.predict(
        test[predictor_features]
    )

    return {
        "feature": target_feature,
        "r2": r2_score(
            test[target_feature],
            pred
        ),
        "mae": mean_absolute_error(
            test[target_feature],
            pred
        ),
        "rmse": np.sqrt(
            mean_squared_error(
                test[target_feature],
                pred
            )
        )
    }

candidate_features = (
    candidate_summary
    .head(15)["feature"]
    .tolist()
)

surrogate_results = []

for feature in candidate_features:

    predictors = [
        f for f in sc_features
        if f in train_df.columns
        and f != feature
    ]

    result = surrogate_regression_test(
        train_df,
        test_df,
        target_feature=feature,
        predictor_features=predictors
    )

    surrogate_results.append(result)

surrogate_results = pd.DataFrame(
    surrogate_results
)

display(
    surrogate_results.sort_values("r2")
)

final_summary = (
    candidate_summary
    .merge(
        surrogate_results,
        on="feature",
        how="left"
    )
)

display(
    final_summary[
        [
            "feature",
            "shap_rank",
            "shap_pct",
            "cluster",
            "cluster_size",
            "best_sc_proxy",
            "abs_spearman",
            "auc",
            "gini",
            "mutual_information",
            "r2",
            "mae"
        ]
    ]
)

final_summary["strong_direct_proxy"] = (
    final_summary["abs_spearman"] >= 0.70
)

final_summary["strong_joint_proxy"] = (
    final_summary["r2"] >= 0.80
)

final_summary["potential_missing_signal"] = (
    ~final_summary["strong_direct_proxy"]
    & ~final_summary["strong_joint_proxy"]
)

display(
    final_summary[
        final_summary["potential_missing_signal"]
    ].sort_values(
        "shap_pct",
        ascending=False
    )
)

candidate_additions = (
    final_summary.loc[
        final_summary["potential_missing_signal"],
        "feature"
    ]
    .head(10)
    .tolist()
)

base_features = [
    f for f in sc_features
    if f in train_df.columns
]

challenger_features = list(dict.fromkeys(
    base_features + candidate_additions
))

base_model = LGBMClassifier(
    **scorecard_params
)

challenger_model = LGBMClassifier(
    **scorecard_params
)

base_model.fit(
    train_df[base_features],
    train_df[TARGET]
)

challenger_model.fit(
    train_df[challenger_features],
    train_df[TARGET]
)

base_pred = base_model.predict_proba(
    test_df[base_features]
)[:, 1]

challenger_pred = challenger_model.predict_proba(
    test_df[challenger_features]
)[:, 1]

base_auc = roc_auc_score(
    test_df[TARGET],
    base_pred
)

challenger_auc = roc_auc_score(
    test_df[TARGET],
    challenger_pred
)

print("Base AUC:", base_auc)
print("Challenger AUC:", challenger_auc)
print("AUC change:", challenger_auc - base_auc)

def subgroup_performance(
    df,
    target,
    pred,
    mask
):
    y = df.loc[mask, target]
    p = pred[mask.to_numpy()]

    return {
        "n": len(y),
        "bad_rate": y.mean(),
        "predicted_bad_rate": p.mean(),
        "calibration_gap": y.mean() - p.mean(),
        "actual_pred_ratio": y.mean() / p.mean(),
        "auc": roc_auc_score(y, p)
    }

groups = {
    "All": pd.Series(
        True,
        index=test_df.index
    ),

    "RV < 545":
        test_df[RV_SCORE] < 545,

    "RV 545-599":
        (test_df[RV_SCORE] >= 545)
        & (test_df[RV_SCORE] < 600),

    "RV >= 600":
        test_df[RV_SCORE] >= 600
}

comparison = []

for group_name, mask in groups.items():

    base = subgroup_performance(
        test_df,
        TARGET,
        base_pred,
        mask
    )

    challenger = subgroup_performance(
        test_df,
        TARGET,
        challenger_pred,
        mask
    )

    comparison.append({
        "group": group_name,

        "n": base["n"],
        "actual_br": base["bad_rate"],

        "base_pred_br":
            base["predicted_bad_rate"],

        "challenger_pred_br":
            challenger["predicted_bad_rate"],

        "base_cal_gap":
            base["calibration_gap"],

        "challenger_cal_gap":
            challenger["calibration_gap"],

        "base_auc":
            base["auc"],

        "challenger_auc":
            challenger["auc"]
    })

comparison = pd.DataFrame(
    comparison
)

display(comparison)

