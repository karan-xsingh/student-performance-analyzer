"""Command-line report: EDA charts + model comparison.

Usage:
    python run_analysis.py                      # math
    python run_analysis.py --subject portuguese
    python run_analysis.py --data-dir ./data    # use local CSVs
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import analyzer as an


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", choices=list(an.SUBJECTS), default="math")
    ap.add_argument("--data-dir", default=str(an.DATA_DIR))
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = an.load_data(args.subject, Path(args.data_dir))

    print(f"\n== Summary ({args.subject}) ==")
    for k, v in an.summary(df).items():
        print(f"  {k}: {v}")

    # ---- EDA charts
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(df["G3"], bins=21, ax=ax)
    ax.axvline(an.PASS_MARK, color="red", ls="--", label="pass mark")
    ax.set(title="Final grade (G3) distribution", xlabel="G3")
    ax.legend()
    fig.savefig(out / "grade_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, col in zip(axes.flat,
                       ["studytime", "failures", "absences", "Medu", "goout", "higher"]):
        if col == "absences":
            sns.scatterplot(data=df, x="absences", y="G3", alpha=0.5, ax=ax)
        else:
            sns.boxplot(data=df, x=col, y="G3", ax=ax)
        ax.set_title(f"G3 by {col}")
    fig.tight_layout()
    fig.savefig(out / "drivers.png", dpi=150)
    plt.close(fig)

    corr = an.top_correlations(df)
    print("\n== Top correlations with G3 ==")
    print(corr.round(3).to_string())

    # ---- models: with and without earlier grades
    for use_prior in (True, False):
        label = "WITH G1/G2" if use_prior else "WITHOUT G1/G2 (habits & background only)"
        results, fitted, _ = an.train_models(df, use_prior_grades=use_prior)
        print(f"\n== Models {label} ==")
        print(results.to_string(index=False))

        imp = an.feature_importance(fitted[("reg", "Random Forest")])
        fig, ax = plt.subplots(figsize=(7, 4.5))
        imp[::-1].plot.barh(ax=ax)
        ax.set(title=f"Random Forest feature importance {label}")
        tag = "with_prior" if use_prior else "no_prior"
        fig.savefig(out / f"importance_{tag}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    print(f"\nCharts saved to {out.resolve()}")


if __name__ == "__main__":
    main()
