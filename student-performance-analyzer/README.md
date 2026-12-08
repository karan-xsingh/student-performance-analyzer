# Student Performance Analyzer

Analyze and predict secondary-school student performance using the UCI
[Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance)
dataset (Paulo Cortez, 2008; 649 Portuguese-class and 395 math-class students,
30 features, no missing values; CC BY 4.0).

## What it does
- **Explore**: grade distribution, pass rate, grade by study time / failures /
  absences / parents' education / going out, top correlations with the final grade.
- **Model**: predicts final grade `G3` (regression) and pass/fail (`G3 >= 10`,
  classification) with Linear/Logistic Regression and Random Forest, against a
  naive baseline.
- **Two settings**: with the earlier grades `G1`/`G2` (very accurate, mostly
  copies them) and without (predicts from habits and background, which is the
  more useful question).
- **Predict**: Streamlit tab where you set a student's profile and get a
  predicted grade and pass chance.

## Setup
```bash
pip install -r requirements.txt
```
The CSVs are already included in `data/` (CC BY 4.0). If they are missing, they download automatically on first run. If your network
blocks it, download the zip from the dataset page, extract
`student-mat.csv` and `student-por.csv` into `data/`.

## Run
```bash
python run_analysis.py                     # report + charts in outputs/
python run_analysis.py --subject portuguese
streamlit run app.py                       # interactive dashboard
```

## Files
| File | Purpose |
|---|---|
| `analyzer.py` | loading, EDA helpers, models, feature importance |
| `run_analysis.py` | command-line report and saved charts |
| `app.py` | Streamlit dashboard |

## Results (run on the real UCI data)

| | Math (395 students) | Portuguese (649 students) |
|---|---|---|
| Mean final grade (0-20) | 10.42 | 11.91 |
| Pass rate (G3 >= 10) | 67.1% | 84.6% |
| Best model WITH G1/G2 | Random Forest, MAE 1.04, R2 0.88, accuracy 88.9% | Random Forest, MAE 0.81, R2 0.89, accuracy 92.0% |
| Best model WITHOUT G1/G2 | Random Forest, MAE 3.04, R2 0.25, accuracy 66.7% | Random Forest, MAE 2.09, R2 0.19, accuracy 81.6% |
| Majority-class baseline accuracy | 67.2% | 84.6% |

Charts are in `outputs/math/` and `outputs/portuguese/`.

## Findings
- **Earlier grades dominate.** G2 correlates 0.91 (math) and 0.92 (Portuguese)
  with the final grade, and the models with G1/G2 are accurate mainly because
  they lean on G2.
- **Past failures matter most among non-grade features.** Students with no past
  failures average 11.3 (math) and 12.5 (Portuguese) versus 5.7 and 8.1 for
  those with three failures. Failures is the top non-grade feature for
  Portuguese and second for math.
- **Wanting higher education is a strong signal.** Students who want to go on
  to higher education average 10.6 vs 6.8 (math) and 12.3 vs 8.8 (Portuguese).
  Only 20 math and 69 Portuguese students said no, so treat this carefully.
- **Parents' education, weekend alcohol use and going out** show smaller,
  consistent effects.
- **Habits and background alone predict poorly.** Without G1/G2 the pass/fail
  models do not beat the majority-class baseline (math 66.7% vs 67.2%,
  Portuguese 81.6% vs 84.6%). Regression R2 is only 0.19 to 0.25. Background
  features can rank students a little, but they cannot reliably predict
  who will pass.

## Limitations
- Only two schools in one country, collected around 2005-2006.
- Many features are self-reported questionnaire answers.
- Absences ranks high in the math model but the relationship is non-linear
  and noisy (many students with zero absences still score 0 in G3).
- A single 75/25 split was used; results vary somewhat with the random seed.
- The same students appear in both subject files, so the two results are not
  independent.

## Citation
P. Cortez and A. Silva, "Using Data Mining to Predict Secondary School Student
Performance," 2008. Dataset DOI: 10.24432/C5TG7T. Licensed CC BY 4.0.
