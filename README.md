# ReHAct: rehabilitation exercise recognition from wearable sensors

My solution to Track 1 of **ReHAct** (Hackathon for Rehabilitation Activity Recognition), an applied machine learning hackathon on health organised at Université Paris 8 in December 2026.

[Competition page](https://deeplab.ai-univ-paris8.fr/competitions/rehact-track-1-capteurs-inertiels-portes-et-reeducation-mx8tedyk) (in French)

## The problem

Home rehabilitation relies on exercises that patients repeat without their physiotherapist. Recognising which exercise is being performed is the first step towards a system that can track whether patients follow their programme.

The task is to recognise which of 7 physiotherapy exercises a person is doing, using two tri-axial accelerometers worn on the wrist and on the thigh and sampled at 100 Hz. A prediction is made for every 5 s window, and the metric is macro F1. Test subjects never appear in the training set, so the model has to work on new people.

The rules allow classical machine learning only: no neural networks, no pre-trained models and no external data.

## Result

| | Macro F1 |
|---|---|
| Cross-validation by subject, per window | 0.926 |
| Cross-validation by subject, after smoothing | 0.960 |
| Public leaderboard | 0.98365 |
| **Private leaderboard** | **0.98438** |

This tied for 2nd place on the private leaderboard with seven other participants, behind a best score of 0.98463.

**This is not the final hackathon ranking.** The leaderboard counted for 60% of the grade, and the rest came from a jury assessment of the notebook. I did not win a prize in the final ranking.

## Approach

1. **Preprocessing**. Both sensors are interpolated onto a common 100 Hz grid, because the raw time steps are irregular and the two sensors do not share timestamps.
2. **Features**. 78 features in 6 families were built, and 46 were kept: per-axis statistics, acceleration norm and spectrum.
3. **Validation**. 5-fold GroupKFold by subject, with the main comparisons repeated over 5 random seeds. Every learned step is fitted inside the training folds.
4. **Model**. A Random Forest of 300 trees. It was compared with logistic regression, SVM, k-NN, Extra-Trees, LightGBM and soft voting.
5. **Smoothing**. Window probabilities are averaged over each recording, which gives one exercise per recording. The rules allow this.

## What I learned

- Most errors come from exercises 2 and 3. Three subjects out of 22 account for 63% of these confusions. One of them performs exercise 2 with so little movement that it looks like the static exercise 3.
- Tuning the Random Forest and combining models brought no gain beyond the noise between seeds. Better features and smoothing are what raised the score.
- The model relies heavily on features tied to the sensor axes. Without them, the smoothed score falls from 0.960 to 0.885, so sensor placement has to be consistent in practice.

The notebook also contains an interpretability section, with interpretable baselines, permutation importance, SHAP explanations and a discussion of clinical trust.

## Running the notebook

The full analysis is in [rehact_track1.ipynb](rehact_track1.ipynb). It was run with Python 3.12 and takes about 10 minutes.

```bash
pip install numpy==2.5.5 pandas==3.1.1 scipy==1.18.1 scikit-learn==1.9.1 matplotlib==3.11.2 lightgbm==4.7.0 shap==0.54.1 jupyterlab
```

The data is not included, because the competition rules forbid redistributing it. If you have access to it through the competition page, extract it as follows:

```
data/
  train/
    thigh/
    wrist/
    metadata.csv
  test/
    thigh/
    wrist/
    windows.csv
  sample_submission.csv
```

## Certificate of participation
![Certificate of participation](certificate.png)

## Author

Mykyta Zaginei, Master 1 student at Université Paris 8.
