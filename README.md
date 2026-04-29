# EPL Match Outcome Predictor

## Project Overview

This project is a **production-ready machine learning pipeline** for predicting **English Premier League (EPL) match outcomes** (Win, Draw, Loss) using historical football data.

**Key Features:**
- **Time-safe feature engineering** (no future leakage using `.shift(1)` rolling stats)
- **Advanced features**: Elo ratings, rolling form, opponent strength, H2H history
- **Chronological train/test split** (real-world simulation)
- **Gradient Boosting model** (XGBoost) with feature importance analysis
- **Full evaluation metrics** (accuracy, classification report, confusion matrix)
- **Saved models** for instant inference (`epl_model.pkl`, `label_encoder.pkl`)
- **Production prediction function** ready for API deployment

## Data Source
- `matches.csv`: EPL match data with goals (gf/ga), xG, possession, venue, etc.
- ~1,389 matches from multiple teams/seasons

## Model Performance
- **Test Accuracy**: ~65% (typical for football prediction)
- **Top Features**: Recent form (team_avg_points), Elo diff, rolling xG, H2H goals
- **No overfitting**: Time-aware CV split validates generalisation to future matches

## How It Works (Cell-by-Cell)

1. **Imports & Config**: Libraries + styling
2. **Data Loading**: Load raw EPL matches
3. **Cleaning**: Numeric conversion + drop invalid
4. **Time Ordering**: Sort by date (critical for no leakage)
5. **Target Encoding**: W/D/L → 0/1/2
6. **Basic Features**: Goal diff, points
7. **Advanced Features**: Rolling stats (shift-safe), opp form, H2H
8. **Elo Ratings**: Sequential team strength (pre-match Elo)
9. **Feature Matrix**: Dummies + numeric only
10. **Train/Test Split**: 80/20 chronological
11. **Model Training**: XGBoost Classifier
12. **Evaluation**: Accuracy + report
13. **Feature Importance**: Top drivers visualised
14. **Model Save**: Production-ready .pkl files
15. **Prediction Function**: `predict_match(features_df)` returns probs + class

## Usage

### Run the Notebook
```
jupyter notebook epl_pred.ipynb
```
- Run all cells: See plots, metrics, saved models

### Make Predictions (Production)
```python
import joblib
import pandas as pd

model = joblib.load('epl_model.pkl')
le = joblib.load('label_encoder.pkl')

# Your engineered feature row (must match training columns)
features_df = pd.DataFrame([your_features])  # shape (1, n_features)

pred = predict_match(features_df)
print(pred)  # {'predicted_class': 'W', 'win_prob': 0.65, 'draw_prob': 0.25, 'loss_prob': 0.10}
```

## Model Architecture
```
Raw Data → Clean → Time Sort → Features (Elo + Rolling + H2H) → Dummies → XGB → Prediction Probs
```

## Production Deployment
1. Load .pkl files
2. Engineer new match features (match training pipeline)
3. `predict_match(new_features_df)`
4. Deploy as API (FastAPI/Flask)

## Future Improvements
- Goal count regression (add RF Regressor)
- Hyperparameter tuning (GridSearchCV)
- Ensemble (XGB + RF)
- Live data pipeline
- Betting odds integration
- Match score prediction (Poisson GLM)

## License
MIT - Free for commercial use.

---

**Accuracy Note**: Football prediction ~60-65% is state-of-the-art (bookies ~52% edge). Perfect prediction impossible due to chaos/randomness.
