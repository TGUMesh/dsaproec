# 🚀 Quick Start Guide

Get your AQI Prediction System up and running in 5 minutes!

## ⚡ Fast Setup (3 Steps)

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Prepare Your Data

Place your CSV files in the `data/` folder:

```
data/
├── stations.csv
├── stations_hour.csv
├── station_day.csv
├── city_hour.csv
└── city_day.csv
```

### Step 3: Run Training Pipeline

```bash
python train_pipeline.py
```

That's it! The system will:

- ✅ Preprocess all data
- ✅ Train 6+ models
- ✅ Generate visualizations
- ✅ Create performance reports

## 🎮 Launch Dashboard

After training completes, launch the interactive dashboard:

```bash
streamlit run main.py
```

Your browser will open at `http://localhost:8501`

## 🎯 What You Get

### Trained Models

- Random Forest
- XGBoost
- LightGBM
- CatBoost
- LSTM (if TensorFlow installed)
- Ensemble Model

### Outputs in `outputs/` folder:

- `preprocessed_data.csv` - Cleaned dataset with features
- `predictions.csv` - Model predictions
- `model_comparison.csv` - Performance metrics
- `training_summary_report.txt` - Detailed analysis

### Visualizations in `plots/` folder:

- `model_comparison.png` - Performance comparison
- `predictions_vs_actual.png` - Accuracy visualization
- `residual_analysis.png` - Error analysis
- `feature_importance_*.png` - Top features per model

### Saved Models in `models/` folder:

- `*.pkl` - Scikit-learn/XGBoost/LightGBM models
- `*.h5` - LSTM model (if trained)
- `results.json` - Performance metrics

## 📊 Using the Dashboard

### 1. Overview Tab

- View dataset statistics
- Explore data distributions
- Check data quality

### 2. Predictions Tab

- Select city or station
- Choose prediction horizon
- Generate real-time forecasts
- View accuracy metrics

### 3. Model Comparison Tab

- Compare all models
- View RMSE, MAE, R² scores
- Analyze feature importance
- Rank model performance

### 4. Analysis Tab

- Detect anomalies
- View correlation matrices
- Analyze temporal patterns
- Identify seasonal trends

### 5. Export Tab

- Download predictions as CSV
- Export model metrics
- Generate reports

## ⚙️ Configuration Options

### Change Data Level

Edit in `train_pipeline.py`:

```python
preprocessor, df_processed, datasets = load_and_preprocess_data(
    data_dir='data',
    level='city_hour'  # Options: 'city_hour', 'city_day', 'station_hour', 'station_day'
)
```

### Enable Hyperparameter Tuning

Uncomment in `train_pipeline.py`:

```python
# Uncomment this line:
hyperparameter_tuning(trainer, X_train_scaled, y_train)
```

**Note**: This increases training time but may improve accuracy

### Adjust LSTM Parameters

In `model_train.py`:

```python
trainer.train_lstm_model(
    X_train, y_train, X_test, y_test,
    sequence_length=24,  # Lookback window
    epochs=50,           # Training epochs
    batch_size=32        # Batch size
)
```

## 🐛 Quick Troubleshooting

### Problem: "No module named 'tensorflow'"

**Solution**: TensorFlow is optional

```bash
# Option 1: Install TensorFlow
pip install tensorflow

# Option 2: Skip LSTM (other models will still work)
# No action needed - system will skip LSTM automatically
```

### Problem: "File not found" error

**Solution**: Check your data folder structure

```bash
ls data/
# Should show: stations.csv, stations_hour.csv, etc.
```

### Problem: Out of memory during training

**Solution**: Reduce data size

```python
# In data_preprocessing.py, add sampling:
df = df.sample(frac=0.5, random_state=42)  # Use 50% of data
```

### Problem: Dashboard is slow

**Solution**: Use cached models

```python
# Don't retrain models every time
# Just run: streamlit run main.py
# Models will be loaded from models/ folder
```

## 🎓 Tutorial: First Prediction

1. **Start the dashboard**

   ```bash
   streamlit run main.py
   ```

2. **Navigate to "Predictions" tab**

3. **Select your city** from the dropdown

4. **Choose prediction horizon** (e.g., 24 hours)

5. **Click "Generate Predictions"**

6. **View results**:

   - Actual vs Predicted chart
   - Performance metrics (RMSE, MAE, R²)
   - Accuracy scatter plot

7. **Export results** from the "Export" tab

## 📈 Expected Performance

On typical datasets, you should see:

| Metric   | Expected Range |
| -------- | -------------- |
| RMSE     | 9-15           |
| MAE      | 7-12           |
| R² Score | 0.85-0.92      |

**Best Model**: Usually Ensemble or LightGBM

## 🔄 Retraining Models

To retrain with new data:

1. Add new data to `data/` folder
2. Run training pipeline:
   ```bash
   python train_pipeline.py
   ```
3. New models will be saved to `models/`
4. Dashboard will automatically use updated models

## 📚 Next Steps

- **Customize models**: Edit hyperparameters in `model_train.py`
- **Add features**: Modify `data_preprocessing.py`
- **Integrate APIs**: Add weather data or real-time feeds
- **Deploy**: See README.md for deployment instructions

## 💡 Pro Tips

1. **Use GPU for faster training**: Install `tensorflow-gpu`
2. **Monitor training**: Check `outputs/training_summary_report.txt`
3. **Compare models**: Review `plots/model_comparison.png`
4. **Understand predictions**: Use SHAP plots for interpretability
5. **Regular updates**: Retrain monthly with new data

## 🆘 Need Help?

- **Documentation**: See README.md for detailed instructions
- **Issues**: Check common problems in Troubleshooting section
- **Examples**: Review code comments in each module

---

**Ready to predict air quality? Run `python train_pipeline.py` now! 🚀**
