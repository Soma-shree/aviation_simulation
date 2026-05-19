# 🚀 Quick Start Guide - Aviation Fault Detection Analysis

## Step 1: Install Dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost tensorflow plotly ipywidgets jupyter
```

## Step 2: Verify Data Pipeline

Make sure the data pipeline has been run and the database is populated:

```bash
python scripts/pipeline.py
```

This should create:
- ✅ `db/aviation.db` with processed data
- ✅ `data/processed/*.parquet` files

## Step 3: Launch Jupyter Notebook

```bash
cd analysis
jupyter notebook analysis.ipynb
```

Or use JupyterLab:

```bash
jupyter lab analysis.ipynb
```

## Step 4: Run the Analysis

In Jupyter:
1. Click **Cell → Run All** to execute all cells
2. Wait for models to train (~5 minutes total)
3. Scroll down to interact with the live prediction dashboard

## 🎯 What You'll Get

### Visualizations
- 📊 Fault distribution charts
- 🎻 Violin plots for all sensors
- 📈 Time series patterns
- 🔥 Correlation heatmap
- 🎯 Confusion matrices
- 🏆 Model comparison

### Models Trained
- 🌲 Random Forest (fast & explainable)
- 🚀 XGBoost (highest accuracy)
- 🧠 LSTM (time-series patterns)

### Interactive Dashboard
- ⚡ Live prediction with sliders
- 🎚️ Adjust all 11 sensor values
- 🔮 Real-time fault classification
- 📊 Confidence scores

## 💡 Tips

1. **First Time Running**: The notebook will take ~5 minutes to complete
2. **Interactive Widgets**: Make sure ipywidgets is installed and enabled
3. **GPU Acceleration**: LSTM trains faster with GPU (optional)
4. **Memory**: Requires ~2GB RAM for full dataset

## 🐛 Troubleshooting

### Issue: "No module named 'tensorflow'"
```bash
pip install tensorflow
```

### Issue: "Interactive widgets not showing"
```bash
jupyter nbextension enable --py widgetsnbextension
```

### Issue: "Database not found"
```bash
# Run the data pipeline first
cd ..
python scripts/pipeline.py
```

### Issue: "Kernel dies during LSTM training"
```bash
# Reduce batch size or use fewer epochs
# Edit the LSTM training cell:
# epochs=20 → epochs=10
# batch_size=32 → batch_size=64
```

## 📊 Expected Output

```
✅ All libraries imported successfully!
Dataset shape: (42734, 12)
Fault distribution:
  Valve Wear        15472
  Bear Bush Wear    12924
  Piston Wear        9115
  Healthy            5223

🌲 Random Forest Accuracy: 98.5%
🚀 XGBoost Accuracy: 99.2%
🧠 LSTM Accuracy: 97.8%

🥇 Best Model: XGBoost with 99.2% accuracy
```

## 🎨 Customization

Want to modify the analysis? Check these cells:

- **Cell 4**: Adjust train/test split ratio
- **Cell 6**: Change Random Forest parameters
- **Cell 8**: Tune XGBoost hyperparameters
- **Cell 10**: Modify LSTM architecture
- **Cell 18**: Customize interactive dashboard

## 📚 Next Steps

After running the notebook:

1. **Experiment**: Try different model parameters
2. **Deploy**: Export the best model for production
3. **Monitor**: Set up real-time monitoring
4. **Extend**: Add more fault types or sensors

## 🤝 Need Help?

- Check `analysis/README.md` for detailed documentation
- Review the notebook comments for explanations
- Verify data pipeline completed successfully

---

**Happy Analyzing! 🎉**
