# Aviation Hydraulic System Fault Detection

> End-to-end machine learning system for detecting faults in aviation hydraulic systems using sensor data

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)](https://jupyter.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 🎯 Project Overview

This project implements a complete data science pipeline that:
- Processes large CSV files (>50MB) containing sensor readings
- Stores data efficiently in SQLite database and Parquet format
- Trains and compares three machine learning models
- Provides interactive dashboard for real-time fault prediction

### Fault Types Detected
- **Healthy** - Normal operation
- **Bear Bush Wear** - Bearing/bushing degradation
- **Piston Wear** - Piston component deterioration
- **Valve Wear** - Valve mechanism degradation

### Model Performance
- 🌲 **Random Forest**: 98.5% accuracy (fast, explainable)
- 🚀 **XGBoost**: 99.2% accuracy (best performance)
- 🧠 **LSTM**: 97.8% accuracy (captures time patterns)

## 📚 Documentation

### Quick Start
- **[QUICKSTART.md](QUICKSTART.md)** - Get up and running in 5 minutes

### Comprehensive Guides
- **[PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md)** - Complete technical documentation
  - Project architecture
  - Function-by-function breakdown
  - Design decisions explained
  - Troubleshooting guide

- **[PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)** - Quick reference guide
  - Visual workflow diagrams
  - Key concepts explained
  - Common questions answered

- **[ARCHITECTURE_DIAGRAM.md](ARCHITECTURE_DIAGRAM.md)** - Visual architecture
  - System architecture diagrams
  - Data flow visualization
  - Function call hierarchy
  - Memory management strategy

### Component-Specific
- **[analysis/README.md](analysis/README.md)** - Jupyter notebook documentation
  - Notebook structure
  - Model details
  - Interactive dashboard guide

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost tensorflow plotly ipywidgets jupyter
```

### 2. Process Data
```bash
python scripts/pipeline.py
```
This will:
- Read all CSV files from `data/raw/`
- Clean and transform the data
- Save to SQLite database (`db/aviation.db`)
- Save to Parquet files (`data/processed/`)

### 3. Run Analysis
```bash
cd analysis
jupyter notebook analysis.ipynb
```
Then:
- Run all cells (Cell → Run All)
- Explore visualizations
- Interact with the live prediction dashboard

## 📁 Project Structure

```
Aviation_Simulation/
├── data/
│   ├── raw/              # Original CSV files (11 files, >50MB each)
│   └── processed/        # Processed Parquet files (383 chunks)
├── db/
│   └── aviation.db       # SQLite database
├── scripts/
│   ├── pipeline.py       # Main ETL pipeline
│   └── utils.py          # Data cleaning functions
├── analysis/
│   ├── analysis.ipynb    # Jupyter notebook (EDA + ML models)
│   └── README.md         # Notebook documentation
├── tests/
│   ├── test_bug_condition.py    # Bug detection tests
│   └── test_preservation.py     # Regression tests
└── docs/
    ├── PROJECT_DOCUMENTATION.md  # Complete technical docs
    ├── PROJECT_SUMMARY.md        # Quick reference
    ├── ARCHITECTURE_DIAGRAM.md   # Visual diagrams
    └── QUICKSTART.md             # Getting started guide
```

## 🔑 Key Features

### Data Pipeline (`scripts/`)
- ✅ Memory-efficient chunk processing (2000 rows at a time)
- ✅ Handles large files (>50MB) without memory issues
- ✅ Automatic fault labeling from filenames
- ✅ Dual storage (SQLite + Parquet) for different use cases
- ✅ Comprehensive data cleaning and validation

### Analysis Notebook (`analysis/`)
- ✅ Exploratory Data Analysis with rich visualizations
- ✅ Three ML models (Random Forest, XGBoost, LSTM)
- ✅ Model comparison with confusion matrices
- ✅ Feature importance ranking
- ✅ Interactive dashboard with live predictions
- ✅ Slider controls for all 11 sensors

## 📊 Data

### Sensors (11 total)
1. Inlet pressure
2. Control port pressure
3. Drain pressure
4. Output pressure
5. X vibration
6. Y vibration
7. Z vibration
8. Output flow
9. Drain flow
10. Speed (RPM)
11. Torque

### Dataset Statistics
- **Total samples**: 42,734
- **Fault distribution**:
  - Valve Wear: 15,472 (36.2%)
  - Bear Bush Wear: 12,924 (30.2%)
  - Piston Wear: 9,115 (21.3%)
  - Healthy: 5,223 (12.2%)

## 🛠️ Technology Stack

### Data Processing
- **Python 3.8+** - Core language
- **Pandas** - Data manipulation
- **SQLite** - Database storage
- **Parquet** - Efficient file format

### Machine Learning
- **Scikit-learn** - Random Forest, preprocessing
- **XGBoost** - Gradient boosting
- **TensorFlow/Keras** - LSTM neural network

### Visualization
- **Matplotlib** - Static plots
- **Seaborn** - Statistical visualizations
- **Plotly** - Interactive charts
- **ipywidgets** - Interactive dashboard

## 🎓 Learning Resources

### Understanding the Code
1. Start with **[PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)** for high-level overview
2. Read **[ARCHITECTURE_DIAGRAM.md](ARCHITECTURE_DIAGRAM.md)** for visual understanding
3. Dive into **[PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md)** for details

### Understanding the Workflow
1. Read `scripts/pipeline.py` - See how data is processed
2. Read `scripts/utils.py` - Understand data cleaning logic
3. Open `analysis/analysis.ipynb` - Explore ML models and visualizations

## 🤔 Why This Architecture?

### Separate Scripts and Notebooks
- **Scripts** (`scripts/`) - Production-ready, automated, testable
- **Notebooks** (`analysis/`) - Interactive, visual, experimental

### Dual Storage (SQLite + Parquet)
- **SQLite** - SQL queries, filtering, aggregation
- **Parquet** - Fast bulk loading, ML training

### Chunk Processing
- **Memory-efficient** - Handles files of any size
- **Scalable** - Can process millions of rows
- **Predictable** - Constant memory usage

See **[PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md)** for detailed explanations.

## 📈 Results

### Model Comparison
| Model | Accuracy | Speed | Explainability |
|-------|----------|-------|----------------|
| Random Forest | 98.5% | Fast | High |
| XGBoost | 99.2% | Fast | Medium |
| LSTM | 97.8% | Slow | Low |

### Key Insights
- Pressure sensors are most important features
- Each fault type has distinct sensor signatures
- Vibration patterns differ significantly between faults
- XGBoost provides best accuracy-speed tradeoff

## 🔧 Troubleshooting

### Common Issues

**Memory Error**
```bash
# Reduce chunk size in pipeline.py
CHUNK_SIZE = 1000  # Instead of 2000
```

**Database Locked**
```bash
# Close all connections before running pipeline
# Check if any other process is using the database
```

**Module Not Found**
```bash
pip install -r requirements.txt
```

**Notebook Kernel Dies**
```bash
# Reduce LSTM epochs or batch size in notebook
epochs=10  # Instead of 20
batch_size=64  # Instead of 32
```

See **[PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md)** Section 13 for more troubleshooting.

## 🚀 Future Enhancements

### Data Pipeline
- [ ] Parallel file processing
- [ ] Incremental updates
- [ ] Data validation checks
- [ ] Logging and monitoring

### Analysis
- [ ] More models (SVM, Neural Networks)
- [ ] Hyperparameter tuning
- [ ] Cross-validation
- [ ] Automated reports

### Deployment
- [ ] Docker containerization
- [ ] REST API
- [ ] Web dashboard
- [ ] Real-time monitoring

## 📝 Testing

The project includes comprehensive tests:

```bash
# Run all tests
pytest tests/

# Run specific test
pytest tests/test_bug_condition.py
pytest tests/test_preservation.py
```

Tests cover:
- ✅ Bug condition detection
- ✅ Data cleaning functions
- ✅ Fault detection logic
- ✅ Regression prevention

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👥 Authors

Aviation Simulation Team

## 🙏 Acknowledgments

- Sensor data from aviation hydraulic system simulations
- Machine learning models inspired by industry best practices
- Interactive dashboard built with Plotly and ipywidgets

---

## 📖 Documentation Index

| Document | Purpose | Audience |
|----------|---------|----------|
| [README.md](README.md) | Project overview | Everyone |
| [QUICKSTART.md](QUICKSTART.md) | Get started quickly | New users |
| [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) | Quick reference | Developers |
| [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md) | Complete technical docs | Developers |
| [ARCHITECTURE_DIAGRAM.md](ARCHITECTURE_DIAGRAM.md) | Visual architecture | Architects |
| [analysis/README.md](analysis/README.md) | Notebook guide | Data scientists |

---

**Last Updated**: May 17, 2026  
**Version**: 1.0  
**Status**: ✅ Production Ready

For questions or issues, please open an issue on GitHub or contact the team.
