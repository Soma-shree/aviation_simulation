# Aviation Hydraulic System Fault Detection - Complete Project Documentation

## Table of Contents
1. [Project Overview](#project-overview)
2. [Project Architecture](#project-architecture)
3. [Directory Structure](#directory-structure)
4. [Data Pipeline Scripts](#data-pipeline-scripts)
5. [Analysis Notebook](#analysis-notebook)
6. [Why Separate Environments](#why-separate-environments)
7. [Workflow Explanation](#workflow-explanation)
8. [Function-by-Function Breakdown](#function-by-function-breakdown)

---

## 1. Project Overview

### Purpose
This project implements an end-to-end machine learning system for detecting faults in aviation hydraulic systems using sensor data. The system processes raw sensor readings, stores them in a structured database, and uses multiple ML models to classify different fault types.

### Key Objectives
- **Data Processing**: Clean and standardize large CSV files containing sensor readings
- **Storage**: Efficiently store processed data in SQLite database and Parquet files
- **Analysis**: Perform exploratory data analysis to understand fault patterns
- **Modeling**: Train and compare multiple ML models (Random Forest, XGBoost, LSTM)
- **Deployment**: Provide interactive dashboard for real-time fault prediction

### Fault Types Detected
1. **Healthy** - Normal operation, no faults
2. **Bear Bush Wear** - Bearing/bushing degradation
3. **Piston Wear** - Piston component deterioration
4. **Valve Wear** - Valve mechanism degradation

---

## 2. Project Architecture

```
Aviation_Simulation/
│
├── data/                          # Data storage
│   ├── raw/                       # Original CSV files (>50MB each)
│   │   ├── healthy1.csv
│   │   ├── healthy2.csv
│   │   ├── bearbush1.csv
│   │   ├── bearbush2.csv
│   │   ├── bearbush3.csv
│   │   ├── piston_wear1.csv
│   │   ├── piston_wear2.csv
│   │   ├── piston_wear3.csv
│   │   ├── valve_wear1.csv
│   │   ├── valve_wear2.csv
│   │   └── valve_wear3.csv
│   │
│   └── processed/                 # Processed parquet files
│       └── *.parquet              # 383 chunk files
│
├── db/                            # Database storage
│   └── aviation.db                # SQLite database
│
├── scripts/                       # Data processing scripts
│   ├── pipeline.py                # Main ETL pipeline
│   └── utils.py                   # Helper functions
│
├── analysis/                      # Analysis and modeling
│   ├── analysis.ipynb             # Jupyter notebook
│   └── README.md                  # Analysis documentation
│
├── tests/                         # Test suite
│   ├── test_bug_condition.py     # Bug detection tests
│   └── test_preservation.py      # Regression tests
│
└── .kiro/                         # Spec-driven development
    └── specs/
        └── aviation-pipeline-column-fix/
            ├── bugfix.md          # Bug requirements
            ├── design.md          # Technical design
            └── tasks.md           # Implementation tasks
```

---

## 3. Directory Structure Explained

### `/data/raw/`
**Purpose**: Stores original, unprocessed CSV files from hydraulic system sensors

**Characteristics**:
- Files are very large (>50MB each)
- Contains 11 CSV files (2 healthy, 3 bearbush, 3 piston_wear, 3 valve_wear)
- Each file has ~millions of sensor readings
- Column names are in English (title case with spaces)
- Contains duplicate "Time" columns (one per sensor)

**Why separate from processed?**
- Preserves original data for reproducibility
- Allows reprocessing with different parameters
- Backup in case of processing errors

### `/data/processed/`
**Purpose**: Stores cleaned, chunked data in efficient Parquet format

**Characteristics**:
- 383 Parquet files (one per chunk)
- Each chunk contains 2000 rows
- Standardized column names (lowercase with underscores)
- No duplicate columns
- No missing values
- Includes fault labels

**Why Parquet format?**
- **Columnar storage**: Faster queries on specific columns
- **Compression**: Smaller file sizes (~10x smaller than CSV)
- **Type preservation**: Maintains data types (no string-to-number conversion needed)
- **Fast I/O**: Much faster to read/write than CSV
- **Schema included**: Self-describing format

### `/db/`
**Purpose**: Centralized database for querying and analysis

**Why SQLite?**
- **No server required**: Embedded database, easy to deploy
- **ACID compliant**: Ensures data integrity
- **SQL queries**: Powerful filtering and aggregation
- **Portable**: Single file, easy to backup/share
- **Fast**: Optimized for read-heavy workloads

### `/scripts/`
**Purpose**: Production-ready data processing code

**Why Python scripts (not notebooks)?**
- **Automation**: Can be scheduled (cron jobs, task scheduler)
- **Version control**: Easier to track changes in Git
- **Testing**: Can write unit tests
- **Reusability**: Import functions in other scripts
- **Performance**: Runs faster without notebook overhead
- **Production deployment**: Can be containerized (Docker)

### `/analysis/`
**Purpose**: Exploratory analysis and model development

**Why Jupyter Notebook?**
- **Interactive**: See results immediately
- **Visualization**: Inline plots and charts
- **Experimentation**: Try different approaches quickly
- **Documentation**: Mix code, results, and explanations
- **Presentation**: Share findings with stakeholders
- **Prototyping**: Test ideas before production

### `/tests/`
**Purpose**: Ensure code correctness and prevent regressions

**Why separate test directory?**
- **Organization**: Keep tests separate from source code
- **CI/CD**: Easy to run all tests automatically
- **Coverage**: Track which code is tested
- **Regression prevention**: Catch bugs before deployment

---

## 4. Data Pipeline Scripts

### 4.1 `scripts/pipeline.py` - Main ETL Pipeline

**Purpose**: Orchestrates the entire data processing workflow

#### Key Components:

##### **Constants**
```python
DATA_FOLDER = r'D:\Aviation_Simulation\data\raw'
DB_PATH = r'D:\Aviation_Simulation\db\aviation.db'
CHUNK_SIZE = 2000
```

**Why these constants?**
- `DATA_FOLDER`: Centralized path configuration (easy to change)
- `DB_PATH`: Single source of truth for database location
- `CHUNK_SIZE = 2000`: Memory-efficient processing
  - Large files (>50MB) can't fit in RAM all at once
  - 2000 rows is a good balance between speed and memory
  - Allows processing files of any size

##### **Function: `process_file(filepath, conn)`**

**Purpose**: Process a single CSV file in chunks

**Parameters**:
- `filepath`: Path to the CSV file to process
- `conn`: SQLite database connection (reused for efficiency)

**Process Flow**:
```python
def process_file(filepath, conn):
    print(f"\nProcessing: {os.path.basename(filepath)}")
    
    # Step 1: Read CSV in chunks (memory-efficient)
    for i, chunk in enumerate(pd.read_csv(filepath, chunksize=CHUNK_SIZE)):
        
        # Step 2: Clean and transform data
        chunk = clean_chunk(chunk, filepath)
        
        # Step 3: Save to SQLite (for querying)
        chunk.to_sql("hydraulic_data", conn, if_exists="append", index=False)
        
        # Step 4: Save to Parquet (for fast loading)
        chunk.to_parquet(
            f"data/processed/{os.path.basename(filepath)}_chunk{i}.parquet",
            index=False
        )
```

**Why this approach?**
1. **Chunking**: Processes large files without loading entire file into memory
2. **Dual storage**: 
   - SQLite for SQL queries and filtering
   - Parquet for fast bulk loading in analysis
3. **Append mode**: Allows processing multiple files into same database
4. **Progress tracking**: Prints filename being processed

##### **Function: `main()`**

**Purpose**: Entry point that coordinates the entire pipeline

**Process Flow**:
```python
def main():
    # Step 1: Connect to database
    conn = sqlite3.connect(DB_PATH)
    
    # Step 2: Find all CSV files
    files = glob.glob(os.path.join(DATA_FOLDER, "*.csv"))
    
    # Step 3: Process each file
    for file in files:
        process_file(file, conn)
    
    # Step 4: Close connection
    conn.close()
    print("\n Pipeline completed safely!")
```

**Why this design?**
- **Single connection**: Reuses database connection (faster than opening/closing per file)
- **Glob pattern**: Automatically finds all CSV files (no hardcoding filenames)
- **Sequential processing**: Processes files one by one (predictable, easier to debug)
- **Clean shutdown**: Ensures database connection is properly closed

---

### 4.2 `scripts/utils.py` - Helper Functions

**Purpose**: Reusable data cleaning and transformation functions

#### Key Components:

##### **Dictionary: `CHINESE_TO_ENGLISH`**

```python
CHINESE_TO_ENGLISH = {
    '供油压力PT2_MPa': 'inlet_pressure',
    '控制口压力PT3_MPa': 'control_port_pressure',
    '排油口压力PT4_MPa': 'drain_pressure',
    # ... more mappings
}
```

**Purpose**: Maps Chinese column names to English standardized names

**Why needed?**
- **Backward compatibility**: Some older CSV files might have Chinese names
- **Internationalization**: Supports multiple data sources
- **Standardization**: Ensures consistent column names across all data

##### **Dictionary: `ENGLISH_TO_STANDARD`**

```python
ENGLISH_TO_STANDARD = {
    'Inlet pressure': 'inlet_pressure',
    'Control port pressure': 'control_port_pressure',
    'Drain pressure': 'drain_pressure',
    # ... more mappings
}
```

**Purpose**: Maps English title case names to standardized lowercase names

**Why needed?**
- **Current data format**: Actual CSV files use this format
- **Consistency**: Converts "Inlet pressure" → "inlet_pressure"
- **Database compatibility**: Lowercase names are SQL-friendly
- **Python conventions**: Follows snake_case naming

##### **Dictionary: `FILE_FAULT_MAP`**

```python
FILE_FAULT_MAP = {
    'healthy': 'Healthy',
    'bearbush': 'Bear Bush Wear',
    'piston_wear': 'Piston Wear',
    'valve_wear': 'Valve Wear',
}
```

**Purpose**: Maps filename prefixes to human-readable fault labels

**Why needed?**
- **Automatic labeling**: Extracts fault type from filename
- **No manual labeling**: Saves time and reduces errors
- **Scalability**: Easy to add new fault types

##### **List: `SENSOR_COLS`**

```python
SENSOR_COLS = list(CHINESE_TO_ENGLISH.values())
```

**Purpose**: Defines the expected sensor columns

**Why needed?**
- **Validation**: Ensures all required columns are present
- **Filtering**: Removes unwanted columns
- **Documentation**: Lists all sensors in one place

##### **Function: `detect_fault(filepath)`**

```python
def detect_fault(filepath):
    fname = os.path.basename(filepath).lower()
    for prefix, label in FILE_FAULT_MAP.items():
        if fname.startswith(prefix):
            return label
    return 'Unknown'
```

**Purpose**: Automatically determines fault type from filename

**How it works**:
1. Extracts filename from full path
2. Converts to lowercase for case-insensitive matching
3. Checks if filename starts with known prefix
4. Returns corresponding fault label
5. Returns 'Unknown' if no match found

**Example**:
- `"healthy1.csv"` → `"Healthy"`
- `"bearbush2.csv"` → `"Bear Bush Wear"`
- `"piston_wear3.csv"` → `"Piston Wear"`

##### **Function: `clean_chunk(df, filepath)`**

**Purpose**: Core data cleaning and transformation logic

**Process Flow**:

```python
def clean_chunk(df, filepath):
    # Step 1: Drop Time columns
    time_cols = [c for c in df.columns if c.startswith('Time')]
    df = df.drop(columns=time_cols, errors='ignore')
```
**Why?** Time columns are duplicates (one per sensor) and not useful for analysis

```python
    # Step 2: Rename columns (try both mappings)
    df = df.rename(columns=CHINESE_TO_ENGLISH)
    df = df.rename(columns=ENGLISH_TO_STANDARD)
```
**Why?** Supports both Chinese and English column names (backward compatible)

```python
    # Step 3: Keep only sensor columns
    keep_cols = [c for c in SENSOR_COLS if c in df.columns]
    df = df[keep_cols]
```
**Why?** Removes any extra columns that aren't sensors

```python
    # Step 4: Convert to numeric
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
```
**Why?** 
- Ensures all values are numbers (not strings)
- `errors='coerce'` converts invalid values to NaN (doesn't crash)

```python
    # Step 5: Drop rows with missing values
    df.dropna(inplace=True)
```
**Why?** ML models can't handle missing values, so remove incomplete rows

```python
    # Step 6: Add fault label
    df['fault'] = detect_fault(filepath)
    
    return df
```
**Why?** Adds the target variable for supervised learning

---

## 5. Analysis Notebook

### 5.1 Why Jupyter Notebook?

**Jupyter notebooks are ideal for data science because**:

1. **Interactive Development**
   - Run code cell-by-cell
   - See results immediately
   - Iterate quickly on ideas

2. **Visualization**
   - Plots appear inline
   - Interactive widgets (sliders, dropdowns)
   - Rich media (images, videos, HTML)

3. **Documentation**
   - Mix code, results, and explanations
   - Markdown for formatted text
   - LaTeX for mathematical equations

4. **Reproducibility**
   - Captures entire analysis workflow
   - Others can re-run and verify results
   - Version control friendly (with tools like nbdime)

5. **Presentation**
   - Share findings with non-technical stakeholders
   - Export to HTML, PDF, slides
   - Publish on GitHub, nbviewer

### 5.2 Notebook Structure

The notebook is organized into logical sections:

#### **Section 1: Data Loading**
- Connects to SQLite database
- Loads processed data
- Displays basic statistics

**Why separate from pipeline?**
- Pipeline runs once (data processing)
- Analysis runs many times (experimentation)
- Different purposes, different tools

#### **Section 2: EDA (Exploratory Data Analysis)**
- Visualizes fault distributions
- Creates violin plots for sensors
- Shows time series patterns
- Generates correlation heatmap

**Purpose**: Understand data before modeling

#### **Section 3: Data Preparation**
- Splits data (train/test)
- Scales features
- Encodes labels

**Why in notebook?**
- Experiment with different split ratios
- Try different scaling methods
- Visualize distributions

#### **Section 4: Model Training**
- Trains Random Forest
- Trains XGBoost
- Trains LSTM

**Why three models?**
- **Random Forest**: Baseline, fast, explainable
- **XGBoost**: Best accuracy, industry standard
- **LSTM**: Captures time-series patterns

#### **Section 5: Model Comparison**
- Confusion matrices
- Accuracy comparison
- Feature importance

**Purpose**: Choose best model for deployment

#### **Section 6: Interactive Dashboard**
- Live prediction with sliders
- Real-time fault classification
- Confidence visualization

**Purpose**: Demonstrate model in action

---

## 6. Why Separate Environments?

### 6.1 Python Scripts vs Jupyter Notebooks

| Aspect | Python Scripts | Jupyter Notebooks |
|--------|---------------|-------------------|
| **Purpose** | Production, automation | Exploration, presentation |
| **Execution** | Run once, start to finish | Run cell-by-cell |
| **Output** | Logs, files, database | Inline plots, tables |
| **Version Control** | Easy (plain text) | Harder (JSON format) |
| **Testing** | Unit tests, CI/CD | Manual verification |
| **Deployment** | Docker, cron jobs | JupyterHub, Binder |
| **Performance** | Faster (no overhead) | Slower (notebook overhead) |
| **Debugging** | Print, logging, debugger | Print, inline display |

### 6.2 When to Use Each

**Use Python Scripts for**:
- Data pipelines (ETL)
- Scheduled jobs
- Production code
- APIs and web services
- Command-line tools

**Use Jupyter Notebooks for**:
- Data exploration
- Prototyping models
- Creating visualizations
- Documenting analysis
- Teaching and presentations

### 6.3 Our Project's Approach

**Scripts (`scripts/`)**: 
- Process raw data → database
- Run once or on schedule
- Production-ready, tested code

**Notebook (`analysis/`)**: 
- Load processed data → models
- Run many times during development
- Experimental, iterative code

**This separation provides**:
- **Modularity**: Each component has clear responsibility
- **Reusability**: Scripts can be imported in notebooks
- **Maintainability**: Easier to update and debug
- **Scalability**: Can deploy scripts and notebooks separately

---

## 7. Workflow Explanation

### 7.1 Complete Data Flow

```
Raw CSV Files (data/raw/)
         ↓
    [pipeline.py]
         ↓
    [utils.py: clean_chunk()]
         ↓
    ┌────────────────┐
    ↓                ↓
SQLite DB      Parquet Files
(db/)          (data/processed/)
    ↓                ↓
    └────────┬───────┘
             ↓
    [analysis.ipynb]
             ↓
    ┌────────┴────────┐
    ↓                 ↓
  EDA            ML Models
Visualizations   (RF, XGB, LSTM)
    ↓                 ↓
Dashboard      Predictions
```

### 7.2 Step-by-Step Execution

**Step 1: Data Processing (One-time or Scheduled)**
```bash
python scripts/pipeline.py
```
- Reads all CSV files from `data/raw/`
- Cleans and transforms data
- Saves to SQLite database
- Saves to Parquet files
- Takes ~5-10 minutes for all files

**Step 2: Analysis and Modeling (Iterative)**
```bash
jupyter notebook analysis/analysis.ipynb
```
- Loads data from database
- Performs EDA
- Trains models
- Evaluates performance
- Creates interactive dashboard
- Takes ~5 minutes to run all cells

### 7.3 Why This Workflow?

**Advantages**:
1. **Separation of Concerns**: Data processing separate from analysis
2. **Efficiency**: Process data once, analyze many times
3. **Flexibility**: Can update models without reprocessing data
4. **Scalability**: Can add more data sources easily
5. **Reproducibility**: Clear, documented workflow

---

## 8. Function-by-Function Breakdown

### 8.1 `pipeline.py` Functions

#### `process_file(filepath, conn)`

**Input**:
- `filepath` (str): Full path to CSV file
- `conn` (sqlite3.Connection): Database connection

**Output**: None (side effects: writes to database and files)

**What it does**:
1. Opens CSV file in chunks
2. Cleans each chunk
3. Saves to database
4. Saves to Parquet file

**Why chunking?**
- Files are >50MB (millions of rows)
- Can't load entire file into memory
- Processes 2000 rows at a time

**Example**:
```python
conn = sqlite3.connect('db/aviation.db')
process_file('data/raw/healthy1.csv', conn)
# Result: Data added to database and parquet files created
```

#### `main()`

**Input**: None

**Output**: None (side effects: processes all files)

**What it does**:
1. Connects to database
2. Finds all CSV files
3. Processes each file
4. Closes database connection

**Why separate from process_file?**
- `main()` orchestrates the workflow
- `process_file()` handles individual files
- Separation of concerns

**Example**:
```python
main()
# Result: All CSV files processed
```

### 8.2 `utils.py` Functions

#### `detect_fault(filepath)`

**Input**: `filepath` (str) - Path to CSV file

**Output**: `str` - Fault label

**What it does**:
1. Extracts filename from path
2. Converts to lowercase
3. Matches against known prefixes
4. Returns fault label

**Logic**:
```python
"healthy1.csv" → "healthy" → "Healthy"
"bearbush2.csv" → "bearbush" → "Bear Bush Wear"
"unknown.csv" → no match → "Unknown"
```

**Why lowercase?**
- Case-insensitive matching
- Handles "Healthy1.csv" and "healthy1.csv" the same

**Example**:
```python
detect_fault("data/raw/piston_wear1.csv")
# Returns: "Piston Wear"
```

#### `clean_chunk(df, filepath)`

**Input**:
- `df` (pd.DataFrame): Raw data chunk
- `filepath` (str): Source file path

**Output**: `pd.DataFrame` - Cleaned data chunk

**What it does**:
1. Drops Time columns
2. Renames columns to standard format
3. Keeps only sensor columns
4. Converts to numeric
5. Drops rows with missing values
6. Adds fault label

**Transformations**:

**Before**:
```
Time | Inlet pressure | Time.1 | Control port pressure | ...
0.0  | 0.75          | 0.0    | 0.65                  | ...
0.01 | 0.78          | 0.01   | 0.62                  | ...
```

**After**:
```
inlet_pressure | control_port_pressure | ... | fault
0.75          | 0.65                  | ... | Healthy
0.78          | 0.62                  | ... | Healthy
```

**Why each step?**
1. **Drop Time**: Duplicates, not useful
2. **Rename**: Standardize column names
3. **Keep sensors**: Remove extra columns
4. **Convert numeric**: Ensure correct data types
5. **Drop NaN**: ML models need complete data
6. **Add fault**: Target variable for supervised learning

**Example**:
```python
raw_chunk = pd.read_csv("data/raw/healthy1.csv", nrows=100)
clean_chunk_data = clean_chunk(raw_chunk, "data/raw/healthy1.csv")
# Result: Cleaned DataFrame with 11 sensors + fault label
```

---

## 9. Key Design Decisions

### 9.1 Why SQLite?

**Alternatives considered**:
- CSV files: Too slow for queries
- PostgreSQL: Overkill, requires server
- MongoDB: Not ideal for tabular data

**Why SQLite wins**:
- No server setup required
- Fast for read-heavy workloads
- ACID compliant
- Single file (easy backup)
- Built into Python

### 9.2 Why Parquet?

**Alternatives considered**:
- CSV: Too slow, no compression
- JSON: Inefficient for tabular data
- HDF5: Complex, less portable

**Why Parquet wins**:
- Columnar storage (fast column access)
- Excellent compression
- Preserves data types
- Industry standard (Spark, Pandas)
- Fast I/O

### 9.3 Why Chunk Processing?

**Alternatives considered**:
- Load entire file: Runs out of memory
- Line-by-line: Too slow

**Why chunking wins**:
- Memory-efficient
- Reasonable speed
- Handles files of any size
- Parallelizable (future enhancement)

### 9.4 Why Three Models?

**Random Forest**:
- Baseline model
- Fast training
- Feature importance
- Explainable

**XGBoost**:
- State-of-the-art accuracy
- Handles imbalanced data
- Robust to outliers
- Industry standard

**LSTM**:
- Captures temporal patterns
- Deep learning approach
- Handles sequences
- Future-proof (can add more layers)

---

## 10. Common Questions

### Q: Why not use one big script?

**A**: Separation of concerns
- `pipeline.py`: Data processing
- `utils.py`: Reusable functions
- `analysis.ipynb`: Modeling and visualization

Each has a clear purpose, easier to maintain.

### Q: Why not process data in the notebook?

**A**: Notebooks are for exploration, not production
- Scripts are faster
- Scripts can be automated
- Scripts are easier to test
- Notebooks are for iterative analysis

### Q: Why save to both SQLite and Parquet?

**A**: Different use cases
- SQLite: SQL queries, filtering, aggregation
- Parquet: Fast bulk loading for ML

### Q: Why not use a cloud database?

**A**: Simplicity and portability
- No internet required
- No costs
- Easy to share (single file)
- Can migrate to cloud later if needed

### Q: Can I add more fault types?

**A**: Yes! Just:
1. Add CSV files to `data/raw/`
2. Update `FILE_FAULT_MAP` in `utils.py`
3. Run `pipeline.py`
4. Re-run notebook

---

## 11. Performance Considerations

### Memory Usage
- **Chunking**: Processes 2000 rows at a time (~1MB per chunk)
- **Total RAM needed**: ~2GB for full analysis
- **Database size**: ~100MB for 42,000 rows

### Processing Time
- **Pipeline**: ~5-10 minutes for all files
- **Random Forest**: ~10 seconds
- **XGBoost**: ~15 seconds
- **LSTM**: ~2-3 minutes (20 epochs)

### Optimization Opportunities
1. **Parallel processing**: Process multiple files simultaneously
2. **GPU acceleration**: Use GPU for LSTM training
3. **Incremental updates**: Only process new data
4. **Caching**: Cache processed chunks

---

## 12. Future Enhancements

### Data Pipeline
- [ ] Add data validation checks
- [ ] Implement incremental updates
- [ ] Add logging and monitoring
- [ ] Parallelize file processing

### Analysis
- [ ] Add more models (SVM, Neural Networks)
- [ ] Implement hyperparameter tuning
- [ ] Add cross-validation
- [ ] Create automated reports

### Deployment
- [ ] Containerize with Docker
- [ ] Create REST API
- [ ] Deploy dashboard to web
- [ ] Add real-time monitoring

---

## 13. Troubleshooting

### Issue: "Memory Error"
**Solution**: Reduce `CHUNK_SIZE` in `pipeline.py`

### Issue: "Database locked"
**Solution**: Close all connections before running pipeline

### Issue: "Module not found"
**Solution**: Install dependencies: `pip install -r requirements.txt`

### Issue: "Notebook kernel dies"
**Solution**: Reduce LSTM epochs or batch size

---

## Conclusion

This project demonstrates a complete ML pipeline:
1. **Data Processing**: Automated, efficient, scalable
2. **Storage**: Dual format (SQLite + Parquet)
3. **Analysis**: Interactive, visual, comprehensive
4. **Modeling**: Multiple approaches, compared
5. **Deployment**: Interactive dashboard

The separation of scripts and notebooks provides the best of both worlds: production-ready data processing and flexible, interactive analysis.

---

**Last Updated**: May 17, 2026
**Version**: 1.0
**Author**: Aviation Simulation Team
