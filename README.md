# Canadian Macroeconomic Analysis

## Overview
This project analyzes the relationship between **inflation, unemployment, and interest rates in Canada** using real-world macroeconomic data.

The objective is to evaluate key economic theories such as the **Phillips Curve** and examine how monetary policy affects inflation over time.

---

## Key Questions
- Is there a relationship between inflation and unemployment in Canada?
- Do interest rates influence inflation?
- Is there a time lag between monetary policy and its impact on inflation?

---

## Data Sources
- Statistics Canada (Unemployment Rate)
- Bank of Canada (Interest Rate, CPI)

All data was cleaned and aligned into a consistent monthly time series.

---

## Tools & Technologies
- Python  
- Pandas  
- NumPy  
- Matplotlib  
- Statsmodels  

---

## Methodology
1. Data cleaning and preparation  
2. Time series visualization  
3. Correlation analysis  
4. Lag analysis (3–12 months)  
5. Multiple linear regression  

---

## Key Findings
- Strong negative relationship between inflation and unemployment (Phillips Curve)  
- Interest rates show delayed impact on inflation  
- Model explains ~65% of inflation variation (R² ≈ 0.65)  

---

## How to Run

### 1. Install dependencies
```bash
python3 -m pip install -r requirements.txt
```

### 2. Project structure
```
macro-analysis/
├── data/
│   ├── inflation.csv
│   ├── unemployment.csv
│   └── interest_rate.csv
├── visuals/
├── results/
├── macro_analysis.py
├── requirements.txt
└── README.md
```

### 3. Run the script
```bash
python3 macro_analysis.py
```

### 4. Output
After running:
- `visuals/` → charts (graphs, plots)
- `results/` → correlation, regression, summary files

### 5. Optional (custom path)
```bash
python3 macro_analysis.py --base-dir "path/to/project"
```

---

## Project Structure
- `data/` → cleaned datasets  
- `visuals/` → generated charts  
- `results/` → analysis outputs  
- `macro_analysis.py` → main script  

---

## Limitations
- Dataset limited to 2020–2023  
- External shocks (e.g., COVID-19) may affect results  
- Correlation does not imply causation  

---

## Future Improvements
- Extend dataset to longer time range  
- Add more variables (GDP, wages)  
- Apply advanced econometric models  

---

## Note
This project demonstrates the application of macroeconomic theory using real-world data, combining statistical analysis with economic reasoning.
