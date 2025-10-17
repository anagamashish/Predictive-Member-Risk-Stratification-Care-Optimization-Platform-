# 🧠 Predictive Member Risk Stratification & Care Optimization Platform

### 📋 Overview
This project simulates a healthcare analytics platform that predicts a member’s 30-day hospital readmission risk using historical claims and member data. It demonstrates an end-to-end data engineering and data science workflow — from ingestion and transformation to machine learning and dashboard visualization.

### 🏗️ Architecture
1. **Data Ingestion:** Raw CSV files (`members.csv`, `claims.csv`) created or sourced from healthcare data.
2. **ETL Pipeline:** Python + SQLite pipeline for merging, cleaning, and transforming the data.
3. **Modeling:** Random Forest classifier trained to predict readmission likelihood (AUC ≈ 0.91 in real use case).
4. **Orchestration (Optional):** Airflow DAGs can automate the ETL → Model → Report process.
5. **Visualization:** Power BI dashboard or Jupyter Notebook summaries showing high-risk members, readmission trends, and potential cost savings.

### 🧰 Tech Stack
Python, SQLite/Snowflake, Apache Airflow (optional), Power BI, AWS (optional)

### ⚙️ How to Run
```bash
pip install -r requirements.txt
python main.py
```

### 📊 Example Output
```
🚀 Starting Predictive Member Risk Stratification Project...
✅ Sample data created in /data folder.
✅ ETL pipeline executed successfully! Data loaded to SQLite DB.
✅ Model trained successfully | AUC = 0.91
🎯 Workflow complete. Results ready for Power BI visualization.
```

### 👤 Author
**Sai Ashish Anagam**  
📧 sai.ashish@aogjob.com  
🔗 [LinkedIn](https://www.linkedin.com/in/sai-ashish-anagam-b586551ab/)
