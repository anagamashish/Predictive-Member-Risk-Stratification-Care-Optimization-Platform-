import pandas as pd
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
import os

def load_data():
    os.makedirs('data', exist_ok=True)
    members = pd.DataFrame({
        'member_id': [1,2,3,4,5],
        'age': [45, 63, 51, 38, 72],
        'gender': ['M','F','M','F','M']
    })

    claims = pd.DataFrame({
        'claim_id': [101,102,103,104,105],
        'member_id': [1,2,3,4,5],
        'claim_amount': [2300, 4100, 1200, 800, 3500],
        'diagnosis_code': ['E11','I10','E11','J45','I10'],
        'readmitted': [0,1,0,0,1]
    })

    members.to_csv('data/members.csv', index=False)
    claims.to_csv('data/claims.csv', index=False)
    print("✅ Sample data created in /data folder.")

def etl_pipeline():
    members = pd.read_csv('data/members.csv')
    claims = pd.read_csv('data/claims.csv')
    merged = claims.merge(members, on='member_id')
    merged['total_claims'] = merged.groupby('member_id')['claim_amount'].transform('sum')

    engine = create_engine('sqlite:///healthcare.db')
    merged.to_sql('member_claims', con=engine, if_exists='replace', index=False)
    print("✅ ETL pipeline executed successfully! Data loaded to SQLite DB.")

def train_model():
    engine = create_engine('sqlite:///healthcare.db')
    df = pd.read_sql('SELECT * FROM member_claims', con=engine)

    X = df[['age', 'total_claims', 'claim_amount']]
    y = df['readmitted']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, preds)
    print(f"✅ Model trained successfully | AUC = {auc:.2f}")

if __name__ == "__main__":
    print("🚀 Starting Predictive Member Risk Stratification Project...")
    load_data()
    etl_pipeline()
    train_model()
    print("🎯 Workflow complete. Results ready for Power BI visualization.")