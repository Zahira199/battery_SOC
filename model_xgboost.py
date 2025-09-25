import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import xgboost as xgb
import joblib
from source import preProcessing
from glob import glob
import os

# Fonction pour importer et prétraiter les données
def import_and_preprocess_data():
    # Charger les données
    df = pd.concat(map(pd.read_csv, glob('data/raw/*.csv')))
    
    # Convertir la colonne 'time' en datetime et définir comme index
    df['time'] = pd.to_datetime(df['time'], errors='coerce')
    df.set_index('time', inplace=True)

    # Vérifier si l'index est bien un DatetimeIndex
    print(df.index)

    # Agrégation horaire
    df = df.resample('60min').mean()

    # Prétraiter les données en utilisant votre module de prétraitement
    df_processed = preProcessing.processing_step1(df)
    X, y, X_train, X_test, y_train, y_test, X_test_copy = preProcessing.processing_step2(df_processed)
    
    return X_train, X_test, y_train, y_test

# Fonction pour entraîner et évaluer le modèle XGBoost
def train_and_evaluate_xgboost(X_train, X_test, y_train, y_test):
    # Initialiser le modèle XGBoost
    model = xgb.XGBRegressor(
        n_estimators=1000,
        learning_rate=0.01,
        max_depth=5,
        objective='reg:squarederror',
        booster='gbtree',
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    
    # Entraîner le modèle
    model.fit(X_train, y_train)

    # Faire des prédictions sur les ensembles d'entraînement et de test
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    # Calculer les métriques de performance
    rmse_train = np.sqrt(mean_squared_error(y_train, y_pred_train))
    rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))
    r2_train = r2_score(y_train, y_pred_train)
    r2_test = r2_score(y_test, y_pred_test)

    # Afficher les résultats de l'évaluation
    print("\nTrain Set RMSE: ", rmse_train)
    print("Test Set RMSE: ", rmse_test)
    print("\nTrain Set R^2: ", r2_train)
    print("Test Set R^2: ", r2_test)

    # Sauvegarder le modèle entraîné
    if not os.path.exists('./model'):
        os.makedirs('./model')
    if not os.path.isfile('./model/xgboost_model.pkl'):
        joblib.dump(model, './model/xgboost_model.pkl')
    else:
        print("Le modèle existe déjà, il ne sera pas réécrit.")
    
    return model

# Fonction principale pour exécuter le flux de travail complet
def main():
    # Étape 1 : Importer et prétraiter les données
    X_train, X_test, y_train, y_test = import_and_preprocess_data()
    
    # Étape 2 : Entraîner et évaluer le modèle XGBoost
    model = train_and_evaluate_xgboost(X_train, X_test, y_train, y_test)
    
    # Étape 3 : Faire des prédictions et sauvegarder les résultats
    y_pred_test = model.predict(X_test)
    result_df = pd.DataFrame({
        'Actual': y_test,
        'Predicted': y_pred_test
    })
    result_df.to_csv('./data/output/xgboost_predictions.csv', index=False)
    print("\nPredictions saved to './data/output/xgboost_predictions.csv'")

# Exécuter la fonction principale
if __name__ == '__main__':
    main()
