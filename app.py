import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import numpy as np

# Charger les modèles entraînés
rf_model = joblib.load("model/rf_model.pkl")
xgb_model = joblib.load("model/xgboost_model.pkl")

# Titre de l'application
st.title("🔋 Comparaison des Modèles de Prédiction du SOC des Batteries Li-ion")

# Upload du fichier CSV
uploaded_file = st.file_uploader("📂 Importer un fichier CSV contenant les données de la batterie", type=["csv"])

if uploaded_file is not None:
    # Lecture du fichier
    df = pd.read_csv(uploaded_file)
    st.write("Aperçu des données :", df.head())

    # Vérification des colonnes requises
    required_columns = ["I", "V", "T_avg", "E", "Q"]
    if all(col in df.columns for col in required_columns):
        
        # Faire les prédictions avec les deux modèles
        df["SOC_RF"] = rf_model.predict(df[required_columns])
        df["SOC_XGB"] = xgb_model.predict(df[required_columns])
        
        # Afficher les résultats
        st.subheader("📊 Résultats de la Prédiction")
        st.write(df[["I", "V", "T_avg", "E", "Q", "SOC_RF", "SOC_XGB"]].head())
        
        # Visualisation des prédictions
        st.subheader("📈 Comparaison des Prédictions")
        plt.figure(figsize=(10, 5))
        plt.plot(df.index, df["SOC_RF"], label="Random Forest", color="blue")
        plt.plot(df.index, df["SOC_XGB"], label="XGBoost", color="red", linestyle="dashed")
        plt.xlabel("Index")
        plt.ylabel("State of Charge (%)")
        plt.title("Évolution du SOC Prédit par les Modèles")
        plt.legend()
        st.pyplot(plt)
        
        # Calcul des métriques
        from sklearn.metrics import mean_squared_error, r2_score
        rmse_rf = np.sqrt(mean_squared_error(df["SOC_XGB"], df["SOC_RF"]))
        r2_rf = r2_score(df["SOC_XGB"], df["SOC_RF"])
        rmse_xgb = np.sqrt(mean_squared_error(df["SOC_RF"], df["SOC_XGB"]))
        r2_xgb = r2_score(df["SOC_RF"], df["SOC_XGB"])
        
        # Affichage des métriques
        st.subheader("📊 Comparaison des Performances")
        metrics_df = pd.DataFrame({
            "Modèle": ["Random Forest", "XGBoost"],
            "RMSE": [rmse_rf, rmse_xgb],
            "R²": [r2_rf, r2_xgb]
        })
        st.write(metrics_df)
        
        # Graphique des métriques
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(["Random Forest", "XGBoost"], [rmse_rf, rmse_xgb], color=['blue', 'red'])
        ax.set_ylabel("RMSE")
        ax.set_title("Comparaison du RMSE")
        st.pyplot(fig)
        
        # Option pour télécharger les résultats
        st.download_button(
            label="📥 Télécharger les Prédictions (CSV)",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="comparaison_predictions.csv",
            mime="text/csv",
        )
    else:
        st.error("Le fichier CSV doit contenir les colonnes suivantes : I, V, T_avg, E, Q")