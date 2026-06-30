
import pandas as pd

# Charger le fichier depuis ton projet

df = pd.read_csv(r"C:\Users\administrateur local\Fertilité_spatiale\data\points_echantillonnage_sol_zone_pilote.csv")

# 1. Aperçu des données

print(df.info())
print(df.isna().sum())  # Compter les valeurs manquantes

# 2. Remplacer les valeurs manquantes de phosphore par la moyenne

df["phosphore_ppm"] = df["phosphore_ppm"].fillna(df["phosphore_ppm"].mean())

# 3. Supprimer les doublons éventuels

df = df.drop_duplicates()

# 4. Vérifier les types

df["ph_eau"] = pd.to_numeric(df["ph_eau"], errors="coerce")
df["matiere_organique_pct"] = pd.to_numeric(df["matiere_organique_pct"], errors="coerce")

# 5. Sauvegarder le fichier nettoyé

df.to_csv(r"C:\Users\administrateur local\Fertilité_spatiale\data\points_echantillonnage_sol_zone_pilote_clean.csv", index=False)

print("Nettoyage terminé et fichier sauvegardé.")
