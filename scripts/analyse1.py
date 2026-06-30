
import pandas as pd
import folium
import seaborn as sns
import matplotlib.pyplot as plt
import os

# =========================
# 1. IMPORTATION DES DONNÉES
# =========================
# Fichier brut sur le bureau
source_file = r"C:\Users\administrateur local\Desktop\points_echantillonnage_sol_zone_pilote.csv"

# Charger les données
df = pd.read_csv(source_file)

# Créer dossier outputs dans le projet
output_dir = r"C:\Users\administrateur local\Desktop\Fertilité_spatiale\outputs"
os.makedirs(output_dir, exist_ok=True)

# =========================
# 2. ANALYSE DESCRIPTIVE
# =========================
desc_stats = df[["ph_eau", "matiere_organique_pct", "phosphore_ppm"]].describe()
desc_stats.to_csv(os.path.join(output_dir, "statistiques_descriptives.csv"))

moyennes_par_parcelle = df.groupby("id_parcelle")[["ph_eau", "matiere_organique_pct", "phosphore_ppm"]].mean()
moyennes_par_parcelle.to_csv(os.path.join(output_dir, "moyennes_par_parcelle.csv"))

# =========================
# 3. CORRÉLATIONS ENTRE VARIABLES
# =========================
correlations = df[["ph_eau", "matiere_organique_pct", "phosphore_ppm"]].corr()
correlations.to_csv(os.path.join(output_dir, "correlations.csv"))

plt.figure(figsize=(6,4))
sns.heatmap(correlations, annot=True, cmap="coolwarm")
plt.title("Corrélations entre variables du sol")
plt.savefig(os.path.join(output_dir, "correlations_heatmap.png"))
plt.close()

# =========================
# 4. CLASSIFICATION PAR PARCELLE
# =========================
df_class = df.groupby("id_parcelle")["ph_eau"].mean().reset_index()
df_class["classe_pH"] = pd.cut(df_class["ph_eau"],
                               bins=[0,5.5,7,14],
                               labels=["Acide","Neutre","Basique"])
df_class.to_csv(os.path.join(output_dir, "classification_par_parcelle.csv"), index=False)

# =========================
# 5. CARTOGRAPHIE INTERACTIVE
# =========================
m = folium.Map(location=[df["latitude"].mean(), df["longitude"].mean()], zoom_start=10)

for _, row in df.iterrows():
    folium.CircleMarker(
        location=[row["latitude"], row["longitude"]],
        radius=5,
        popup=f"{row['id_point']} | Parcelle: {row['id_parcelle']} | pH: {row['ph_eau']:.2f}",
        color="green" if row["ph_eau"] >= 6 else "red",
        fill=True
    ).add_to(m)

map_path = os.path.join(output_dir, "carte_sol.html")
m.save(map_path)

# =========================
# 6. LISTE DES FICHIERS GÉNÉRÉS
# =========================
print("\nFichiers générés dans outputs :")
print(os.listdir(output_dir))
