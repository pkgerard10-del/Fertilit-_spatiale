
import pandas as pd
import folium
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.multicomp import pairwise_tukeyhsd

# =========================
# 1. CHEMINS
# =========================
source_file = r"C:\Users\administrateur local\Desktop\points_echantillonnage_sol_zone_pilote.csv"
clean_file = r"C:\Users\administrateur local\Desktop\Fertilité_spatiale\data\points_echantillonnage_sol_zone_pilote_clean.csv"
output_dir = r"C:\Users\administrateur local\Desktop\Fertilité_spatiale\outputs"
os.makedirs(os.path.dirname(clean_file), exist_ok=True)
os.makedirs(output_dir, exist_ok=True)

# =========================
# 2. NETTOYAGE DU FICHIER
# =========================
df = pd.read_csv(source_file)
df["phosphore_ppm"] = df["phosphore_ppm"].fillna(df["phosphore_ppm"].mean())
df.to_csv(clean_file, index=False)

# =========================
# 3. ANOVA ET TEST DE TUKEY
# =========================
anova_model = ols('phosphore_ppm ~ C(id_parcelle)', data=df).fit()
anova_table = sm.stats.anova_lm(anova_model, typ=2)
anova_table.to_csv(os.path.join(output_dir, "anova_par_parcelle.csv"))

tukey = pairwise_tukeyhsd(endog=df["phosphore_ppm"].dropna(),
                          groups=df["id_parcelle"].dropna(),
                          alpha=0.05)
with open(os.path.join(output_dir, "tukey_test.txt"), "w") as f:
    f.write(str(tukey))

# =========================
# 4. ANALYSE COMPARATIVE
# =========================
comparaison = df.groupby("id_parcelle")[["ph_eau","matiere_organique_pct","phosphore_ppm"]].mean()
comparaison.to_csv(os.path.join(output_dir, "moyennes_par_parcelle.csv"))

# =========================
# 5. ACP + VISUALISATIONS
# =========================
X = df[["ph_eau","matiere_organique_pct","phosphore_ppm"]].dropna()
X_scaled = StandardScaler().fit_transform(X)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Cercle de corrélation
fig, ax = plt.subplots(figsize=(6,6))
circle = plt.Circle((0,0),1,color='blue',fill=False)
ax.add_artist(circle)
for i, var in enumerate(["pH eau","Matière organique (%)","Phosphore (ppm)"]):
    ax.arrow(0,0,pca.components_[0,i],pca.components_[1,i],
             head_width=0.05, head_length=0.05, fc='red', ec='red')
    plt.text(pca.components_[0,i]*1.1,pca.components_[1,i]*1.1,var,
             color='black', ha='center', va='center')
plt.xlim(-1.1,1.1); plt.ylim(-1.1,1.1)
plt.xlabel("PC1"); plt.ylabel("PC2")
plt.title("Cercle de corrélation ACP")
plt.grid(); plt.axhline(0,color='grey'); plt.axvline(0,color='grey')
plt.savefig(os.path.join(output_dir,"ACP_cercle_correlation.png"))
plt.close()

# Clustering K-means
kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(X_scaled)
df.loc[X.index, "cluster"] = clusters
df.to_csv(os.path.join(output_dir, "donnees_clusters.csv"), index=False)

# Scatter plot ACP avec clusters
df_plot = pd.DataFrame(X_pca, columns=["PC1","PC2"])
df_plot["cluster"] = df.loc[X.index,"cluster"]
plt.figure(figsize=(8,6))
sns.scatterplot(data=df_plot, x="PC1", y="PC2", hue="cluster", palette="Set1", s=80)
plt.title("Projection des individus sur ACP")
plt.savefig(os.path.join(output_dir,"ACP_individus_clusters.png"))
plt.close()

# =========================
# 6. ANALYSE PREDICTIVE + VISUALISATIONS
# =========================
X_pred = df[["ph_eau","matiere_organique_pct","altitude_m"]].dropna()
y_pred = df.loc[X_pred.index, "phosphore_ppm"]

X_train, X_test, y_train, y_test = train_test_split(X_pred, y_pred, test_size=0.2, random_state=42)
model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)
score = model.score(X_test, y_test)
with open(os.path.join(output_dir, "score_predictif.txt"), "w") as f:
    f.write(f"Score R² : {score}")

y_pred_values = model.predict(X_test)

# Histogramme des prédictions
plt.figure(figsize=(8,6))
plt.hist(y_pred_values, bins=15, color="skyblue", edgecolor="black")
plt.title("Histogramme des valeurs prédites")
plt.savefig(os.path.join(output_dir,"prediction_histogramme.png"))
plt.close()

# Boxplot réel vs prédit
plt.figure(figsize=(8,6))
sns.boxplot(data=[y_test, y_pred_values], palette="Set2")
plt.xticks([0,1], ["Réel","Prédit"])
plt.title("Boîte à moustaches Réel vs Prédit")
plt.savefig(os.path.join(output_dir,"prediction_boxplot.png"))
plt.close()

# Camembert des clusters
cluster_counts = df["cluster"].value_counts()
plt.figure(figsize=(6,6))
plt.pie(cluster_counts, labels=cluster_counts.index, autopct="%1.1f%%", colors=["blue","green","red"])
plt.title("Répartition des clusters")
plt.savefig(os.path.join(output_dir,"clusters_camembert.png"))
plt.close()

# =========================
# 7. CARTOGRAPHIE
# =========================
m = folium.Map(location=[df["latitude"].mean(), df["longitude"].mean()], zoom_start=10)
for _, row in df.iterrows():
    folium.CircleMarker(
        location=[row["latitude"], row["longitude"]],
        radius=5,
        popup=f"{row['id_point']} | Parcelle: {row['id_parcelle']} | pH: {row['ph_eau']:.2f} | Cluster: {row.get('cluster','NA')}",
        color="blue" if row.get("cluster",0) == 0 else "green" if row.get("cluster",0) == 1 else "red",
        fill=True
    ).add_to(m)
m.save(os.path.join(output_dir,"carte_sol_clusters.html"))

# =========================
# 8. LISTE DES FICHIERS GÉNÉRÉS
# =========================
print("\n✅ Fichiers générés dans outputs :")
for fichier in os.listdir(output_dir):
    print("-", fichier)
