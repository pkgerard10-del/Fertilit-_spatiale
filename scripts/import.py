
import os
import shutil

# Chemin du fichier source (sur ton bureau)

source_file = r"C:\Users\administrateur local\Desktop\points_echantillonnage_sol_zone_pilote.csv"

# Chemin du projet

project_dir = r"C:\Users\administrateur local\Fertilité_spatiale"
data_dir = os.path.join(project_dir, "data")

# Créer le dossier data s'il n'existe pas

os.makedirs(data_dir, exist_ok=True)

# Chemin de destination

destination_file = os.path.join(data_dir, "points_echantillonnage_sol_zone_pilote.csv")

# Copier le fichier dans le dossier data

shutil.copy(source_file, destination_file)

print(f"Fichier copié dans : {destination_file}")
