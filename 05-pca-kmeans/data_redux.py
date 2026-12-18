import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Cargar los datos desde el archivo CSV
df = pd.read_csv('countries.csv')

# Limpieza de los datos: Eliminar filas con valores NaN o vacíos en las columnas de población y área
df_clean = df[['Nombre', 'Población', 'Área (km²)']].dropna()

# Asegúrate de que los datos son numéricos
df_clean['Población'] = pd.to_numeric(df_clean['Población'], errors='coerce')
df_clean['Área (km²)'] = pd.to_numeric(df_clean['Área (km²)'], errors='coerce')

# Eliminar filas con valores NaN después de convertir a numérico
df_clean = df_clean.dropna()

# Normalizar los datos
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df_clean[['Población', 'Área (km²)']])

# Aplicar PCA
pca = PCA(n_components=2)  # Reducir a 2 componentes principales
pca_result = pca.fit_transform(scaled_data)

# Graficar los resultados de PCA
plt.figure(figsize=(12, 8))
plt.scatter(pca_result[:, 0], pca_result[:, 1], c='blue', edgecolor='black')

# Añadir los nombres de los países al gráfico
for i, country in enumerate(df_clean['Nombre']):
    plt.text(pca_result[i, 0], pca_result[i, 1], country, fontsize=8, ha='right')

# Etiquetas de los ejes y título
plt.xlabel('Componente Principal 1')
plt.ylabel('Componente Principal 2')
plt.title('PCA - Población y Área de los Países')
plt.grid(True)
plt.show()

# Mostrar la varianza explicada por cada componente
print(f'Varianza explicada por cada componente: {pca.explained_variance_ratio_}')
