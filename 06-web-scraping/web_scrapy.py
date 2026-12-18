import requests
from bs4 import BeautifulSoup
import pandas as pd

# URL objetivo
url = "https://scrapethissite.com/pages/simple/"

try:
    # Realizar la solicitud HTTP a la página
    response = requests.get(url)
    response.raise_for_status()  # Verifica errores HTTP

    # Parsear el contenido HTML
    soup = BeautifulSoup(response.text, 'html.parser')

    # Encontrar todas las divisiones que contienen información de países
    country_divs = soup.find_all('div', class_='country')

    # Inicializar listas para almacenar los datos
    nombres, capitales, poblaciones, areas = [], [], [], []

    # Recorrer cada div para extraer datos
    for div in country_divs:
        try:
            # Nombre del país
            nombre = div.find('h3', class_='country-name').text.strip()
            nombres.append(nombre)

            # Capital
            capital = div.find('span', class_='country-capital').text.strip()
            capitales.append(capital)

            # Población
            poblacion = div.find('span', class_='country-population').text.strip().replace(',', '')
            poblaciones.append(int(poblacion) if poblacion.isdigit() else None)

            # Área
            area = div.find('span', class_='country-area').text.strip().replace(',', '')
            areas.append(float(area) if area.replace('.', '', 1).isdigit() else None)

        except AttributeError:
            # Manejar datos faltantes
            nombres.append(None)
            capitales.append(None)
            poblaciones.append(None)
            areas.append(None)

    # Crear un DataFrame con los datos
    data = {
        'Nombre': nombres,
        'Capital': capitales,
        'Población': poblaciones,
        'Área (km²)': areas
    }
    df = pd.DataFrame(data)

    # Guardar los datos en un archivo CSV
    df.to_csv('countries.csv', index=False)

    print("Datos extraídos y guardados exitosamente en 'countries.csv'.")
    print(df.head())

except requests.exceptions.RequestException as e:
    print(f"Error en la solicitud HTTP: {e}")
