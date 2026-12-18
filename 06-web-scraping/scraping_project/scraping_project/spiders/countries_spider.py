import scrapy

class CountriesSpider(scrapy.Spider):
    name = 'countries'
    start_urls = ['https://scrapethissite.com/pages/simple/']

    def parse(self, response):
        countries = response.css('div.country')
        if not countries:
            self.log("No se encontraron elementos con la clase 'country'. Revisa la estructura del HTML.")

        for country in countries:
            # Corrige el nombre capturando todo el texto dentro de h3 y limpiando
            name_parts = country.css('h3.country-name::text').getall()
            name = ''.join([part.strip() for part in name_parts])

            capital = country.css('span.country-capital::text').get(default='').strip()
            population = country.css('span.country-population::text').get(default='').strip()
            area = country.css('span.country-area::text').get(default='').strip()

            # Convertir población y área a números si es posible
            population = int(population.replace(',', '')) if population else None
            area = float(area.replace(',', '')) if area else None

            yield {
                'Nombre': name,
                'Capital': capital,
                'Población': population,
                'Área (km²)': area
            }



""" 
def parse(self, response):
    # Guardar el HTML de la página para inspección manual
    with open("debug_page.html", "w", encoding="utf-8") as f:
        f.write(response.text)

    # Continuar con la extracción
    rows = response.css('tr.country')
    if not rows:
        self.log("No se encontraron filas con la clase 'country'.")

    for row in rows:
        name = row.css('td.country-name::text').get(default='').strip()
        population = row.css('td.country-population::text').get(default='').strip()
        area = row.css('td.country-area::text').get(default='').strip()

        # Limpieza de datos
        population = int(population.replace(',', '')) if population else None
        area = float(area.replace(',', '')) if area else None

        yield {
            'Nombre': name,
            'Población': population,
            'Área': area
        }
"""