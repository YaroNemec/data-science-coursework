import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from tensorflow.keras import regularizers
import tensorflow as tf
from datetime import datetime
from sklearn.utils import shuffle
from sklearn.metrics import roc_auc_score, confusion_matrix
from tensorflow.keras.models import load_model

from sklearn.metrics import roc_auc_score, confusion_matrix, f1_score, precision_score, recall_score

from tensorflow.keras import regularizers
from tensorflow.keras import initializers
import tensorflow as tf

def cargar_archivos_entrenamiento():
    """
    Carga los datos desde los archivos CSV.
    """
    bikes_users = pd.read_csv("BikesUsersIN.csv", encoding='latin1')
    no_bikes_users = pd.read_csv("NoBikesUsersIN.csv", encoding='latin1')
    return bikes_users, no_bikes_users


def cargar_prospecto():
    """Carga los datos desde el archivo de prospectos CSV."""
    prospecto = pd.read_csv("ProspectiveBuyer.csv", encoding='latin1')
    return prospecto

def preprocesar_prospecto(data):
    """
    Carga y procesa el archivo de prospectos, devolviendo un DataFrame con columnas relevantes y transformadas.
    
    - Filtra columnas importantes.
    - Calcula la edad basada en la columna 'BirthDate' y la elimina.
    - Categorización de 'YearlyIncome' en cinco rangos.
    - Convierte columnas categóricas a valores numéricos usando Label Encoding.

    Parámetros:
        data (pd.DataFrame): DataFrame de entrada con datos de prospectos.

    Retorno:
        pd.DataFrame: DataFrame procesado con columnas relevantes y transformadas.
    """

    # Definir columnas relevantes y validar su existencia
    columnas_relevantes = ["Country", "State", "City", "YearlyIncome", "TotalChildren", 
                           "NumberChildrenAtHome", "NumberCarsOwned", "Education", 
                           "BirthDate", "OrderQty", "TotalDue"]

    columnas_faltantes = [col for col in columnas_relevantes if col not in data.columns]
    if columnas_faltantes:
        raise ValueError(f"Faltan las siguientes columnas en los datos: {columnas_faltantes}")

    # Filtrar y reordenar columnas
    data = data[columnas_relevantes].copy()

    # Manejo de valores nulos
    if data.isnull().any().any():
        print("Advertencia: Hay valores nulos en el archivo. Estos serán imputados o eliminados.")
        data = data.fillna(0)  # Imputar con 0 (o usa otro método según el contexto)

    # Procesar 'BirthDate' para calcular la edad
    data['BirthDate'] = pd.to_datetime(data['BirthDate'])
    if data['BirthDate'].isnull().any():
        raise ValueError("Algunas fechas de nacimiento no son válidas.")

    today = datetime.now()
    data['Age'] = data['BirthDate'].apply(lambda x: today.year - x.year - ((today.month, today.day) < (x.month, x.day)))

    # Eliminar 'BirthDate' ya que no es relevante después de calcular la edad
    data = data.drop(columns=["BirthDate"])

    # Categorizar 'YearlyIncome' basado en los valores numéricos
    bins = [0, 25000, 50000, 75000, 100000, float('inf')]
    labels = [1, 2, 3, 4, 5]  # Mapeo según las categorías definidas anteriormente
    data['YearlyIncome'] = pd.cut(data['YearlyIncome'], bins=bins, labels=labels, right=False)

    # Convertir columnas categóricas a valores numéricos
    categorical_columns = ['Country', 'State', 'City', 'Education']
    label_encoders = {}
    for col in categorical_columns:
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col].astype(str))  # Asegurarse de que los valores son cadenas antes de codificar
        label_encoders[col] = le

    # Asegurarse de que todas las columnas estén en formato numérico
    data = data.apply(pd.to_numeric, errors='coerce')  # Convertir cualquier columna restante a numérica

    print("Archivo de prospectos procesado correctamente.")
    return data




def preprocesamiento_archivos_entrenamiento(bikes_users, no_bikes_users):
    """
    Preprocesa los datos:
    - Agrega la columna 'target'.
    - Calcula la edad a partir de 'BirthDate'.
    - Convierte variables categóricas a numéricas.
    - Escala las características numéricas.
    - Divide en entrenamiento/prueba.
    """
    # Agregar columna 'target'
    bikes_users['target'] = 1
    no_bikes_users['target'] = 0

    # Combinar los conjuntos de datos
    data = pd.concat([bikes_users, no_bikes_users], ignore_index=True)

    # Definir columnas relevantes y ordenarlas
    columnas_relevantes = ["Country", "State", "City", "YearlyIncome", "TotalChildren", "NumberChildrenAtHome", "NumberCarsOwned", "Education", "BirthDate", "target", "OrderQty" ,"TotalDue"]
    data = data[columnas_relevantes]

    # Procesar 'BirthDate' para calcular la edad
    data['BirthDate'] = pd.to_datetime(data['BirthDate'])
    current_year = datetime.now().year
    data['Age'] = current_year - data['BirthDate'].dt.year

    # Eliminar 'BirthDate' ya que no es relevante después de calcular la edad
    data = data.drop(columns=["BirthDate"])

    # Mapear los valores de 'YearlyIncome' a valores numéricos o categorizar por rangos
    bins = [0, 25000, 50000, 75000, 100000, float('inf')]
    labels = [1, 2, 3, 4, 5]
    if data['YearlyIncome'].dtype == 'object':  # Si tiene rangos como texto
        income_mapping = {
            "0-25000": 1,
            "25001-50000": 2,
            "50001-75000": 3,
            "75001-100000": 4,
            "greater than 100000": 5
        }
        data['YearlyIncome'] = data['YearlyIncome'].map(income_mapping)
    else:  # Si tiene números, categorizarlos
        data['YearlyIncome'] = pd.cut(data['YearlyIncome'], bins=bins, labels=labels, right=False)

    # Convertir columnas categóricas a valores numéricos
    categorical_columns = ['Country', 'State', 'City', 'Education']
    label_encoders = {}
    for col in categorical_columns:
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col])
        label_encoders[col] = le

    # Separar características y etiqueta
    X = data.drop(columns=["target"])  # X son las características
    y = data["target"]  # y es el vector de etiquetas

    # Escalar las características numéricas
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Mezclar los datos aleatoriamente
    X, y = shuffle(X, y, random_state=42)

    # Dividir los datos en entrenamiento y prueba
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Datos procesados y listos para entrenamiento.")
    return X_train, X_test, y_train, y_test



def crear_modelo(input_shape):
    """
    Crea y compila el modelo de TensorFlow.
    """
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(128, activation='relu', 
                              input_shape=(input_shape,), 
                              kernel_regularizer=regularizers.l2(0.01),
                              kernel_initializer=initializers.HeNormal()),  # HeNormal para mejores inicializaciones
        tf.keras.layers.Dropout(0.4),  # Aumenta el Dropout para evitar sobreajuste
        tf.keras.layers.Dense(64, activation='relu', 
                              kernel_regularizer=regularizers.l2(0.01),
                              kernel_initializer=initializers.HeNormal()), 
        tf.keras.layers.Dropout(0.4),  # Aumenta el Dropout para evitar sobreajuste
        tf.keras.layers.Dense(1, activation='sigmoid')  # Activación sigmoide para clasificación binaria
    ])

    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    
    model.summary()
    return model


def entrenar_modelo(model, X_train, y_train, modelo_guardado="modelo_entrenado.h5"):
    """
    Entrena el modelo con los datos de entrenamiento y guarda el modelo entrenado.
    """
    early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    
    history = model.fit(X_train, y_train, epochs=20, batch_size=32, validation_split=0.2, callbacks=[early_stopping])
    
    # Guardar el modelo entrenado
    model.save(modelo_guardado)
    print(f"Modelo guardado como {modelo_guardado}")
    
    return history


def evaluar_modelo(model, X_test, y_test):
    """
    Evalúa el modelo y muestra algunas predicciones.
    """
    # Evaluar el modelo
    loss, accuracy = model.evaluate(X_test, y_test, verbose=2)
    print(f"Accuracy: {accuracy:.2f}")
    
    # Hacer predicciones
    predictions = model.predict(X_test)
    predicted_probabilities = predictions.flatten()

    # Mostrar algunas predicciones
    for i in range(50):  # Mostrar las primeras 50 predicciones
        print(f"Probabilidad de comprar bicicleta: {predicted_probabilities[i]:.2f} (Real: {y_test.values[i]})")

    # Evaluación con ROC AUC
    roc_auc = roc_auc_score(y_test, predicted_probabilities)
    print(f"ROC AUC: {roc_auc:.2f}")

    # Matriz de confusión
    predicted_classes = (predicted_probabilities > 0.5).astype(int)
    conf_matrix = confusion_matrix(y_test, predicted_classes)
    print("Matriz de Confusión:")
    print(conf_matrix)

    # Cálculo de F1 Score, Precision y Recall
    f1 = f1_score(y_test, predicted_classes)
    precision = precision_score(y_test, predicted_classes)
    recall = recall_score(y_test, predicted_classes)

    # Mostrar las métricas
    print(f"F1 Score: {f1:.2f}")
    print(f"Precision: {precision:.2f}")
    print(f"Recall: {recall:.2f}")


def cargar_modelo(modelo_guardado="modelo_entrenado.h5"):
    """
    Carga el modelo entrenado desde un archivo guardado.
    """
    model = load_model(modelo_guardado)
    print(f"Modelo cargado desde {modelo_guardado}")
    return model

def main():
    """
    Función principal que ejecuta el flujo completo.
    """
    # Cargar los datos
    bikes_users, no_bikes_users = cargar_archivos_entrenamiento()
    
    # Preprocesar los datos
    X_train, X_test, y_train, y_test = preprocesamiento_archivos_entrenamiento(bikes_users, no_bikes_users)
    
    # Crear el modelo
    #model = crear_modelo(X_train.shape[1])


    
    # Entrenar el modelo y guardarlo
    #entrenar_modelo(model, X_train, y_train, modelo_guardado="modelo_entrenado.h5")
    
    # Cargar el modelo guardado
    model = cargar_modelo(modelo_guardado="modelo_entrenado.h5")
    
    # Evaluar el modelo
    evaluar_modelo(model, X_test, y_test)
    print("#################OTRAS PREDICCIONES##################")

    prospect_data = cargar_prospecto()

    print(prospect_data)

    X_prospect = preprocesar_prospecto(prospect_data)

    print("X _Train Shape 0: ", X_train.shape[0])
    print("X _Train Shape 1: ", X_train.shape[1])
    print("Y _Train Shape 0: ", y_train.shape[0])
    print("Y _Prospect Shape 0: ", X_prospect.shape[1])

    # Hacer predicciones
    predictions = model.predict(X_prospect)
    predicted_probabilities = predictions.flatten()

    # Mostrar algunas predicciones
    for i in range(50):  # Mostrar las primeras 50 predicciones
        print(f"Probabilidad de comprar bicicleta del prospecto: {predicted_probabilities[i]:.2f} ")
    

if __name__ == "__main__":
    main()
