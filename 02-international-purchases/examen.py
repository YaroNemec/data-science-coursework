import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from datetime import datetime
from sklearn.utils import shuffle
from tensorflow.keras import regularizers, initializers
from tensorflow.keras.models import load_model
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight

def cargar_datos():
    # Cargar datos (suponiendo que ya están en un DataFrame de pandas)
    data = pd.read_csv('InternationalPurchases2.csv', encoding='latin-1')
    return data

def preprocesamiento(data):
    """
    Preprocesa los datos:
    - Agrega la columna 'target'.
    - Calcula la edad a partir de 'BirthDate'.
    - Convierte variables categóricas a numéricas.
    - Escala las características numéricas.
    - Divide en entrenamiento/prueba.
    """

    # Definir columnas relevantes y ordenarlas
    columnas_relevantes = [	"CustomerID" , "BirthDate",	"YearlyIncome",	"TotalChildren",	"NumberChildrenAtHome",	 "TotalDue",	"OrderDate"  ,"NumberCarsOwned", "IsInternational" ,"Education" , "Gender" ,"MaritalStatus",  "YearsAsCustomer" ] # , "Territory"
    data = data[columnas_relevantes]

    # Procesar 'BirthDate' para calcular la edad
    data['BirthDate'] = pd.to_datetime(data['BirthDate'])
    current_year = datetime.now().year
    data['Age'] = current_year - data['BirthDate'].dt.year

    # Eliminar 'BirthDate' ya que no es relevante después de calcular la edad
    data = data.drop(columns=["BirthDate"])

    # Procesar 'OrderDate' para calcular la edad
    data['OrderDate'] = pd.to_datetime(data['OrderDate'])
    current_year = datetime.now().year
    data['OrderAge'] = current_year - data['OrderDate'].dt.year

    # Eliminar 'OrderDate' ya que no es relevante después de calcular la edad
    data = data.drop(columns=["OrderDate"])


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
    categorical_columns = ['Education' , 'Gender' ,'MaritalStatus' ] # , 'Territory'
    label_encoders = {}
    for col in categorical_columns:
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col])
        label_encoders[col] = le

    # Separar características y etiqueta
    X = data.drop(columns=["IsInternational"])  # X son las características
    y = data["IsInternational"]  # y es el vector de etiquetas

    # Escalar las características numéricas
    scaler = StandardScaler()
    X = scaler.fit_transform(X) #"y" no es necesario normalizar porque es 0 o 1

    # Mezclar los datos aleatoriamente
    X, y = shuffle(X, y, random_state=42)

    # Dividir los datos en entrenamiento y prueba
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Datos procesados y listos para entrenamiento.")
    return X_train, X_test, y_train, y_test



def crear_modelo_DL(input_shape):
    """
    Crea y compila el modelo de TensorFlow.
    """
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(32, activation='relu', input_shape=(input_shape,), kernel_regularizer=regularizers.l1_l2(0.01)),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.3),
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


def entrenar_modelo_DL(model, X_train, y_train, modelo_guardado="modelo_entrenado.h5"):
    """
    Entrena el modelo con los datos de entrenamiento y guarda el modelo entrenado.
    """
    early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    
    history = model.fit(X_train, y_train, epochs=20, batch_size=32, validation_split=0.2, callbacks=[early_stopping])
    
    # Guardar el modelo entrenado
    model.save(modelo_guardado)
    print(f"Modelo guardado como {modelo_guardado}")
    
    return history

def calcular_class_weights(y_train):
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_train),
        y=y_train
    )
    return dict(enumerate(class_weights))

def crear_modelo_machine_learning():
    # Crear y entrenar el modelo
    model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
    return model

def evaluar_modelo_machine_learning(model, X_test, y_test):
    """
    Evalúa el modelo y muestra algunas predicciones.
    """
    # Evaluar el modelo
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print("Accuracy:", accuracy)
    
    # Hacer predicciones
    predictions = model.predict(X_test)
    predicted_probabilities = predictions.flatten()

    # Mostrar algunas predicciones
    for i in range(50):  # Mostrar las primeras 50 predicciones
        print(f"Probabilidad de que sea compra internacional: {predicted_probabilities[i]:.2f} (Real: {y_test.values[i]})")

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


    evaluacion_grafica(y_test, predicted_probabilities)


def evaluacion_grafica(y_test, predicted_probabilities):
        roc_auc = roc_auc_score(y_test, predicted_probabilities)
        # Curva ROC
        fpr, tpr, thresholds = roc_curve(y_test, predicted_probabilities)
        plt.plot(fpr, tpr, label='Logistic Regression (AUC = %0.2f)' % roc_auc)
        plt.plot([0, 1], [0, 1],'r--')
        plt.xlim([0, 1])
        plt.ylim([0, 1])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver operating characteristic')
        plt.legend(loc="lower right")
        plt.show()

        # Histograma de probabilidades
        plt.hist(predicted_probabilities, bins=20)
        plt.xlabel("Probabilidad de Compra Internacional")
        plt.ylabel("Número de Observaciones")
        plt.title("Histograma de Probabilidades Predichas")
        plt.show()


def evaluar_modelo_DL(model, X_test, y_test):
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
    evaluacion_grafica(y_test, predicted_probabilities)

def cargar_modelo_DL(modelo_guardado="modelo_entrenado.h5"):
    """
    Carga el modelo entrenado desde un archivo guardado.
    """
    model = load_model(modelo_guardado)
    print(f"Modelo cargado desde {modelo_guardado}")
    return model


def main():
    # Primero trabajamos con el modelo de Machine Learning

    # Importamos los datos obtenidos de SQL  transformados a csv
    data = cargar_datos()

    # Verificamos la data
    print(data.head())

    # preprocesamos los datos tanto para el modelo de Machine Learning como para el de Deep learning
    X_train, X_test, y_train, y_test = preprocesamiento(data)

    # Creo el modelo de Machine learning
    MMmodel = crear_modelo_machine_learning()
    MMmodel.fit(X_train, y_train) # Se lo entrena
    evaluar_modelo_machine_learning(MMmodel, X_test, y_test) # Y se grafica y evalua

    # Creo el modelo de Deep learning 
    DLmodel = crear_modelo_DL(X_train.shape[1])
    
    
    # Entrenamos y guardamos el modelo de Deep Learning
    entrenar_modelo_DL(DLmodel, X_train, y_train, modelo_guardado="modelo_entrenado.h5")

    # Cargamos el modelo para evaluarlo
    DLmodel = cargar_modelo_DL(modelo_guardado="modelo_entrenado.h5")

    # Evaluamos el modelo
    evaluar_modelo_DL(DLmodel, X_test, y_test)

if __name__ == "__main__":
    main()
