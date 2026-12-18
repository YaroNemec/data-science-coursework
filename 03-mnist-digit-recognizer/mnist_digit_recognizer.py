import tkinter as tk
from PIL import ImageGrab, Image, ImageTk
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.datasets import mnist
import matplotlib.pyplot as plt
import numpy as np

def create_and_train_model():
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    x_train, x_test = x_train / 255.0, x_test / 255.0

    model = Sequential([
        Flatten(input_shape=(28, 28)),
        Dense(256, activation='relu'),
        Dropout(0.3),
        Dense(50, activation='relu'),
        Dropout(0.3),
        Dense(10, activation='softmax')
    ])

    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    model_checkpoint = ModelCheckpoint('best_mnist_model.keras', monitor='val_accuracy', save_best_only=True)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1)

    model.fit(x_train, y_train, epochs=10, batch_size=64, validation_split=0.1, 
              callbacks=[early_stopping, model_checkpoint, reduce_lr])

    test_loss, test_acc = model.evaluate(x_test, y_test)
    print(f"Precisión en el conjunto de prueba: {test_acc:.4f}")
    return model

def process_canvas(canvas, width=28, height=28):
    canvas.update()
    x = canvas.winfo_rootx()
    y = canvas.winfo_rooty()
    x1 = x + canvas.winfo_width()
    y1 = y + canvas.winfo_height()

    # Capturar la pantalla dentro del área del lienzo
    img = ImageGrab.grab((x, y, x1, y1)).convert("L").resize((width, height))

    # Invertir colores y normalizar
    img_inverted = Image.fromarray(255 - np.array(img))  # Invertir colores
    img_array = np.array(img_inverted) / 255.0  # Normalizar

    # Devolver la imagen procesada (array) y la imagen invertida (PIL)
    return img_array, img_inverted


class DrawingApp:
    def __init__(self, root, model):
        self.root = root
        self.model = model

        # Marco principal
        self.main_frame = tk.Frame(root)
        self.main_frame.pack(fill=tk.BOTH, expand=True)

        # Lienzo para dibujar
        self.canvas = tk.Canvas(self.main_frame, width=200, height=200, bg='white')
        self.canvas.grid(row=0, column=0, padx=10, pady=10)
        self.canvas.bind('<B1-Motion>', self.paint)
        self.canvas.bind('<ButtonRelease-1>', self.predict)

        # Imagen preprocesada y predicción
        self.processed_frame = tk.Frame(self.main_frame)
        self.processed_frame.grid(row=0, column=1, padx=10, pady=10)
        self.processed_label = tk.Label(self.processed_frame)
        self.processed_label.pack()
        self.prediction_label = tk.Label(self.processed_frame, text="", font=("Arial", 18))
        self.prediction_label.pack()

        # Imagen adicional
        self.image_frame = tk.Frame(self.main_frame)
        self.image_frame.grid(row=0, column=2, padx=10, pady=10)
        self.additional_label = tk.Label(self.image_frame)
        self.additional_label.pack()

        # Cargar imagen adicional
        try:
            additional_img = Image.open("NiñoDibujando.jpg").resize((200, 200))
            self.additional_img_tk = ImageTk.PhotoImage(additional_img)
            self.additional_label.config(image=self.additional_img_tk)
        except FileNotFoundError:
            self.additional_label.config(text="Imagen no encontrada", font=("Arial", 14))

        self.last_x, self.last_y = None, None

    def paint(self, event):
        if self.last_x and self.last_y:
            self.canvas.create_line(self.last_x, self.last_y, event.x, event.y, width=12, fill='black', capstyle=tk.ROUND, smooth=True)
        self.last_x, self.last_y = event.x, event.y

    def predict(self, event):
        self.last_x, self.last_y = None, None
        img_array, img = process_canvas(self.canvas)
        prediction = self.model.predict(img_array.reshape(1, 28, 28))
        predicted_number = np.argmax(prediction)

        # Mostrar imagen preprocesada
        img_tk = ImageTk.PhotoImage(img.resize((200, 200)))
        self.processed_label.config(image=img_tk)
        self.processed_label.image = img_tk

        # Mostrar predicción
        self.prediction_label.config(text=f"Predicción: {predicted_number}")

        # Limpiar lienzo
        self.canvas.delete('all')

# Main
if __name__ == "__main__":
    print("Entrenando el modelo...")
    model = create_and_train_model()
    print("Modelo entrenado. Iniciando la aplicación...")

    root = tk.Tk()
    root.title("Reconocimiento de Dígitos")
    app = DrawingApp(root, model)
    root.mainloop()