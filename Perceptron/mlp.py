import numpy as np

# Multilayer perceptron 
class MultiLayerPerceptron:
    def __init__(self, input_layer_neurons, hidden_layer_neurons, 
                 output_layer_neurons, learning_rate, epochs):
        
        self.iln = input_layer_neurons
        self.hln = hidden_layer_neurons
        self.output_layer_neurons = output_layer_neurons

        self.lr = learning_rate
        self.epochs = epochs

        # Pesos y Sesgos aleatorios
        # Pesos entre Input y Hidden
        self.wh = np.random.uniform(size=(input_layer_neurons, hidden_layer_neurons))
        self.bh = np.random.uniform(size=(1, hidden_layer_neurons))

        # Pesos entre Hidden y Output
        self.w_out = np.random.uniform(size=(hidden_layer_neurons, output_layer_neurons))
        self.b_out = np.random.uniform(size=(1, output_layer_neurons))
        self.predicted_output = np.zeros((1, output_layer_neurons))

    def sigmoid(self, x):
        return 1.0 / (1.0 + np.exp(-x))

    def sigmoid_derivative(self, x):
        return x * (1.0 - x)

    def forward(self, inputs):
        # --- FORWARD PASS ---
        # Capa oculta
        hidden_layer_input = np.dot(inputs, self.wh) + self.bh
        hidden_layer_activation = self.sigmoid(hidden_layer_input)

        # Capa de salida
        output_layer_input = np.dot(hidden_layer_activation, self.w_out) + self.b_out
        output_activation = self.sigmoid(output_layer_input)

        return hidden_layer_activation, output_activation

    def predict(self, inputs):
        _, output = self.forward(inputs)
        return output

    def train(self, training_inputs, labels):
        print("Entrenando...")
        for epoch in range(self.epochs):
            # --- FORWARD ---
            hidden_layer_activation, prediction = self.forward(training_inputs)

            # --- BACKWARD ---
            # Error en la salida
            error = labels - prediction

            # Gradiente en la salida
            d_predicted_output = error * self.sigmoid_derivative(prediction)

            # Error en la capa oculta
            error_hidden_layer = d_predicted_output.dot(self.w_out.T)

            # Gradiente en la capa oculta
            d_hidden_layer = error_hidden_layer * self.sigmoid_derivative(hidden_layer_activation)

            # --- ACTUALIZACIÓN DE PESOS ---
            self.w_out += hidden_layer_activation.T.dot(d_predicted_output) * self.lr
            self.b_out += np.sum(d_predicted_output, axis=0, keepdims=True) * self.lr

            self.wh += training_inputs.T.dot(d_hidden_layer) * self.lr
            self.bh += np.sum(d_hidden_layer, axis=0, keepdims=True) * self.lr

        self.predicted_output = prediction

    def print_results(self):
        # 5. Resultados
        print("\n¡Entrenamiento finalizado!")
        print("Predicciones finales (deben acercarse a [0, 1, 1, 0]):")
        print(self.predicted_output)
        
        # Redondeamos para ver la decisión clara
        print("\nDecisión Binaria:")
        print(np.round(self.predicted_output))


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    # Datos XOR
    inputs = np.array([[0, 0],
                       [0, 1],
                       [1, 0],
                       [1, 1]])
    expected_output = np.array([[0],
                                [1],
                                [1],
                                [0]])  # Matriz de columnas (4x1)

    # Inicializacion
    input_layer_neurons = 2
    hidden_layer_neurons = 2
    output_layer_neurons = 1

    learning_rate = 0.1
    epochs = 10000

    mlp = MultiLayerPerceptron(input_layer_neurons, hidden_layer_neurons, 
                               output_layer_neurons, learning_rate, epochs)

    mlp.train(inputs, expected_output)
    mlp.print_results()

# =============================================================================
# END
# =============================================================================
