# =============================================================================
# Perceptron - Clasificador lineal
# =============================================================================

# =============================================================================
# Teorica - Anatomia
# =============================================================================

# Formula basica
# z = dot(W, X) + b
# W = pesos (Importancia asignada a cada input)
# X = input
# b = bias (Umbral de decision)
# W y X son vectores

# Por ultimo se necesita una capa de decision (Funcion de activacion)
# output = ( z <= 0 ) 0 ? 1

# =============================================================================
# Algoritmo de Aprendizaje
# =============================================================================

# Al principio los pesos son aleatorios
# Regla de aprendizaje
# W_new = W_old + ( Learning_rate * Error * Input )
# Error = Predicction - Real (+1 o -1)
# Si predijo 0 y era 1, el error es +1. (Hay que subir los pesos)
# Si predijo 1 y era 0, el error es $-1$. (Hay que bajar los pesos)
# Learning_rate usuales 0.01, 0.1. Velocidad de convergencia.

# =============================================================================

import numpy as np

class Perceptron:
	def __init__(self, input_size, learning_rate=0.1, epochs=30):
		self.lr = learning_rate
		self.epochs = epochs
		# Inicializar el vector con ceros.
		self.weights = np.zeros(input_size+1) # +1 para agregar el bias como un peso extra.

	def activation_function(self, x):
		return 1 if x >= 0 else 0

	def predict(self, inputs):
		summation = np.dot(inputs, self.weights[1:]) + self.weights[0] # weights[0] = bias
		return self.activation_function(summation)

	def train(self, training_inputs, labels):
		for _ in range(self.epochs):
			for inputs, label in zip(training_inputs, labels):

				# Prediction is a vector
				prediction = self.predict(inputs)

				# Error vector
				error = label - prediction

				# Update Weights
				self.weights[1:] += self.lr * error * inputs

				# Update bias
				self.weights[0] += self.lr * error

# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    # Vamos a enseñar la compuerta lógica AND
    # Solo devuelve 1 si AMBAS entradas son 1
    
    # Entradas: [0,0], [0,1], [1,0], [1,1]
    inputs = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ])
    
    # Salidas esperadas (AND)
    targets = np.array([0, 0, 0, 1])

    # Crear el cerebro
    p = Perceptron(input_size=2)
    
    print("Entrenando para 'AND'...")
    p.train(inputs, targets)
    
    print("¡Entrenamiento para 'AND' completado!")
    print(f"Pesos finales: {p.weights[1:]}")
    print(f"Sesgo final: {p.weights[0]}")
    
    # Probar
    print("\nPrueba final:")
    print(f"Entrada [1, 1] -> Predicción: {p.predict([1, 1])} (Esperado: 1)")
    print(f"Entrada [0, 1] -> Predicción: {p.predict([0, 1])} (Esperado: 0)")

    # Logic OR
    targets = np.array([0, 1, 1, 1])

	# Crear el cerebro
    p = Perceptron(input_size=2)
    
    print("\nEntrenando para 'OR'...")
    p.train(inputs, targets)
    
    print("¡Entrenamiento para 'OR' completado!")
    print(f"Pesos finales: {p.weights[1:]}")
    print(f"Sesgo final: {p.weights[0]}")
    
    # Probar
    print("\nPrueba final:")
    print(f"Entrada [0, 0] -> Predicción: {p.predict([0, 0])} (Esperado: 0)")
    print(f"Entrada [0, 1] -> Predicción: {p.predict([0, 1])} (Esperado: 1)")
    print(f"Entrada [1, 0] -> Predicción: {p.predict([1, 0])} (Esperado: 1)")
    print(f"Entrada [1, 1] -> Predicción: {p.predict([1, 1])} (Esperado: 1)")

    # Logic XOR
    targets = np.array([0, 1, 1, 0])

	# Crear el cerebro
    p = Perceptron(input_size=2)
    
    print("\nEntrenando para 'XOR'...")
    p.train(inputs, targets)
    
    print("¡Entrenamiento para 'XOR' completado!")
    print(f"Pesos finales: {p.weights[1:]}")
    print(f"Sesgo final: {p.weights[0]}")
    
    # Probar
    print("\nPrueba final:")
    print(f"Entrada [0, 0] -> Predicción: {p.predict([0, 0])} (Esperado: 0)")
    print(f"Entrada [0, 1] -> Predicción: {p.predict([0, 1])} (Esperado: 1)")
    print(f"Entrada [1, 0] -> Predicción: {p.predict([1, 0])} (Esperado: 1)")
    print(f"Entrada [1, 1] -> Predicción: {p.predict([1, 1])} (Esperado: 0)")

# =============================================================================
# END
# =============================================================================