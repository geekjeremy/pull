import ollama
import keras # This import is for integrating the LLM output into a Keras workflow if needed later

# Ensure the Ollama server is running at http://localhost:11434

# Function to get a response from the Mistral model
def generate_mistral_response(prompt):
    # Specify the 'mistral' model name
    response = ollama.chat(model='mistral', messages=[
        {'role': 'user', 'content': prompt},
    ])
    return response['message']['content']

# Example usage
prompt = 'Using the Mistral model, explain the difference between a Keras model and a TensorFlow model in simple terms.'

print(f"Sending prompt to the Mistral model...")
ai_response = generate_mistral_response(prompt)
print("\nAI Response:")
print(ai_response)

# Using the Mistral model, explain the difference between a Keras model and a TensorFlow model in simpl
# ... e terms. 
#  In the context of deep learning and natural language processing (NLP), both Keras and TensorFlow 
# are open-source libraries for building and training machine learning models. However, there is a 
# relationship between them: TensorFlow is a more low-level library, while Keras provides a 
# higher-level abstraction on top of it.
#
# In simple terms:
#
# * **TensorFlow** is a powerful library that provides low-level APIs for defining and training 
# neural networks. It gives you direct control over data flow, memory management, and computation 
# graphs in your models. TensorFlow can be used for both machine learning and deep learning tasks, 
# and it offers GPU acceleration for faster computations.
#
# * **Keras** is a high-level library that runs on top of TensorFlow. It was designed to simplify the 
# process of building and training neural networks for deep learning tasks such as image recognition, 
# natural language processing, and generative models. Keras provides simpler and more intuitive APIs 
# for defining and training models compared to TensorFlow, making it easier for beginners to get 
# started with machine learning. Under the hood, Keras uses TensorFlow's low-level APIs to perform 
# computations efficiently.
#
# When using a model like Mistral (a transformer-based NLP model), you might find it more convenient 
# to work with Keras since it offers simpler APIs for defining and training models without 
# sacrificing performance due to the underlying TensorFlow engine. However, if you require fine 
# control over your neural network architecture or computation graphs, using TensorFlow directly can 
# provide more flexibility.
#
