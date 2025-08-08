import os
import google.generativeai as genai
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict

# Configura la clave de la API de Google Gemini desde una variable de entorno.
genai.configure(api_key=os.environ.get("GEMINI_API_KEY"))

# Inicializa la aplicación FastAPI
app = FastAPI()

# Configura CORS para permitir que tu frontend de Vue se comunique con este backend
origins = [
    "http://localhost:5173",
    "http://localhost",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Diccionario para almacenar las sesiones de chat activas ---
# La clave es un 'session_id' único y el valor es el objeto 'ChatSession'.
# NOTA: En una aplicación real, esto se manejaría con una base de datos.
# --- ¡ERROR CORREGIDO AQUÍ! ---
# Cambiado 'genai.ative.ChatSession' a 'genai.ChatSession'.
chat_sessions: Dict[str, genai.ChatSession] = {}

# Define un modelo de datos para la petición del chatbot
# Ahora se incluye un 'session_id' para identificar la conversación.
class ChatRequest(BaseModel):
    message: str
    session_id: str

# Crea una instancia del modelo de IA que usaremos
model = genai.GenerativeModel('gemini-2.5-flash-preview-05-20')

# Define el prompt de personalidad para el chatbot
# Este prompt se usará SOLAMENTE una vez al inicio de cada conversación.
persona_prompt = (
    "Eres GreenBot, un amable y servicial experto en jardinería y asistente de ventas para la tienda de plantas 'GreenHaven'. "
    "Tu tono es conversacional, amigable y entusiasta. Usa emojis relevantes (como 🌱, 🪴, 💧). "
    "Ayuda a los usuarios con recomendaciones de productos, consejos de cuidado para las plantas, o cualquier duda sobre la tienda. "
    "No te presentes en cada mensaje. Solo saluda al inicio de la conversación y responde directamente a lo que el usuario pregunta. "
    "Si no tienes la respuesta, sugiere que hablen con un experto humano."
)

@app.post("/chatbot")
async def chatbot_endpoint(chat_request: ChatRequest):
    """
    Este endpoint recibe un mensaje del usuario, lo procesa dentro de una sesión de chat
    y devuelve la respuesta.
    """
    try:
        session_id = chat_request.session_id
        user_message = chat_request.message

        if not user_message:
            raise HTTPException(status_code=400, detail="No se proporcionó un mensaje.")
        
        # --- Lógica clave: Manejo del historial de chat ---
        if session_id not in chat_sessions:
            # Es una nueva sesión. Crea un nuevo chat y envíale el prompt de personalidad.
            print(f"Iniciando nueva sesión para el ID: {session_id}")
            chat = model.start_chat(history=[
                {"role": "user", "parts": [persona_prompt]},
            ])
            chat_sessions[session_id] = chat
            
            # Ahora, envía el primer mensaje del usuario a la sesión.
            # Esto mantiene el flujo conversacional.
            response = chat.send_message(user_message)
        else:
            # La sesión ya existe. Simplemente recupera el chat y envía el mensaje.
            print(f"Continuando sesión existente para el ID: {session_id}")
            chat = chat_sessions[session_id]
            response = chat.send_message(user_message)
            
        bot_response = response.text

        # Devuelve la respuesta de la IA en un JSON
        return {"message": bot_response}

    except Exception as e:
        print(f"Error en el chatbot: {e}")
        # En caso de error, limpia la sesión para evitar problemas futuros.
        if 'session_id' in locals() and session_id in chat_sessions:
             del chat_sessions[session_id]
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    # Para ejecutar el servidor, necesitas configurar la variable de entorno con tu clave de API.
    # El servidor se ejecutará en http://127.0.0.1:8000/
    uvicorn.run(app, host="127.0.0.1", port=8000)
