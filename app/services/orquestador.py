import json

from pydantic import ValidationError

from app.schemas.chat import ChatSalida, HerramientaUsada
from app.schemas.prestamo import PrestamoEntrada
from app.services.modelo import predecir

from app.schemas.chat import Mensaje, ChatSalida
from app.services.llm import LLMSimulado, LLMGuionado, LLMLiteLLM

NOMBRE_TOOL = "calcular_riesgo_impago"
MAX_VUELTAS = 4

SISTEMA = (
    "Eres un asistente de riesgo de un banco. Cuando tengas todos los datos de una solicitud de "
    "prestamo, llama a la herramienta calcular_riesgo_impago. Si falta algun dato, pidelo. "
    "Nunca inventes valores. Responde en espanol y de forma breve."
)


def leer_argumentos(texto):
    """YA HECHO: convierte el texto JSON de la tool en dict ({} si no es JSON valido)."""
    try:
        datos = json.loads(texto)
    except (json.JSONDecodeError, TypeError):
        return {}
    if isinstance(datos, dict):
        return datos
    return {}

def definir_tool() -> dict:
    return {
        "type": "function",
        "function": {
            "name": NOMBRE_TOOL,
            "description": "Calcula el riesgo de impago de un prestamo.",
            "parameters": PrestamoEntrada.model_json_schema(),
        },
    }

def ejecutar_tool(nombre: str, argumentos_json: dict) -> dict:
    if nombre != NOMBRE_TOOL:
        return {
            "ok": False,
            "error": f"Herramienta desconocida: {nombre}",
        }

    argumentos = leer_argumentos(argumentos_json)

    try:
        argumentos = leer_argumentos(argumentos_json)

        entrada = PrestamoEntrada.model_validate(argumentos)

        resultado = predecir(entrada)

        return {
            "ok": True,
            "probabilidad_impago": resultado.probabilidad_impago,
            "decision": resultado.decision,
        }
    
    except Exception as error:
        return {
            "ok": False,
            "error": str(error),
        }

def responder(mensajes: list[Mensaje], llm: LLMSimulado | LLMGuionado | LLMLiteLLM) -> ChatSalida:
    historial = [
        {"role": "system", "content": SISTEMA}
    ]
    for mensaje in mensajes:
        historial.append(mensaje.model_dump())

    herramientas = [definir_tool()]
    ultima_herramienta = None

    for _ in range(MAX_VUELTAS):
        respuesta_llm = llm.completar(historial, herramientas)

        llamadas = respuesta_llm.get("tool_calls")

        if not llamadas:
            return ChatSalida(
                respuesta=respuesta_llm.get("content")
                or "No se ha podido generar una respuesta.",
                herramienta=ultima_herramienta,
            )

        historial.append(respuesta_llm)

        for llamada in llamadas:
            nombre = llamada["function"]["name"]
            argumentos_json = llamada["function"]["arguments"]

            resultado = ejecutar_tool(nombre, argumentos_json)

            ultima_herramienta = HerramientaUsada(
                nombre=nombre,
                argumentos=leer_argumentos(argumentos_json),
                resultado=resultado,
            )

            historial.append({
                "role": "tool",
                "tool_call_id": llamada["id"],
                "content": json.dumps(resultado),
            })

    return ChatSalida(
        respuesta="No he podido completar la solicitud. Intentalo de nuevo.",
        herramienta=ultima_herramienta,
    )
