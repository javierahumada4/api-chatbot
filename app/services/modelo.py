import joblib

from app.config import MODEL_PATH
from app.schemas.prestamo import PrediccionSalida, PrestamoEntrada

# Orden en el que el modelo espera las variables
VARIABLES = [
    "edad",
    "ingresos_mensuales",
    "importe_prestamo",
    "plazo_meses",
    "antiguedad_laboral_anios",
    "impagos_previos",
]

model = joblib.load(MODEL_PATH)

def decidir(probabilidad: float) -> str:
    if probabilidad < 0.2:
        return "aprobar"
    elif probabilidad < 0.5:
        return "revisar"
    else:
        return "rechazar"

def predecir(entrada: PrestamoEntrada) -> PrediccionSalida:
    valores = [getattr(entrada, variable) for variable in VARIABLES]

    probabilidad = float(model.predict_proba([valores])[0][1])
    decision = decidir(probabilidad)

    return PrediccionSalida(probabilidad_impago=probabilidad, decision=decision)