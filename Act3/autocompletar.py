
import sys
import requests
import json

API_URL = "http://localhost:5000/complete"

def autocomplete(prompt: str, max_tokens: int = 100, temperature: float = 0.7) -> str:
    """
    Llama a la API local del modelo RNN y devuelve el autocompletado.
    
    Parámetros:
    -----------
    prompt      : texto inicial (lo que escribiste en el editor)
    max_tokens  : cuántos caracteres generar
    temperature : creatividad (0.5=conservador, 0.7=normal, 1.0=creativo)
    """
    try:
        response = requests.post(
            API_URL,
            json={
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
            timeout=60,  # máximo 10 segundos de espera
        )
        response.raise_for_status()
        data = response.json()
        return data.get("completion", prompt)

    except requests.exceptions.ConnectionError:
        print("ERROR: No se puede conectar a la API.")
        print("Asegúrate de que api.py está corriendo: python api.py")
        sys.exit(1)
    except requests.exceptions.Timeout:
        print("ERROR: La API tardó demasiado en responder.")
        sys.exit(1)
    except Exception as e:
        print(f"ERROR inesperado: {e}")
        sys.exit(1)


def main():
    # Si se pasa un argumento, usarlo como prompt
    if len(sys.argv) > 1:
        prompt = " ".join(sys.argv[1:])
    else:
        # Modo interactivo: pedir el prompt al usuario
        print("=== Asistente de Código RNN ===")
        print("Escribe el inicio de tu código en C y presiona Enter.")
        print("(Ctrl+C para salir)\n")
        prompt = input("Prompt: ")

    if not prompt.strip():
        print("El prompt está vacío.")
        sys.exit(0)

    print(f"\nGenerando autocompletado para: {repr(prompt)}\n")
    print("-" * 50)

    resultado = autocomplete(prompt, max_tokens=120, temperature=0.7)
    print(resultado)
    print("-" * 50)


if __name__ == "__main__":
    main()


