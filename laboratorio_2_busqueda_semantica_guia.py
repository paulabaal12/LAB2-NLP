from __future__ import annotations

from typing import Iterable
import re

import numpy as np


MODELO_EMBEDDINGS = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


CORPUS = [
    "Taylor Swift anunció tres fechas de su gira en el estadio nacional.",
    "Las entradas para el concierto de Bad Bunny se agotaron en menos de una hora.",
    "El escenario del show de Dua Lipa tenía pantallas LED gigantes y pirotecnia.",
    "Los fans acamparon dos días afuera del estadio para estar en primera fila.",
    "Karol G cerró su concierto con un popurrí de sus éxitos más famosos.",
    "La preventa de boletos para Coldplay inicia el próximo lunes a las diez de la mañana.",
    "El sonido del concierto fue criticado por problemas técnicos en las primeras canciones.",
    "Shakira sorprendió al público invitando a un artista local al escenario.",
    "Los precios de las entradas VIP incluyen acceso al soundcheck y mercancía exclusiva.",
    "El festival de pop reunió a más de cincuenta mil personas durante el fin de semana.",
    "Harry Styles pospuso su concierto por una tormenta eléctrica en la ciudad.",
    "La fila para comprar mercancía oficial daba la vuelta a todo el recinto.",
    "Ariana Grande interpretó una balada acústica que hizo llorar a los asistentes.",
    "El concierto comenzó con media hora de retraso por fallas en el sistema de luces.",
    "Los organizadores habilitaron transporte gratuito desde el centro hacia el estadio.",
    "Billie Eilish agradeció en español a sus seguidores guatemaltecos.",
    "La banda telonera calentó al público con versiones de clásicos del pop.",
    "El coro de miles de personas cantando a capela fue el momento más emotivo de la noche.",
    "Se prohibió el ingreso de cámaras profesionales y botellas al recinto del concierto.",
    "La gira mundial de Rosalía incluirá por primera vez una parada en Centroamérica.",
    "El artista lanzó confeti dorado sobre el público durante la última canción.",
    "Los boletos de reventa se vendían al triple del precio original en internet.",
    "Sabrina Carpenter abrió su concierto con un vestido rosa lleno de brillos.",
    "El público lloró de emoción cuando Sabrina Carpenter cantó su canción más popular.",
    "Taylor Swift sorprendió a sus fans cambiando el setlist en la última fecha de la gira.",
    "La coreografía de Sabrina Carpenter durante el bis se volvió viral en redes sociales.",
    "Harry Styles invitó a un fan al escenario para cantar juntos una canción.",
    "El vestuario de Taylor Swift cambió más de diez veces durante el show.",
    "Rosalía cantó su repertorio completo en español y sorprendió con una frase en catalán.",
    "El público coreó en español cada canción del setlist durante todo el concierto.",
    "El artista hizo su entrada al escenario entre aplausos y luces de colores.",
    "Muchos fans se abrazaron y lloraron durante el cierre emotivo del concierto.",
]


CONSULTAS = [
    "¿Dónde compro boletos para un concierto?",
    "problemas técnicos durante el show",
    "artistas que cantaron en español",
    "cuánto cuestan las entradas",
    "momentos emocionantes con el público",
]


STOPWORDS = {
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "en",
    "a", "al", "y", "o", "que", "con", "por", "para", "mi", "su", "se", "es",
    "durante", "sobre", "hacia", "desde", "más", "mas", "donde", "dónde",
    "cuanto", "cuánto", "cuestan", "qué", "como", "cómo",
}


def cargar_modelo(nombre_modelo: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        mensaje = (
            "No se encontro la libreria 'sentence-transformers'.\n"
            "Instale las dependencias con:\n\n"
            "    pip install sentence-transformers numpy scikit-learn\n\n"
            "Si usa Google Colab:\n\n"
            "    !pip install sentence-transformers numpy scikit-learn\n"
        )
        raise SystemExit(mensaje) from exc

    return SentenceTransformer(nombre_modelo)


def generar_embeddings(modelo, textos: list[str]) -> np.ndarray:
    embeddings = modelo.encode(textos, normalize_embeddings=True)
    return np.asarray(embeddings)


def similitud_coseno(embedding_consulta: np.ndarray, embeddings_corpus: np.ndarray) -> np.ndarray:
    return embeddings_corpus @ embedding_consulta


def buscar_semanticamente(
    consulta: str,
    corpus: list[str],
    embeddings_corpus: np.ndarray,
    modelo,
    top_k: int = 3,
) -> list[dict]:
    embedding_consulta = generar_embeddings(modelo, [consulta])[0]
    puntajes = similitud_coseno(embedding_consulta, embeddings_corpus)

    indices_ordenados = np.argsort(puntajes)[::-1][:top_k]

    resultados = []
    for posicion, indice in enumerate(indices_ordenados, start=1):
        resultados.append({
            "rank": posicion,
            "indice": int(indice),
            "texto": corpus[indice],
            "score": float(puntajes[indice]),
        })

    return resultados


def tokenizar_simple(texto: str) -> set[str]:
    palabras = re.findall(r"\b\w+\b", texto.lower())
    return {p for p in palabras if p not in STOPWORDS}


def buscar_por_palabras_clave(consulta: str, corpus: list[str], top_k: int = 3) -> list[dict]:
    tokens_consulta = tokenizar_simple(consulta)
    resultados = []

    for indice, texto in enumerate(corpus):
        tokens_texto = tokenizar_simple(texto)
        coincidencias = tokens_consulta.intersection(tokens_texto)
        score = len(coincidencias)

        resultados.append({
            "indice": indice,
            "texto": texto,
            "score": score,
            "coincidencias": sorted(coincidencias),
        })

    resultados.sort(key=lambda item: item["score"], reverse=True)

    resultados_top = resultados[:top_k]
    for posicion, resultado in enumerate(resultados_top, start=1):
        resultado["rank"] = posicion

    return resultados_top


def imprimir_resultados_semanticos(consulta: str, resultados: Iterable[dict]) -> None:
    print("\nBusqueda semantica")
    print(f"Consulta: {consulta}")

    for resultado in resultados:
        print(
            f"  {resultado['rank']}. "
            f"score={resultado['score']:.4f} | "
            f"{resultado['texto']}"
        )


def imprimir_resultados_keyword(consulta: str, resultados: Iterable[dict]) -> None:
    print("\nBusqueda por palabras clave")
    print(f"Consulta: {consulta}")

    for resultado in resultados:
        coincidencias = ", ".join(resultado["coincidencias"]) or "sin coincidencias"
        print(
            f"  {resultado['rank']}. "
            f"score={resultado['score']} | "
            f"coincidencias={coincidencias} | "
            f"{resultado['texto']}"
        )


def comparar_busquedas(
    consulta: str,
    corpus: list[str],
    embeddings_corpus: np.ndarray,
    modelo,
    top_k: int = 3,
) -> None:
    print("=" * 100)
    print(f"CONSULTA: {consulta}")
    print("=" * 100)

    resultados_semanticos = buscar_semanticamente(
        consulta=consulta,
        corpus=corpus,
        embeddings_corpus=embeddings_corpus,
        modelo=modelo,
        top_k=top_k,
    )
    resultados_keyword = buscar_por_palabras_clave(consulta, corpus, top_k=top_k)

    imprimir_resultados_semanticos(consulta, resultados_semanticos)
    imprimir_resultados_keyword(consulta, resultados_keyword)
    print()


def main() -> None:
    print("Cargando modelo de embeddings...")
    modelo = cargar_modelo(MODELO_EMBEDDINGS)

    print("Generando embeddings del corpus...")
    embeddings_corpus = generar_embeddings(modelo, CORPUS)

    print(f"Corpus: {len(CORPUS)} oraciones")
    print(f"Dimension de embeddings: {embeddings_corpus.shape[1]}")

    for consulta in CONSULTAS:
        comparar_busquedas(
            consulta=consulta,
            corpus=CORPUS,
            embeddings_corpus=embeddings_corpus,
            modelo=modelo,
            top_k=3,
        )


if __name__ == "__main__":
    main()