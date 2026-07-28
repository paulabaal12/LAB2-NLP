# CC3103 - Procesamiento de Lenguaje Natural
# Laboratorio: Embeddings y recuperación semántica
# Tema: Conciertos de música pop

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import re

# mínimo 20 oraciones en español (conciertos pop)

oraciones = [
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
]

# consultas de prueba 
consultas = [
    "¿Dónde compro boletos para un concierto?",
    "problemas técnicos durante el show",
    "artistas que cantaron en español",
    "cuánto cuestan las entradas",
    "momentos emocionantes con el público",
]

# embeddings locales

print("Cargando modelo de embeddings...")
model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

embeddings_corpus = model.encode(oraciones)
print(f"Embeddings generados: {embeddings_corpus.shape[0]} oraciones, "
      f"{embeddings_corpus.shape[1]} dimensiones\n")

# ranking top-k por similitud coseno

def busqueda_semantica(consulta, k=3):
    """Devuelve los k documentos más similares a la consulta según similitud coseno."""
    embedding_consulta = model.encode([consulta])
    similitudes = cosine_similarity(embedding_consulta, embeddings_corpus)[0]
    indices_top_k = np.argsort(similitudes)[::-1][:k]
    return [(i, similitudes[i], oraciones[i]) for i in indices_top_k]

# busqueda clave

STOPWORDS = {
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "en",
    "a", "al", "y", "o", "que", "con", "por", "para", "mi", "su", "se", "es",
    "durante", "sobre", "hacia", "desde", "más", "mas", "donde", "dónde",
    "cuanto", "cuánto", "cuestan", "qué", "como", "cómo",
}

def tokenizar(texto):
    """Minúsculas, quita signos y separa en palabras, filtrando stopwords."""
    palabras = re.findall(r"\w+", texto.lower(), flags=re.UNICODE)
    return [p for p in palabras if p not in STOPWORDS]

def busqueda_keywords(consulta, k=3):
    """Rankea documentos por cantidad de palabras clave compartidas con la consulta."""
    tokens_consulta = set(tokenizar(consulta))
    puntajes = []
    for i, oracion in enumerate(oraciones):
        tokens_doc = set(tokenizar(oracion))
        coincidencias = len(tokens_consulta & tokens_doc)
        puntajes.append((i, coincidencias))
    puntajes.sort(key=lambda x: x[1], reverse=True)
    return [(i, score, oraciones[i]) for i, score in puntajes[:k]]

# comparación de resultados
K = 3

for consulta in consultas:
    print("=" * 70)
    print(f"CONSULTA: {consulta}")
    print("=" * 70)

    print(f"\n--- Búsqueda semántica (embeddings, top-{K}) ---")
    for i, score, texto in busqueda_semantica(consulta, k=K):
        print(f"  [{score:.4f}] ({i:02d}) {texto}")

    print(f"\n--- Búsqueda por palabras clave (top-{K}) ---")
    for i, score, texto in busqueda_keywords(consulta, k=K):
        print(f"  [{score} coincidencias] ({i:02d}) {texto}")

    print()
