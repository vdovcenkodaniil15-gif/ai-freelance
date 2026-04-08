from dotenv import load_dotenv
import os
from groq import Groq
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# 1. База знаний клиента
documents = [
    "Однокомнатные квартиры: от 5 млн рублей, площадь 35-45 кв.м.",
    "Двухкомнатные квартиры: от 8 млн рублей, площадь 55-70 кв.м.",
    "Трёхкомнатные квартиры: от 12 млн рублей, площадь 75-95 кв.м.",
    "Ипотека: от 8.5% годовых, первый взнос от 20%.",
    "Офис продаж: ул. Ленина 15, работаем пн-сб 9:00-19:00.",
    "Телефон: +7 (495) 123-45-67",
    "Для записи на просмотр позвоните или оставьте заявку на сайте.",
]

# 2. Создаём эмбеддинги
print("Загружаю модель эмбеддингов...")
model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
embeddings = model.encode(documents)

# 3. Создаём векторную базу FAISS
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(np.array(embeddings))
print("Векторная база готова!\n")

def get_answer(question):
    # Ищем похожие чанки
    q_embedding = model.encode([question])
    distances, indices = index.search(np.array(q_embedding), k=2)
    
    # Берём топ-2 релевантных куска
    context = "\n".join([documents[i] for i in indices[0]])
    
    # Отправляем в LLM с контекстом
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": f"""Ты помощник агентства недвижимости.
Отвечай ТОЛЬКО на основе этой информации:
{context}
Если ответа нет в информации — так и скажи."""},
            {"role": "user", "content": question}
        ]
    )
    return response.choices[0].message.content

# 4. Чат
print("RAG-бот запущен. Введите 'выход' для остановки.\n")
while True:
    question = input("Вопрос: ")
    if question.lower() == "выход":
        break
    print(f"Ответ: {get_answer(question)}\n")