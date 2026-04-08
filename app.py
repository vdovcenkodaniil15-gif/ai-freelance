from dotenv import load_dotenv
import os
from groq import Groq
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import streamlit as st

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# База знаний — сюда потом вставишь данные реального клиента
documents = [
    "Однокомнатные квартиры: от 5 млн рублей, площадь 35-45 кв.м.",
    "Двухкомнатные квартиры: от 8 млн рублей, площадь 55-70 кв.м.",
    "Трёхкомнатные квартиры: от 12 млн рублей, площадь 75-95 кв.м.",
    "Ипотека: от 8.5% годовых, первый взнос от 20%.",
    "Офис продаж: ул. Ленина 15, работаем пн-сб 9:00-19:00.",
    "Телефон: +7 (495) 123-45-67",
    "Для записи на просмотр позвоните или оставьте заявку на сайте.",
]

@st.cache_resource
def load_rag():
    model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    embeddings = model.encode(documents)
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(np.array(embeddings))
    return model, index

def get_answer(question, model, index):
    q_emb = model.encode([question])
    _, indices = index.search(np.array(q_emb), k=2)
    context = "\n".join([documents[i] for i in indices[0]])
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": f"""Ты помощник агентства недвижимости.
Отвечай ТОЛЬКО на основе этой информации:
{context}
Если ответа нет — так и скажи."""},
            {"role": "user", "content": question}
        ]
    )
    return response.choices[0].message.content

# Интерфейс
st.title("🏠 Альфа Недвижимость — ИИ-консультант")
st.caption("Задайте вопрос про квартиры, ипотеку или офис")

model, index = load_rag()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

if question := st.chat_input("Ваш вопрос..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Думаю..."):
            answer = get_answer(question, model, index)
        st.write(answer)
    
    st.session_state.messages.append({"role": "assistant", "content": answer})