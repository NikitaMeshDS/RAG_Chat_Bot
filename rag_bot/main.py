from rag_pipeline import build_rag_chain
from file_extractor import file_loader

FILE_PATH = "Примеры тем для проекта.pdf"

if __name__ == "__main__":
    docs = file_loader(FILE_PATH)
    qa_chain = build_rag_chain(docs)

    print("RAG-бот готов! Введите 'exit' для выхода.")
    chat_history = []
    while True:
        query = input("Вы: ")
        if query.lower() in ["exit", "quit"]:
            break
        result = qa_chain.invoke({"question": query, "chat_history": chat_history})
        answer = result["answer"]
        chat_history.append((query, answer))
        print("Бот:", answer)
