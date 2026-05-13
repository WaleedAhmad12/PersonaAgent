from dotenv import load_dotenv
import os

from langchain_community.vectorstores import FAISS

from src.data_loader import load_text_file
from src.chunker import create_chunks
from src.embeddings import create_vectorstore, get_embeddings
from src.retriever import retrieve_relevant_chunks
from src.persona_extractor import extract_persona


option = "elon_persona"


import os
os.environ["HUGGINGFACEHUB_API_TOKEN"] = os.getenv("HF_TOKEN")
load_dotenv()


raw_data = load_text_file("data/raw/elon_raw.txt")
template = load_text_file("data/template/persona_template.txt")




Persona_path = "data/Personas/elon_persona/elon_persona.json"

if os.path.exists(Persona_path):

    print("\n🔁 Persona already exists. Loading...")

    with open(Persona_path, "r", encoding="utf-8") as f:
        persona = f.read()

    print("\n✅ Persona Loaded!\n")
    print(persona)

else:    
    VECTOR_DB_PATH = "vectorstore/faiss_index"

    os.makedirs("vectorstore", exist_ok=True)

    if os.path.exists(VECTOR_DB_PATH):

        print("\n🔁 Loading existing vectorstore...")

        vectorstore = FAISS.load_local(
            VECTOR_DB_PATH,
            get_embeddings(),
            allow_dangerous_deserialization=True
        )

    else:
    
        chunks = create_chunks(raw_data)
        print(f"\n✅ Total Chunks Created: {len(chunks)}")

        print("\n🆕 Creating new vectorstore...")

        vectorstore = create_vectorstore(chunks)

        vectorstore.save_local(VECTOR_DB_PATH)

    print("\n✅ Vectorstore Ready")






    template_fields = [
        line.strip()
        for line in template.split("\n")
        if line.strip()
    ]

    all_retrieved = {}

    for field in template_fields:

        docs = retrieve_relevant_chunks(
            vectorstore,
            field,
            k=3
        )

        all_retrieved[field] = docs

    print("\n✅ Relevant Chunks Retrieved Per Field")






    # -----------------------------
    # PERSONA EXTRACTION
    # -----------------------------

    persona = extract_persona(
        template,
        all_retrieved
    )

    # -----------------------------
    # SAVE OUTPUT
    # -----------------------------

    os.makedirs(f"data/Personas/{option}", exist_ok=True)

    with open(f"data/Personas/{option}/{option}.json", "w", encoding="utf-8") as f:
        f.write(persona)

    print("\n✅ Persona Extraction Complete!\n")