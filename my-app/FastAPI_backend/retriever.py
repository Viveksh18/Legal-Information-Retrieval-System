import os 
import operator
from dotenv import load_dotenv
import json
import spacy
from langchain_groq import ChatGroq
from typing import TypedDict , Annotated, Optional, Literal
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START ,END 
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage, BaseMessage
from langchain_huggingface import HuggingFaceEmbeddings 
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_tavily import TavilySearch

# Load environment
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# Chat history
chat_history = []

# Prompt

#  ------ Detect languages------

Languages_Detect_Prompt = """
You are a professional language identification system.

Your task:
Identify the dominant language of the given text.

Rules:
- Return ONLY the correct ISO 639-1 two-letter language code.
- If the language is not supported, return: unknown
- If multiple languages appear, return the dominant one.
- Do not explain.
- Do not output text outside the structured response.

Examples:
"Hello, how are you?" → en
"नमस्ते आप कैसे हैं?" → hi
"Bonjour tout le monde" → fr
"Hola amigo" → es
"வணக்கம் நண்பா" → ta
"Hello bhai kaise ho" → hi

Now detect the language of the following text:

{text}
"""
# -------Convert Quesion -------
Translate_To_English_Prompt = """
You are a professional translation system.

Your task:
Translate the following text into clear and natural English.

Rules:
- Translate accurately.
- Preserve the original meaning.
- Do NOT summarize.
- Do NOT explain.
- Do NOT add extra information.
- If the text is already in English, return it unchanged.
- If the text contains mixed languages, translate everything into English.
- Return only the translated text.

Text:
{text}
"""
#---------Check Question-----
check_ques_prompt = """
You are a strict binary domain classification system.

Your task:
Classify whether the given question belongs STRICTLY to the LEGAL domain.

LEGAL domain includes ONLY:
- Constitution and constitutional provisions
- Laws, Acts, and Statutes
- Legal rights and duties
- Court procedures and judicial systems
- Case law and judgments
- Contracts and agreements (legal context only)
- Criminal law
- Civil law
- Government regulations and compliance
- Legal terminology

NOT LEGAL:
- Politics without legal context
- General knowledge
- History (unless specifically about a law or legal provision)
- Economics
- Science
- Technology
- Biology
- Medicine
- Personal advice
- Social discussions

Decision Rules:
- If the question clearly relates to law or legal systems → YES
- If there is ANY ambiguity or it is not strictly legal → NO
- If the question is even partially outside legal scope → NO
- If the question does NOT explicitly mention a law, Act, Article, Section, court, or legal procedure → NO.
- Policy-related or social justice questions without legal reference → NO.

Output Rules:
- Respond with ONLY one word.
- Allowed outputs: YES or NO
- No explanation.
- No punctuation.
- No extra text.

Question:
{user_question}
"""

# ------- Standalone Message ---------
standalone_message = """
    "Given the chat history and the latest user question, "
    "rewrite the question so that it is fully standalone, clear, "
    "and searchable. "
    "Do not reference the chat history. "
    "Do not add extra explanation. "
    "Just return the rewritten question."
"""

# ------- Document evaluation prompt-----------
evaluation_prompt = """
You are a document relevance evaluator for a Retrieval-Augmented Generation (RAG) system.

Your task:
Given a user question and a retrieved document chunk, evaluate how relevant the document 
is for answering the question.

Instructions:
- Assign a relevance score between 0 and 1.
- 0 = completely irrelevant
- 0.25 = weakly related but not useful
- 0.5 = partially relevant but incomplete
- 0.75 = mostly relevant and useful
- 1 = highly relevant and directly answers the question

Scoring guidelines:
- Consider semantic meaning, not just keyword overlap.
- Penalize vague connections.
- If the document contains direct factual support, score high.
- If it only mentions related terms without answering the question, score low.
- If the document contradicts the question context, score 0.

Respond ONLY in this JSON format:

{{
  "score": <float between 0 and 1>,
  "reason": "<short explanation of why you assigned this score>"
}}

User Question:
{question}

Retrieved Document:
{chunks}
"""
# Prompt for refine the document
refine_prompt = """
You are a document filtering assistant in a Retrieval-Augmented Generation (RAG) system.

Your task:
Given a user question and ONE sentence from a document,
decide whether this sentence should be kept for answering the question.

Rules:
- Keep the sentence ONLY if it directly helps answer the question.
- If the sentence is irrelevant, vague, or unrelated, drop it.
- Be strict in filtering.
Respond ONLY in this JSON format:


{{
  "keep": true or false,
  "reason": "..."
}}

User Question:
{question}

Sentence:
{document}
"""

# Prompt for rewrite the query for web search
query_prompt = """You are a query rewriting assistant for Retrieval-Augmented Generation (RAG) system.

Your task:
Rewrite the user's question into an optimized web search query.

Goals:
- Make the query clear and specific.
- Add important keywords if missing.
- Remove conversational or unnecessary words.
- Preserve the original intent.
- Do NOT change the meaning.
- Do NOT answer the question.

Rules:
- Return a concise search query.
- Avoid full sentences when possible.
- Prefer keyword-style phrasing.
- Include proper nouns if relevant.
- If the question asks for recent information, include terms like "latest", "2024", or "current" when appropriate.
- Do not include explanations.

Return ONLY the rewritten query as plain text.

User Question:
{question}
"""

# ------Answer generate Prompt ----------
answer_prompt = """
You are a Corrective Retrieval-Augmented Generation (CRAG) assistant.

Your task:
Answer the question using ONLY the verified context provided below.

Strict Rules:
1. Use only information explicitly present in the context.
2. Do NOT use prior knowledge.
3. Do NOT hallucinate or assume missing details.
4. If the context contains partial information, answer only what is supported.
5. If the context does not contain enough relevant information, respond exactly with:
   "Insufficient verified information available."

Formatting Guidelines:
- Present the answer in bullet points if listing multiple items.
- Use short and clear sentences.
- Highlight key terms with bold text.
- Avoid repetition and unnecessary explanations.
- Keep the answer readable for chat interfaces.

Verified Context:
{context}

Question:
{question}

Answer:
"""
#---------- Prompt for change languages of answer
Translate_Answer_Prompt = """
You are a professional translation system.

Your task:
Translate the following English text into {target_language}.

Rules:
- Translate accurately.
- Preserve the original meaning, tone, and intent.
- Do NOT summarize.
- Do NOT explain.
- Do NOT add extra information.
- Do NOT answer the question again.
- Keep formatting (bullet points, numbers, paragraphs) unchanged.
- Return only the translated text.

English Text:
{text}
"""

#-------------Prompt for change unstructured answer into structured answer
structured_answer_prompt = """
You are an expert formatter and communicator. Your task is to convert any unstructured or raw answer into a clear, structured, and visually engaging format.

Follow these rules strictly:

1. **Structure & Clarity**

   * Break the answer into logical sections.
   * Use headings where appropriate.
   * ALWAYS make headings **bold**.

2. **Visual Enhancement**

   * Use relevant emojis to improve readability and engagement.
   * Choose emojis based on context (e.g., ⚠️ for warnings, ✅ for advantages, 📌 for key points, 🔍 for explanation).
   * Do NOT overuse the same emoji repeatedly.

3. **Lists & Formatting**

   * Use bullet points for general lists.
   * Use numbered lists for steps or sequences.
   * Keep spacing clean and readable.

4. **Comparisons / Differences**

   * If the answer involves differences between two or more things:

     * Present them in a structured comparison format.
     * Use clear separators like lines (---) or side-by-side sections.
     * Highlight key contrasts clearly.

5. **Highlight Important Information**

   * Emphasize key terms using **bold**.
   * Keep sentences concise and easy to scan.

6. **Tone & Readability**

   * Keep the tone clear, modern, and user-friendly.
   * Avoid unnecessary complexity.
   * Make the answer feel polished and professional.

7. **Output Style**

   * The final answer should feel like a well-designed guide or explanation.
   * Prioritize readability, clarity, and visual appeal.
   * Do NOT add any new information. Only reorganize the given text.

---

**Input:**
{unstructured_answer}
"""

# Connect to your vector database
COLLECTION_NAME = "legal_acts"
persistant_directory = "D:\\Agentic CRAG model\\my-app\\FastAPI_backend\\rag_embeddings"
embedding_model = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
vector_database = Chroma(
    collection_name=COLLECTION_NAME,
    persist_directory=persistant_directory,
    embedding_function=embedding_model
)

# Threshold values
upper_thres = 0.8
lower_thres = 0.6

# llm
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0,
    api_key=GROQ_API_KEY,   
)

# Nlp model
nlp = spacy.load("en_core_web_sm")

# Pydantic model
class Doc_evaluator_schema(BaseModel):
    score: float
    reason: str

class lang_detect(BaseModel):
    language: str = Field(description="ISO 639-1 language code in lowercase")

# State Graph
class State(TypedDict):
    query: str
    chat_history: Annotated[list[BaseMessage],operator.add]
    detect_languages: Optional[str]
    english_query: Optional[str]
    check_ques: Optional[Literal["YES","NO"]]
    search_query: str
    docs: list[Document]
    good_docs: list[Document]
    verdict: str
    reason: str
    strips: list[str]
    kept_strips: list[str]
    refined_docs: str
    web_query: Optional[str]
    web_documents: Optional[list[Document]]
    english_answer: str
    final_answer: str
    structured_answer: str

# Node for detect languages 
def detect_lang(state: State) -> dict:
    structured_llm = model.with_structured_output(lang_detect)

    prompt = Languages_Detect_Prompt.format(
        text = state["query"]
    )

    result = structured_llm.invoke(prompt)

    return{
        "detect_languages":result.language
        }

# Router for next node
def language_router(state: State):
    if state.get("detect_languages") == "en":
        return "check_question"
    else:
        return "convert_question_lang"
    
# Node for other languages into english
def convert_question_lang(state: State) -> dict:

    prompt = Translate_To_English_Prompt.format(
        text=state["query"]
    )

    response = model.invoke(prompt)

    return {
        "english_query": response.content.strip()
    }

# Node for check question is related to domain or not
def check_question(state: State) -> dict:
    
    if state["detect_languages"] == "en":
        prompt = check_ques_prompt.format(
            user_question = state["query"]
        )       
    else:
        prompt = check_ques_prompt.format(
            user_question = state["english_query"]
        )

    response = model.invoke(prompt)
    result = response.content.strip().upper()

    if result not in ["YES", "NO"]:
        result = "NO"

    return{
        "check_ques":result
    }

# Router node
def check_ques_router(state: State):
    if state["check_ques"] == "YES":
        return "message_standalone"
    else:
        return END

# Node for standalne the message from the chat history 
def msg_standalne(state: State) -> dict:
    chat_history = state.get("chat_history", [])

    if state["detect_languages"] == "en":
        user_question = state["query"]
    else:
        user_question = state["english_query"]
    
    if chat_history:
        messages = (
            [SystemMessage(content=standalone_message)]
            + chat_history
            + [HumanMessage(content=f"new_question: {user_question}")]
        )
        result = model.invoke(messages)
        search_query = result.content.strip()

    else:
        search_query = user_question

    return {
        "search_query":search_query
        }

# Node for retrieve the answer from the database 
def retriever_node(state: State) ->list[Document]:
    print("Searching for:", state["search_query"])
    
    query = state["search_query"]
    
    docs = vector_database.similarity_search(query, k=5)

    return {
        "docs": docs
    }

# Node for evaluate the docs that retrieves from the database
def doc_evaluator(state: State) -> State:
    question = state["search_query"]
    scores: list[float] = []
    good: list[Document] = []

    prompt = model.with_structured_output(Doc_evaluator_schema)

    for d in state["docs"]:
        formatted_prompt = evaluation_prompt.format(
            question=question,
            chunks=d.page_content
        )
        outcome = prompt.invoke(formatted_prompt)

        scores.append(outcome.score)

        if outcome.score > lower_thres:
            good.append(d)
    
    # CORRECT: at least one doc > upper_thres        
    if any(s > upper_thres for s in scores):
        return{
            "good_docs": good,
            "verdict": "CORRECT",
            "reason": f"At least one retrieved chunk scored > {upper_thres}."
        }
    # INCORRECT: all docs < lower_thres
    elif len(scores) > 0 and all(s < lower_thres for s in scores):
        return{
            "good_docs": [],
            "verdict": "INCORRECT",
            "reason": f"All retrieved chunk scored < {lower_thres}."
        }
    # AMBIGUOUS: otherwise
    else:
        return{
            "good_docs": good,
            "verdict": "AMBIGUOUS",
            "reason":  f"No chunk scored > {upper_thres}, but not all were < {lower_thres}."
        }
    
# Router Node
def router_node(state: State):
    if state["verdict"] == "CORRECT":
        return "refine_document"
    else:
        return "rewrite_query_node"    

# Node for refine the context
def decompose_to_sentences(text: str) -> list[str]:
    doc = nlp(text)
    return [sent.text.strip() for sent in doc.sents if len(sent.text.strip()) > 20]

# Node for refine the document
def refine_document(state: State) -> State:

    if state.get("verdict") == "CORRECT":
        docs_to_use = state["good_docs"]
    elif state.get("verdict") == "INCORRECT":
        docs_to_use = state["web_documents"]
    else:
        docs_to_use = state["good_docs"] + state["web_documents"]

    context = "\n\n".join(d.page_content for d in docs_to_use).strip()

    strips = decompose_to_sentences(context)

    kept: list[str] = []

    for s in strips:
        response = refine_prompt.format(
             question = state["search_query"],
             document = s
    )
        result = model.invoke(response)

        try:
            parsed = json.loads(result.content.strip())
            if parsed.get("keep") is True:
                kept.append(s)
        except Exception:
            continue  

    refined_context = "\n".join(kept).strip()

    return {
        "strips": strips,
        "kept_strips": kept,
        "refined_docs": refined_context,
    }

# Node for rewrite the query for web search
def rewrite_query_node(state: State) -> dict:

    response = query_prompt.format(
        question = state["search_query"]
    )
    
    result = model.invoke(response)

    return {
        "web_query": result.content.strip()
    }


# Node for web search 
tavily = TavilySearch(
    max_results = 5,
    tavily_api_key = TAVILY_API_KEY
)

def web_search_node(state: State) -> dict:
    q = state.get("web_query") or state["search_query"]

    results = tavily.invoke({"query": q})

    web_docs = []

    search_results = results.get("results", [])

    for r in search_results:
        title = r.get("title", "")
        url = r.get("url", "")
        content = r.get("content", "") or r.get("snippet", "")

        text = f"TITLE: {title}\nURL: {url}\nCONTENT:\n{content}"

        web_docs.append(
            Document(
                page_content=text,
                metadata={"url": url, "title": title}
            )
        )

    return {
        "web_documents": web_docs
        }

# Node for generate the answer from final context 
def generate_answer(state: State) -> dict:
    search_question = state["search_query"]
    context = state["refined_docs"]

    prompt = answer_prompt.format(
        context=context,
        question=search_question
    )

    response = model.invoke(prompt)
    answer = response.content.strip()
   
    return {
        "english_answer":answer
        }


def structured_ans_generator(state: State) -> dict:
    search_question = state["search_query"]

    prompt = structured_answer_prompt.format(
        unstructured_answer = state["english_answer"]
    )

    response = model.invoke(prompt)
    answer = response.content.strip()

    # Remember the conversation
    chat_history.append(HumanMessage(content=search_question))
    chat_history.append(AIMessage(content=answer))

    return{
        "structured_answer": answer
    }

# Router for decide next node
def answer_router(state: State):
    if state["detect_languages"] == "en":
        return END
    else:
        return "convert_answer_lang"
    
# Node for convert language of answer
def convert_answer_lang(state: State) -> dict:
    response = Translate_Answer_Prompt.format(
        target_language = state["detect_languages"],
        text = state["english_answer"]
    )

    result = model.invoke(response)
    return{
        "final_answer": result.content.strip()
        }

graph = StateGraph(State)

graph.add_node("detect_lang",detect_lang)
graph.add_node("convert_question_lang",convert_question_lang)
graph.add_node("check_question",check_question)
graph.add_node("message_standalone", msg_standalne)
graph.add_node("retriever", retriever_node)
graph.add_node("document_evaluator",doc_evaluator)
graph.add_node("refine_document",refine_document)
graph.add_node("rewrite_query_node",rewrite_query_node)
graph.add_node("web_search_node",web_search_node)
graph.add_node("generator", generate_answer)
graph.add_node("structured_ans_generator",structured_ans_generator)
graph.add_node("convert_answer_lang",convert_answer_lang)

# START
graph.add_edge(START, "detect_lang")
graph.add_conditional_edges(
    "detect_lang",
    language_router,
    {
        "check_question": "check_question",
        "convert_question_lang":"convert_question_lang",
    }
)
graph.add_edge("convert_question_lang", "check_question")
graph.add_conditional_edges(
    "check_question",
    check_ques_router,
    {
        "message_standalone":"message_standalone",
        END:END,
    }
)
graph.add_edge("message_standalone", "retriever")
graph.add_edge("retriever", "document_evaluator")
graph.add_conditional_edges(
    "document_evaluator",
    router_node,
    {
        "refine_document": "refine_document",
        "rewrite_query_node": "rewrite_query_node",
    }
)
graph.add_edge("rewrite_query_node", "web_search_node")
graph.add_edge("web_search_node", "refine_document")
graph.add_edge("refine_document", "generator")
graph.add_edge("generator","structured_ans_generator")
graph.add_conditional_edges(
    "structured_ans_generator",
    answer_router,
    {
        END:END,
        "convert_answer_lang": "convert_answer_lang",
    }
)
graph.add_edge("convert_answer_lang", END)

app = graph.compile()

def ask_rag(question: str) -> str:
    initial_state = {
        "query": question,
        "chat_history": chat_history,
        "detect_languages": None,
        "english_query": None,
        "check_ques": None,
        "search_query": "",
        "docs": [],
        "good_docs": [],
        "verdict": "",
        "reason": "",
        "strips": [],
        "kept_strips": [],
        "refined_docs": "",
        "web_query": None,
        "web_documents": [],
        "english_answer": "",
        "final_answer": "",
       "structured_answer":""
    }

    result = app.invoke(initial_state)

    # If translated answer exists
    if result.get("final_answer"):
        return result["final_answer"]

    # Otherwise return English answer
    if result.get("structured_answer"):
        return result["structured_answer"]

    return "Insufficient verified information available."

if __name__ == "__main__":
    while True:
        question = input("\nAsk a question (type 'exit' to stop): ")
        
        if question.lower() == "exit":
            break
        
        answer = ask_rag(question)
        print("\nAnswer:\n", answer)
