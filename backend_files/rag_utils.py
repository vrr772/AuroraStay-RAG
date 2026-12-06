import json
import os
import re
from functools import lru_cache
import logging
from openai import AuthenticationError
from langchain_openai.chat_models.base import OpenAIAuthenticationError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_fixed, before_sleep_log
from sklearn.feature_extraction.text import TfidfVectorizer
from langchain_openai import ChatOpenAI

gateway_retry = retry(retry=retry_if_exception_type((AuthenticationError, OpenAIAuthenticationError)), stop=stop_after_attempt(4), wait=wait_fixed(2), before_sleep=before_sleep_log(logging.getLogger("gateway_retry"), logging.WARNING), reraise=True)
class GatewayChatOpenAI(ChatOpenAI):
    @gateway_retry
    def invoke(self, *args, **kwargs):
        return super().invoke(*args, **kwargs)


@lru_cache(maxsize=1)
def lexical_search_index(vectorstore):
    chunks = [
        vectorstore.docstore.search(vectorstore.index_to_docstore_id[i])
        for i in range(vectorstore.index.ntotal)
    ]
    index = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
    vectors = index.fit_transform([chunk.page_content for chunk in chunks])
    ids = {(chunk.page_content, chunk.metadata["source"]): i for i, chunk in enumerate(chunks)}
    return chunks, index, vectors, ids


@lru_cache(maxsize=1)
def retrieval_models():
    options = {"temperature": 0, "api_key": os.environ["OPENAI_API_KEY"],
               "base_url": os.environ["OPENAI_API_BASE"]}
    return (
        GatewayChatOpenAI(model="gpt-4o-mini", max_tokens=300, **options),
        GatewayChatOpenAI(model="gpt-4o", max_tokens=400, **options),
    )


def json_reply(model, prompt):
    output = model.invoke(prompt, response_format={"type": "json_object"}).content
    if not isinstance(output, str):
        raise ValueError("Retrieval model did not return text JSON.")
    return json.loads(output)


def corpus_coverage(query, chunks, property_name, amenities):
    if property_name is not None and not isinstance(property_name, str):
        raise ValueError("Invalid property name returned by search rewrite.")
    if not isinstance(amenities, list) or any(not isinstance(item, str) for item in amenities):
        raise ValueError("Invalid amenities returned by search rewrite.")
    terms = ([property_name] if property_name else []) + amenities
    if any(not item.strip() or item.casefold() not in query.casefold() for item in terms):
        raise ValueError("Coverage terms must be verbatim phrases from the question.")
    if not property_name or not amenities:
        return None

    text = "\n".join(chunk.page_content for chunk in chunks).casefold()
    words = set(re.findall(r"[a-z0-9]+", text))

    def missing(term):
        parts = re.findall(r"[a-z0-9]+", term.casefold())
        return term.casefold() not in text and any(part not in words for part in parts)

    missing_amenities = [item for item in amenities if missing(item)]
    if not missing(property_name) or not missing_amenities:
        return None
    phrases = [property_name, *missing_amenities]
    formatted = ", ".join(json.dumps(item, ensure_ascii=False) for item in phrases)
    return (
        f"Derived index-coverage check: The exact phrases {formatted} do not occur "
        f"in any of the {len(chunks)} indexed policy chunks. This is a verbatim "
        "text search, not proof about actual hotel offerings; the documents may use "
        "different wording. Verify availability directly with the property.\n\n"
        "Metadata: {'source': 'derived index-coverage check'}"
    )


def retrieve(query: str, k: int = 6, vectorstore=None) -> list[str]:
    if not isinstance(query, str) or not query.strip() or type(k) is not int or k < 1:
        raise ValueError("A non-empty query and a positive integer k are required.")
    if vectorstore is None:
        raise ValueError("A vector store is required.")
    chunks, lexical_index, lexical_vectors, chunk_indices = lexical_search_index(vectorstore)
    rewriter, selector = retrieval_models()
    rewritten = json_reply(
        rewriter,
        "You prepare searches for a hotel-policy document retrieval system. "
        "Return a JSON object with key 'queries', containing three short searches. "
        "Also return 'property_name' as a verbatim property name from the question or null, "
        "and 'amenities' as an array of verbatim facility or amenity names in the question. "
        "Do not include inferred names or facts; use an empty array when none are named. "
        "Cover every distinct part of the user's question and useful policy synonyms. "
        "Retain any specific property names. Do not invent policy details or answer the question.\n"
        f"Question: {query}",
    )
    rewrites = rewritten.get("queries")
    if not isinstance(rewrites, list) or len(rewrites) != 3 or any(
        not isinstance(value, str) or not value.strip() for value in rewrites
    ):
        raise ValueError("Invalid generated search queries.")
    scores = {}
    for search in [query] + rewrites:
        lexical = (lexical_vectors @ lexical_index.transform([search]).T).toarray().ravel()
        for rank, index in enumerate(lexical.argsort()[::-1][:20], 1):
            if lexical[index] > 0:
                scores[int(index)] = scores.get(int(index), 0) + 1 / (60 + rank)
        semantic = vectorstore.similarity_search_with_score(search, k=min(20, len(chunks)))
        for rank, (doc, _) in enumerate(semantic, 1):
            index = chunk_indices[(doc.page_content, doc.metadata["source"])]
            scores[index] = scores.get(index, 0) + 1 / (60 + rank)
    ranked = sorted(scores, key=scores.get, reverse=True)[:45]
    choices = "\n\n".join(f"[{i}] {chunks[i].page_content}" for i in ranked)
    selection = json_reply(
        selector,
        "Select the policy excerpts that best answer the user's question. "
        "Return JSON with key 'ids' as an ordered array of excerpt numbers. "
        "Choose only directly relevant excerpts and cover all parts of the question. "
        "Prefer complete evidence and exceptions, not duplicate excerpts. "
        "Use the fewest excerpts needed; omit generic or merely related text. "
        "If no excerpt directly answers a part, select the most relevant policy instead of padding with generic material. "
        "Do not add facts, infer unstated policy, or choose unrelated excerpts. "
        f"Choose at most {k} excerpts.\nQuestion: {query}\n\nExcerpts:\n{choices}",
    )
    ids = selection.get("ids")
    if not isinstance(ids, list) or not ids or len(ids) > k:
        raise ValueError("Invalid selected excerpt list.")
    if any(type(i) is not int or i not in ranked for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("Selected excerpts are duplicated or invalid.")
    selected = [
        f"Content:\n{chunks[i].page_content}\n\nMetadata:\n{chunks[i].metadata}" for i in ids
    ]
    coverage = corpus_coverage(query, chunks, rewritten.get("property_name"), rewritten.get("amenities"))
    if coverage:
        return [coverage, *selected[:k - 1]]
    return selected


def generate(query, retrieved_chunks, model):
    prompt = (
        "Answer the hotel-policy question using only the supplied policy excerpts. "
        "Answer all parts directly, include relevant conditions and exceptions, and do not invent facts. "
        "If the question requests details that are not stated in the excerpts, explicitly say which details "
        "are not specified; a general category does not establish its exact features or contents. "
        "Keep the answer relevant to the question and suggest consulting the property when information "
        "is unavailable.\n\n"
        f"Question: {query}\n\nPolicy excerpts:\n{retrieved_chunks}"
    )
    return model.invoke(prompt)


def rag(
    query: str,
    k: int = 6,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = GatewayChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks