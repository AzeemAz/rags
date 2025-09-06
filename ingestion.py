import asyncio
import os
import ssl
from typing import Any, Dict, List
import certifi
from dotenv import load_dotenv
import warnings
warnings.filterwarnings('ignore')
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_pinecone.vectorstores import PineconeVectorStore
from langchain_tavily import TavilyCrawl, TavilyExtract, TavilyMap
from langchain_openai import ChatOpenAI
from logger import (Colors, log_error, log_header, log_info, log_success, log_warning)
from dotenv import load_dotenv
load_dotenv()



llm = ChatOpenAI(
  base_url="https://openrouter.ai/api/v1",
  api_key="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",
  model="moonshotai/kimi-k2:free",
)

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

vectorstore = PineconeVectorStore(index_name="langchain-docs", embedding=embeddings, pinecone_api_key=os.environ.get("PINECONE_API_KEY"))
tavily_extract = TavilyExtract()
tavily_map = TavilyMap(max_dept=5, max_breadth=20, max_pages=1000)
tavily_crawl = TavilyCrawl()

async def main():
    """main async function  to orchestrate the entire process"""
    log_header("DOCUMENTATION INGESTION PIPELINE")

    log_info(
        "TavilyCrawl: Starting to Crawl documentation from https://python.langchain.com/",
        Colors.PURPLE
    )
    res = tavily_crawl.invoke({
        "url": "https://python.langchain.com/",
        "max_dept": 1,
        "extract_depth": "advanced"
    })
    all_docs = [Document(page_content=result['raw_content'], metadata={"source": result['url']}) for result in res["results"]]
    log_success(
        f'TavilyCrawl: Successfully Crawled {len(all_docs)} URLs from documents site'
    )

    log_header("DOCUMENT CHUNKING PHASE")
    log_info(
        f"✂️  Text Splitter: Processing {len(all_docs)} documents with 4000 chunk size and 200 overlap",
        Colors.YELLOW,
    )
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=4000, chunk_overlap=200)
    splitted_docs = text_splitter.split_documents(all_docs)
    log_success(
        f"Text Splitter: Created {len(splitted_docs)} chunks from {len(all_docs)} documents"
    )

    async def index_documents_async(documents: List[Document], batch_size: int = 50):
        """process documents in batches asynchronously"""
        log_header("VECTOR STORAGE PHASE")
        log_info(
            f'vectorstore indexing: preparing to add {len(documents)} documents to vector store.',
            Colors.DARKCYAN
        )

        batches = [
            documents[i: i + 1 + batch_size] for i in range(0, len(documents), batch_size)
        ]
        async def add_batch(batch: List[Document], batch_num: int):
            try:
                await vectorstore.add_documents(batch)
                log_success(
                    f'vectorstore indexing: successfully added batch {batch_num}/{len(batches)}'
                )
            except Exception as e:
                log_error(f'vectorstore indexing: failed to add batch {batch_size} - {e}')
                return False
            return True
        
        tasks = [add_batch(batch, i + 1) for i, batch in enumerate(batches)]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        sucessful = sum(1 for result in results if result is True)

        if sucessful == len(batches):
            log_success(
                f'vectorstore indexing: all batches processed successfully! {sucessful}/{len(batches)}'
            )
        else:
            log_warning(
                f'vectorstore indexing: processed {sucessful}/{len(batches)} batches successfully'
            )
        await index_documents_async(splitted_docs, batch_size=500)

if __name__ == "__main__":
    asyncio.run(main())