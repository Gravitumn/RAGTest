import asyncpg
from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
import httpx
from sentence_transformers import SentenceTransformer
from fastapi import Body
import logging
from pydantic import BaseModel

powerapp_service_url = "" #add url for return result back to Power App
            
class BotRequest(BaseModel):
    id: str
    message: str

class ContextItem(BaseModel):
    DataNo: str
    Category: str

logger = logging.getLogger(__name__)

# ---- Life Cycle ----
@asynccontextmanager
async def lifespan(app: FastAPI):
    load_embedding_model()
    await init_db_pool()
    yield
    await close_db_pool()

app = FastAPI(lifespan=lifespan)

db_pool = None
embedding_model = None

# ---- DB pool ----
async def init_db_pool():
    global db_pool
    db_pool = await asyncpg.create_pool(
        user="myuser",
        password="mypassword",
        database="mydatabase",
        host="localhost",
        port="5432",
        min_size=2,
        max_size=10,
    )

async def close_db_pool():
    global db_pool
    if db_pool:
        await db_pool.close()


async def get_db_conn():
    if db_pool is None:
        raise RuntimeError("DB pool not initialized")
    async with db_pool.acquire() as conn:
        yield conn

def load_embedding_model():
    global embedding_model
    embedding_model = SentenceTransformer("BAAI/bge-m3")



# --- API ----

@app.get("/")
async def root():
    return {"message":"Service Ready"}

@app.get("/admin/context_list")
async def contextList(
    page: int = 1,
    page_size: int = 20,
    category_no: str | None = None,
    category_label: str | None = None,
    query_word: str | None = None,
):
    page = max(1, page)
    page_size = max(1, page_size)
    offset = (page - 1) * page_size

    sql_query = """
        SELECT 
            id,
            category_no,
            category_label,
            LEFT(content, 120) AS content_preview,
            LENGTH(content) AS content_length,
            created_at,
            updated_at
        FROM contexts
        WHERE
            ($1::text IS NULL OR category_no = $1)
            AND ($2::text IS NULL OR category_label ILIKE '%' || $2 || '%')
            AND ($3::text IS NULL OR content ILIKE '%' || $3 || '%')
        ORDER BY updated_at DESC
        LIMIT $4 OFFSET $5
    """

    async with db_pool.acquire() as conn:
        rows = await conn.fetch(
            sql_query,
            category_no,
            category_label,
            query_word,
            page_size,
            offset,
        )

    return [dict(row) for row in rows]

def to_pgvector(vec: list[float]) -> str:
    return "[" + ",".join(str(x) for x in vec) + "]"

@app.post("/json_to_db")
async def json_to_db(payload: list[dict] = Body(...)):
    if not payload:
        return HTTPException(status_code=400, detail="Payload is empty")
    
    try:
        texts = [item["content"] for item in payload]

        embeddings = embedding_model.encode(
            texts,
            normalize_embeddings=True
        ).tolist()

        async with db_pool.acquire() as conn:
            await conn.executemany(
                """
                INSERT INTO contexts
                (category_no, category_label, content, embedding)
                VALUES ($1, $2, $3, $4)
                """,
                [
                    (
                        item["category_no"],
                        item["category_label"],
                        item["content"],
                        to_pgvector(emb),
                    )
                    for item, emb in zip(payload, embeddings)
                ]
            )
        return {"inserted":len(payload)}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Failed to insert documents")
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
    

@app.post("/query_data")
async def query_data(req: BotRequest):
    query_text = req.message
    
    query_embedding = embedding_model.encode(query_text).tolist()
    async with db_pool.acquire() as conn:
        ans_str = "["+",".join(map(str,query_embedding)) + "]"
        rows = await conn.fetch(
            """
                SELECT category_no, category_label, embedding <=> $1::vector AS similarity_score
                FROM contexts
                ORDER BY similarity_score ASC
                LIMIT 1;
            """,
            ans_str
        )

        if rows:
            result = {
                "DataNo":req.id,
                "Category":rows[0]["category_no"],
            }
        
        
            async with httpx.AsyncClient() as client:
                await client.post(powerapp_service_url, json=result)
    return {"status":"success"}