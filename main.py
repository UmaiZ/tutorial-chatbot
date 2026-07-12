from fastapi import FastAPI
from pydantic import BaseModel
from chat import ChatService
from fastapi.responses import FileResponse

app = FastAPI()
chat_service = ChatService()

HARDCODED_USER_ID = 1


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    answer: str


@app.get("/")
async def root():
    return FileResponse("static/index.html")


@app.get("/exercises")
async def exercises():
    return chat_service.get_exercises.invoke({})


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    answer = await chat_service.chat(user_id=HARDCODED_USER_ID, message=request.message)
    return ChatResponse(answer=answer)
