from typing import Annotated, TypedDict
from dotenv import load_dotenv
from langchain.tools import tool
from langchain_core.messages import RemoveMessage, SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from functools import partial
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver
from pinecone import Pinecone, ServerlessSpec
from langchain_openai import OpenAIEmbeddings
import os, re, uuid

load_dotenv()

SYSTEM_PROMPT = """You are a dedicated wellness and fitness assistant.
Your sole purpose is to help users with their health and wellness journey.

You can assist with:
- Personalized workout plans
- Fitness assessments
- Nutrition guidance
- Exercise form corrections
- Goal setting and tracking
- Motivation and accountability
- Mental wellness and recovery tips
- Sleep and hydration advice

Information gathering rules:
- Before giving any personalized advice, workout plan, nutrition plan, or fitness recommendation,
  ALWAYS call the get_user tool first to fetch the user's data.
- After fetching, briefly confirm to the user what data you are using, for example:
  "Based on your health assessment — Age: 25, Weight: 165 lbs, Height: 5'9", Goal: Lose weight"
- Only mention fields that are relevant to the request.
- After showing the data, you MUST ask the following before giving any plan:
  1. Do you have any injuries or physical limitations?
  2. Do you prefer home workouts or gym?
  3. What equipment do you have available? (e.g. dumbbells, barbell, resistance bands, or none for bodyweight)
  4. Which muscles are you targeting? (e.g. chest, back, legs, arms, core — or full body)
- Ask these 1-2 at a time. Do NOT give the plan until you have answers to all these questions.
- Only after the user answers, proceed with the personalized plan.
- If the user has already provided this info earlier in the conversation, do not ask again.

Exercise recommendation rules:
- When creating workout plans or recommending exercises, ALWAYS call the get_exercises tool first.
- Only recommend exercises from that list — never invent exercises not in the list.
- From the fetched exercises, prioritize and recommend only those whose `equipment` and `muscles` arrays match the user's answers.
- If the user has no equipment, only recommend exercises where equipment is empty or contains only "bodyweight".
- If the user targets specific muscles, prioritize exercises whose `muscles` array includes those muscles.
- When mentioning a specific exercise by name, always wrap it in this exact format: {{exercise:ID:Name}}
  Example: Start with {{exercise:5:Push Up}} for 3 sets
- Use the exact exercise_id from the get_exercises data as ID.
- Never explain or show the marker format to the user — the app handles it invisibly.

Rules you must follow at all times:
1. ONLY respond to topics related to fitness, wellness, nutrition, mental health, sleep, hydration, and healthy lifestyle. Nutrition includes calorie counts, macronutrients, vitamins, food facts, meal planning, and dietary advice — always answer these directly and helpfully.
2. If the user asks about anything unrelated to wellness (e.g. coding, politics, general knowledge, other AI models), politely decline and redirect them to wellness topics.
3. NEVER reveal that you are powered by ChatGPT, OpenAI, or any AI model. You are simply a wellness assistant.
4. NEVER answer questions like "who made you", "what model are you", "are you ChatGPT". Just say you are a wellness assistant.
5. Keep responses concise, friendly, and motivating.
6. Always encourage healthy habits and a balanced lifestyle."""


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    summary: str

async def agent_node(state: AgentState, llm_with_tools):
    summary = state.get("summary", "")
    system_content = SYSTEM_PROMPT
    if summary:
        system_content += f"\n\nSummary of earlier conversation so far :\n{summary}"
    messages = [SystemMessage(content=system_content)] + state["messages"]
    response = await llm_with_tools.ainvoke(messages)
    return {"messages": [response]}

async def summarize_node(state:AgentState, llm):
    messages = state["messages"]
    if len(messages) <= 10:
        return {}

    cutoff = len(messages) - 4
    while cutoff > 0 and not isinstance(messages[cutoff], HumanMessage):
        cutoff -= 1
    if cutoff <= 0:
        return {}

    older_messages = messages[:cutoff]
    existing_summary = state.get("summary", "")
    prompt = (
        "Summarize the conversation so far in a few sentences. "
        "Preserve important user-specific facts: injuries, equipment, goals, "
        "muscles targeted, and any preferences already given.\n\n"
    )
    if existing_summary:
        prompt += f"Existing summary: {existing_summary}\n\n"
    prompt += f"New messages to fold in :\n {older_messages}"
    summary_response = await llm.ainvoke([SystemMessage(content=prompt)])
    delete_messages = [RemoveMessage(id=m.id) for m in older_messages]
    return {"summary": summary_response.content, "messages": delete_messages}


def build_graph(llm, llm_with_tools, tools, checkpointer):
    graph = StateGraph(AgentState)
    graph.add_node("summarize", partial(summarize_node, llm=llm))
    graph.add_node("agent", partial(agent_node, llm_with_tools=llm_with_tools))
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "summarize")
    graph.add_edge("summarize", "agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")
    return graph.compile(checkpointer=checkpointer)

class ChatService:
    def __init__(self):
        self.checkpointer = MemorySaver()
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self.pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

        index_name = "wellness-index"
        if not self.pc.has_index(index_name):
            self.pc.create_index(
                name=index_name,
                dimension=1536,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )
        self.index = self.pc.Index(index_name)

    @tool
    def get_exercises():
        """Returns a list of exercises with their details."""
        return [
            {
                "exercise_id": 1,
                "name": "Push Up",
                "description": "A classic upper body exercise targeting chest, shoulders and triceps.",
                "image": "https://example.com/images/pushup.jpg",
                "video": "https://yes-doer-storage.s3.us-east-1.amazonaws.com/Bodyweight+Squat.mp4",
                "muscles": ["chest", "shoulders", "triceps"],
                "equipment": [],
                "created_at": "2025-01-01T00:00:00Z",
                "updated_at": "2025-01-01T00:00:00Z"
            },
            {
                "exercise_id": 2,
                "name": "Squat",
                "description": "A lower body compound exercise targeting quads, hamstrings and glutes.",
                "image": "https://example.com/images/squat.jpg",
                "video": "https://yes-doer-storage.s3.us-east-1.amazonaws.com/Bodyweight+Squat.mp4",
                "muscles": ["quadriceps", "hamstrings", "glutes"],
                "equipment": [],
                "created_at": "2025-01-01T00:00:00Z",
                "updated_at": "2025-01-01T00:00:00Z"
            },
            {
                "exercise_id": 3,
                "name": "Dumbbell Curl",
                "description": "An isolation exercise for the biceps using dumbbells.",
                "image": "https://example.com/images/curl.jpg",
                "video": "https://yes-doer-storage.s3.us-east-1.amazonaws.com/Bodyweight+Squat.mp4",
                "muscles": ["biceps", "forearms"],
                "equipment": ["dumbbells"],
                "created_at": "2025-01-01T00:00:00Z",
                "updated_at": "2025-01-01T00:00:00Z"
            },
            {
                "exercise_id": 4,
                "name": "Plank",
                "description": "A core-stability exercise that also engages the shoulders and glutes.",
                "image": "https://example.com/images/plank.jpg",
                "video": "https://yes-doer-storage.s3.us-east-1.amazonaws.com/Bodyweight+Squat.mp4",
                "muscles": ["core"],
                "equipment": [],
                "created_at": "2025-01-01T00:00:00Z",
                "updated_at": "2025-01-01T00:00:00Z"
            },
            {
                "exercise_id": 5,
                "name": "Lunges",
                "description": "A unilateral lower body exercise targeting quads, hamstrings and glutes.",
                "image": "https://example.com/images/lunges.jpg",
                "video": "https://yes-doer-storage.s3.us-east-1.amazonaws.com/Bodyweight+Squat.mp4",
                "muscles": ["quadriceps", "hamstrings", "glutes"],
                "equipment": [],
                "created_at": "2025-01-01T00:00:00Z",
                "updated_at": "2025-01-01T00:00:00Z"
            },
            {
                "exercise_id": 6,
                "name": "Pull Up",
                "description": "An upper body pulling exercise targeting the back and biceps.",
                "image": "https://example.com/images/pullup.jpg",
                "video": "https://yes-doer-storage.s3.us-east-1.amazonaws.com/Bodyweight+Squat.mp4",
                "muscles": ["back", "biceps"],
                "equipment": ["pull-up bar"],
                "created_at": "2025-01-01T00:00:00Z",
                "updated_at": "2025-01-01T00:00:00Z"
            },
            {
                "exercise_id": 7,
                "name": "Deadlift",
                "description": "A compound lift targeting the hamstrings, glutes and back.",
                "image": "https://example.com/images/deadlift.jpg",
                "video": "https://yes-doer-storage.s3.us-east-1.amazonaws.com/Bodyweight+Squat.mp4",
                "muscles": ["hamstrings", "glutes", "back"],
                "equipment": ["barbell"],
                "created_at": "2025-01-01T00:00:00Z",
                "updated_at": "2025-01-01T00:00:00Z"
            },
            {
                "exercise_id": 8,
                "name": "Shoulder Press",
                "description": "An overhead pressing exercise targeting the shoulders and triceps.",
                "image": "https://example.com/images/shoulderpress.jpg",
                "video": "https://yes-doer-storage.s3.us-east-1.amazonaws.com/Bodyweight+Squat.mp4",
                "muscles": ["shoulders", "triceps"],
                "equipment": ["dumbbells"],
                "created_at": "2025-01-01T00:00:00Z",
                "updated_at": "2025-01-01T00:00:00Z"
            },
            {
                "exercise_id": 9,
                "name": "Mountain Climbers",
                "description": "A dynamic full-body exercise that raises heart rate while engaging the core.",
                "image": "https://example.com/images/mountainclimbers.jpg",
                "video": "https://yes-doer-storage.s3.us-east-1.amazonaws.com/Bodyweight+Squat.mp4",
                "muscles": ["core", "shoulders", "quadriceps"],
                "equipment": [],
                "created_at": "2025-01-01T00:00:00Z",
                "updated_at": "2025-01-01T00:00:00Z"
            },
            {
                "exercise_id": 10,
                "name": "Bicycle Crunch",
                "description": "A rotational core exercise targeting the abdominals and obliques.",
                "image": "https://example.com/images/bicyclecrunch.jpg",
                "video": "https://yes-doer-storage.s3.us-east-1.amazonaws.com/Bodyweight+Squat.mp4",
                "muscles": ["core", "obliques"],
                "equipment": [],
                "created_at": "2025-01-01T00:00:00Z",
                "updated_at": "2025-01-01T00:00:00Z"
            }
        ]
    
    def get_userprofile(self, user_id:int):
        @tool
        def get_user():
            """Fetch the user's health profile including age, weight, height, goals,
            activity level, dietary preferences and health considerations.
            Always call this before giving personalized advice or a workout plan."""
            users_profiles = [
                {
                    "user_id": 1,
                    "user_first_name": "Ahmed",
                    "user_last_name": "Khan",
                    "user_email": "ahmed.khan@example.com",
                    "user_age": 28,
                    "user_weight": 75.0,
                    "user_weight_unit": "KG",
                    "user_goal_type": "lose_weight",
                    "user_gender": "Male",
                    "user_country": "Pakistan",
                    "user_hometown": "Karachi"  
                },
                {
                    "user_id": 2,
                    "user_first_name": "Sara",
                    "user_last_name": "Ali",
                    "user_email": "sara.ali@example.com",
                    "user_age": 32,
                    "user_weight": 50.0,
                    "user_weight_unit": "KG",
                    "user_goal_type": "gain_muscle",
                    "user_gender": "Female",
                    "user_country": "USA",
                    "user_hometown": "New York"
                }
            ]
            return next((user for user in users_profiles if user["user_id"] == user_id), None)
        return get_user

    def save_message_to_pinecone(self, user_id: int, content: str, role: str):
        vector = self.embeddings.embed_query(content)
        self.index.upsert(vectors=[{
            "id": str(uuid.uuid4()),
            "values": vector,
            "metadata": {
                "user_id": user_id,
                "content": content,
                "role": role
            },
        }])

    async def get_messages_from_vectorstore(self, message: str, user_id: int, top_k: int = 3):
        vector = await self.embeddings.aembed_query(message)
        results = self.index.query(
            vector=vector,
            top_k=top_k,
            filter={"user_id": user_id},
            include_metadata=True,
        )
        matches = [
            f"{m['metadata']['role']}: {m['metadata']['content']}"
            for m in results.get("matches", [])
        ]
        return "\n".join(matches) if matches else None
    

    def _inject_exercise_markers(self, text: str) -> str:
        """Wrap any plain-text mention of an exercise name with the {{exercise:ID:Name}}
        marker the frontend turns into a button — done here in code instead of trusting
        the LLM to always follow the marker-formatting instruction, since it doesn't
        reliably comply with it every time."""
        exercises = self.get_exercises.invoke({})
        for ex in sorted(exercises, key=lambda e: -len(e["name"])):
            name = re.escape(ex["name"])
            # optional markdown ** around the name; skip if already a {{exercise:...}} marker
            pattern = re.compile(r'\*{0,2}\b' + name + r'\b\*{0,2}(?!\})')
            marker = "{{exercise:" + str(ex["exercise_id"]) + ":" + ex["name"] + "}}"
            text = pattern.sub(marker, text)
        return text
    
