import asyncio
import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException

# Google
from google import genai
from google.genai import types

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

CALENDARS_PATH = Path(os.getenv("CALENDARS_PATH", BASE_DIR / "calendars.json"))
ROOMS_PATH = Path(os.getenv("ROOMS_PATH", BASE_DIR / "rooms.json"))

# Google
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = "gemini-3.5-flash-lite"

app = FastAPI(title="Campus Study Agents")

GROUP = ("Alex", "Jamie", "Morgan")
GOAL = "Find a quiet room for Alex, Jamie, and Morgan for one hour between 13:00 and 17:00."

def tool(name, description, **properties):
    return {
        "type": "function",
        "name": name,
        "description": description,
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
    }


CALENDAR_TOOL = tool(
    "get_calendar", "Get one group member's busy times for the sample afternoon.",
    student={"type": "string", "enum": list(GROUP)},
)
ROOM_TOOLS = [
    tool("list_rooms", "Get the room names, IDs, seating capacities, and quietness."),
    tool("get_room_slots", "Get the available time slots for one room ID.",
         room_id={"type": "string"}),
]

async def run_agent(client, instructions, tools, execute):
    declarations = [
        types.FunctionDeclaration(
            name=tool_spec["name"],
            description=tool_spec["description"],
            parameters_json_schema=tool_spec["parameters"],
        )
        for tool_spec in tools
    ]

    chat = client.chats.create(
        model=GEMINI_MODEL,
        config=types.GenerateContentConfig(
            system_instruction=instructions,
            tools=[types.Tool(function_declarations=declarations)],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=True
            ),
        ),
    )

    message = GOAL

    for _ in range(8):
        response = await chat.send_message(message)
        calls = response.function_calls or []
        if not calls:
            return

        results = []
        for call in calls:
            result = await execute(call.name, **(call.args or {}))
            results.append(
                types.Part(
                    function_response=types.FunctionResponse(
                        id=call.id,
                        name=call.name,
                        response={"result": result},
                    )
                )
            )

        message = results

    raise RuntimeError("An agent reached its tool-call limit.")

def minutes(clock):
    hour, minute = map(int, clock.split(":"))
    return hour * 60 + minute


def clock(value):
    return f"{value // 60:02d}:{value % 60:02d}"


def group_free_windows(calendars):
    busy = sorted(
        (minutes(start), minutes(end))
        for intervals in calendars.values()
        for start, end in intervals
    )
    windows = []
    cursor = minutes("13:00")
    end_of_day = minutes("17:00")
    for start, end in busy:
        gap_end = min(start, end_of_day)
        if gap_end - cursor >= 60:
            windows.append([cursor, gap_end])
        cursor = max(cursor, end)
    if end_of_day - cursor >= 60:
        windows.append([cursor, end_of_day])
    return windows


def find_match(windows, rooms, slots):
    matches = []
    for room in rooms:
        for start, end in slots[room["id"]]:
            for free_start, free_end in windows:
                meeting_start = max(free_start, minutes(start))
                meeting_end = min(free_end, minutes(end))
                if meeting_end - meeting_start >= 60:
                    matches.append((meeting_start, room["name"]))
    if not matches:
        return None
    start, room = min(matches)
    return {"room": room, "start": clock(start), "end": clock(start + 60)}


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@app.get("/debug")
async def debug():
    return {
        "script": str(Path(__file__).resolve()),
        "rooms_path": str(ROOMS_PATH.resolve()),
        "rooms_exists": ROOMS_PATH.is_file(),
        "rooms_content": load_json(ROOMS_PATH),
        "env_override": os.getenv("ROOMS_PATH"),
    }


@app.post("/plan")
async def plan():
    if not os.getenv("GEMINI_API_KEY"):
        raise HTTPException(503, "Set GEMINI_API_KEY in backend/.env.")
    for path in (CALENDARS_PATH, ROOMS_PATH):
        if not path.is_file():
            raise HTTPException(503, f"Missing data file: {path}")

    rooms = None
    checked_calendars = {}
    checked_slots = {}
    traces = {"Schedule agent": [], "Room agent": []}

    async def schedule_tool(name, student):
        busy = calendars[student]
        checked_calendars[student] = busy
        traces["Schedule agent"].append({
            "tool": name, "arguments": {"student": student}, "result": busy,
        })
        return busy

    async def room_tool(name, room_id=None):
        nonlocal rooms
        if name == "list_rooms":
            rooms = await asyncio.to_thread(load_json, ROOMS_PATH)   # load ROOMS
            result = [
                {key: value for key, value in room.items() if key != "available"}
                for room in rooms
            ]
            arguments = {}
        else:
            room = next((room for room in (rooms or []) if room["id"] == room_id), None)
            arguments = {"room_id": room_id}
            if room is None:
                result = {"error": "Call list_rooms and use a room ID it returns."}
            else:
                result = room["available"]
                checked_slots[room_id] = result
        traces["Room agent"].append({
            "tool": name, "arguments": arguments, "result": result,
        })
        return result

    def eligible_rooms():
        return [room for room in (rooms or []) if room["quiet"] and room["seats"] >= len(GROUP)]

    try:

        calendars = await asyncio.to_thread(load_json, CALENDARS_PATH)

        async with genai.Client(api_key=GEMINI_API_KEY).aio as client:
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(run_agent(
                    client,
                    "You are the schedule agent. Collect the busy times for each named group "
                    "member using get_calendar. Once all three have been checked, finish.",
                    [CALENDAR_TOOL],
                    schedule_tool,
                ))
                tasks.create_task(run_agent(
                    client,
                    "You are the room agent. Discover rooms and obtain the available slots "
                    "for every quiet room that seats the group. Use IDs returned by list_rooms. "
                    "Skip unsuitable rooms. Finish once all suitable rooms have been checked.",
                    ROOM_TOOLS,
                    room_tool,
                ))
        candidates = eligible_rooms()
        if set(checked_calendars) != set(GROUP) or rooms is None or any(
            room["id"] not in checked_slots for room in candidates
        ):
            raise RuntimeError("The agents did not finish checking the sample data.")
        windows = group_free_windows(checked_calendars)
        return {
            "free_windows": [[clock(start), clock(end)] for start, end in windows],
            "recommendation": find_match(windows, candidates, checked_slots),
            "traces": traces,
        }
    except Exception as exc:
        import logging

        logging.getLogger("uvicorn.error").exception("Study plan failed")
        raise HTTPException(502, "Unable to complete the lookup. Check the backend log.") from exc