from pydantic import BaseModel, Field

class ActionItem(BaseModel):
    task: str
    owner: str | None = None
    deadline: str | None = None

class MeetingExtraction(BaseModel):
    meeting_title: str
    action_items: list[ActionItem]

meeting = MeetingExtraction(
    meeting_title="Engineering Weekly Sync",

    action_items=[
        {
            "task": "Fix authentication API",
            "owner": "Ravi",
            "deadline": "Friday"
        },

        {
            "task": "Update documentation",
            "owner": "Maya",
            "deadline": None
        }
    ]
)

for action in meeting.action_items:
    print(action.task)
    print(action.owner)
    print(action.deadline)


data = meeting.model_dump()

print(data)
print(type(data))

json_data = meeting.model_dump_json(indent=2)

print(json_data)

