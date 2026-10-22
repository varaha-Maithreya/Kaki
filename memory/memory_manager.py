"""
Memory Manager for Kaki 2.0

Keeps per-user conversational memories in process. This is the only memory backend: the earlier
TencentDB-Agent-Memory integration was never wired up (its import path was wrong and its config was
a placeholder), so it has been removed.
"""


class MemoryManager:
    def __init__(self, agent_id: str = "kaki_quirky"):
        self.agent_id = agent_id
        self.memory_store = []

    def add_memory(self, user_id: str, content: str):
        """Save a new memory for the user."""
        self.memory_store.append({"user_id": user_id, "content": content})

    def get_memories(self, user_id: str) -> list:
        """Retrieve relevant memories for the user."""
        return [m["content"] for m in self.memory_store if m["user_id"] == user_id]
