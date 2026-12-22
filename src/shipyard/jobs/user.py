"""A simulated user: a model that plays the person a trial's harness works for, as a harness's
`user` table asks. It alone reads the task's instruction. Each message it writes is a run of the
harness, and each after the first resumes the harness's own session, as `pi --continue` does, so
the trial is one conversation; the task's tests grade what is left once it ends.

The user's model is called from this process, not through the proxy: its words reach the model
being trained as what it reads, never as what it said.

Harbor's own user agents are not used: they talk to a harness over ACP, which pi does not speak,
and which changes the tools Claude Code has."""

from __future__ import annotations

import json
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any

from harbor.models.agent.context import AgentContext
from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from harbor.agents.base import BaseAgent
    from harbor.environments.base import BaseEnvironment
    from harbor.models.trial.config import AgentConfig

#: What the user is told of how it talks to the harness, under Harbor's own user prompt.
HOW_TO_TALK = Path(__file__).with_name("user.md")
#: The reply that ends the conversation, as `HOW_TO_TALK` states it.
DONE = "DONE"
#: What the user reads before its first message, and for a run that ended without a word.
READY = "(The agent is ready. Write your first message.)"
SILENT = "(The agent said nothing.)"
#: The conversation, in the trial's directory, out of the sandbox's reach.
CONVERSATION = "conversation.json"
#: Tokens a message of the user's may take.
MESSAGE_TOKENS = 2048


class User(BaseModel):
    """The `user` table of a harness: the model that plays the user, and how long it may go on."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    #: The model, as litellm names it, such as `anthropic/claude-haiku-5-5`; its key is the
    #: provider's own variable, where the run runs.
    model: str = Field(min_length=1)
    #: Messages it may send before the conversation is ended for it.
    max_turns: int = Field(default=10, ge=1)

    def lacks(self) -> list[str]:
        """Return the variables its model needs here that are not set."""
        import litellm

        return list(litellm.validate_environment(self.model)["missing_keys"])


#: The user of the trial the runner in this task runs; None for one given the instruction.
USER: ContextVar[User | None] = ContextVar("user", default=None)


class UserApiError(RuntimeError):
    """The user's model could not be called. Its name ends as `admit.endpoint_failed` reads one,
    so the trial is masked: the harness did not end the conversation."""


def resumes(agent: AgentConfig) -> bool:
    """Return whether `agent` can go on with its session, as each message of a user's asks."""
    from harbor.agents.factory import AgentFactory

    return AgentFactory.get_agent_class_from_config(agent).capabilities.resume


class Conversation:
    """Stands for a trial's agent, whose run it makes a conversation with `user`. All else Harbor
    asks of the agent is the agent's own answer."""

    def __init__(self, agent: BaseAgent, user: User) -> None:
        self.agent = agent
        self.user = user

    def __getattr__(self, name: str) -> Any:
        return getattr(self.agent, name)

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        from harbor.trial.simulated_user import render_user_prompt

        goal = render_user_prompt(instruction, HOW_TO_TALK.read_text(encoding="utf-8"))
        seen = [{"role": "system", "content": goal}, {"role": "user", "content": READY}]
        said: list[dict[str, str]] = []
        speak = self.agent.run
        for _ in range(self.user.max_turns):
            message = await self._next(seen)
            if message in ("", DONE):
                break
            # Each run is given a context of its own: Harbor fills the trial's from the
            # harness's logs once this returns, and only while it is empty.
            await speak(message, environment, AgentContext())
            reply = await self._reply(environment)
            said.append({"user": message, "agent": reply})
            (self.agent.logs_dir.parent / CONVERSATION).write_text(
                json.dumps(said, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            seen += [
                {"role": "assistant", "content": message},
                {"role": "user", "content": reply or SILENT},
            ]
            speak = self.agent.resume
            # A prompt module was read with the first message; its session holds it.
            self.agent._prompt_template_path = None

    async def _next(self, seen: list[dict[str, str]]) -> str:
        """Return the user's next message."""
        import litellm

        try:
            found = await litellm.acompletion(
                model=self.user.model, messages=seen, max_tokens=MESSAGE_TOKENS, num_retries=3
            )
        except Exception as failed:
            raise UserApiError(f"the user's model, {self.user.model}: {failed}") from failed
        return (found.choices[0].message.content or "").strip()

    async def _reply(self, environment: BaseEnvironment) -> str:
        """Return what the harness last said, from the trajectory it makes of its logs."""
        logs = self.agent.logs_dir
        if environment.capabilities.mounted:
            await environment.prepare_logs_for_host()
        else:
            await environment.download_dir(
                source_dir=self.agent.environment_logs_dir.as_posix(), target_dir=logs
            )
        made = logs / "trajectory.json"
        made.unlink(missing_ok=True)
        self.agent.populate_context_post_run(AgentContext())
        if not made.is_file():
            raise RuntimeError(f"{self.agent.name()} left no trajectory to read its reply from")
        for step in reversed(json.loads(made.read_text(encoding="utf-8"))["steps"]):
            if step["source"] == "user":
                break
            if step["source"] == "agent" and (text := _text(step.get("message"))):
                return text
        return ""


def _text(message: str | list[dict[str, Any]] | None) -> str:
    if isinstance(message, list):
        message = "\n".join(part.get("text") or "" for part in message)
    return (message or "").strip()
