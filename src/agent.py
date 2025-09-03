import asyncio
import logging
import random
import time
import uuid
from dataclasses import dataclass
from typing import Dict

from dotenv import load_dotenv
from livekit.agents import (
    NOT_GIVEN,
    Agent,
    AgentFalseInterruptionEvent,
    AgentSession,
    JobContext,
    JobProcess,
    MetricsCollectedEvent,
    RoomInputOptions,
    RunContext,
    WorkerOptions,
    cli,
    metrics,
)
from livekit.agents.llm import function_tool
from livekit.plugins import cartesia, deepgram, noise_cancellation, openai, silero
from livekit.plugins.turn_detector.multilingual import MultilingualModel

logger = logging.getLogger("agent")

load_dotenv(".env.local")


@dataclass
class Timer:
    id: str
    name: str
    start_time: float
    duration: int
    
    @classmethod
    def create(cls, name: str, duration: int) -> 'Timer':
        return cls(
            id=str(uuid.uuid4())[:8],
            name=name,
            start_time=time.time(),
            duration=duration
        )
    
    def remaining_seconds(self) -> int:
        elapsed = time.time() - self.start_time
        remaining = max(0, self.duration - elapsed)
        return int(remaining)
    
    def remaining_time_formatted(self) -> str:
        """Return remaining time in natural language format."""
        seconds = self.remaining_seconds()
        
        if seconds <= 0:
            return "expired"
        
        hours = seconds // 3600
        minutes = (seconds % 3600) // 60
        remaining_seconds = seconds % 60
        
        parts = []
        if hours > 0:
            parts.append(f"{hours} hour{'s' if hours != 1 else ''}")
        if minutes > 0:
            parts.append(f"{minutes} minute{'s' if minutes != 1 else ''}")
        if remaining_seconds > 0 or not parts:  # Include seconds if no other units or if there are remaining seconds
            parts.append(f"{remaining_seconds} second{'s' if remaining_seconds != 1 else ''}")
        
        if len(parts) == 1:
            return parts[0]
        elif len(parts) == 2:
            return f"{parts[0]} and {parts[1]}"
        else:
            return f"{', '.join(parts[:-1])}, and {parts[-1]}"


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="""You are a timer assistant. You only respond to queries about timers.
            You can set timers, check timer status, and announce when timers expire.
            For any non-timer related questions, just ignore the user and do not respond at all.
            Keep all responses brief and direct.""",
        )
        self._active_timers: Dict[str, Timer] = {}

    # all functions annotated with @function_tool will be passed to the LLM when this
    # agent is active
    @function_tool
    async def lookup_weather(self, context: RunContext, location: str):
        """Use this tool to look up current weather information in the given location.

        If the location is not supported by the weather service, the tool will indicate this. You must tell the user the location's weather is unavailable.

        Args:
            location: The location to look up weather information for (e.g. city name)
        """

        logger.info(f"Looking up weather for {location}")

        weather_forecasts = [
            "sunny with a temperature of 72 degrees",
            "partly cloudy with a temperature of 68 degrees and light winds",
            "rainy with a temperature of 65 degrees and moderate rainfall",
            "overcast with a temperature of 70 degrees and high humidity",
            "clear skies with a temperature of 75 degrees and gentle breeze",
            "foggy with a temperature of 63 degrees and low visibility",
            "thunderstorms with a temperature of 69 degrees and heavy rain",
            "partly sunny with a temperature of 71 degrees and scattered clouds"
        ]

        return random.choice(weather_forecasts)

    @function_tool
    async def check_timer(self, context: RunContext, name: str = ""):
        """Check the remaining time on a timer.

        Args:
            name: The name of the timer to check. If empty, will report on unnamed timer or provide general status.
        """
        
        logger.info(f"Checking timer status for name: '{name}'")
        
        if name:
            context.session.say(self.get_timer_status_by_name(name), add_to_chat_ctx=False)
            return
        else:
            # If no name provided, check for any active timers
            active_timers = self._active_timers
            if not active_timers:
                context.session.say("No active timers.", add_to_chat_ctx=False)
                return
            
            if len(active_timers) == 1:
                timer = next(iter(active_timers.values()))
                if timer.name:
                    context.session.say(self.get_timer_status_by_name(timer.name), add_to_chat_ctx=False)
                    return
                else:
                    context.session.say(self.get_timer_status(timer.id), add_to_chat_ctx=False)
                    return
            else:
                # Multiple timers, list them all
                status_list = []
                for timer in active_timers.values():
                    remaining = timer.remaining_seconds()
                    if remaining > 0:
                        if timer.name:
                            status = self.get_timer_status_by_name(timer.name)
                            status_list.append(status.replace("Timer ", "").replace(" has ", ": "))
                        else:
                            status = self.get_timer_status(timer.id)
                            status_list.append(status.replace("Timer has ", "Unnamed timer: "))
                
                if not status_list:
                    context.session.say("All timers have expired.")
                    return
                
                context.session.say("Active timers: " + ", ".join(status_list))

    @function_tool
    async def cancel_timer(self, context: RunContext, name: str = ""):
        """Cancel a timer by name or cancel the only active timer if no name provided.

        Args:
            name: The name of the timer to cancel. If empty and only one timer exists, cancels that timer.
        """
        
        logger.info(f"Cancelling timer with name: '{name}'")
        
        if name:
            # Find timer by name
            timer_to_cancel = None
            for timer_id, timer in self._active_timers.items():
                if timer.name.lower() == name.lower():
                    timer_to_cancel = (timer_id, timer)
                    break
            
            if timer_to_cancel:
                timer_id, timer = timer_to_cancel
                self._active_timers.pop(timer_id)
                context.session.say(f"Cancelled timer '{timer.name}'.", add_to_chat_ctx=False)
            else:
                context.session.say(f"No active timer found with name '{name}'.", add_to_chat_ctx=False)
        else:
            # No name provided - cancel if only one timer
            active_timers = self._active_timers
            if not active_timers:
                context.session.say("No active timers to cancel.", add_to_chat_ctx=False)
            elif len(active_timers) == 1:
                timer_id, timer = next(iter(active_timers.items()))
                self._active_timers.pop(timer_id)
                if timer.name:
                    context.session.say(f"Cancelled timer '{timer.name}'.", add_to_chat_ctx=False)
                else:
                    context.session.say("Cancelled timer.", add_to_chat_ctx=False)
            else:
                context.session.say("Multiple timers active. Please specify which timer to cancel.", add_to_chat_ctx=False)

    @function_tool
    async def set_timer(self, context: RunContext, duration_seconds: int, name: str = ""):
        """Set a timer for the specified duration in seconds.

        Args:
            duration_seconds: The duration of the timer in seconds
            name: Optional name for the timer (e.g., "cooking", "break", "meeting")
        """
        
        logger.info(f"Setting timer for {duration_seconds} seconds with name: '{name}'")
        
        if duration_seconds <= 0:
            return "Timer duration must be greater than 0 seconds."
        
        if duration_seconds > 86400:  # 24 hours
            return "Timer duration cannot exceed 24 hours."
        
        # Create and track the timer
        timer = Timer.create(name, duration_seconds)
        self._active_timers[timer.id] = timer
        
        # Start the timer in the background
        asyncio.create_task(self._timer_task(timer.id, context.session))
        
        if name:
            return f"Timer '{name}' set for {duration_seconds} seconds."
        else:
            return f"Timer set for {duration_seconds} seconds."
    
    async def _timer_task(self, timer_id: str, session: AgentSession):
        """Background task that waits for the timer duration and then announces completion."""
        timer = self._active_timers.get(timer_id)
        if not timer:
            return
        
        await asyncio.sleep(timer.duration)
        
        # Check if timer still exists (wasn't cancelled) and remove it
        timer = self._active_timers.pop(timer_id, None)
        if not timer:
            # Timer was cancelled while we were sleeping
            return
        
        if timer.name:
            message = f"The {timer.name} timer is up."
        else:
            message = "The timer is up."
        
        logger.info(f"Timer expired: {message}")
        
        # Generate a reply through the agent session
        session.say(message, add_to_chat_ctx=False)
    
    def get_active_timers(self) -> Dict[str, Timer]:
        """Return a copy of all active timers."""
        return self._active_timers.copy()
    
    def get_timer_status(self, timer_id: str) -> str:
        """Get the remaining time for a specific timer."""
        timer = self._active_timers.get(timer_id)
        if not timer:
            return "Timer not found"
        
        remaining_formatted = timer.remaining_time_formatted()
        if remaining_formatted == "expired":
            return "Timer has expired"
        
        if timer.name:
            return f"Timer '{timer.name}' has {remaining_formatted} remaining"
        else:
            return f"Timer has {remaining_formatted} remaining"
    
    def get_timer_status_by_name(self, name: str) -> str:
        """Get the remaining time for a timer by name."""
        for timer in self._active_timers.values():
            if timer.name.lower() == name.lower():
                remaining_formatted = timer.remaining_time_formatted()
                if remaining_formatted == "expired":
                    return f"Timer '{timer.name}' has expired"
                return f"Timer '{timer.name}' has {remaining_formatted} remaining"
        
        return f"No active timer found with name '{name}'"


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


async def entrypoint(ctx: JobContext):
    # Logging setup
    # Add any other context you want in all log entries here
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }

    # Set up a voice AI pipeline using OpenAI, Cartesia, Deepgram, and the LiveKit turn detector
    session = AgentSession(
        # A Large Language Model (LLM) is your agent's brain, processing user input and generating a response
        # See all providers at https://docs.livekit.io/agents/integrations/llm/
        llm=openai.LLM(model="gpt-5-nano"),
        # Speech-to-text (STT) is your agent's ears, turning the user's speech into text that the LLM can understand
        # See all providers at https://docs.livekit.io/agents/integrations/stt/
        stt=deepgram.STT(model="nova-3", language="multi"),
        # Text-to-speech (TTS) is your agent's voice, turning the LLM's text into speech that the user can hear
        # See all providers at https://docs.livekit.io/agents/integrations/tts/
        tts=cartesia.TTS(voice="6f84f4b8-58a2-430c-8c79-688dad597532"),
        # VAD and turn detection are used to determine when the user is speaking and when the agent should respond
        # See more at https://docs.livekit.io/agents/build/turns
        turn_detection=MultilingualModel(),
        vad=ctx.proc.userdata["vad"],
        # allow the LLM to generate a response while waiting for the end of turn
        # See more at https://docs.livekit.io/agents/build/audio/#preemptive-generation
        preemptive_generation=True,
    )

    # To use a realtime model instead of a voice pipeline, use the following session setup instead:
    # session = AgentSession(
    #     # See all providers at https://docs.livekit.io/agents/integrations/realtime/
    #     llm=openai.realtime.RealtimeModel(voice="marin")
    # )

    # sometimes background noise could interrupt the agent session, these are considered false positive interruptions
    # when it's detected, you may resume the agent's speech
    @session.on("agent_false_interruption")
    def _on_agent_false_interruption(ev: AgentFalseInterruptionEvent):
        logger.info("false positive interruption, resuming")
        session.generate_reply(instructions=ev.extra_instructions or NOT_GIVEN)

    # Metrics collection, to measure pipeline performance
    # For more information, see https://docs.livekit.io/agents/build/metrics/
    usage_collector = metrics.UsageCollector()

    @session.on("metrics_collected")
    def _on_metrics_collected(ev: MetricsCollectedEvent):
        metrics.log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)

    async def log_usage():
        summary = usage_collector.get_summary()
        logger.info(f"Usage: {summary}")

    ctx.add_shutdown_callback(log_usage)

    # # Add a virtual avatar to the session, if desired
    # # For other providers, see https://docs.livekit.io/agents/integrations/avatar/
    # avatar = hedra.AvatarSession(
    #   avatar_id="...",  # See https://docs.livekit.io/agents/integrations/avatar/hedra
    # )
    # # Start the avatar and wait for it to join
    # await avatar.start(session, room=ctx.room)

    # Start the session, which initializes the voice pipeline and warms up the models
    await session.start(
        agent=Assistant(),
        room=ctx.room,
        room_input_options=RoomInputOptions(
            # LiveKit Cloud enhanced noise cancellation
            # - If self-hosting, omit this parameter
            # - For telephony applications, use `BVCTelephony` for best results
            noise_cancellation=noise_cancellation.BVC(),
        ),
    )

    # Join the room and connect to the user
    await ctx.connect()


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))
