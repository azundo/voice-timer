import asyncio
import logging
import random
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Optional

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


class TimerEvent(ABC):
    """Base class for timer events."""
    pass


@dataclass
class AddTimeEvent(TimerEvent):
    """Event to add time to a timer."""
    seconds: int


@dataclass
class PauseEvent(TimerEvent):
    """Event to pause a timer."""
    pass


@dataclass
class ResumeEvent(TimerEvent):
    """Event to resume a timer."""
    pass


@dataclass
class Timer:
    id: str
    name: str
    start_time: float
    duration: int
    paused: bool = False
    pause_start_time: Optional[float] = None
    total_pause_duration: float = 0.0
    
    def __post_init__(self):
        """Initialize the event queue after dataclass creation."""
        self.event_queue: asyncio.Queue[TimerEvent] = asyncio.Queue()
    
    @classmethod
    def create(cls, name: str, duration: int) -> 'Timer':
        return cls(
            id=str(uuid.uuid4())[:8],
            name=name,
            start_time=time.time(),
            duration=duration
        )
    
    def remaining_seconds(self) -> int:
        if self.paused and self.pause_start_time:
            # Timer is paused, calculate based on time when it was paused
            elapsed_before_pause = self.pause_start_time - self.start_time - self.total_pause_duration
            remaining = max(0, self.duration - elapsed_before_pause)
        else:
            # Timer is running, calculate based on current time
            elapsed = time.time() - self.start_time - self.total_pause_duration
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
    
    async def send_event(self, event: TimerEvent):
        """Send an event to this timer."""
        await self.event_queue.put(event)
    
    def pause(self):
        """Pause the timer."""
        if not self.paused:
            self.paused = True
            self.pause_start_time = time.time()
    
    def resume(self):
        """Resume the timer."""
        if self.paused and self.pause_start_time:
            self.total_pause_duration += time.time() - self.pause_start_time
            self.paused = False
            self.pause_start_time = None
    
    def add_time(self, seconds: int):
        """Add time to the timer."""
        self.duration += seconds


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
    async def pause_timer(self, context: RunContext, name: str = ""):
        """Pause a timer by name or pause the only active timer if no name provided.

        Args:
            name: The name of the timer to pause. If empty and only one timer exists, pauses that timer.
        """
        
        logger.info(f"Pausing timer with name: '{name}'")
        
        if name:
            # Find timer by name
            timer_to_pause = None
            for timer_id, timer in self._active_timers.items():
                if timer.name.lower() == name.lower():
                    timer_to_pause = timer
                    break
            
            if timer_to_pause:
                if timer_to_pause.paused:
                    context.session.say(f"Timer '{timer_to_pause.name}' is already paused.", add_to_chat_ctx=False)
                else:
                    await timer_to_pause.send_event(PauseEvent())
                    context.session.say(f"Paused timer '{timer_to_pause.name}'.", add_to_chat_ctx=False)
            else:
                context.session.say(f"No active timer found with name '{name}'.", add_to_chat_ctx=False)
        else:
            # No name provided - pause if only one timer
            active_timers = self._active_timers
            if not active_timers:
                context.session.say("No active timers to pause.", add_to_chat_ctx=False)
            elif len(active_timers) == 1:
                timer = next(iter(active_timers.values()))
                if timer.paused:
                    if timer.name:
                        context.session.say(f"Timer '{timer.name}' is already paused.", add_to_chat_ctx=False)
                    else:
                        context.session.say("Timer is already paused.", add_to_chat_ctx=False)
                else:
                    await timer.send_event(PauseEvent())
                    if timer.name:
                        context.session.say(f"Paused timer '{timer.name}'.", add_to_chat_ctx=False)
                    else:
                        context.session.say("Paused timer.", add_to_chat_ctx=False)
            else:
                context.session.say("Multiple timers active. Please specify which timer to pause.", add_to_chat_ctx=False)

    @function_tool
    async def resume_timer(self, context: RunContext, name: str = ""):
        """Resume a paused timer by name or resume the only paused timer if no name provided.

        Args:
            name: The name of the timer to resume. If empty and only one paused timer exists, resumes that timer.
        """
        
        logger.info(f"Resuming timer with name: '{name}'")
        
        if name:
            # Find timer by name
            timer_to_resume = None
            for timer_id, timer in self._active_timers.items():
                if timer.name.lower() == name.lower():
                    timer_to_resume = timer
                    break
            
            if timer_to_resume:
                if not timer_to_resume.paused:
                    context.session.say(f"Timer '{timer_to_resume.name}' is not paused.", add_to_chat_ctx=False)
                else:
                    await timer_to_resume.send_event(ResumeEvent())
                    context.session.say(f"Resumed timer '{timer_to_resume.name}'.", add_to_chat_ctx=False)
            else:
                context.session.say(f"No active timer found with name '{name}'.", add_to_chat_ctx=False)
        else:
            # No name provided - find paused timers
            paused_timers = [timer for timer in self._active_timers.values() if timer.paused]
            if not paused_timers:
                context.session.say("No paused timers to resume.", add_to_chat_ctx=False)
            elif len(paused_timers) == 1:
                timer = paused_timers[0]
                await timer.send_event(ResumeEvent())
                if timer.name:
                    context.session.say(f"Resumed timer '{timer.name}'.", add_to_chat_ctx=False)
                else:
                    context.session.say("Resumed timer.", add_to_chat_ctx=False)
            else:
                context.session.say("Multiple paused timers. Please specify which timer to resume.", add_to_chat_ctx=False)

    @function_tool
    async def add_time_to_timer(self, context: RunContext, additional_seconds: int, name: str = ""):
        """Add time to an existing timer.

        Args:
            additional_seconds: The number of seconds to add to the timer
            name: The name of the timer to add time to. If empty and only one timer exists, adds time to that timer.
        """
        
        logger.info(f"Adding {additional_seconds} seconds to timer with name: '{name}'")
        
        if additional_seconds <= 0:
            context.session.say("Cannot add zero or negative time to a timer.", add_to_chat_ctx=False)
            return
        
        if name:
            # Find timer by name
            timer_to_modify = None
            for timer_id, timer in self._active_timers.items():
                if timer.name.lower() == name.lower():
                    timer_to_modify = timer
                    break
            
            if timer_to_modify:
                await timer_to_modify.send_event(AddTimeEvent(additional_seconds))
                formatted_time = self._format_seconds_for_speech(additional_seconds)
                context.session.say(f"Added {formatted_time} to timer '{timer_to_modify.name}'.", add_to_chat_ctx=False)
            else:
                context.session.say(f"No active timer found with name '{name}'.", add_to_chat_ctx=False)
        else:
            # No name provided - add time if only one timer
            active_timers = self._active_timers
            if not active_timers:
                context.session.say("No active timers to add time to.", add_to_chat_ctx=False)
            elif len(active_timers) == 1:
                timer = next(iter(active_timers.values()))
                await timer.send_event(AddTimeEvent(additional_seconds))
                formatted_time = self._format_seconds_for_speech(additional_seconds)
                if timer.name:
                    context.session.say(f"Added {formatted_time} to timer '{timer.name}'.", add_to_chat_ctx=False)
                else:
                    context.session.say(f"Added {formatted_time} to timer.", add_to_chat_ctx=False)
            else:
                context.session.say("Multiple timers active. Please specify which timer to add time to.", add_to_chat_ctx=False)
    
    def _format_seconds_for_speech(self, seconds: int) -> str:
        """Format seconds for natural speech (e.g., '5 minutes' instead of '300 seconds')."""
        if seconds < 60:
            return f"{seconds} second{'s' if seconds != 1 else ''}"
        elif seconds < 3600:
            minutes = seconds // 60
            remaining_seconds = seconds % 60
            if remaining_seconds == 0:
                return f"{minutes} minute{'s' if minutes != 1 else ''}"
            else:
                return f"{minutes} minute{'s' if minutes != 1 else ''} and {remaining_seconds} second{'s' if remaining_seconds != 1 else ''}"
        else:
            hours = seconds // 3600
            remaining_minutes = (seconds % 3600) // 60
            remaining_seconds = seconds % 60
            
            parts = []
            if hours > 0:
                parts.append(f"{hours} hour{'s' if hours != 1 else ''}")
            if remaining_minutes > 0:
                parts.append(f"{remaining_minutes} minute{'s' if remaining_minutes != 1 else ''}")
            if remaining_seconds > 0:
                parts.append(f"{remaining_seconds} second{'s' if remaining_seconds != 1 else ''}")
            
            if len(parts) == 1:
                return parts[0]
            elif len(parts) == 2:
                return f"{parts[0]} and {parts[1]}"
            else:
                return f"{', '.join(parts[:-1])}, and {parts[-1]}"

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
        """Event-driven timer task that handles pause, resume, and add-time events."""
        timer = self._active_timers.get(timer_id)
        if not timer:
            return
            
        logger.info(f"Starting timer task for {timer_id}")
        
        while True:
            # Check if timer still exists (wasn't cancelled)
            timer = self._active_timers.get(timer_id)
            if not timer:
                logger.info(f"Timer {timer_id} was cancelled")
                return
            
            # If timer is paused, wait for events without timeout
            if timer.paused:
                logger.info(f"Timer {timer_id} is paused, waiting for events")
                try:
                    event = await timer.event_queue.get()
                    await self._handle_timer_event(timer, event)
                    continue
                except Exception as e:
                    logger.error(f"Error handling event for timer {timer_id}: {e}")
                    continue
            
            # Timer is running, wait for remaining time or for an event
            remaining_seconds = timer.remaining_seconds()
            if remaining_seconds <= 0:
                # Timer expired
                break
                
            logger.debug(f"Timer {timer_id} waiting for {remaining_seconds}s or event")
            
            try:
                # Wait for an event or timeout
                event = await asyncio.wait_for(timer.event_queue.get(), timeout=remaining_seconds)
                await self._handle_timer_event(timer, event)
            except asyncio.TimeoutError:
                # Timer expired naturally
                logger.info(f"Timer {timer_id} expired naturally")
                break
            except Exception as e:
                logger.error(f"Error in timer task for {timer_id}: {e}")
                break
        
        # Timer expired - remove from active timers and announce
        timer = self._active_timers.pop(timer_id, None)
        if not timer:
            return  # Was already cancelled
            
        if timer.name:
            message = f"The {timer.name} timer is up."
        else:
            message = "The timer is up."
        
        logger.info(f"Timer expired: {message}")
        session.say(message, add_to_chat_ctx=False)
    
    async def _handle_timer_event(self, timer: Timer, event: TimerEvent):
        """Handle a timer event."""
        if isinstance(event, PauseEvent):
            logger.info(f"Pausing timer {timer.id}")
            timer.pause()
        elif isinstance(event, ResumeEvent):
            logger.info(f"Resuming timer {timer.id}")
            timer.resume()
        elif isinstance(event, AddTimeEvent):
            logger.info(f"Adding {event.seconds} seconds to timer {timer.id}")
            timer.add_time(event.seconds)
        else:
            logger.warning(f"Unknown event type: {type(event)}")
    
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
        
        if timer.paused:
            if timer.name:
                return f"Timer '{timer.name}' is paused with {remaining_formatted} remaining"
            else:
                return f"Timer is paused with {remaining_formatted} remaining"
        else:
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
                
                if timer.paused:
                    return f"Timer '{timer.name}' is paused with {remaining_formatted} remaining"
                else:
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
