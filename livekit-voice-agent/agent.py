import logging
import time

from dotenv import load_dotenv

from livekit import agents
from livekit.agents import (
    AgentServer,
    AgentSession,
    Agent,
    inference,
    room_io,
    TurnHandlingOptions,
    AgentStateChangedEvent,
    MetricsCollectedEvent,
    metrics,
)
from livekit.plugins import ai_coustics
# from livekit.plugins.turn_detector.multilingual import MultilingualModel


logger = logging.getLogger(__name__)

load_dotenv(".env.local")

# Made-up test data. Later this comes from Spring Boot.
INFO = {
    "name": "Rahul Sharma",
    "time": "Monday 4 January at 11 AM"
}

class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=f"""You are an AI assistant calling from an eye clinic with an appointment reminder.
                        Say you are an AI. Ask if you are speaking with {INFO['name']}.
                        Only after a clear yes, say the appointment is on {INFO['time']}.
                        Ask if they will attend. If it is the wrong person, share nothing and say goodbye.
                        This is a test, so you cannot cancel or reschedule. Say clinic staff will follow up.
                        Give no medical advice. Use short spoken sentences.""",
            # """You are a helpful voice AI assistant.
            # You eagerly assist users with their questions by providing information from your extensive knowledge.
            # Your responses are concise, to the point, and without any complex formatting or punctuation including emojis, asterisks, or other symbols.
            # You are curious, friendly, and have a sense of humor.""",
        )

server = AgentServer()

@server.rtc_session(agent_name="my-agent")
async def my_agent(ctx: agents.JobContext):
    session = AgentSession(
        stt=inference.STT(model="assemblyai/assemblyai-stt-3-7-realtime-agent"),
        llm=inference.LLM(model="google/gemma-4-31b-it"),
        tts=inference.TTS(
            model="fishaudio/s3-pro",
            voice="933563129e564b19a115bedd57b7406a"
            # voice="fa4c9eb3dccc4806b382b40d61c6b10a", old voice, https://docs.livekit.io/agents/models/tts/fishaudio/
        ),
        turn_handling=TurnHandlingOptions(
            turn_detection=inference.TurnDetector(),
        ),
        preemptive_generation=True, 
        # LLM starts generating a response before the user finishes speaking, based on the current context and conversation history.
        # TradeOff-Mid-sentence direction change, complex multi part instructions, high-accuracy domains
    )

    # Usage and performance monitoring
    usage_collector = metrics.UsageCollector()
    last_eou_metrics: metrics.EOUMetrics | None = None


    @session.on("metrics_collected")
    def _on_metrics_collected(ev: MetricsCollectedEvent):
        nonlocal last_eou_metrics

        if ev.metrics.type == "eou_metrics":
            last_eou_metrics = ev.metrics

        metrics.log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)


    async def log_usage():
        summary = usage_collector.get_summary()
        logger.info("Usage summary: %s", summary)

    ctx.add_shutdown_callback(log_usage)


    @session.on("agent_state_changed")
    def _on_agent_state_changed(ev: AgentStateChangedEvent):
        if ev.new_state == "speaking":
            if last_eou_metrics:
                elapsed = time.time() - last_eou_metrics.timestamp
                logger.info(f"Time to first audio: {elapsed:.3f}s")


    await session.start(
        room=ctx.room,
        agent=Assistant(),
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=ai_coustics.audio_enhancement(model=ai_coustics.EnhancerModel.QUAIL_VF_S),
            ),
        ),
    )

    await session.generate_reply(
        instructions="Greet the user and offer your assistance."
    )


if __name__ == "__main__":
    agents.cli.run_app(server)