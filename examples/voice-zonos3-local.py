"""Run a Deepgram and OpenAI voice bot with in-process ZONOS3."""

import os

from dotenv import load_dotenv
from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transports.base_transport import BaseTransport
from pipecat.workers.runner import WorkerRunner

from pipecat_zonos3 import Zonos3LocalTTSService

load_dotenv()


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    """Build and run the voice pipeline for the selected transport."""
    stt = DeepgramSTTService(api_key=os.environ["DEEPGRAM_API_KEY"])
    llm = OpenAILLMService(
        api_key=os.environ["OPENAI_API_KEY"],
        settings=OpenAILLMService.Settings(
            system_instruction="Keep replies brief and conversational for spoken playback."
        ),
    )
    tts = Zonos3LocalTTSService(
        device=os.getenv("ZONOS3_DEVICE", "cpu"),
        voices_dir=os.getenv("ZONOS3_VOICES_DIR", "assets/default_voices"),
        settings=Zonos3LocalTTSService.Settings(voice=os.getenv("ZONOS3_VOICE")),
    )

    context = LLMContext()
    user, assistant = LLMContextAggregatorPair(context)
    pipeline = Pipeline([transport.input(), stt, user, llm, tts, transport.output(), assistant])
    worker = PipelineWorker(
        pipeline,
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
        processor_unusable_policy=ProcessorUnusablePolicy.END,
    )
    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)

    @transport.event_handler("on_client_connected")
    async def greet(transport, client):
        context.add_message({"role": "developer", "content": "Say hello and ask how you can help."})
        await worker.queue_frame(LLMRunFrame())

    @transport.event_handler("on_client_disconnected")
    async def finish(transport, client):
        await runner.cancel()

    await runner.run()


async def bot(runner_args: RunnerArguments):
    """Create the transport and start the bot."""
    await run_bot(await create_transport(runner_args), runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
