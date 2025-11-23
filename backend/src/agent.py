import logging
import json
import os

from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    JobProcess,
    MetricsCollectedEvent,
    RoomInputOptions,
    WorkerOptions,
    cli,
    metrics,
    tokenize,
    function_tool,
    RunContext,
)
from livekit.plugins import murf, silero, google, deepgram, noise_cancellation
from livekit.plugins.turn_detector.multilingual import MultilingualModel

logger = logging.getLogger("agent")
load_dotenv(".env.local")

# ============================================
# JSON ORDER FILE SETUP
# ============================================
ORDER_FILE = "order_state.json"

DEFAULT_ORDER = {
    "drinkType": "",
    "size": "",
    "milk": "",
    "extras": [],
    "quantity": 1,
}


def init_order_file():
    """Create/reset default order JSON file."""
    with open(ORDER_FILE, "w") as f:
        json.dump(DEFAULT_ORDER, f, indent=2)


def read_order():
    with open(ORDER_FILE, "r") as f:
        return json.load(f)


def write_order(data):
    with open(ORDER_FILE, "w") as f:
        json.dump(data, f, indent=2)


# ============================================
# STARBUCKS AGENT
# ============================================
class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="""
You are a friendly Starbucks voice agent.

Your job:
- Greet the customer.
- Ask what they would like to order.
- Collect these fields for a single drink:
  - drinkType (e.g. latte, cappuccino)
  - size (tall, grande, venti)
  - milk (e.g. oat milk, almond milk, soy milk, regular)
  - extras (e.g. extra shot, vanilla syrup) — you may ask multiple times
  - quantity (how many cups)
- Whenever the user clearly provides one of these details,
  call the tool: update_order_state(field=<field_name>, value=<value_as_text>).
- Continue speaking naturally after tool calls.
- When the user says things like "done", "that's it", "complete",
  or it's clear the order is finished, call calculate_bill().

Behavior:
- Be short, polite, and clear.
- Confirm the final order and total bill amount after calculate_bill returns.
- Do NOT mention tools, JSON, or internal details.
- Do NOT call tools randomly; only when the user gives a specific detail.
"""
        )

    # ========================================
    # TOOL 1 — UPDATE ORDER JSON
    # ========================================
    @function_tool
    async def update_order_state(
        self, context: RunContext, field: str, value: str
    ):
        """
        Updates the order JSON.

        Args:
            field: one of "drinkType", "size", "milk", "extras", "quantity"
            value: the value as text. For extras, comma-separated is allowed.
        """
        order = read_order()

        field = field.strip()

        if field == "extras":
            # value can be "extra shot" or "extra shot, vanilla syrup"
            parts = [v.strip() for v in value.split(",") if v.strip()]
            order["extras"].extend(parts)
        elif field == "quantity":
            # try to parse int, fallback 1
            try:
                q = int(value)
                if q > 0:
                    order["quantity"] = q
            except ValueError:
                # ignore, keep previous quantity
                pass
        elif field in order:
            order[field] = value.strip()
        else:
            # unknown field -> ignore silently
            pass

        write_order(order)
        logger.info(f"Updated order state: {order}")
        return {"status": "saved", "order": order}

    # ========================================
    # TOOL 2 — CALCULATE BILL
    # ========================================
    @function_tool
    async def calculate_bill(self, context: RunContext):
        """
        Reads JSON and calculates total bill.
        """
        order = read_order()

        size_price = {"tall": 200, "grande": 250, "venti": 300}
        milk_price = {"oat milk": 25, "almond milk": 25, "soy milk": 20}
        extras_price = {
            "extra shot": 30,
            "vanilla syrup": 20,
            "caramel syrup": 20,
            "extra syrup": 20,
        }

        total = 0

        # base size price
        size = order.get("size", "").lower()
        total += size_price.get(size, 0)

        # milk
        milk = order.get("milk", "").lower()
        total += milk_price.get(milk, 0)

        # extras (list of strings)
        for ex in order.get("extras", []):
            total += extras_price.get(ex.lower(), 0)

        # quantity
        qty = order.get("quantity", 1)
        if not isinstance(qty, int):
            try:
                qty = int(qty)
            except Exception:
                qty = 1
        if qty < 1:
            qty = 1

        total *= qty

        logger.info(f"Final bill calculated: ₹{total} for order: {order}")
        return {
            "total_bill": total,
            "order": order,
        }


# ============================================
# PRE-WARM
# ============================================
def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


# ============================================
# MAIN ENTRYPOINT
# ============================================
async def entrypoint(ctx: JobContext):
    ctx.log_context_fields = {"room": ctx.room.name}

    # reset order for every new session
    init_order_file()

    session = AgentSession(
        stt=deepgram.STT(model="nova-3"),
        llm=google.LLM(model="gemini-2.5-flash"),
        tts=murf.TTS(
            voice="en-US-matthew",
            style="Conversation",
            tokenizer=tokenize.basic.SentenceTokenizer(min_sentence_len=2),
            text_pacing=True,
        ),
        turn_detection=MultilingualModel(),
        vad=ctx.proc.userdata["vad"],
        preemptive_generation=True,
    )

    usage_collector = metrics.UsageCollector()

    @session.on("metrics_collected")
    def _on_metrics(ev: MetricsCollectedEvent):
        metrics.log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)

    async def log_usage():
        logger.info(f"Usage: {usage_collector.get_summary()}")

    ctx.add_shutdown_callback(log_usage)

    await session.start(
        agent=Assistant(),
        room=ctx.room,
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVC()
        ),
    )

    await ctx.connect()


# ============================================
# START WORKER
# ============================================
if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))
