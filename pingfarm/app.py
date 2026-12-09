"""The web service.

    uvicorn pingfarm.app:app --reload

Endpoints
    GET  /                 a simple chat page (demo without WhatsApp)
    GET  /health           is it alive, and which parts are switched on
    GET  /privacy          the privacy policy page (Meta needs a public URL for it)
    POST /ask              JSON {user_id, text, lat, lon}  -> reply   (for testing)
    POST /ask/photo        multipart photo upload          -> reply
    GET  /webhook          Meta's verification handshake
    POST /webhook          incoming WhatsApp messages (Meta Cloud API)
    POST /twilio           incoming WhatsApp messages (Twilio sandbox)
    (Telegram needs no endpoint: a background thread polls Telegram for new messages)
"""
import logging
import os
import threading
from contextlib import nullcontext
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, PlainTextResponse, Response
from pydantic import BaseModel

from .agent import Agent
from .generation import choose_answerer
from .privacy import privacy_html
from .rag.chunking import chunk_all
from .rag.documents import load_documents
from .rag.embed import Embedder
from .rag.search import Retriever
from .state import State
from .telegram_channel import TelegramClient, poll_forever
from .twilio_channel import TwilioClient, parse_twilio, verify_twilio_signature
from .whatsapp import WhatsAppClient, parse_incoming, parse_statuses, verify_signature

ROOT = Path(__file__).resolve().parents[1]

# Secrets live in a local .env file (git-ignored), never in the code. Real environment variables win.
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env", override=False)


def build_agent(state: State | None = None, answerer=None, classifier=None) -> Agent:
    """Wire everything together. Config from our experiments: fixed-200 chunks + header, dense search + reranker
    (hit@3 0.77 on the starter set). The abstain threshold was calibrated on this same retriever.

    PINGFARM_MODE=kiosk (the default) is the village-centre bot: farmer profiles, buttons, four languages (kiosk/).
    PINGFARM_MODE=classic is the earlier question-and-answer bot on its own.

    Two optional switches (environment or .env); both keep the same retrieval, gate and dose guard:
      PINGFARM_ENGINE=langgraph     run the steps as a LangGraph state graph (graph_agent.py)
      PINGFARM_ANSWERER=langchain   write the answer with the LangChain chain (langchain_pipeline.py)"""
    docs = load_documents()
    chunks = chunk_all(docs, "fixed", header=True, size=200, overlap=40)
    embedder = Embedder()
    retriever = Retriever(chunks, embedder)
    engine = Agent
    if os.environ.get("PINGFARM_ENGINE", "").strip().lower() == "langgraph":
        from .graph_agent import GraphAgent

        engine = GraphAgent
    agent = engine(retriever, answerer or choose_answerer(), embedder, state or State(ROOT / "data" / "pingfarm.sqlite"),
                   classifier=classifier, rerank=True)
    if os.environ.get("PINGFARM_MODE", "kiosk").strip().lower() == "classic":
        return agent
    from .kiosk import KioskAgent

    return KioskAgent(agent)


def _load_classifier():
    path = ROOT / "models" / "leaf_classifier.pt"
    if not path.exists():
        return None
    from .vision.classifier import LeafClassifier

    return LeafClassifier.load(path)


class AskBody(BaseModel):
    user_id: str = "demo"
    text: str | None = None
    lat: float | None = None
    lon: float | None = None


def create_app(agent: Agent | None = None, wa: WhatsAppClient | None = None, twilio: TwilioClient | None = None,
               telegram: TelegramClient | None = None) -> FastAPI:
    app = FastAPI(title="PingFarm")
    app.state.agent = agent
    app.state.wa = wa or WhatsAppClient()
    app.state.twilio = twilio or TwilioClient()
    app.state.telegram = telegram or TelegramClient()
    app.state.telegram_stop = threading.Event()

    build_lock = threading.Lock()

    def get_agent() -> Agent:
        # Loading the models takes about a minute. The lock makes two requests that arrive together share ONE load
        # instead of each loading their own copy (which made every answer take minutes).
        with build_lock:
            if app.state.agent is None:
                app.state.agent = build_agent(classifier=_load_classifier())
        return app.state.agent

    app.state.get_agent = get_agent

    @app.on_event("startup")
    def preload_agent():
        # Load the models now, in the background, so the first farmer does not wait. Off for tests (agent given) and
        # with PINGFARM_PRELOAD=0.
        if app.state.agent is None and os.environ.get("PINGFARM_PRELOAD", "1") != "0":
            threading.Thread(target=get_agent, name="preload-agent", daemon=True).start()
            logging.getLogger(__name__).info("loading the models in the background")
        # Telegram: ask for new messages in the background (no public address needed). Only when a bot token is set.
        tg = app.state.telegram
        if not tg.dry_run and os.environ.get("PINGFARM_TELEGRAM_POLL", "1") != "0":
            threading.Thread(target=poll_forever, args=(app, tg, app.state.telegram_stop, process_message),
                             name="telegram-poll", daemon=True).start()
            logging.getLogger(__name__).info("telegram polling started")

    @app.on_event("shutdown")
    def stop_telegram():
        app.state.telegram_stop.set()

    @app.get("/health")
    def health():
        a = app.state.agent
        return {"ok": True, "agent_loaded": a is not None,
                "engine": type(a).__name__ if a else None,
                "photo_diagnosis": bool(a and a.classifier),
                "llm": (getattr(a.answerer, "label", None) or type(a.answerer).__name__) if a else None,
                "whatsapp_dry_run": app.state.wa.dry_run,
                "twilio_dry_run": app.state.twilio.dry_run,
                "telegram_on": not app.state.telegram.dry_run}

    @app.post("/ask")
    def ask(body: AskBody):
        loc = (body.lat, body.lon) if body.lat is not None and body.lon is not None else None
        r = get_agent().handle(body.user_id, text=body.text, location=loc)
        return {"text": r.text, "sources": r.sources, "abstained": r.abstained, "trace": r.trace,
                "buttons": getattr(r, "buttons", [])}

    @app.post("/ask/photo")
    async def ask_photo(user_id: str = Form("demo"), photo: UploadFile = File(...)):
        data = await photo.read()
        if len(data) > 8_000_000:
            raise HTTPException(413, "photo too large")
        r = get_agent().handle(user_id, image=data)
        return {"text": r.text, "sources": r.sources, "abstained": r.abstained, "trace": r.trace}

    @app.get("/webhook")
    def verify(mode: str = Query("", alias="hub.mode"), token: str = Query("", alias="hub.verify_token"),
               challenge: str = Query("", alias="hub.challenge")):
        expected = os.environ.get("WHATSAPP_VERIFY_TOKEN")
        if mode == "subscribe" and expected and token == expected:
            return PlainTextResponse(challenge)
        raise HTTPException(403, "verification failed")

    @app.post("/webhook")
    async def webhook(request: Request, background: BackgroundTasks):
        raw = await request.body()
        if not verify_signature(raw, request.headers.get("X-Hub-Signature-256"), os.environ.get("WHATSAPP_APP_SECRET")):
            raise HTTPException(403, "bad signature")
        # Answer Meta immediately (it retries if we are slow); do the real work in the background.
        payload = await request.json()
        log = logging.getLogger("uvicorn.error")  # the logger whose messages appear in the server's output
        for status, errors in parse_statuses(payload):  # did WhatsApp really deliver what we sent?
            log.warning("delivery report: %s %s", status, errors) if errors or status == "failed" else log.info("delivery report: %s", status)
        for msg in parse_incoming(payload):
            background.add_task(process_message, app, msg)
        return {"status": "received"}

    @app.post("/twilio")
    async def twilio_webhook(request: Request, background: BackgroundTasks):
        """Twilio's WhatsApp sandbox posts a web form here. Answer at once; the reply goes out by Twilio's API."""
        form = {k: str(v) for k, v in (await request.form()).items()}
        proto = request.headers.get("x-forwarded-proto", request.url.scheme)
        host = request.headers.get("x-forwarded-host") or request.headers.get("host", request.url.netloc)
        urls = {f"{proto}://{host}{request.url.path}", str(request.url)}  # Twilio signs the public address it called
        if os.environ.get("TWILIO_WEBHOOK_URL"):
            urls.add(os.environ["TWILIO_WEBHOOK_URL"])
        signature = request.headers.get("X-Twilio-Signature")
        if not any(verify_twilio_signature(u, form, signature, os.environ.get("TWILIO_AUTH_TOKEN")) for u in urls):
            raise HTTPException(403, "bad signature")
        for msg in parse_twilio(form):
            background.add_task(process_message, app, msg, app.state.twilio)
        return Response(content="<Response></Response>", media_type="application/xml")

    @app.get("/privacy", response_class=HTMLResponse)
    def privacy():
        return privacy_html()

    @app.get("/", response_class=HTMLResponse)
    def home():
        return (ROOT / "pingfarm" / "static" / "chat.html").read_text(encoding="utf-8")

    return app


def process_message(app: FastAPI, msg, channel=None) -> None:
    agent, wa = app.state.get_agent(), channel or app.state.wa  # the Meta client unless told otherwise
    if not agent.state.first_time_seeing(msg.msg_id):
        return  # a retry of a message we already handled
    typing = getattr(wa, "typing_while", None)  # channels that can show "typing..." while we think
    with typing(msg.sender) if typing else nullcontext():
        _handle(agent, wa, msg)


def _handle(agent, wa, msg) -> None:
    try:
        if msg.kind == "audio":
            wa.send_text(msg.sender, "Voice notes are coming soon. For now please type your question or send a photo.")
            return
        if msg.kind == "image":
            reply = agent.handle(msg.sender, image=wa.download_media(msg.media_id))
        elif msg.kind == "location":
            reply = agent.handle(msg.sender, location=msg.location)
        elif msg.kind == "text":
            reply = agent.handle(msg.sender, text=msg.text)
        else:
            return
        fmt = getattr(wa, "format_reply", None)  # a channel may lay the reply out its own way (Telegram does)
        if fmt:
            body = fmt(reply.text, reply.sources)
        else:
            body = reply.text
            if reply.sources:
                body += "\n\nSources: " + "; ".join(s["title"] for s in reply.sources[:2])
        buttons = getattr(reply, "buttons", None)
        if buttons is not None and hasattr(wa, "send_sticker"):  # a channel with buttons and stickers (Telegram)
            if getattr(reply, "photo", None) and hasattr(wa, "send_photo"):
                wa.send_photo(msg.sender, reply.photo)
            if reply.sticker:
                wa.send_sticker(msg.sender, reply.sticker)
            wa.send_text(msg.sender, body, buttons=buttons)
        else:
            if buttons:  # elsewhere the choices are listed, to be typed
                body += "\n\n" + "  |  ".join(label for row in buttons for label in row)
            wa.send_text(msg.sender, body)
    except Exception:  # never leave a farmer without any answer
        wa.send_text(msg.sender, "Sorry, something went wrong on my side. Please try again in a little while.")
        raise


app = create_app()
