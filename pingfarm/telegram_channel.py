"""Telegram as a third way in (next to Meta's WhatsApp Cloud API and Twilio's WhatsApp sandbox).

Why: Telegram bots are free and need no business verification, no payment and no public web address. The bot asks
Telegram for new messages ("long polling") instead of waiting for Telegram to call us, so it works from a laptop
with nothing else running.

    TELEGRAM_BOT_TOKEN   from @BotFather in Telegram (looks like 123456:ABC...). It is a secret: only in .env.

Messages become the same Incoming object the other channels produce, so the agent does not know the difference.
"""
import logging
import os
import re
import threading
from contextlib import contextmanager
from pathlib import Path

import httpx

from .whatsapp import Incoming

PIN_BUTTON = "📍 Share exact location"   # a key that makes Telegram send the phone's GPS spot

API = "https://api.telegram.org"
MAX_BODY = 4000  # Telegram allows 4096 characters per message
STICKERS = Path(__file__).resolve().parent / "static" / "mascot"
log = logging.getLogger("uvicorn.error")

# httpx logs every request address at INFO level, and Telegram's address contains the bot token.
logging.getLogger("httpx").setLevel(logging.WARNING)


def parse_update(update: dict) -> list[Incoming]:
    """One Telegram update -> zero or one Incoming. Ids are prefixed so they never clash with other channels."""
    m = update.get("message")
    if not m or "chat" not in m:
        return []
    msg_id = f"tg:{update.get('update_id')}"
    inc = Incoming(msg_id=msg_id, sender=str(m["chat"]["id"]), kind="other")
    if m.get("location"):
        inc.kind, inc.location = "location", (float(m["location"]["latitude"]), float(m["location"]["longitude"]))
    elif m.get("photo"):
        inc.kind, inc.media_id, inc.text = "image", m["photo"][-1]["file_id"], m.get("caption")  # last = biggest size
    elif m.get("voice") or m.get("audio"):
        inc.kind = "audio"
    elif m.get("text"):
        text = m["text"].strip()
        if text.startswith("/start"):
            text = "hello"  # Telegram sends /start when someone opens the bot: treat it as a greeting
        inc.kind, inc.text = "text", text
    return [inc] if inc.kind != "other" else []


_CITE = re.compile(r"\s*\[\d+(?:\s*[,;]\s*\d+)*\]")        # [2] or [1, 3]: passage numbers mean nothing to a farmer
_STEPS = re.compile(r"[ \t]+(?=\d{1,2}\.\s)")                  # " 2. Grow ..." -> start the step on its own line


def format_reply(text: str, sources: list[dict], max_sources: int = 2) -> str:
    """Make a reply easy to read in a chat bubble: one step per line, no stray citation numbers, then a short
    list of sources (title and link). Plain text only: no Markdown to break on odd characters."""
    body = _CITE.sub("", text).strip()
    if len(re.findall(r"(?:^|\s)\d{1,2}\.\s", body)) >= 2:  # only split real numbered lists
        body = _STEPS.sub("\n", body)
    body = re.sub(r"[ \t]+\n", "\n", body)
    body = re.sub(r"\n{3,}", "\n\n", body)
    shown = [s for s in sources if s.get("title")][:max_sources]
    if shown:
        body += "\n\nSources:\n" + "\n".join(f"- {s['title']}" + (f"\n  {s['url']}" if s.get("url") else "") for s in shown)
    return body


class TelegramClient:
    """Same two methods the app uses on the other clients (send_text, download_media), plus get_updates."""
    format_reply = staticmethod(format_reply)  # the app uses this when a channel provides it

    def __init__(self, token: str | None = None, dry_run: bool | None = None):
        self.token = token or os.environ.get("TELEGRAM_BOT_TOKEN")
        self.dry_run = dry_run if dry_run is not None else not self.token
        self.sent: list[tuple[str, str]] = []
        self.keyboards: list[list] = []      # the buttons sent with each of those messages
        self.photos: list[bytes] = []
        self.stickers: list[str] = []

    def _url(self, method: str) -> str:
        return f"{API}/bot{self.token}/{method}"

    def send_text(self, to: str, body: str, buttons: list[list[str]] | None = None):
        """`buttons` become big tap-to-answer keys under the typing box; an empty list removes them."""
        self.sent.append((to, body))
        self.keyboards.append(buttons)
        if self.dry_run:
            return
        parts = range(0, len(body), MAX_BODY) or [0]
        for i in parts:
            message = {"chat_id": to, "text": body[i:i + MAX_BODY], "disable_web_page_preview": True}  # no big link cards
            if buttons is not None and i == parts[-1]:
                message["reply_markup"] = ({"keyboard": [[({"text": label, "request_location": True} if label == PIN_BUTTON else {"text": label})
                                                          for label in row] for row in buttons],
                                            "resize_keyboard": True, "is_persistent": True}
                                           if buttons else {"remove_keyboard": True})
            httpx.post(self._url("sendMessage"), json=message, timeout=20).raise_for_status()

    def send_photo(self, to: str, png: bytes):
        """A picture (the government site's captcha). Never worth failing a reply over."""
        self.photos.append(png)
        if self.dry_run:
            return
        try:
            httpx.post(self._url("sendPhoto"), data={"chat_id": to}, files={"photo": ("captcha.png", png, "image/png")},
                       timeout=20).raise_for_status()
        except Exception as e:
            log.warning("photo not sent: %s", type(e).__name__)

    def send_sticker(self, to: str, mood: str):
        """A picture of Chitti. Never worth failing a reply over."""
        path = STICKERS / f"{mood}.webp"
        if not path.exists():
            return
        self.stickers.append(mood)
        if self.dry_run:
            return
        try:
            httpx.post(self._url("sendSticker"), data={"chat_id": to},
                       files={"sticker": (path.name, path.read_bytes(), "image/webp")}, timeout=20).raise_for_status()
        except Exception as e:
            log.warning("sticker not sent: %s", type(e).__name__)  # not the message: it holds the token

    @contextmanager
    def typing_while(self, to: str):
        """Show "typing..." in the chat for as long as the block runs (Telegram clears it after about 5 seconds)."""
        stop = threading.Event()

        def pulse():
            while not stop.is_set():
                try:
                    if not self.dry_run:
                        httpx.post(self._url("sendChatAction"), json={"chat_id": to, "action": "typing"}, timeout=10)
                except Exception:
                    pass  # a missed indicator is not worth failing the answer
                stop.wait(4)

        t = threading.Thread(target=pulse, daemon=True)
        t.start()
        try:
            yield
        finally:
            stop.set()

    def download_media(self, file_id: str) -> bytes:
        info = httpx.get(self._url("getFile"), params={"file_id": file_id}, timeout=20).raise_for_status().json()
        path = info["result"]["file_path"]
        return httpx.get(f"{API}/file/bot{self.token}/{path}", timeout=60).raise_for_status().content

    def get_updates(self, offset: int | None, wait: int = 25) -> list[dict]:
        params = {"timeout": wait, "allowed_updates": '["message"]'}
        if offset is not None:
            params["offset"] = offset
        r = httpx.get(self._url("getUpdates"), params=params, timeout=wait + 10).raise_for_status().json()
        return r.get("result", [])


def poll_forever(app, client: TelegramClient, stop: threading.Event, handler) -> None:
    """Fetch new messages and hand each to `handler(app, msg, client)`. Survives network errors."""
    offset = None
    while not stop.is_set():
        try:
            for update in client.get_updates(offset):
                offset = update["update_id"] + 1
                for msg in parse_update(update):
                    try:
                        handler(app, msg, client)
                    except Exception:
                        log.exception("telegram message failed")
        except Exception as e:  # network blip, Telegram hiccup: wait and try again
            log.warning("telegram poll error: %s", type(e).__name__)  # never log the exception text: it holds the token
            stop.wait(5)
