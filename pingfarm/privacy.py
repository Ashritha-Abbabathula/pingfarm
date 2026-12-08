"""The privacy policy page (Meta asks for a public URL before an app can be published). Plain words, no tracking."""
import html
import os

POLICY = """
<h1>PingFarm privacy policy</h1>
<p>PingFarm is a free farm advisory assistant for tomato and potato. A farmer chats with it in Telegram, often on a
shared computer at a village centre. It gives advice taken from public agriculture documents and shows the source.
It is a learning project and not a commercial service.</p>

<h2>What we collect</h2>
<ul>
  <li>The chat ID, the name you type to pick your profile, your language, and your messages and leaf photos.</li>
  <li>Things you tell the assistant: village or location, crop, soil type, soil test readings, planting date, how much
  you want to sell and your transport cost.</li>
</ul>

<h2>Why</h2>
<p>Only to answer you. We do not sell your data or share it for advertising.</p>

<h2>Who else sees it</h2>
<p>Telegram (or WhatsApp) carries the messages. <b>Google Gemini</b> receives your messages with a little of the recent
chat so it can understand them, the replies so it can translate them (a reply may contain your name), and
<b>your leaf photos</b> for a second opinion. Phone, email, Aadhaar and PAN numbers typed in a message are hidden first.
Your village name or location is sent to map and weather services (Open-Meteo, OpenStreetMap).</p>

<h2>On a shared computer</h2>
<p>Tap <b>End</b> when you finish. Other people using the same chat can see earlier messages on the screen and can
choose your name, because there is no password. Do not type anything you want to keep private.</p>

<h2>How long we keep it</h2>
<p>Your profile and message history stay until you delete them.</p>

<h2>Deleting your data</h2>
<p>Open your profile and send <b>delete my data</b>. Your profile, location and message history are removed from our
database straight away. Messages still visible in Telegram must be cleared in Telegram.</p>

<h2>Advice limits</h2>
<p>PingFarm gives general information from published sources. It does not replace a local agriculture officer
(Krishi Vigyan Kendra). It never states a pesticide amount that is not written in a source.</p>
{contact}
"""

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>PingFarm privacy policy</title>
<style>body{{font-family:system-ui,sans-serif;max-width:42rem;margin:2rem auto;padding:0 1rem;line-height:1.55;color:#1a1a1a}}
h1{{font-size:1.6rem}}h2{{font-size:1.15rem;margin-top:1.6rem}}</style></head>
<body>{body}</body></html>"""


def privacy_html() -> str:
    """The page. The contact line shows only if PINGFARM_CONTACT_EMAIL is set (nothing personal is published by default)."""
    email = os.environ.get("PINGFARM_CONTACT_EMAIL", "").strip()
    contact = f"<h2>Contact</h2><p>Questions: {html.escape(email)}</p>" if email else ""
    return PAGE.format(body=POLICY.format(contact=contact))
