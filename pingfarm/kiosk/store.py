"""Who is sitting at the computer, and what we remember about each farmer.

One Telegram chat (the centre's computer) holds many farmers. Each gets an id like "<chat>:2", and everything the rest
of PingFarm stores (village, crop, chat history) is filed under that id, so one farmer never sees another's details.
"""
import json
import time

IDLE_SECONDS = 20 * 60  # after this long without a message, ask again who is there


class Farmers:
    def __init__(self, db):
        self.db = db
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS kiosk_farmers(farmer_id TEXT PRIMARY KEY, chat TEXT, name TEXT, data TEXT);
            CREATE TABLE IF NOT EXISTS kiosk_session(chat TEXT PRIMARY KEY, farmer_id TEXT, stage TEXT, last REAL);
            """
        )
        db.commit()

    # ---- the chat: who is active right now
    def session(self, chat: str, now: float | None = None) -> tuple[str | None, str | None]:
        row = self.db.execute("SELECT farmer_id, stage, last FROM kiosk_session WHERE chat=?", (chat,)).fetchone()
        if not row or (now or time.time()) - row[2] > IDLE_SECONDS:
            return None, None
        return row[0], row[1]

    def set_session(self, chat: str, farmer_id: str | None, stage: str | None = None):
        self.db.execute("INSERT OR REPLACE INTO kiosk_session(chat, farmer_id, stage, last) VALUES (?,?,?,?)",
                        (chat, farmer_id, stage, time.time()))
        self.db.commit()

    # ---- the farmers
    def names(self, chat: str) -> dict[str, str]:
        """name -> farmer_id, newest first."""
        rows = self.db.execute("SELECT name, farmer_id FROM kiosk_farmers WHERE chat=? ORDER BY rowid DESC", (chat,)).fetchall()
        return dict(rows)

    def create(self, chat: str, name: str) -> str:
        used = [int(f.rsplit(":", 1)[1]) for f in self.names(chat).values()]
        farmer_id = f"{chat}:{max(used, default=0) + 1}"
        self.db.execute("INSERT INTO kiosk_farmers(farmer_id, chat, name, data) VALUES (?,?,?,?)", (farmer_id, chat, name, "{}"))
        self.db.commit()
        return farmer_id

    def get(self, farmer_id: str) -> dict:
        row = self.db.execute("SELECT name, data FROM kiosk_farmers WHERE farmer_id=?", (farmer_id,)).fetchone()
        return {"name": row[0], **json.loads(row[1])} if row else {}

    def save(self, farmer_id: str, data: dict):
        keep = {k: v for k, v in data.items() if k != "name"}
        self.db.execute("UPDATE kiosk_farmers SET data=? WHERE farmer_id=?", (json.dumps(keep, ensure_ascii=False), farmer_id))
        self.db.commit()

    def forget(self, farmer_id: str):
        self.db.execute("DELETE FROM kiosk_farmers WHERE farmer_id=?", (farmer_id,))
        self.db.execute("UPDATE kiosk_session SET farmer_id=NULL, stage=NULL WHERE farmer_id=?", (farmer_id,))
        self.db.commit()
