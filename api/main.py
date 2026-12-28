import sqlite3
from contextlib import asynccontextmanager, closing
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

DB_PATH = Path(__file__).resolve().parents[1] / "db" / "detections.sqlite3"


class FaceDetection(BaseModel):
    event_id: str
    person: str
    timestamp: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(DB_PATH)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""
            CREATE TABLE IF NOT EXISTS face_detections (
                id INTEGER PRIMARY KEY,
                event_id TEXT NOT NULL,
                person TEXT NOT NULL,
                timestamp TEXT NOT NULL
            )
        """)
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/")
def read_root() -> FaceDetection:
    with closing(sqlite3.connect(DB_PATH)) as db:
        db.row_factory = sqlite3.Row
        row = db.execute("""
            SELECT event_id, person, timestamp
            FROM face_detections ORDER BY id DESC LIMIT 1
        """).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="No detections found")
    return FaceDetection(**dict(row))


@app.post("/detect/")
def detected_face(face_data: FaceDetection):
    with closing(sqlite3.connect(DB_PATH)) as db:
        db.execute(
            """
            INSERT INTO face_detections (event_id, person, timestamp)
            VALUES (?, ?, ?)
            """,
            (face_data.event_id, face_data.person, face_data.timestamp),
        )
        db.commit()
    return face_data
